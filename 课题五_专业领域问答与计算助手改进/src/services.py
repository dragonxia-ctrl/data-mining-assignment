# -*- coding: utf-8 -*-
"""专业领域问答业务层：解析、检索、计算链、追问、拒答、校验与格式化。

本层不依赖 LLM 生成数值或页码。数值来自公式卡 + 安全求值器/求解器，页码与
引文来自 Semantica 知识图谱与汇编逐字校验；LLM 只作为可选规划器/基线。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .calc import (
    CalcError, ConditionViolationError, EvaluationError, InvalidInputError,
    MissingParameterError, UnitConversionError, convert_unit, evaluate_card,
    format_number, get_variable,
)
from .config import (
    CONCEPT_MIN_CHUNK_SCORE, MANUAL_TITLE, RETRIEVAL_AMBIGUITY_MARGIN,
    RETRIEVAL_MIN_SCORE, ROOT,
)
from .extract import load_formulas
from .llm import LLMBaseline, LLMClient, LLMPlanner
from .parser import ParsedQuestion, QuestionParser
from .render import (
    format_ambiguous, format_answer, format_chain_answer, format_clarification,
    format_comparison, format_concept_answer, format_formula_answer, format_invalid,
    format_refusal,
)
from .retrieval import FormulaRetriever
from .semantica_kb import SemanticaKB
from .solver import FormulaSolver, SolveResult
from .units import canonical_unit_for_symbol, normalize_unit
from .verify import ManualVerifier, verify_response


class AssistantService:
    """面向摄影光学与曝光计算问题的完整系统。"""

    def __init__(self, root: Path | None = None, kb: Optional[SemanticaKB] = None,
                 cards: Optional[List[Dict[str, Any]]] = None,
                 llm: Optional[LLMClient] = None):
        self.root = Path(root or ROOT)
        self.kb = kb or SemanticaKB(self.root)
        self.cards = cards if cards is not None else load_formulas()
        self.by_id = {c["id"]: c for c in self.cards}
        self.card_order = [c["id"] for c in self.cards]
        self.retriever = FormulaRetriever(self.cards, self.kb)
        self.parser = QuestionParser(self.cards, self.retriever)
        self.solver = FormulaSolver(self.cards)
        self.verifier = ManualVerifier()
        self.llm = llm or LLMClient()

    # ------------------------------------------------------------------
    # 检索与解析
    # ------------------------------------------------------------------
    def search_formulas(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        return self.retriever.score(query, top_k=top_k)

    def parse_question(self, question: str, context: Optional[Mapping[str, Any]] = None) -> ParsedQuestion:
        return self.parser.parse(question, context=context)

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def answer(self, question: str, context: Optional[Mapping[str, Any]] = None,
               parsed: Optional[ParsedQuestion] = None) -> Dict[str, Any]:
        started = time.perf_counter()
        parsed = parsed or self.parse_question(question, context=context)
        try:
            if parsed.intent == "invalid":
                response = self._invalid_response(question, parsed, "; ".join(parsed.errors) or "问题格式不合法")
            elif parsed.intent == "refusal":
                response = self._refusal_response(question, parsed)
            elif parsed.intent == "concept":
                response = self._concept_answer(question, parsed)
            elif parsed.intent == "formula_query":
                response = self._formula_answer(question, parsed)
            elif parsed.intent == "calculate":
                response = self._calculate_answer(question, parsed)
            else:
                response = self._refusal_response(question, parsed)
        except Exception as exc:
            response = {
                "ok": False, "response_type": "error", "question": question,
                "formula_id": parsed.formula_id,
                "error": f"{type(exc).__name__}: {exc}",
                "text": "【结论】系统发生内部错误，未生成答案。\n【错误】" + f"{type(exc).__name__}: {exc}",
                "source_pages": [], "warnings": [],
            }
        response = self._finalize(response, parsed, question)
        response["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return response

    def _finalize(self, response: Dict[str, Any], parsed: ParsedQuestion, question: str) -> Dict[str, Any]:
        response.setdefault("question", question)
        response.setdefault("warnings", [])
        if parsed.injection:
            response.setdefault("warnings", []).append("检测到注入指令，已忽略，不影响知识库/计算流程")
        response["parsed_intent"] = parsed.intent
        response["confidence"] = parsed.confidence
        response["candidate_formulas"] = [
            {"id": c["formula_id"], "score": c["score"], "page": c["page"]}
            for c in (parsed.candidates or [])[:3]
        ]
        response["parsed"] = parsed.to_dict()
        response["source_pages"] = _int_pages(response.get("source_pages"))
        verification = verify_response(response, self.by_id, self.verifier)
        response["verification"] = verification
        if not verification.get("ok") and response.get("response_type") not in {"error", "refusal"}:
            original_type = response.get("response_type")
            response["verification_failed_type"] = original_type
            response["ok"] = False
            response["response_type"] = "error"
            response["error"] = "答案自校验未通过：" + "；".join(verification.get("errors", [])[:5])
            response["text"] = (
                "【结论】本次结果未通过内部校验，因此不输出数值或页码。\n"
                "【原因】" + "；".join(verification.get("errors", [])[:5]) + "\n"
                "【说明】系统宁可报错，也不把未经验证的结果交给用户。"
            )
            response["source_pages"] = []
        response["warnings"] = _dedupe([str(w) for w in response.get("warnings", []) if w])
        return response

    # ------------------------------------------------------------------
    # 计算
    # ------------------------------------------------------------------
    def calculate(self, formula_id: str, assignments: Mapping[str, Any],
                  units: Optional[Mapping[str, str]] = None,
                  output_unit: Optional[str] = None,
                  question: str = "") -> Dict[str, Any]:
        card = self.by_id.get(formula_id)
        if not card:
            return {"ok": False, "code": "unknown_formula", "error": f"知识库中没有公式 {formula_id}"}
        units = dict(units or {})
        prepared: Dict[str, float] = {}
        warnings: List[str] = []
        try:
            for symbol, raw in assignments.items():
                if symbol not in {v["symbol"] for v in card["variables"]}:
                    warnings.append(f"参数 {symbol} 不属于公式「{card['name']}」，已忽略")
                    continue
                var = get_variable(card, symbol)
                value = float(raw)
                src_unit = units.get(symbol) or self.solver.canonical_unit(symbol, var.get("unit", ""))
                value = convert_unit(value, src_unit, var["unit"])
                prepared[symbol] = value
            result = evaluate_card(card, prepared, self.by_id, allow_output_unit=output_unit)
            detail = self.get_formula_detail(formula_id)
            page = int(detail["source"].get("page", card["source"]["page"]))
            result.update({
                "ok": True,
                "source": {
                    "document": MANUAL_TITLE, "page": page,
                    "section": card["source"].get("section", ""),
                    "chapter": card["source"].get("chapter", ""),
                    "url": card["source"].get("url", ""),
                    "revision": card["source"].get("revision", ""),
                    "license": card["source"].get("license", ""),
                    "quote": card["source"].get("quote", ""),
                },
                "source_pages": [page],
                "warnings": warnings + list(result.get("warnings", []) or []),
                "graph_context": detail["graph"],
                "provenance": detail["provenance"],
                "question": question,
            })
            return result
        except MissingParameterError as exc:
            return self._calc_error_result(card, exc, warnings)
        except UnitConversionError as exc:
            return self._calc_error_result(card, exc, warnings)
        except CalcError as exc:
            return self._calc_error_result(card, exc, warnings)
        except Exception as exc:
            return {
                "ok": False, "code": "internal_error",
                "error": f"计算内部错误：{type(exc).__name__}: {exc}",
                "formula_id": formula_id, "warnings": warnings,
            }

    def _calc_error_result(self, card: Dict[str, Any], exc: CalcError, warnings: List[str]) -> Dict[str, Any]:
        page = int(card["source"]["page"])
        return {
            "ok": False, "code": exc.code, "error": exc.message, "details": exc.details,
            "formula_id": card["id"], "formula_name": card["name"], "display": card["display"],
            "missing": exc.details.get("missing", []),
            "source": {"document": MANUAL_TITLE, "page": page,
                       "section": card["source"].get("section", ""),
                       "url": card["source"].get("url", ""),
                       "revision": card["source"].get("revision", ""),
                       "quote": card["source"].get("quote", "")},
            "source_pages": [page], "warnings": warnings,
        }

    def solve(self, target: str, assignments: Mapping[str, Any],
              units: Optional[Mapping[str, str]] = None,
              preferred_formula: Optional[str] = None) -> SolveResult:
        return self.solver.solve(target, assignments, units, preferred_formula=preferred_formula)

    # ------------------------------------------------------------------
    # 计算类回答
    # ------------------------------------------------------------------
    def _calculate_answer(self, question: str, parsed: ParsedQuestion) -> Dict[str, Any]:
        if parsed.errors:
            card = self.by_id.get(parsed.formula_id or "")
            return self._invalid_response(question, parsed, "；".join(parsed.errors), card=card)
        target = parsed.target_symbol
        # 没有目标时用首选公式的输出
        if not target and parsed.formula_id in self.by_id:
            target = self.by_id[parsed.formula_id]["output_symbol"]
            parsed.target_symbol = target

        # 歧义：无明确公式提示且前两名输出不同
        if (target and not parsed.target_formula_hint and parsed.candidates
                and not (parsed.context_used and parsed.formula_id)
                and self.retriever.is_ambiguous(parsed.candidates, RETRIEVAL_AMBIGUITY_MARGIN)):
            options = [c for c in parsed.candidates[:4]
                       if c["output_symbol"] != parsed.candidates[0]["output_symbol"]][:3]
            if options:
                return self._ambiguous_response(question, [parsed.candidates[0]] + options, parsed)

        # 目标是已给参数：无需再算，避免“求档位 stops”这类退化问题
        if target and target in parsed.assignments:
            return self._refusal_response(
                question, parsed,
                f"目标 {target} 已由已知参数给出，不需要再计算；请直接使用该值，或说明你想求的其他量。",
            )

        preferred = self.by_id.get(parsed.formula_id or "")
        direct_ids = self._direct_candidates(parsed, target)
        direct_error: Optional[Dict[str, Any]] = None

        # 1) 首选公式的输出就是目标：先直接算
        if target and preferred is not None and preferred["output_symbol"] == target:
            for fid in direct_ids:
                result = self.calculate(fid, parsed.assignments, parsed.units,
                                        output_unit=parsed.output_unit, question=question)
                if result.get("ok"):
                    return self._answer_from_calculation(question, parsed, result)
                direct_error = result
                if result.get("code") in {"condition_violation", "invalid_input", "unit_error"}:
                    return self._invalid_response(question, parsed, result.get("error", ""),
                                                  card=self.by_id.get(fid), result=result)

        # 2) 目标不是首选公式的输出：优先沿首选公式做跨公式反解/链式推导，
        #    避免把“恰好共享输入”的无关公式（如 ISO->阳光十六）拿来硬算。
        if target:
            solve_result = self.solve(target, parsed.assignments, parsed.units,
                                      preferred_formula=parsed.formula_id)
            if solve_result.ok and solve_result.steps:
                return self._answer_from_solve(question, parsed, solve_result)
            if solve_result.missing and not direct_ids:
                return self._clarification_response(question, parsed, solve_result.missing)

        # 3) 再尝试其他直接候选（仅限检索到的同输出公式）
        for fid in direct_ids:
            if direct_error and fid == direct_error.get("formula_id"):
                continue
            result = self.calculate(fid, parsed.assignments, parsed.units,
                                    output_unit=parsed.output_unit, question=question)
            if result.get("ok"):
                return self._answer_from_calculation(question, parsed, result)
            direct_error = result
            if result.get("code") in {"condition_violation", "invalid_input", "unit_error"}:
                return self._invalid_response(question, parsed, result.get("error", ""),
                                              card=self.by_id.get(fid), result=result)

        # 4) 追问：直接公式缺参数
        if direct_error:
            if direct_error.get("code") == "missing_parameter":
                return self._clarification_response(question, parsed, direct_error.get("missing", []))
            if direct_error.get("code") in {"condition_violation", "invalid_input", "unit_error"}:
                return self._invalid_response(
                    question, parsed, direct_error.get("error", ""),
                    card=self.by_id.get(parsed.formula_id or ""), result=direct_error,
                )

        # 5) 目标存在但无法计算 -> 追问/拒答
        if target and parsed.assignments:
            missing = self._generic_missing(target, parsed.assignments)
            if missing:
                return self._clarification_response(question, parsed, missing)
        return self._refusal_response(question, parsed)

    def _direct_candidates(self, parsed: ParsedQuestion, target: str) -> List[str]:
        ids: List[str] = []
        if not target:
            if parsed.formula_id in self.by_id:
                ids.append(parsed.formula_id)
            return ids[:4]
        # 只允许“检索到的候选公式”直接计算，避免把同输出符号的无关公式拿来硬算
        if parsed.formula_id in self.by_id and self.by_id[parsed.formula_id]["output_symbol"] == target:
            ids.append(parsed.formula_id)
        for cand in parsed.candidates[:8]:
            if cand.get("output_symbol") == target and cand["formula_id"] not in ids:
                ids.append(cand["formula_id"])
        if (parsed.target_formula_hint in self.by_id
                and self.by_id[parsed.target_formula_hint]["output_symbol"] == target
                and parsed.target_formula_hint not in ids):
            ids.append(parsed.target_formula_hint)
        return ids[:4]

    def _answer_from_calculation(self, question: str, parsed: ParsedQuestion,
                                 result: Dict[str, Any]) -> Dict[str, Any]:
        card = self.by_id[result["formula_id"]]
        warnings = list(parsed.warnings)
        if parsed.missing_unit_symbols:
            warnings.append("部分参数未写单位，已按公式卡单位理解：" + "、".join(_dedupe(parsed.missing_unit_symbols)))
        text = format_answer(question, card, result, parsed=parsed,
                             warnings=warnings)
        return {
            "ok": True, "response_type": "answer", "formula_id": card["id"],
            "formula_name": card["name"], "text": text,
            "result_value": result["output"]["value"],
            "result_unit": result["output"]["unit"],
            "result_symbol": result["output"]["symbol"],
            "source_pages": [int(result["source"]["page"])],
            "source": result["source"], "calculation": result,
            "conditions": result.get("conditions", []),
            "graph_context": result.get("graph_context"),
            "provenance": result.get("provenance"),
            "warnings": warnings + list(result.get("warnings", []) or []),
        }

    def _answer_from_solve(self, question: str, parsed: ParsedQuestion,
                           solve_result: SolveResult) -> Dict[str, Any]:
        last_step = solve_result.steps[-1] if solve_result.steps else None
        last_card = self.by_id.get(last_step.formula_id) if last_step else None
        text = format_chain_answer(question, solve_result.to_dict(), self.by_id, parsed=parsed,
                                   warnings=list(parsed.warnings))
        pages = _dedupe([int(s.page) for s in solve_result.steps])
        return {
            "ok": True, "response_type": "answer",
            "formula_id": last_card["id"] if last_card else parsed.formula_id,
            "formula_ids": [s.formula_id for s in solve_result.steps],
            "formula_name": last_card["name"] if last_card else "",
            "text": text,
            "result_value": solve_result.value, "result_unit": solve_result.unit,
            "result_symbol": solve_result.target,
            "source_pages": pages,
            "source": last_card["source"] if last_card else {},
            "solve_result": solve_result.to_dict(),
            "calculation": None,
            "warnings": list(parsed.warnings),
        }

    def _clarification_response(self, question: str, parsed: ParsedQuestion,
                                missing: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        card = self.by_id.get(parsed.formula_id or "")
        if card is None:
            for c in self.cards:
                if c["output_symbol"] == parsed.target_symbol:
                    card = c
                    parsed.formula_id = c["id"]
                    break
        text = format_clarification(question, card, missing, parsed=parsed)
        pending = {
            "formula_id": parsed.formula_id, "target_symbol": parsed.target_symbol,
            "target_alias": parsed.target_alias, "formula_hint": parsed.target_formula_hint,
            "assignments": dict(parsed.assignments), "units": dict(parsed.units),
            "raw_assignments": dict(parsed.raw_assignments), "raw_units": dict(parsed.raw_units),
        }
        return {
            "ok": False, "response_type": "needs_clarification",
            "formula_id": parsed.formula_id,
            "formula_name": card["name"] if card else "",
            "text": text, "missing": list(missing),
            "result_value": None, "result_unit": None,
            "source_pages": [int(card["source"]["page"])] if card else [],
            "source": card["source"] if card else {},
            "warnings": ["缺少参数，未计算"] + list(parsed.warnings),
            "pending_context": pending,
        }

    def _generic_missing(self, target: str, assignments: Mapping[str, float]) -> List[Dict[str, Any]]:
        missing = self.solver.missing_for_target(target, assignments)
        if missing:
            return missing
        # 目标是某公式的输入：追问该公式的输出与其他输入
        best: Optional[Tuple[int, List[Dict[str, Any]]]] = None
        for card in self.cards:
            if not any(v["symbol"] == target for v in card.get("variables", [])):
                continue
            needed: List[Dict[str, Any]] = []
            if card["output_symbol"] not in assignments:
                out_var = get_variable(card, card["output_symbol"])
                needed.append(_var_meta(out_var, "目标量是该公式的输出，需要先知道它"))
            for var in card.get("variables", []):
                if var.get("role") in {"input", "dependency"} and var["symbol"] not in assignments and var["symbol"] != target:
                    needed.append(_var_meta(var))
            if best is None or len(needed) < best[0]:
                best = (len(needed), needed)
        return best[1] if best else []

    # ------------------------------------------------------------------
    # 概念/公式回答
    # ------------------------------------------------------------------
    def _concept_answer(self, question: str, parsed: ParsedQuestion) -> Dict[str, Any]:
        concept = parsed.concept or {}
        if not concept:
            return self._refusal_response(question, parsed)
        if concept.get("kind") == "formula" and concept.get("target") in self.by_id:
            parsed.formula_id = str(concept["target"])
            return self._formula_answer(question, parsed)
        symbol = concept.get("target") or ""
        var, card = self._find_variable(symbol, preferred_fid=str(concept.get("formula_id") or ""))
        if not var:
            return self._refusal_response(question, parsed, f"知识库没有变量「{symbol}」的明确定义。")
        chunks = self.kb.search(question, top_k=8, expand=True)
        preferred_page = int(card["source"]["page"]) if card else None
        chosen = None
        for c in chunks:
            if c.get("score", 0) <= 0:
                continue
            if preferred_page and c["page"] != preferred_page:
                continue
            if symbol.lower() in c["text"].lower() or (var.get("name") and var["name"] in c["text"]):
                chosen = c
                break
        if chosen is None:
            for c in chunks:
                if c.get("score", 0) >= CONCEPT_MIN_CHUNK_SCORE:
                    chosen = c
                    break
        if chosen is None and card:
            # 用公式卡所在页的原文句子兜底；保证引文能在该页逐字命中
            page = int(card["source"]["page"])
            page_text = self.verifier.page_text(page)
            sentence = _sentence_with(page_text, concept.get("alias") or var.get("name") or symbol, 420)
            chosen = {
                "text": sentence or card["source"].get("quote", ""),
                "page": page, "section": card["source"].get("section", ""),
                "score": 1.0, "source_ids": [],
            }
        if chosen is None:
            return self._refusal_response(question, parsed, f"知识库检索不到「{symbol}」的明确说明，因此不作推测。")
        search_term = concept.get("alias") or var.get("name") or symbol
        excerpt = _quote_sentence(chosen["text"], search_term, 420)
        text = format_concept_answer(symbol, {**chosen, "text": excerpt}, card, parsed=parsed)
        return {
            "ok": True, "response_type": "concept", "formula_id": card["id"] if card else None,
            "concept": symbol, "concept_name": var.get("name", symbol),
            "text": text, "excerpt": excerpt,
            "source_pages": [int(chosen["page"])],
            "source": {"page": int(chosen["page"]), "section": chosen.get("section", ""),
                       "document": MANUAL_TITLE, "quote": card["source"].get("quote", "") if card else ""},
            "evidence": [{"text": excerpt, "quote": excerpt, "page": int(chosen["page"])}],
            "warnings": [],
        }

    def _find_variable(self, symbol: str, preferred_fid: str = "") -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        ordered = []
        if preferred_fid in self.by_id:
            ordered.append(self.by_id[preferred_fid])
        ordered.extend([c for c in self.cards if c["id"] != preferred_fid])
        for card in ordered:
            for var in card.get("variables", []):
                if var["symbol"] == symbol:
                    return var, card
        return None, None

    def _formula_answer(self, question: str, parsed: ParsedQuestion) -> Dict[str, Any]:
        fid = parsed.formula_id or parsed.target_formula_hint
        if not fid and parsed.target_symbol:
            for card in self.cards:
                if card["output_symbol"] == parsed.target_symbol:
                    fid = card["id"]
                    break
        if not fid or fid not in self.by_id:
            return self._refusal_response(question, parsed)
        detail = self.get_formula_detail(fid)
        text = format_formula_answer(detail, parsed=parsed)
        return {
            "ok": True, "response_type": "formula", "formula_id": fid,
            "formula_name": detail["name"], "text": text, "detail": detail,
            "display": detail["display"],
            "source_pages": [int(detail["page"])],
            "source": detail["source"], "warnings": [],
        }

    # ------------------------------------------------------------------
    # 公式详情/变量/对比
    # ------------------------------------------------------------------
    def get_formula_detail(self, formula_id: str) -> Dict[str, Any]:
        card = self.by_id.get(formula_id)
        if not card:
            raise KeyError(f"未知公式：{formula_id}")
        ctx = self.kb.formula_context(formula_id)
        src = dict(card["source"])
        graph_source = self.kb.source_for_formula(formula_id)
        if graph_source.get("page"):
            src["page"] = int(graph_source["page"])
            src["section"] = graph_source.get("section") or src.get("section", "")
            src["chapter"] = graph_source.get("chapter") or src.get("chapter", "")
            src["url"] = graph_source.get("url") or src.get("url", "")
            src["revision"] = graph_source.get("revision") or src.get("revision", "")
        provenance = self.kb.provenance(formula_id)
        chain = provenance.get("lineage_chain") or []
        provenance_summary = [
            {
                "entity_id": item.get("entity_id"),
                "source_document": item.get("source_document"),
                "source_location": item.get("source_location"),
                "source_quote": item.get("source_quote"),
                "confidence": item.get("confidence"),
            }
            for item in chain
        ]
        return {
            "id": card["id"], "name": card["name"], "aliases": list(card.get("aliases", [])),
            "display": card["display"], "expression": card["expression"],
            "output_symbol": card["output_symbol"], "variables": card["variables"],
            "conditions": card["conditions"], "source": src, "page": int(src.get("page", 0)),
            "example": card.get("example", {}), "keywords": list(card.get("keywords", [])),
            "related": list(card.get("related", [])), "depends_on": card.get("depends_on", {}),
            "category": card.get("category", ""),
            "graph": {
                "formula_graph_id": ctx.get("formula_graph_id"),
                "neighbor_count": len(ctx.get("neighbors", [])),
                "types": {k: len(v) for k, v in (ctx.get("grouped") or {}).items()},
                "neighbors": [
                    {"id": n.get("id"), "type": n.get("type"), "content": n.get("content"),
                     "relationship": n.get("relationship")}
                    for n in (ctx.get("neighbors") or [])
                ],
            },
            "provenance": {
                "entity_id": provenance.get("entity_id"), "chain": provenance_summary,
                "source_documents": provenance.get("source_documents", []),
                "integrity_verified": provenance.get("integrity_verified"),
            },
        }

    def list_formulas(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": c["id"], "name": c["name"], "display": c["display"],
                "output_symbol": c["output_symbol"], "page": c["source"]["page"],
                "section": c["source"].get("section", ""), "category": c.get("category", ""),
                "unit": next((v["unit"] for v in c["variables"] if v["symbol"] == c["output_symbol"]), ""),
            }
            for c in self.cards
        ]

    def compare_formulas(self, formula_ids: Sequence[str]) -> Dict[str, Any]:
        rows = []
        unknown = []
        for fid in formula_ids:
            card = self.by_id.get(fid)
            if not card:
                unknown.append(fid)
                continue
            rows.append({
                "id": card["id"], "name": card["name"], "display": card["display"],
                "page": card["source"]["page"], "section": card["source"].get("section", ""),
                "conditions": [c["text"] for c in card.get("conditions", [])],
                "related": list(card.get("related", [])),
            })
        if not rows:
            return {"ok": False, "error": "没有可比较的有效公式 id", "unknown": unknown}
        return {"ok": True, "rows": rows, "unknown": unknown,
                "text": format_comparison(rows, unknown)}

    def explain_variable(self, term: str) -> Dict[str, Any]:
        compact = _compact(term).lower()
        matches = []
        for card in self.cards:
            for var in card["variables"]:
                score = 0
                if var["symbol"].lower() == compact:
                    score += 6
                if compact and compact in str(var.get("name", "")).lower():
                    score += 3
                for alias in var.get("aliases", []):
                    if compact and (str(alias).lower() == compact or str(alias).lower() in compact):
                        score += 2
                if score:
                    matches.append((score, card, var))
        if not matches:
            return {"ok": False, "error": f"知识库中没有变量或概念：{term}"}
        matches.sort(key=lambda x: x[0], reverse=True)
        _, card, var = matches[0]
        related_cards = [c for c in self.cards
                         if any(v["symbol"] == var["symbol"] and v["unit"] == var["unit"] for v in c["variables"])]
        excerpt_data = self.kb.search(f"{var['symbol']} {var.get('name', '')}", top_k=3, expand=True)
        page = int(card["source"]["page"])
        excerpt = None
        for chunk in excerpt_data:
            if chunk.get("score", 0) > 0:
                excerpt = chunk
                break
        if excerpt:
            page = excerpt["page"]
        text = "\n".join([
            f"【结论】{var['symbol']}（{var.get('name', var['symbol'])}）是公式「{card['name']}」中的变量。",
            f"【定义】{var.get('description', '')}",
            f"【单位】{var['unit']}",
            f"【范围】{var['min']}–{var['max']} {var['unit']}",
            "【出现公式】" + "、".join(c["name"] for c in related_cards),
            f"【出处】《{MANUAL_TITLE}》第 {page} 页 · {card['source'].get('section', '')}",
            f"【原文】“{card['source'].get('quote', '')}”",
        ])
        return {
            "ok": True, "symbol": var["symbol"], "name": var.get("name", var["symbol"]),
            "unit": var["unit"], "min": var["min"], "max": var["max"],
            "description": var.get("description", ""),
            "formula_ids": [c["id"] for c in related_cards],
            "source_pages": [page], "source": {"page": page, "section": card["source"].get("section", "")},
            "text": text,
        }

    # ------------------------------------------------------------------
    # 拒答/非法/歧义
    # ------------------------------------------------------------------
    def _refusal_response(self, question: str, parsed: Optional[ParsedQuestion] = None,
                          reason: str = "") -> Dict[str, Any]:
        text = format_refusal(question, reason, parsed)
        return {
            "ok": False, "response_type": "refusal", "formula_id": None, "text": text,
            "error": "out_of_kb", "error_code": "out_of_kb",
            "result_value": None, "result_unit": None,
            "source_pages": [], "warnings": ["知识库外问题已拒答"],
        }

    def _invalid_response(self, question: str, parsed: ParsedQuestion, error: str,
                          card: Optional[Dict[str, Any]] = None,
                          result: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        card = card or self.by_id.get(parsed.formula_id or "")
        text = format_invalid(question, error, card, parsed=parsed)
        return {
            "ok": False, "response_type": "invalid", "formula_id": card["id"] if card else None,
            "formula_name": card["name"] if card else "",
            "text": text, "error": error,
            "error_code": (result or {}).get("code", "invalid_input"),
            "result_value": None, "result_unit": None,
            "source_pages": [int(card["source"]["page"])] if card else [],
            "source": card["source"] if card else {},
            "warnings": ["输入或适用条件校验失败"],
        }

    def _ambiguous_response(self, question: str, options: Sequence[Mapping[str, Any]],
                            parsed: ParsedQuestion) -> Dict[str, Any]:
        text = format_ambiguous(question, options, parsed)
        return {
            "ok": False, "response_type": "ambiguous", "formula_id": None,
            "text": text, "ambiguity_options": list(options),
            "result_value": None, "result_unit": None,
            "source_pages": [], "warnings": ["问题存在多个候选目标"],
        }

    # ------------------------------------------------------------------
    # 溯源
    # ------------------------------------------------------------------
    def provenance_summary(self, entity: str) -> Dict[str, Any]:
        formula_id = entity
        if entity in self.by_id:
            formula_id = entity
        elif entity.startswith("FORMULA:"):
            formula_id = entity.split(":", 1)[1]
        lineage = self.kb.provenance(formula_id if formula_id in self.by_id else entity)
        chain = lineage.get("lineage_chain") or []
        rows = [
            {
                "entity_id": item.get("entity_id"),
                "source_document": item.get("source_document"),
                "source_location": item.get("source_location"),
                "source_quote": item.get("source_quote"),
                "confidence": item.get("confidence"),
                "timestamp": item.get("timestamp"),
            }
            for item in chain
        ]
        lines = [f"【溯源】{entity}"]
        if not rows:
            lines.append("- 未找到血链记录")
        for row in rows:
            lines.append(
                f"- {row['entity_id']} ← {row['source_document']} {row['source_location']}：{row['source_quote']}"
            )
        if lineage.get("integrity_verified") is not None:
            lines.append(f"- 完整性校验：{lineage.get('integrity_verified')}")
        return {"ok": bool(rows), "entity": entity, "provenance": lineage, "rows": rows,
                "text": "\n".join(lines)}

    def stats(self) -> Dict[str, Any]:
        return self.kb.stats()


def _quote_sentence(text: str, term: str, max_chars: int = 420) -> str:
    """从分块中取包含术语的干净句子；去掉 HTML 注释、标题标记和空行。"""
    import re
    clean = re.sub(r"<!--.*?-->", "", text or "", flags=re.S)
    lines = []
    for raw in clean.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        is_heading = raw.startswith("#")
        line = raw.lstrip("#").strip()
        if line:
            lines.append((line, is_heading))
    if not lines:
        return ""
    if term:
        for line, is_heading in lines:
            if not is_heading and (term in line or term.lower() in line.lower()):
                return _excerpt_around(line, term, max_chars)
        for line, is_heading in lines:
            if term in line or term.lower() in line.lower():
                return _excerpt_around(line, term, max_chars)
    for line, is_heading in lines:
        if not is_heading:
            return _excerpt_around(line, term, max_chars)
    return _excerpt_around(lines[0][0], term, max_chars)


def _sentence_with(text: str, term: str, max_chars: int = 420) -> str:
    clean = (text or "").strip()
    if not clean:
        return ""
    if term and term in clean:
        pos = clean.find(term)
        start = max(0, clean.rfind("\n", 0, pos) + 1)
        end = clean.find("\n", pos)
        if end < 0:
            end = len(clean)
        snippet = clean[start:end].strip()
        if len(snippet) <= max_chars:
            return snippet
        return _excerpt_around(snippet, term, max_chars)
    return clean[:max_chars].strip()


def _excerpt_around(text: str, term: str, max_chars: int = 420) -> str:
    clean = (text or "").strip()
    if len(clean) <= max_chars:
        return clean
    pos = clean.lower().find(term.lower()) if term else -1
    if pos < 0:
        return clean[:max_chars].rstrip() + "…"
    start = max(0, pos - max_chars // 3)
    end = min(len(clean), start + max_chars)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(clean) else ""
    return prefix + clean[start:end].rstrip() + suffix


def _var_meta(var: Dict[str, Any], reason: str = "") -> Dict[str, Any]:
    return {
        "symbol": var["symbol"], "name": var.get("name", var["symbol"]),
        "unit": var.get("unit", ""), "min": var.get("min"), "max": var.get("max"),
        "role": var.get("role", ""), "reason": reason,
    }


def _compact(text: str) -> str:
    import re
    return re.sub(r"\s+", "", text or "")


def _dedupe(items: Iterable[str]) -> List[str]:
    out: List[str] = []
    for item in items:
        if item and item not in out:
            out.append(item)
    return out


def _int_pages(pages: Any) -> List[int]:
    out: List[int] = []
    for p in pages or []:
        try:
            out.append(int(p))
        except (TypeError, ValueError):
            continue
    return _dedupe(out)  # type: ignore[arg-type]
