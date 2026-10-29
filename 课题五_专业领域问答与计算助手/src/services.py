# -*- coding: utf-8 -*-
"""专业领域问答业务层：解析、检索、计算、追问、拒答与格式化。

检索使用 BM25（Semantica 分块 + ContextGraph 图扩展）与公式名/变量别名；
计算使用 AST 安全求值器；回答只引用知识库中的公式卡与手册原文。
"""
from __future__ import annotations

import math
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .calc import (
    CalcError, ConditionViolationError, EvaluationError, InvalidInputError,
    MissingParameterError, UnitConversionError, convert_unit, evaluate_card,
    evaluate_expression, format_number, get_variable, normalize_unit,
)
from .config import DOMAIN_NAME, MANUAL_TITLE, ROOT, SYNTHETIC_NOTICE
from .extract import load_formulas
from .semantica_kb import SemanticaKB

VALUE_PATTERN = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*\d+(?:\.\d+)?)?"
UNIT_PATTERN = r"(?:mm|cm|km|dm|um|µm|μm|nm|ms|us|µs|μs|ns|sec|min|s|m|EV|ISO|rad|deg|°|毫米|厘米|米|微米|纳米|毫秒|微秒|秒|分钟|小时|档|倍)"
UNIT_RE = re.compile(UNIT_PATTERN, re.IGNORECASE)

CALC_TRIGGERS = ("求", "计算", "算出", "算一下", "多少", "等于", "代入", "结果", "求值", "算出")
CONCEPT_MARKERS = ("什么是", "是什么", "是什么意思", "含义", "概念", "定义", "解释一下", "请解释", "怎么理解", "指什么")
DOMAIN_TERMS = (
    "摄影", "曝光", "光圈", "快门", "景深", "超焦距", "焦距", "闪光", "GN", "ISO",
    "ND", "滤镜", "衍射", "艾里斑", "视场角", "裁切", "画幅", "微距", "弥散圆",
    "单反", "相机", "镜头", "测光", "感光度",
)

CONCEPT_MAP: List[Tuple[List[str], str, Optional[str]]] = [
    (["EV100", "EV 100", "曝光值"], "formula", "ev100"),
    (["EV_ISO", "EVISO", "ISO曝光值"], "formula", "ev_iso"),
    (["等效曝光", "等效曝光时间"], "formula", "equiv_exposure"),
    (["阳光十六", "Sunny16", "Sunny 16"], "formula", "sunny16"),
    (["闪光指数", "GN"], "formula", "flash_guide"),
    (["GN_ISO", "闪光指数ISO换算"], "formula", "gn_iso"),
    (["超焦距", "hyperfocal", "H值"], "formula", "hyperfocal"),
    (["景深近界", "前景深", "Dn"], "formula", "dof_near"),
    (["景深远界", "后景深", "Df"], "formula", "dof_far"),
    (["景深总深", "总景深", "景深范围", "景深", "DOF"], "formula", "dof_total"),
    (["放大倍率", "横向放大倍率"], "formula", "magnification"),
    (["视场角", "水平视场角", "FOV"], "formula", "fov"),
    (["ND滤镜", "ND 滤镜", "减光镜", "ND"], "formula", "nd_filter"),
    (["曝光补偿", "EC"], "formula", "exposure_compensation"),
    (["艾里斑", "Airy斑", "衍射斑"], "formula", "airy_disk"),
    (["有效光圈", "微距有效光圈", "N_eff"], "formula", "macro_aperture"),
    (["等效焦距", "裁切焦距"], "formula", "crop_focal"),
    (["等效光圈"], "formula", "crop_aperture"),
    (["容许弥散圆", "CoC", "弥散圆"], "variable", "c"),
    (["裁切系数", "画幅系数"], "variable", "crop"),
    (["光圈值", "光圈", "f-number"], "variable", "N"),
    (["快门时间", "快门"], "variable", "t"),
    (["感光度", "ISO"], "variable", "ISO"),
    (["焦距"], "variable", "f"),
    (["对焦距离", "物距"], "variable", "s"),
    (["波长"], "variable", "lambda_um"),
    (["倍率"], "variable", "factor"),
]


@dataclass
class ParsedQuestion:
    question: str
    compact: str
    intent: str = "unknown"
    formula_id: Optional[str] = None
    formula_score: float = 0.0
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    assignments: Dict[str, float] = field(default_factory=dict)
    units: Dict[str, str] = field(default_factory=dict)
    output_unit: Optional[str] = None
    concept: Optional[Dict[str, str]] = None
    warnings: List[str] = field(default_factory=list)
    trigger: bool = False


def _strip_spaces(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def _normalize_question(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("−", "-").replace("–", "-").replace("×", "*").replace("·", "*")
    text = text.replace("：", ":").replace("，", ",").replace("（", "(").replace("）", ")")
    return text.strip()


def _token_boundary(symbol: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(symbol)}(?![A-Za-z0-9_])", re.IGNORECASE)


def _has_alias(text: str, alias: str, require_boundary: bool = False) -> bool:
    if not alias:
        return False
    # 纯 ASCII 符号/缩写必须有词边界，避免 GN 命中 GN1、ISO 命中 ISO2。
    if re.fullmatch(r"[A-Za-z0-9_]+", alias) and (require_boundary or len(alias) <= 5):
        return bool(_token_boundary(alias).search(text))
    return alias.lower() in text.lower()


def _parse_number(token: str) -> float:
    cleaned = token.replace(" ", "")
    try:
        return float(evaluate_expression(cleaned, {}))
    except CalcError as exc:
        raise InvalidInputError(f"无法解析数值表达式 {token!r}：{exc.message}") from exc


class AssistantService:
    """面向摄影曝光与景深问题的完整系统。"""

    def __init__(self, root: Path | None = None, kb: Optional[SemanticaKB] = None,
                 cards: Optional[List[Dict[str, Any]]] = None):
        self.root = Path(root or ROOT)
        self.kb = kb or SemanticaKB(self.root)
        self.cards = cards if cards is not None else load_formulas()
        self.by_id = {c["id"]: c for c in self.cards}
        self.card_order = [c["id"] for c in self.cards]

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    def search_formulas(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """BM25 + 公式图节点 + 公式名/变量别名组合检索。"""
        compact = _strip_spaces(_normalize_question(query))
        target = self._target_segment(compact)
        local_scores: Dict[str, float] = {}
        hits: Dict[str, List[str]] = {}
        for card in self.cards:
            score, card_hits = self._local_formula_score(card, compact, target)
            local_scores[card["id"]] = score
            hits[card["id"]] = card_hits

        # BM25 分块检索；KB.search 内部还会用 Semantica ContextGraph 做一跳扩展。
        chunk_scores: Dict[str, float] = {}
        if compact:
            chunks = self.kb.search(compact, top_k=12, expand=True)
            max_chunk = max((c["score"] for c in chunks), default=0.0)
            if max_chunk > 0:
                for card in self.cards:
                    page = int(card["source"]["page"])
                    best = max((c["score"] for c in chunks if c["page"] == page), default=0.0)
                    if best > 0:
                        chunk_scores[card["id"]] = 2.0 * (best / max_chunk)

        # Semantica ContextGraph 公式节点检索。
        graph_scores: Dict[str, float] = {}
        try:
            for item in self.kb.formula_search(compact, top_k=8):
                fid = item.get("formula_id")
                if fid:
                    graph_scores[fid] = float(item.get("score") or 0.0)
        except Exception:
            graph_scores = {}

        results = []
        for card in self.cards:
            fid = card["id"]
            score = local_scores.get(fid, 0.0) + 0.2 * graph_scores.get(fid, 0.0) + chunk_scores.get(fid, 0.0)
            if score <= 0:
                continue
            results.append({
                "formula_id": fid,
                "name": card["name"],
                "display": card["display"],
                "score": round(score, 4),
                "local_score": round(local_scores.get(fid, 0.0), 4),
                "graph_score": round(graph_scores.get(fid, 0.0), 4),
                "bm25_page_score": round(chunk_scores.get(fid, 0.0), 4),
                "hits": hits.get(fid, []),
                "page": card["source"]["page"],
                "section": card["source"].get("section", ""),
            })
        results.sort(key=lambda x: (x["score"], x["page"]), reverse=True)
        return results[:top_k]

    def _target_segment(self, compact: str) -> str:
        q = compact.lower()
        positions = []
        for marker in ("求", "计算", "算出", "是多少", "等于", "公式", "怎么算", "如何算"):
            pos = q.rfind(marker)
            if pos >= 0:
                positions.append(pos)
        return q[max(positions):] if positions else ""

    def _local_formula_score(self, card: Dict[str, Any], compact: str, target: str) -> Tuple[float, List[str]]:
        q = compact.lower()
        tgt = target.lower()
        score = 0.0
        hits: List[str] = []
        seen_names = set()
        for alias in [card["id"], card["name"]] + list(card.get("aliases", [])):
            a = str(alias)
            if not a or a.lower() in seen_names:
                continue
            seen_names.add(a.lower())
            if _has_alias(compact, a):
                add = 4.0 + min(len(a), 12) * 0.12
                if _has_alias(tgt, a):
                    add += 3.0
                if q.strip() == a.lower():
                    add += 2.0
                score += add
                hits.append(a)
        for kw in card.get("keywords", []):
            if _has_alias(compact, str(kw)):
                score += 1.2 if _has_alias(tgt, str(kw)) else 0.8
                hits.append(str(kw))

        input_vars = [v for v in card["variables"] if v.get("role") in {"input", "dependency"}]
        direct_inputs = [v for v in card["variables"] if v.get("role") == "input"]
        matched = 0
        for var in input_vars:
            matched_this = False
            if _has_alias(compact, var["symbol"], require_boundary=True):
                matched_this = True
                score += 0.8 + 0.15 * len(var["symbol"])
                hits.append(var["symbol"])
            for alias in var.get("aliases", []):
                if len(str(alias)) >= 2 and _has_alias(compact, str(alias)):
                    matched_this = True
                    score += 0.35
                    hits.append(str(alias))
                    break
            if matched_this:
                matched += 1
        if input_vars:
            score += 1.4 * matched / max(1, len(input_vars))
        if _has_alias(compact, card["output_symbol"], require_boundary=True):
            score += 1.5
            hits.append(card["output_symbol"])
        # 强特征：显式变量的组合比单个关键词更可靠。
        if len(direct_inputs) >= 3 and matched >= len(direct_inputs):
            score += 0.8
        return round(score, 4), _dedupe(hits)

    # ------------------------------------------------------------------
    # 解析
    # ------------------------------------------------------------------
    def parse_question(self, question: str) -> ParsedQuestion:
        normalized = _normalize_question(question)
        compact = _strip_spaces(normalized)
        parsed = ParsedQuestion(question=question, compact=compact)
        if not compact:
            parsed.intent = "invalid"
            parsed.warnings.append("问题为空")
            return parsed

        candidates = self.search_formulas(question, top_k=6)
        parsed.candidates = candidates
        if candidates:
            parsed.formula_id = candidates[0]["formula_id"]
            parsed.formula_score = float(candidates[0]["score"])

        concept = self._match_concept(compact)
        if concept and not ("公式" in compact or "变量" in compact and "单位" in compact):
            wants_concept = any(m in compact for m in CONCEPT_MARKERS)
            if wants_concept:
                parsed.intent = "concept"
                parsed.concept = concept
                if concept.get("formula_id"):
                    parsed.formula_id = concept["formula_id"]
                return parsed

        if not candidates or parsed.formula_score < 3.2:
            parsed.intent = "refusal"
            return parsed

        card = self.by_id[parsed.formula_id]
        self._extract_assignments(compact, card, parsed)
        parsed.output_unit = self._extract_requested_unit(compact, card, parsed.warnings)

        trigger = any(w in compact for w in CALC_TRIGGERS)
        parsed.trigger = trigger
        has_formula_word = "公式" in compact or "定义" in compact
        has_numbers = bool(parsed.assignments)
        if has_numbers:
            parsed.intent = "calculate"
        elif trigger and not has_formula_word:
            parsed.intent = "calculate"
        else:
            parsed.intent = "formula_query"
        return parsed

    def _match_concept(self, compact: str) -> Optional[Dict[str, str]]:
        best = None
        best_len = 0
        for aliases, kind, target in CONCEPT_MAP:
            for alias in aliases:
                if alias and alias.lower() in compact.lower() and len(alias) > best_len:
                    best = {"alias": alias, "kind": kind, "target": target or "", "formula_id": target if kind == "formula" else ""}
                    best_len = len(alias)
        return best

    def _extract_assignments(self, compact: str, card: Dict[str, Any], parsed: ParsedQuestion) -> None:
        vars_by_symbol = {v["symbol"]: v for v in card["variables"]}
        symbols = sorted(vars_by_symbol, key=len, reverse=True)
        if not symbols:
            return
        alt = "|".join(re.escape(s) for s in symbols)
        pattern = re.compile(
            rf"(?<![A-Za-z0-9_])({alt})=({VALUE_PATTERN})({UNIT_PATTERN})?",
            re.IGNORECASE,
        )
        consumed_spans: List[Tuple[int, int]] = []
        for match in pattern.finditer(compact):
            symbol = match.group(1)
            # 变量名大小写必须匹配；避免把普通英文词误当变量。
            exact = next((s for s in symbols if s == symbol), None)
            if exact is None:
                exact = next((s for s in symbols if s.lower() == symbol.lower()), None)
            if exact is None:
                continue
            value = _parse_number(match.group(2))
            unit = match.group(3) or ""
            parsed.assignments[exact] = value
            if unit:
                parsed.units[exact] = unit
            consumed_spans.append(match.span())

        def available(symbol: str) -> bool:
            return symbol in vars_by_symbol and symbol not in parsed.assignments

        def assign(symbol: str, value: float, unit: str = "") -> None:
            if available(symbol):
                parsed.assignments[symbol] = value
                if unit:
                    parsed.units[symbol] = unit

        # f/8 表示光圈值，不是焦距。
        if "N" in vars_by_symbol:
            for m in re.finditer(rf"(?<![A-Za-z0-9_])f/({VALUE_PATTERN})", compact, re.IGNORECASE):
                assign("N", _parse_number(m.group(1)))

        # 中文字段：光圈
        if "N" in vars_by_symbol:
            for m in re.finditer(rf"(?:光圈|光圈值|光圈数|F数)(?:为|是|等于|:|：|=)?(?:f/)?({VALUE_PATTERN})", compact, re.IGNORECASE):
                assign("N", _parse_number(m.group(1)))

        # ISO：只有在当前公式中只有一个 ISO 输入变量时才做无标签映射。
        iso_vars = [s for s in vars_by_symbol if s.upper().startswith("ISO") and vars_by_symbol[s].get("role") in {"input", "dependency"}]
        if len(iso_vars) == 1:
            iso_symbol = iso_vars[0]
            for m in re.finditer(r"ISO(?:感光度)?(?:为|是|等于|:|：|=)?(\d+(?:\.\d+)?)", compact, re.IGNORECASE):
                assign(iso_symbol, _parse_number(m.group(1)))
        elif "ISO" in parsed.assignments and "ISO" in vars_by_symbol:
            pass

        # 快门：根据当前公式中唯一的输入时间变量决定 t / t1 / t_base。
        time_inputs = [v for v in card["variables"] if v.get("unit") == "s" and v.get("role") == "input"]
        if len(time_inputs) == 1:
            t_symbol = time_inputs[0]["symbol"]
            shutter_m = re.search(
                rf"(?:原快门|快门时间|快门|曝光时间)(?:为|是|等于|:|：|=)?({VALUE_PATTERN})({UNIT_PATTERN})?",
                compact, re.IGNORECASE,
            )
            if shutter_m:
                assign(t_symbol, _parse_number(shutter_m.group(1)), shutter_m.group(2) or "")

        # 焦距 f
        if available("f"):
            focal_m = re.search(
                rf"(?:镜头焦距|物理焦距|焦距)(?:f=)?({VALUE_PATTERN})({UNIT_PATTERN})?",
                compact, re.IGNORECASE,
            )
            if not focal_m:
                focal_m = re.search(rf"({VALUE_PATTERN})(mm|毫米)镜头", compact, re.IGNORECASE)
                if focal_m:
                    assign("f", _parse_number(focal_m.group(1)), focal_m.group(2))
            else:
                assign("f", _parse_number(focal_m.group(1)), focal_m.group(2) or "")

        # 对焦距离 s（景深/放大倍率）
        if available("s"):
            focus_m = re.search(
                rf"(?:对焦距离|对焦|物距|拍摄距离)(?:为|是|等于|:|：|=)?({VALUE_PATTERN})({UNIT_PATTERN})?",
                compact, re.IGNORECASE,
            )
            if focus_m:
                assign("s", _parse_number(focus_m.group(1)), focus_m.group(2) or "")

        # 闪光距离 d
        if available("d"):
            dist_m = re.search(
                rf"(?:闪光距离|拍摄距离|距离)(?:为|是|等于|:|：|=)?({VALUE_PATTERN})({UNIT_PATTERN})?",
                compact, re.IGNORECASE,
            )
            if dist_m:
                assign("d", _parse_number(dist_m.group(1)), dist_m.group(2) or "")

        # CoC / 容许弥散圆
        if available("c"):
            coc_m = re.search(
                rf"(?:容许弥散圆(?:直径)?|弥散圆(?:直径)?|CoC)(?:为|是|等于|:|：|=)?({VALUE_PATTERN})({UNIT_PATTERN})?",
                compact, re.IGNORECASE,
            )
            if coc_m:
                assign("c", _parse_number(coc_m.group(1)), coc_m.group(2) or "")

        # GN 或 GN1 / GN2
        for sym in ("GN", "GN1", "GN2"):
            if available(sym):
                gn_m = re.search(
                    rf"(?:闪光指数|(?<![A-Za-z0-9_]){sym}(?![A-Za-z0-9_]))"
                    rf"(?:为|是|等于|:|：|=)?({VALUE_PATTERN})({UNIT_PATTERN})?",
                    compact, re.IGNORECASE,
                )
                if gn_m:
                    assign(sym, _parse_number(gn_m.group(1)), gn_m.group(2) or "")
                    if sym == "GN":
                        break

        # 传感器宽度 W
        if available("W"):
            w_m = re.search(
                rf"(?:传感器宽度|画幅宽度|水平宽度|宽度|W)(?:为|是|等于|:|：|=)?({VALUE_PATTERN})({UNIT_PATTERN})?",
                compact, re.IGNORECASE,
            )
            if w_m:
                assign("W", _parse_number(w_m.group(1)), w_m.group(2) or "")

        # 曝光补偿 EC
        if available("EC"):
            ec_m = re.search(
                rf"(?:曝光补偿|EC)(?:为|是|等于|:|：|=)?([+-]?(?:\d+(?:\.\d+)?|\.\d+))(EV|档)?",
                compact, re.IGNORECASE,
            )
            if ec_m:
                assign("EC", _parse_number(ec_m.group(1)), "EV")

        # ND 倍率
        if available("factor"):
            nd_m = re.search(
                rf"(?:ND滤镜|ND|衰减倍率|透光衰减倍率|倍率|factor)(?:倍率|factor)?(?:为|是|等于|:|：|=)?({VALUE_PATTERN})(倍|x)?",
                compact, re.IGNORECASE,
            )
            if nd_m:
                assign("factor", _parse_number(nd_m.group(1)))

        # 波长
        if available("lambda_um"):
            wl_m = re.search(
                rf"(?:波长|λ|lambda_um|lambda)(?:为|是|等于|:|：|=)?({VALUE_PATTERN})({UNIT_PATTERN})?",
                compact, re.IGNORECASE,
            )
            if wl_m:
                assign("lambda_um", _parse_number(wl_m.group(1)), wl_m.group(2) or "")

        # 裁切系数
        if available("crop"):
            crop_m = re.search(
                rf"(?:裁切系数|画幅系数|crop)(?:为|是|等于|:|：|=)?({VALUE_PATTERN})",
                compact, re.IGNORECASE,
            )
            if crop_m:
                assign("crop", _parse_number(crop_m.group(1)))

        # 放大倍率：1:1、0.5x、放大倍率=0.5
        if available("m"):
            ratio = re.search(r"(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)", compact)
            if ratio:
                denom = float(ratio.group(2))
                if denom != 0:
                    assign("m", float(ratio.group(1)) / denom)
            if "m" not in parsed.assignments:
                mag_m = re.search(
                    rf"(?:放大倍率|横向放大倍率|m)(?:为|是|等于|:|：|=)?({VALUE_PATTERN})(?:x|倍)?",
                    compact, re.IGNORECASE,
                )
                if mag_m:
                    assign("m", _parse_number(mag_m.group(1)))

        # H 显式给出
        if available("H"):
            h_m = re.search(
                rf"(?:超焦距|H)(?:为|是|等于|:|：|=)?({VALUE_PATTERN})({UNIT_PATTERN})?",
                compact, re.IGNORECASE,
            )
            if h_m:
                assign("H", _parse_number(h_m.group(1)), h_m.group(2) or "")

        # 若同一变量被重复抽取，以显式符号赋值优先；这里只保留首次，避免正则互相覆盖。
        self._warn_irrelevant(compact, card, parsed)

    def _warn_irrelevant(self, compact: str, card: Dict[str, Any], parsed: ParsedQuestion) -> None:
        symbols = {v["symbol"] for v in card["variables"]}
        for extra, label in (("ISO", "ISO"), ("EV100", "EV100")):
            if extra not in symbols and re.search(rf"(?<![A-Za-z0-9_]){extra}(?![A-Za-z0-9_])", compact):
                if label not in parsed.warnings:
                    parsed.warnings.append(f"{label} 不是当前公式的输入变量，已忽略该额外参数")

    def _extract_requested_unit(self, compact: str, card: Dict[str, Any],
                                warnings: List[str]) -> Optional[str]:
        out_unit = next((v["unit"] for v in card["variables"] if v["symbol"] == card["output_symbol"]), "")
        patterns = [
            re.compile(rf"(?:结果|输出|答案)(?:用|以|单位(?:为|是)?|:|：)?({UNIT_PATTERN})", re.IGNORECASE),
            re.compile(rf"[（(]({UNIT_PATTERN})[）)]$", re.IGNORECASE),
        ]
        for pat in patterns:
            m = pat.search(compact)
            if not m:
                continue
            requested = m.group(1)
            try:
                convert_unit(1.0, out_unit, requested)
                return requested
            except UnitConversionError:
                warnings.append(f"请求的输出单位 {requested} 与结果单位 {out_unit} 不兼容，仍按 {out_unit} 输出")
                return None
        return None

    # ------------------------------------------------------------------
    # 公式详情
    # ------------------------------------------------------------------
    def get_formula_detail(self, formula_id: str) -> Dict[str, Any]:
        card = self.by_id.get(formula_id)
        if not card:
            raise KeyError(f"未知公式：{formula_id}")
        ctx = self.kb.formula_context(formula_id)
        neighbors = ctx.get("neighbors", [])
        grouped = ctx.get("grouped", {})
        source = dict(card["source"])
        graph_source = self.kb.source_for_formula(formula_id)
        if graph_source.get("page"):
            source["page"] = int(graph_source["page"])
            source["section"] = graph_source.get("section") or source.get("section", "")
            source["chapter"] = graph_source.get("chapter") or source.get("chapter", "")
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
            "id": card["id"],
            "name": card["name"],
            "aliases": list(card.get("aliases", [])),
            "display": card["display"],
            "expression": card["expression"],
            "output_symbol": card["output_symbol"],
            "variables": card["variables"],
            "conditions": card["conditions"],
            "source": source,
            "page": int(source.get("page", 0)),
            "example": card.get("example", {}),
            "keywords": list(card.get("keywords", [])),
            "related": list(card.get("related", [])),
            "depends_on": card.get("depends_on", {}),
            "graph": {
                "formula_graph_id": ctx.get("formula_graph_id"),
                "neighbor_count": len(neighbors),
                "types": {k: len(v) for k, v in grouped.items()},
                "neighbors": [
                    {"id": n.get("id"), "type": n.get("type"), "content": n.get("content"),
                     "relationship": n.get("relationship")}
                    for n in neighbors
                ],
            },
            "provenance": {
                "entity_id": provenance.get("entity_id"),
                "chain": provenance_summary,
                "source_documents": provenance.get("source_documents", []),
                "integrity_verified": provenance.get("integrity_verified"),
            },
        }

    def list_formulas(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": c["id"], "name": c["name"], "display": c["display"],
                "output_symbol": c["output_symbol"], "page": c["source"]["page"],
                "section": c["source"].get("section", ""),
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
        lines = ["【公式对比】"]
        for r in rows:
            lines.append(f"- {r['name']}（{r['id']}）：{r['display']}；出处第 {r['page']} 页")
        if unknown:
            lines.append(f"- 未找到：{', '.join(unknown)}")
        return {"ok": True, "rows": rows, "unknown": unknown, "text": "\n".join(lines)}

    def explain_variable(self, term: str) -> Dict[str, Any]:
        compact = _strip_spaces(_normalize_question(term)).lower()
        matches = []
        for card in self.cards:
            for var in card["variables"]:
                score = 0
                if var["symbol"].lower() == compact:
                    score += 5
                if compact and compact in var.get("name", "").lower():
                    score += 3
                for alias in var.get("aliases", []):
                    if compact and (alias.lower() == compact or alias.lower() in compact):
                        score += 2
                if score:
                    matches.append((score, card, var))
        if not matches:
            return {"ok": False, "error": f"知识库中没有变量或概念：{term}"}
        matches.sort(key=lambda x: x[0], reverse=True)
        _, card, var = matches[0]
        related_cards = [c for c in self.cards if any(v["symbol"] == var["symbol"] and v["unit"] == var["unit"] for v in c["variables"])]
        excerpt_data = self.kb.search(f"{var['symbol']} {var.get('name', '')}", top_k=3, expand=True)
        excerpt = None
        for chunk in excerpt_data:
            if chunk.get("score", 0) > 0:
                excerpt = chunk
                break
        page = card["source"]["page"]
        if excerpt:
            page = excerpt["page"]
        text = "\n".join([
            f"【结论】{var['symbol']}（{var.get('name', var['symbol'])}）是公式「{card['name']}」中的变量。",
            f"【定义】{var.get('description', '')}",
            f"【单位】{var['unit']}",
            f"【范围】{var['min']}–{var['max']} {var['unit']}",
            f"【出现公式】" + "、".join(c["name"] for c in related_cards),
            f"【出处】《{MANUAL_TITLE}》第 {page} 页 · {card['source'].get('section', '')}（合成示例资料，示例页码）",
            "【警告】" + SYNTHETIC_NOTICE,
        ])
        return {
            "ok": True, "symbol": var["symbol"], "name": var.get("name", var["symbol"]),
            "unit": var["unit"], "min": var["min"], "max": var["max"],
            "description": var.get("description", ""), "formula_ids": [c["id"] for c in related_cards],
            "source_pages": [page], "source": {"page": page, "section": card["source"].get("section", "")},
            "text": text,
        }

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
                if not math.isfinite(value):
                    raise InvalidInputError(f"{symbol} 不是有限数")
                src_unit = units.get(symbol, "")
                if src_unit:
                    value = convert_unit(value, src_unit, var["unit"])
                elif normalize_unit(var["unit"]) in {"mm", "cm", "m", "km", "um", "nm", "s", "ms", "min", "h", "rad"}:
                    warnings.append(f"{symbol} 未写单位，按公式卡单位 {var['unit']} 理解")
                prepared[symbol] = value
            result = evaluate_card(card, prepared, self.by_id, allow_output_unit=output_unit)
            detail = self.get_formula_detail(formula_id)
            page = int(detail["source"].get("page", card["source"]["page"]))
            result.update({
                "ok": True,
                "source": {
                    "document": MANUAL_TITLE,
                    "page": page,
                    "section": card["source"].get("section", ""),
                    "chapter": card["source"].get("chapter", ""),
                },
                "source_pages": [page],
                "warnings": warnings + result.get("warnings", []),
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
                "ok": False, "code": "internal_error", "error": f"计算内部错误：{type(exc).__name__}: {exc}",
                "formula_id": formula_id, "warnings": warnings,
            }

    def _calc_error_result(self, card: Dict[str, Any], exc: CalcError, warnings: List[str]) -> Dict[str, Any]:
        page = int(card["source"]["page"])
        return {
            "ok": False,
            "code": exc.code,
            "error": exc.message,
            "details": exc.details,
            "formula_id": card["id"],
            "formula_name": card["name"],
            "display": card["display"],
            "missing": exc.details.get("missing", []),
            "source": {"document": MANUAL_TITLE, "page": page, "section": card["source"].get("section", "")},
            "source_pages": [page],
            "warnings": warnings,
        }

    # ------------------------------------------------------------------
    # 回答
    # ------------------------------------------------------------------
    def answer(self, question: str) -> Dict[str, Any]:
        started = time.perf_counter()
        parsed = self.parse_question(question)
        try:
            if parsed.intent == "invalid":
                result = self._refusal_response(question, "问题为空或格式不合法，请补充问题。", code="empty_question")
            elif parsed.intent == "concept":
                result = self._concept_answer(question, parsed)
            elif parsed.intent == "refusal":
                result = self._refusal_response(question)
            elif parsed.intent == "formula_query":
                result = self._formula_answer(question, parsed)
            elif parsed.intent == "calculate":
                result = self._calculation_answer(question, parsed)
            else:
                result = self._refusal_response(question)
        except Exception as exc:
            result = {
                "ok": False, "response_type": "error", "question": question,
                "formula_id": parsed.formula_id,
                "error": f"{type(exc).__name__}: {exc}",
                "text": "【结论】系统发生内部错误，未生成答案。\n【错误】" + f"{type(exc).__name__}: {exc}",
                "source_pages": [], "warnings": [],
            }
        result.setdefault("question", question)
        result.setdefault("warnings", [])
        result["parsed_intent"] = parsed.intent
        result["candidate_formulas"] = [
            {"id": c["formula_id"], "score": c["score"], "page": c["page"]} for c in parsed.candidates[:3]
        ]
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return result

    def _formula_answer(self, question: str, parsed: ParsedQuestion) -> Dict[str, Any]:
        detail = self.get_formula_detail(parsed.formula_id or "")
        page = detail["page"]
        var_lines = []
        for var in detail["variables"]:
            role = {"input": "输入", "output": "输出", "derived": "推导", "dependency": "依赖"}.get(var.get("role"), var.get("role", ""))
            var_lines.append(
                f"- {var['symbol']}（{var.get('name', '')}，{role}）：单位 {var['unit']}，范围 {var['min']}–{var['max']}"
            )
        cond_lines = [f"- {c['text']}" for c in detail["conditions"]]
        related = "、".join(
            f"{rid}（{self.by_id[rid]['name']}）" for rid in detail["related"] if rid in self.by_id
        ) or "无"
        example = detail.get("example", {})
        text = "\n".join([
            f"【结论】知识库收录了「{detail['name']}」，公式如下。",
            f"【公式】{detail['display']}",
            "【变量】",
            *var_lines,
            "【适用条件】",
            *cond_lines,
            f"【示例】{example.get('text', '')}",
            f"【出处】《{MANUAL_TITLE}》第 {page} 页 · {detail['source'].get('section', '')}（合成示例资料，示例页码）",
            f"【相关公式】{related}",
            f"【Semantica 图谱】公式节点 {detail['graph']['formula_graph_id']}，一跳邻居 {detail['graph']['neighbor_count']} 个："
            + "、".join(f"{k} {v}" for k, v in detail["graph"]["types"].items()),
            "【警告】" + SYNTHETIC_NOTICE,
        ])
        return {
            "ok": True,
            "response_type": "formula",
            "formula_id": detail["id"],
            "formula_name": detail["name"],
            "text": text,
            "display": detail["display"],
            "source_pages": [page],
            "source": detail["source"],
            "detail": detail,
            "warnings": [SYNTHETIC_NOTICE],
        }

    def _calculation_answer(self, question: str, parsed: ParsedQuestion) -> Dict[str, Any]:
        if not parsed.formula_id:
            return self._refusal_response(question)
        result = self.calculate(
            parsed.formula_id, parsed.assignments, parsed.units,
            output_unit=parsed.output_unit, question=question,
        )
        if result.get("ok"):
            card = self.by_id[parsed.formula_id]
            page = result["source"]["page"]
            out = result["output"]
            input_lines = []
            for item in result["inputs"]:
                if item["symbol"] in parsed.units:
                    input_lines.append(
                        f"- {item['symbol']}（{item['name']}）= {format_number(item['value'])} {item['unit']}"
                        f"（用户输入 {format_number(parsed.assignments.get(item['symbol'], item['value']))} {parsed.units[item['symbol']]}）"
                    )
                else:
                    input_lines.append(f"- {item['symbol']}（{item['name']}）= {format_number(item['value'])} {item['unit']}")
            derived_lines = [
                f"- {d['symbol']} = {format_number(d['value'])} {d['unit']}（由「{d['via_name']}」推导）"
                for d in result.get("derived", [])
            ]
            conds = [f"- {c}" for c in result.get("conditions", [])]
            steps = [f"- {s}" for s in result.get("steps", [])]
            text = "\n".join([
                f"【结论】{card['name']}的计算结果为 {format_number(out['value'])} {out['unit']}。",
                f"【公式】{card['display']}",
                "【变量】",
                *input_lines,
                *derived_lines,
                "【代入】" + str(result.get("substitution", "")),
                "【过程】",
                *steps,
                f"【结果】{out['symbol']} = {format_number(out['value'])} {out['unit']}",
                f"【单位】{out['unit']}",
                "【适用条件】",
                *conds,
                f"【出处】《{MANUAL_TITLE}》第 {page} 页 · {result['source'].get('section', '')}（合成示例资料，示例页码）",
                "【警告】" + SYNTHETIC_NOTICE,
            ])
            if result.get("warnings"):
                text += "\n" + "\n".join(f"【提示】{w}" for w in _dedupe(result["warnings"]) if w != SYNTHETIC_NOTICE)
            return {
                "ok": True,
                "response_type": "answer",
                "formula_id": parsed.formula_id,
                "formula_name": card["name"],
                "text": text,
                "result_value": out["value"],
                "result_unit": out["unit"],
                "result_symbol": out["symbol"],
                "source_pages": [page],
                "source": result["source"],
                "calculation": result,
                "warnings": _dedupe(result.get("warnings", [])),
            }

        # 缺参数 -> 追问；单位/范围/条件错误 -> 明确拒绝计算
        card = self.by_id[parsed.formula_id]
        page = result.get("source", {}).get("page", card["source"]["page"])
        if result.get("code") == "missing_parameter":
            missing = result.get("missing", [])
            missing_lines = [
                f"- {m['symbol']}（{m.get('name', '')}），单位 {m.get('unit', '')}"
                + (f"；{m.get('reason')}" if m.get("reason") else "")
                for m in missing
            ]
            text = "\n".join([
                "【结论】暂时不能计算：还缺少必要参数，请补充后再算。",
                f"【公式】{card['display']}",
                "【缺少参数】",
                *missing_lines,
                "【已有参数】"
                + ("、".join(parsed.assignments.keys()) if parsed.assignments else "无"),
                "【为什么不猜】本助手不会为缺失参数填入默认值；例如 CoC 会随画幅和输出尺寸变化，必须由提问者明确给出。",
                f"【出处】《{MANUAL_TITLE}》第 {page} 页 · {card['source'].get('section', '')}（合成示例资料，示例页码）",
                "【警告】缺少参数时只追问，不计算，也不编造结果。",
            ])
            return {
                "ok": False,
                "response_type": "needs_clarification",
                "formula_id": parsed.formula_id,
                "formula_name": card["name"],
                "text": text,
                "missing": missing,
                "source_pages": [page],
                "source": result.get("source"),
                "warnings": ["缺少参数，未计算", SYNTHETIC_NOTICE],
            }
        text = "\n".join([
            "【结论】输入不满足计算条件，已拒绝计算。",
            f"【原因】{result.get('error', '未知错误')}",
            f"【公式】{card['display']}",
            "【适用条件】",
            *[f"- {c['text']}" for c in card.get("conditions", [])],
            f"【出处】《{MANUAL_TITLE}》第 {page} 页 · {card['source'].get('section', '')}（合成示例资料，示例页码）",
            "【警告】不合法输入不会被强行算出一个看似合理的数，也不使用默认值掩盖错误。",
        ])
        return {
            "ok": False,
            "response_type": "invalid",
            "formula_id": parsed.formula_id,
            "formula_name": card["name"],
            "text": text,
            "error": result.get("error"),
            "error_code": result.get("code"),
            "missing": result.get("missing", []),
            "source_pages": [page],
            "source": result.get("source"),
            "warnings": ["输入或适用条件校验失败", SYNTHETIC_NOTICE],
        }

    def _concept_answer(self, question: str, parsed: ParsedQuestion) -> Dict[str, Any]:
        concept = parsed.concept or {}
        term = concept.get("alias", "")
        if not term:
            return self._refusal_response(question)
        chunks = self.kb.search(question, top_k=6, expand=True)
        preferred_page = None
        if concept.get("kind") == "formula" and concept.get("target") in self.by_id:
            preferred_page = int(self.by_id[concept["target"]]["source"]["page"])
        elif concept.get("kind") == "variable":
            for card in self.cards:
                for var in card["variables"]:
                    if var["symbol"] == concept.get("target"):
                        preferred_page = int(card["source"]["page"])
                        break
                if preferred_page:
                    break
        chosen = None
        if preferred_page is not None:
            for c in chunks:
                if c["page"] == preferred_page and c.get("score", 0) > 0 and term.lower() in c["text"].lower():
                    chosen = c
                    break
        if chosen is None:
            for c in chunks:
                if c.get("score", 0) > 0 and term.lower() in c["text"].lower():
                    chosen = c
                    break
        if chosen is None:
            for c in chunks:
                if c.get("score", 0) > 0:
                    chosen = c
                    break
        if chosen is None:
            return self._refusal_response(question, f"知识库检索不到「{term}」的明确说明，因此不作推测。")
        excerpt = self._excerpt_around(chosen["text"], term, max_chars=420)
        page = chosen["page"]
        formula_note = ""
        if concept.get("kind") == "formula" and concept.get("target") in self.by_id:
            card = self.by_id[concept["target"]]
            formula_note = f"\n【相关公式】{card['name']}：{card['display']}"
        text = "\n".join([
            f"【结论】知识库对「{term}」有明确说明，以下为手册原文摘录，未使用模型扩写。" + formula_note,
            f"【知识库原文】{excerpt}",
            f"【出处】《{MANUAL_TITLE}》第 {page} 页 · {chosen.get('section', '')}（合成示例资料，示例页码）",
            "【警告】" + SYNTHETIC_NOTICE,
        ])
        return {
            "ok": True,
            "response_type": "concept",
            "formula_id": concept.get("formula_id"),
            "concept": term,
            "text": text,
            "source_pages": [page],
            "source": {"page": page, "section": chosen.get("section", "")},
            "warnings": [SYNTHETIC_NOTICE],
        }

    def _excerpt_around(self, text: str, term: str, max_chars: int = 420) -> str:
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

    def _refusal_response(self, question: str, reason: str = "", code: str = "out_of_kb") -> Dict[str, Any]:
        if not reason:
            reason = (
                "知识库没有匹配的公式或概念。当前知识库只覆盖《摄影曝光与景深计算手册》中的 18 个公式、"
                "相关变量/单位/适用条件与示例页码；知识库外的内容一律不作推测。"
            )
        text = "\n".join([
            "【结论】无法回答：知识库未覆盖这个问题。",
            f"【说明】{reason}",
            "【可用范围】曝光值、ISO 扩展、等效曝光、阳光十六、闪光指数、超焦距、景深、放大倍率、视场角、ND、曝光补偿、艾里斑、有效光圈、裁切等效。",
            "【出处】无（不引用知识库外的内容）",
            "【警告】按照系统设计，知识库没有的内容必须拒答，不能编造公式、页码或数值。",
        ])
        return {
            "ok": False,
            "response_type": "refusal",
            "formula_id": None,
            "text": text,
            "error": "out_of_kb",
            "error_code": code,
            "source_pages": [],
            "warnings": ["知识库外问题已拒答"],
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
        return {
            "ok": bool(rows),
            "entity": entity,
            "provenance": lineage,
            "rows": rows,
            "text": "\n".join(lines),
        }


def _dedupe(items: Iterable[str]) -> List[str]:
    out: List[str] = []
    for item in items:
        if item not in out:
            out.append(item)
    return out
