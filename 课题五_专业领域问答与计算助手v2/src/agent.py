# -*- coding: utf-8 -*-
"""可审计的 Agent：工具注册、规划、重试/降级、Semantica 决策记录。

默认使用确定性规则规划；`use_llm=True` 时允许 LLM 在低置信度问题上选择工具，
但 LLM 不能生成数值、页码或引文——最终答案仍由 services 的确定性流程产生，
并通过 verify.py 校验。
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from .config import LLM_ENABLED, ROOT
from .llm import LLMClient, LLMPlanner
from .services import AssistantService
from .store import BusinessStore
from .verify import verify_response


class ToolError(ValueError):
    """工具参数或执行错误。"""


@dataclass
class Tool:
    name: str
    description: str
    parameters: Dict[str, Dict[str, Any]]
    handler: Callable[..., Any]
    category: str = "general"
    max_retries: int = 1

    def spec(self) -> Dict[str, Any]:
        return {"name": self.name, "description": self.description,
                "parameters": self.parameters, "category": self.category}

    def invoke(self, **kwargs: Any) -> Dict[str, Any]:
        missing = [name for name, spec in self.parameters.items() if spec.get("required") and name not in kwargs]
        if missing:
            return self._result(False, None, f"缺少工具参数：{', '.join(missing)}", None)
        started = time.perf_counter()
        try:
            data = self.handler(**kwargs)
            if isinstance(data, dict) and {"ok", "data", "error", "source"}.issubset(data.keys()):
                result = data
            elif isinstance(data, dict) and "ok" in data:
                result = {
                    "ok": bool(data.get("ok")), "data": data.get("data", data),
                    "error": data.get("error") or (None if data.get("ok") else data.get("text")),
                    "source": data.get("source"),
                }
            else:
                result = self._result(True, data, None, None)
        except KeyError as exc:
            result = self._result(False, None, f"未找到：{exc}", None)
        except Exception as exc:
            result = self._result(False, None, f"{type(exc).__name__}: {exc}", None)
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
        result["tool"] = self.name
        return result

    @staticmethod
    def _result(ok: bool, data: Any, error: Optional[str], source: Any) -> Dict[str, Any]:
        return {"ok": ok, "data": data, "error": error, "source": source}


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if not tool.name:
            raise ToolError("工具名不能为空")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def execute(self, name: str, **kwargs: Any) -> Dict[str, Any]:
        tool = self.get(name)
        if not tool:
            return {"ok": False, "data": None, "error": f"未知工具：{name}", "source": None, "tool": name}
        return tool.invoke(**kwargs)

    def specs(self) -> List[Dict[str, Any]]:
        return [tool.spec() for tool in self._tools.values()]

    def names(self) -> List[str]:
        return list(self._tools.keys())


class Agent:
    """最多 8 步的确定性工具 Agent（可选 LLM 规划）。"""

    def __init__(self, service: Optional[AssistantService] = None, root: Path | None = None,
                 max_steps: int = 8, use_llm: bool = False, llm: Optional[LLMClient] = None):
        self.root = Path(root or ROOT)
        self.service = service or AssistantService(self.root)
        self.kb = self.service.kb
        self.store = BusinessStore(self.root)
        self.max_steps = max_steps
        self.use_llm = use_llm and LLM_ENABLED
        self.llm = llm or self.service.llm
        self.planner = LLMPlanner(self.llm)
        self.registry = ToolRegistry()
        self._register_tools()
        self.last_trace: List[Dict[str, Any]] = []
        self.last_run_id = ""

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------
    def _register_tools(self) -> None:
        service = self.service
        self.registry.register(Tool(
            "search_formula",
            "检索公式：别名/变量/关键词 + BM25 + 字符 TF-IDF + Semantica ContextGraph 图邻居。",
            {
                "query": {"type": "string", "required": True, "description": "自然语言问题或关键词"},
                "top_k": {"type": "integer", "required": False, "description": "返回数量，默认 5"},
            },
            lambda query, top_k=5: self._tool_search_formula(query, int(top_k)),
            category="retrieval",
        ))
        self.registry.register(Tool(
            "formula_detail",
            "读取公式卡详情，并通过 ContextGraph/ProvenanceManager 给出变量、条件、页码与血链。",
            {"formula_id": {"type": "string", "required": True, "description": "公式 id，如 ev100"}},
            lambda formula_id: self._tool_formula_detail(formula_id),
            category="retrieval",
        ))
        self.registry.register(Tool(
            "calculate",
            "按公式卡安全求值，带范围/条件校验、单位换算、缺参数追问与步骤。",
            {
                "formula_id": {"type": "string", "required": True, "description": "公式 id"},
                "assignments": {"type": "object", "required": False, "description": "符号 -> 数值"},
                "units": {"type": "object", "required": False, "description": "符号 -> 单位"},
                "output_unit": {"type": "string", "required": False, "description": "期望输出单位"},
                "question": {"type": "string", "required": False, "description": "原始问题，写入审计"},
            },
            lambda formula_id, assignments=None, units=None, output_unit=None, question="":
                self._tool_calculate(formula_id, assignments or {}, units or {}, output_unit, question),
            category="calculation",
        ))
        self.registry.register(Tool(
            "solve",
            "跨公式求解：前向链式推导 + 单变量数值反解，返回可审计计划与每步出处。",
            {
                "target": {"type": "string", "required": True, "description": "目标符号，如 t、H、DOF"},
                "assignments": {"type": "object", "required": False, "description": "已知符号 -> 数值"},
                "units": {"type": "object", "required": False, "description": "符号 -> 单位"},
                "preferred_formula": {"type": "string", "required": False, "description": "首选公式 id"},
            },
            lambda target, assignments=None, units=None, preferred_formula=None:
                self._tool_solve(target, assignments or {}, units or {}, preferred_formula),
            category="calculation",
        ))
        self.registry.register(Tool(
            "list_formulas",
            "列出知识库收录的全部公式及页码。",
            {}, lambda: self._tool_list_formulas(), category="retrieval",
        ))
        self.registry.register(Tool(
            "explain_variable",
            "解释变量的定义、单位、范围、所在公式与出处。",
            {"term": {"type": "string", "required": True, "description": "变量符号或中文名"}},
            lambda term: self._tool_explain_variable(term), category="explanation",
        ))
        self.registry.register(Tool(
            "compare_formulas",
            "并排比较两个或多个公式的表达式、条件与页码。",
            {"formula_ids": {"type": "array", "required": True, "description": "公式 id 列表"}},
            lambda formula_ids: self._tool_compare_formulas(formula_ids), category="comparison",
        ))
        self.registry.register(Tool(
            "retrieve_context",
            "检索资料汇编分块（BM25 + TF-IDF + 图扩展），返回页码、章节与原文。",
            {
                "query": {"type": "string", "required": True},
                "top_k": {"type": "integer", "required": False},
            },
            lambda query, top_k=5: self._tool_retrieve_context(query, int(top_k)),
            category="retrieval",
        ))
        self.registry.register(Tool(
            "graph_path",
            "在 Semantica ContextGraph 上查找两个公式/实体之间的最短路径。",
            {
                "source": {"type": "string", "required": True},
                "target": {"type": "string", "required": True},
                "max_hops": {"type": "integer", "required": False},
            },
            lambda source, target, max_hops=4: self._tool_graph_path(source, target, int(max_hops)),
            category="graph",
        ))
        self.registry.register(Tool(
            "verify_answer",
            "对结构化回答做重算、页码、引文与结构一致性校验。",
            {"response": {"type": "object", "required": True}},
            lambda response: self._tool_verify(response), category="safety",
        ))
        self.registry.register(Tool(
            "stats",
            "Semantica 图规模、中心性、社区、校验与溯源统计。",
            {}, lambda: self._tool_stats(), category="graph",
        ))

    def _tool_search_formula(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        rows = self.service.search_formulas(query, top_k=top_k)
        return {"ok": True, "data": rows, "error": None,
                "source": {"document": "摄影光学与曝光计算资料汇编",
                           "pages": sorted({int(r["page"]) for r in rows}),
                           "semantica": "ContextGraph + BM25 + TF-IDF"}}

    def _tool_formula_detail(self, formula_id: str) -> Dict[str, Any]:
        detail = self.service.get_formula_detail(formula_id)
        return {"ok": True, "data": detail, "error": None,
                "source": {"document": detail["source"].get("document"),
                           "page": detail["page"], "section": detail["source"].get("section"),
                           "provenance_chain": detail["provenance"].get("chain", []),
                           "graph": detail.get("graph", {})}}

    def _tool_calculate(self, formula_id: str, assignments: Mapping[str, Any],
                        units: Mapping[str, str], output_unit: Optional[str],
                        question: str) -> Dict[str, Any]:
        result = self.service.calculate(formula_id, assignments, units, output_unit, question)
        return {"ok": bool(result.get("ok")), "data": result,
                "error": result.get("error"), "source": result.get("source")}

    def _tool_solve(self, target: str, assignments: Mapping[str, Any],
                    units: Mapping[str, str], preferred_formula: Optional[str]) -> Dict[str, Any]:
        result = self.service.solve(target, assignments, units, preferred_formula)
        return {"ok": bool(result.ok), "data": result.to_dict(), "error": result.error,
                "source": {"pages": [s.page for s in result.steps]}}

    def _tool_list_formulas(self) -> Dict[str, Any]:
        rows = self.service.list_formulas()
        return {"ok": True, "data": rows, "error": None,
                "source": {"pages": sorted({int(r["page"]) for r in rows})}}

    def _tool_explain_variable(self, term: str) -> Dict[str, Any]:
        result = self.service.explain_variable(term)
        return {"ok": bool(result.get("ok")), "data": result,
                "error": result.get("error"), "source": result.get("source")}

    def _tool_compare_formulas(self, formula_ids: List[str]) -> Dict[str, Any]:
        result = self.service.compare_formulas(formula_ids)
        return {"ok": bool(result.get("ok")), "data": result, "error": result.get("error"),
                "source": {"pages": sorted({int(r["page"]) for r in result.get("rows", [])})}}

    def _tool_retrieve_context(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        rows = self.service.kb.search(query, top_k=top_k, expand=True)
        return {"ok": bool(rows), "data": rows, "error": None if rows else "没有命中分块",
                "source": {"pages": sorted({int(r["page"]) for r in rows})}}

    def _tool_graph_path(self, source: str, target: str, max_hops: int = 4) -> Dict[str, Any]:
        result = self.service.kb.graph_path(source, target, max_hops=max_hops)
        return {"ok": bool(result.get("ok")), "data": result, "error": result.get("error"),
                "source": {"path": result.get("path", [])}}

    def _tool_verify(self, response: Mapping[str, Any]) -> Dict[str, Any]:
        result = verify_response(response, self.service.by_id, self.service.verifier)
        return {"ok": bool(result.get("ok")), "data": result,
                "error": None if result.get("ok") else "；".join(result.get("errors", [])),
                "source": None}

    def _tool_stats(self) -> Dict[str, Any]:
        stats = self.service.stats()
        return {"ok": True, "data": stats, "error": None, "source": None}

    # ------------------------------------------------------------------
    # Agent 运行
    # ------------------------------------------------------------------
    def run(self, question: str, context: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        started = time.perf_counter()
        run_id = uuid.uuid4().hex[:12]
        self.last_run_id = run_id
        self.last_trace = []
        tool_summaries: List[Dict[str, Any]] = []
        parsed = None
        planner_name = "rule-based deterministic planner"
        try:
            parsed = self.service.parse_question(question, context=context)
            plan = self._plan(parsed)
            if self.use_llm and parsed.confidence < 0.75 and parsed.intent not in {"invalid", "refusal"}:
                llm_plan = self.planner.plan(question, self.registry.specs(),
                                             hint=f"intent={parsed.intent}, target={parsed.target_symbol}")
                if llm_plan and llm_plan.get("tool") not in {None, "", "refuse"}:
                    tool_name = llm_plan["tool"]
                    if self.registry.get(tool_name):
                        args = llm_plan.get("args") or {}
                        plan = [(f"LLM规划:{tool_name}", tool_name, args)] + plan
                        planner_name = "llm-assisted deterministic planner"
                        self._append_trace({"run_id": run_id, "step": "llm_plan", "tool": tool_name,
                                            "ok": True, "error": None, "args": _compact_args(args),
                                            "confidence": llm_plan.get("confidence")})
                elif llm_plan and llm_plan.get("tool") == "refuse" and parsed.intent == "calculate":
                    # LLM 想拒答，但规则解析认为在域内：保留规则计划，记录分歧
                    self._append_trace({"run_id": run_id, "step": "llm_plan", "tool": "refuse",
                                        "ok": False, "error": "LLM 建议拒答，规则解析保留计算计划"})
            for step_name, tool_name, kwargs in plan:
                if len(self.last_trace) >= self.max_steps:
                    self._append_trace({"run_id": run_id, "step": "max_steps", "tool": None,
                                        "ok": False, "error": f"达到最大 {self.max_steps} 步限制"})
                    break
                result = self._execute_traced(run_id, step_name, tool_name, kwargs, question)
                tool_summaries.append({
                    "step": step_name, "tool": tool_name, "ok": result.get("ok"),
                    "error": result.get("error"), "source": result.get("source"),
                    "elapsed_ms": result.get("elapsed_ms"),
                })
            answer = self.service.answer(question, context=context, parsed=parsed)
        except Exception as exc:
            answer = {
                "ok": False, "response_type": "error", "question": question,
                "formula_id": getattr(parsed, "formula_id", None),
                "error": f"{type(exc).__name__}: {exc}",
                "text": f"【结论】Agent 运行失败，未生成答案。\n【错误】{type(exc).__name__}: {exc}",
                "source_pages": [], "warnings": ["Agent 异常已被捕获"],
            }
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        answer["agent"] = {
            "run_id": run_id, "tool_calls": tool_summaries, "trace_steps": len(self.last_trace),
            "max_steps": self.max_steps, "planner": planner_name,
            "llm_enabled": bool(self.use_llm),
        }
        answer["elapsed_ms"] = elapsed_ms
        entities = [f"FORMULA:{answer['formula_id']}"] if answer.get("formula_id") else []
        decision_id = self._record_decision(
            category="agent_answer", scenario=question,
            reasoning="意图=" + str(getattr(parsed, "intent", "error"))
                      + "；工具=" + ",".join(s["tool"] for s in tool_summaries),
            outcome=str(answer.get("response_type")),
            confidence=float(answer.get("confidence") or (0.98 if answer.get("ok") else 0.9)),
            entities=entities,
            metadata={"run_id": run_id, "source_pages": answer.get("source_pages", []),
                      "formula_id": answer.get("formula_id"), "tool_calls": len(tool_summaries),
                      "verification": (answer.get("verification") or {}).get("ok")},
        )
        answer["agent"]["decision_id"] = decision_id
        self._append_trace({
            "run_id": run_id, "step": "final", "tool": None, "ok": bool(answer.get("ok")),
            "error": None if answer.get("ok") else answer.get("error"),
            "response_type": answer.get("response_type"), "formula_id": answer.get("formula_id"),
            "source_pages": answer.get("source_pages", []), "decision_id": decision_id,
            "elapsed_ms": elapsed_ms,
        })
        answer["agent_trace"] = list(self.last_trace)
        return answer

    def _plan(self, parsed: Any) -> List[tuple]:
        intent = getattr(parsed, "intent", "refusal")
        question = getattr(parsed, "question", "")
        formula_id = getattr(parsed, "formula_id", None)
        target = getattr(parsed, "target_symbol", "")
        plan: List[tuple] = []
        if intent == "concept":
            concept = getattr(parsed, "concept", None) or {}
            if concept.get("kind") == "variable":
                plan.append(("解释变量", "explain_variable",
                             {"term": concept.get("alias") or concept.get("target")}))
                plan.append(("检索原文", "retrieve_context", {"query": question, "top_k": 5}))
            elif formula_id:
                plan.append(("读取公式", "formula_detail", {"formula_id": formula_id}))
            else:
                plan.append(("检索概念", "search_formula", {"query": question, "top_k": 5}))
        elif intent == "formula_query":
            plan.append(("检索公式", "search_formula", {"query": question, "top_k": 5}))
            if formula_id:
                plan.append(("读取公式", "formula_detail", {"formula_id": formula_id}))
        elif intent == "calculate":
            plan.append(("检索公式", "search_formula", {"query": question, "top_k": 5}))
            if target:
                plan.append(("跨公式求解", "solve", {
                    "target": target, "assignments": getattr(parsed, "assignments", {}),
                    "units": getattr(parsed, "units", {}),
                    "preferred_formula": formula_id,
                }))
            elif formula_id:
                plan.append(("执行计算", "calculate", {
                    "formula_id": formula_id,
                    "assignments": getattr(parsed, "assignments", {}),
                    "units": getattr(parsed, "units", {}),
                    "output_unit": getattr(parsed, "output_unit", None),
                    "question": question,
                }))
        else:
            plan.append(("尝试检索", "search_formula", {"query": question, "top_k": 3}))
        return plan[: self.max_steps]

    def _execute_traced(self, run_id: str, step_name: str, tool_name: str,
                        kwargs: Dict[str, Any], question: str) -> Dict[str, Any]:
        attempts = 0
        result = None
        while attempts < 2:
            attempts += 1
            result = self.registry.execute(tool_name, **kwargs)
            if result.get("ok"):
                break
            # 参数错误不重试；内部/未知错误重试一次
            error = str(result.get("error") or "")
            if "缺少工具参数" in error or "未知工具" in error:
                break
        source = result.get("source")
        entities = []
        formula_id = kwargs.get("formula_id")
        if formula_id:
            entities.append(f"FORMULA:{formula_id}")
        decision_id = self._record_decision(
            category="agent_tool", scenario=question,
            reasoning=f"{step_name}: {tool_name}（尝试 {attempts} 次）",
            outcome="ok" if result.get("ok") else "error",
            confidence=0.97 if result.get("ok") else 0.6,
            entities=entities,
            metadata={"run_id": run_id, "step": step_name, "tool": tool_name,
                      "error": result.get("error"), "attempts": attempts,
                      "source": source if isinstance(source, (str, int, float, bool, type(None))) else str(source)[:800]},
        )
        record = {
            "run_id": run_id, "step": step_name, "tool": tool_name,
            "args": _compact_args(kwargs), "ok": bool(result.get("ok")),
            "error": result.get("error"), "source": source, "decision_id": decision_id,
            "elapsed_ms": result.get("elapsed_ms"), "attempts": attempts,
            "step_index": len(self.last_trace),
        }
        self._append_trace(record)
        return result

    def _record_decision(self, category: str, scenario: str, reasoning: str,
                         outcome: str, confidence: float, entities: List[str],
                         metadata: Optional[Dict[str, Any]] = None) -> str:
        try:
            return self.kb.record_decision(
                category=category, scenario=scenario, reasoning=reasoning,
                outcome=outcome, confidence=confidence, entities=entities,
                metadata=metadata or {},
            )
        except Exception:
            return ""

    def _append_trace(self, record: Dict[str, Any]) -> None:
        self.last_trace.append(record)
        try:
            self.store.record_agent_step(record)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 便捷接口
    # ------------------------------------------------------------------
    def call_tool(self, name: str, **kwargs: Any) -> Dict[str, Any]:
        return self.registry.execute(name, **kwargs)

    def tool_specs(self) -> List[Dict[str, Any]]:
        return self.registry.specs()


def _compact_args(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for key, value in kwargs.items():
        if isinstance(value, str) and len(value) > 200:
            out[key] = value[:197] + "..."
        elif isinstance(value, dict):
            out[key] = dict(list(value.items())[:20])
        elif isinstance(value, list):
            out[key] = value[:20]
        else:
            out[key] = value
    return out
