# -*- coding: utf-8 -*-
"""可审计的确定性 Agent：工具注册、规划、异常捕获与 Semantica 决策记录。

这里不使用外部 LLM，而是根据问题解析结果选择工具。工具只返回知识库中的
公式卡、计算结果或图谱上下文；大模型不能凭空生成页码或公式。
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from .config import ROOT
from .services import AssistantService
from .store import BusinessStore


class ToolError(ValueError):
    """工具参数或执行错误。"""


@dataclass
class Tool:
    """一个可调用工具：声明参数、执行并返回统一结构。"""

    name: str
    description: str
    parameters: Dict[str, Dict[str, Any]]
    handler: Callable[..., Any]
    category: str = "general"

    def spec(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "category": self.category,
        }

    def invoke(self, **kwargs: Any) -> Dict[str, Any]:
        missing = [
            name for name, spec in self.parameters.items()
            if spec.get("required") and name not in kwargs
        ]
        if missing:
            return self._result(False, None, f"缺少工具参数：{', '.join(missing)}", None)
        started = time.perf_counter()
        try:
            data = self.handler(**kwargs)
            if isinstance(data, dict) and {"ok", "data", "error", "source"}.issubset(data.keys()):
                result = data
            elif isinstance(data, dict) and "ok" in data:
                result = {
                    "ok": bool(data.get("ok")),
                    "data": data.get("data", data),
                    "error": data.get("error") or (None if data.get("ok") else data.get("text")),
                    "source": data.get("source"),
                }
            else:
                result = self._result(True, data, None, None)
        except KeyError as exc:
            result = self._result(False, None, f"未找到：{exc}", None)
        except Exception as exc:  # 单工具失败不终止整次运行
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
    """最多 6 步的确定性工具 Agent。"""

    def __init__(self, service: Optional[AssistantService] = None, root: Path | None = None,
                 max_steps: int = 6):
        self.root = Path(root or ROOT)
        self.service = service or AssistantService(self.root)
        self.kb = self.service.kb
        self.store = BusinessStore(self.root)
        self.max_steps = max_steps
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
            "检索公式：BM25 分块 + Semantica ContextGraph 图扩展 + 公式名/变量别名。",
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
            {
                "formula_id": {"type": "string", "required": True, "description": "公式 id，如 ev100"},
            },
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
            "list_formulas",
            "列出知识库收录的全部公式及页码。",
            {},
            lambda: self._tool_list_formulas(),
            category="retrieval",
        ))
        self.registry.register(Tool(
            "explain_variable",
            "解释变量的定义、单位、范围、所在公式与出处。",
            {
                "term": {"type": "string", "required": True, "description": "变量符号或中文名"},
            },
            lambda term: self._tool_explain_variable(term),
            category="explanation",
        ))
        self.registry.register(Tool(
            "compare_formulas",
            "并排比较两个或多个公式的表达式、条件与页码。",
            {
                "formula_ids": {"type": "array", "required": True, "description": "公式 id 列表"},
            },
            lambda formula_ids: self._tool_compare_formulas(formula_ids),
            category="comparison",
        ))

    def _tool_search_formula(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        rows = self.service.search_formulas(query, top_k=top_k)
        source = {
            "document": "摄影曝光与景深计算手册",
            "pages": sorted({int(r["page"]) for r in rows}),
            "semantica": "ContextGraph + BM25",
        }
        return {"ok": True, "data": rows, "error": None, "source": source}

    def _tool_formula_detail(self, formula_id: str) -> Dict[str, Any]:
        detail = self.service.get_formula_detail(formula_id)
        return {
            "ok": True,
            "data": detail,
            "error": None,
            "source": {
                "document": detail["source"].get("document"),
                "page": detail["page"],
                "section": detail["source"].get("section"),
                "provenance_chain": detail["provenance"].get("chain", []),
                "graph": detail.get("graph", {}),
            },
        }

    def _tool_calculate(self, formula_id: str, assignments: Mapping[str, Any],
                        units: Mapping[str, str], output_unit: Optional[str],
                        question: str) -> Dict[str, Any]:
        result = self.service.calculate(formula_id, assignments, units, output_unit, question)
        return {
            "ok": bool(result.get("ok")),
            "data": result,
            "error": result.get("error"),
            "source": result.get("source"),
        }

    def _tool_list_formulas(self) -> Dict[str, Any]:
        rows = self.service.list_formulas()
        return {"ok": True, "data": rows, "error": None,
                "source": {"pages": sorted({int(r["page"]) for r in rows})}}

    def _tool_explain_variable(self, term: str) -> Dict[str, Any]:
        result = self.service.explain_variable(term)
        return {
            "ok": bool(result.get("ok")),
            "data": result,
            "error": result.get("error"),
            "source": result.get("source"),
        }

    def _tool_compare_formulas(self, formula_ids: List[str]) -> Dict[str, Any]:
        result = self.service.compare_formulas(formula_ids)
        return {
            "ok": bool(result.get("ok")),
            "data": result,
            "error": result.get("error"),
            "source": {"pages": sorted({int(r["page"]) for r in result.get("rows", [])})},
        }

    # ------------------------------------------------------------------
    # Agent 运行
    # ------------------------------------------------------------------
    def run(self, question: str) -> Dict[str, Any]:
        started = time.perf_counter()
        run_id = uuid.uuid4().hex[:12]
        self.last_run_id = run_id
        self.last_trace = []
        tool_summaries: List[Dict[str, Any]] = []
        parsed = None
        try:
            parsed = self.service.parse_question(question)
            plan = self._plan(parsed)
            for step_name, tool_name, kwargs in plan:
                if len(self.last_trace) >= self.max_steps:
                    self._append_trace({
                        "run_id": run_id, "step": "max_steps", "tool": None,
                        "ok": False, "error": f"达到最大 {self.max_steps} 步限制",
                    })
                    break
                result = self._execute_traced(run_id, step_name, tool_name, kwargs, question)
                tool_summaries.append({
                    "step": step_name,
                    "tool": tool_name,
                    "ok": result.get("ok"),
                    "error": result.get("error"),
                    "source": result.get("source"),
                    "elapsed_ms": result.get("elapsed_ms"),
                })
            answer = self.service.answer(question)
        except Exception as exc:
            answer = {
                "ok": False,
                "response_type": "error",
                "question": question,
                "formula_id": getattr(parsed, "formula_id", None),
                "error": f"{type(exc).__name__}: {exc}",
                "text": f"【结论】Agent 运行失败，未生成答案。\n【错误】{type(exc).__name__}: {exc}",
                "source_pages": [],
                "warnings": ["Agent 异常已被捕获"],
            }
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        answer["agent"] = {
            "run_id": run_id,
            "tool_calls": tool_summaries,
            "trace_steps": len(self.last_trace),
            "max_steps": self.max_steps,
            "planner": "rule-based deterministic planner",
        }
        answer["elapsed_ms"] = elapsed_ms
        entities = [f"FORMULA:{answer['formula_id']}"] if answer.get("formula_id") else []
        decision_id = self._record_decision(
            category="agent_answer",
            scenario=question,
            reasoning="意图=" + str(getattr(parsed, "intent", "error"))
                      + "；工具=" + ",".join(s["tool"] for s in tool_summaries),
            outcome=str(answer.get("response_type")),
            confidence=0.98 if answer.get("ok") else 0.9,
            entities=entities,
            metadata={
                "run_id": run_id,
                "source_pages": answer.get("source_pages", []),
                "formula_id": answer.get("formula_id"),
                "tool_calls": len(tool_summaries),
            },
        )
        answer["agent"]["decision_id"] = decision_id
        self._append_trace({
            "run_id": run_id,
            "step": "final",
            "tool": None,
            "ok": bool(answer.get("ok")),
            "error": None if answer.get("ok") else answer.get("error"),
            "response_type": answer.get("response_type"),
            "formula_id": answer.get("formula_id"),
            "source_pages": answer.get("source_pages", []),
            "decision_id": decision_id,
            "elapsed_ms": elapsed_ms,
        })
        answer["agent_trace"] = list(self.last_trace)
        return answer

    def _plan(self, parsed: Any) -> List[tuple]:
        intent = getattr(parsed, "intent", "refusal")
        question = getattr(parsed, "question", "")
        formula_id = getattr(parsed, "formula_id", None)
        plan: List[tuple] = []
        if intent == "concept":
            concept = getattr(parsed, "concept", None) or {}
            if concept.get("kind") == "variable":
                plan.append(("解释变量", "explain_variable", {"term": concept.get("alias") or concept.get("target")}))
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
            if formula_id:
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
        result = self.registry.execute(tool_name, **kwargs)
        source = result.get("source")
        entities = []
        formula_id = kwargs.get("formula_id")
        if formula_id:
            entities.append(f"FORMULA:{formula_id}")
        decision_id = self._record_decision(
            category="agent_tool",
            scenario=question,
            reasoning=f"{step_name}: {tool_name}",
            outcome="ok" if result.get("ok") else "error",
            confidence=0.97 if result.get("ok") else 0.6,
            entities=entities,
            metadata={
                "run_id": run_id,
                "step": step_name,
                "tool": tool_name,
                "error": result.get("error"),
                "source": source if isinstance(source, (str, int, float, bool, type(None))) else str(source)[:800],
            },
        )
        record = {
            "run_id": run_id,
            "step": step_name,
            "tool": tool_name,
            "args": _compact_args(kwargs),
            "ok": bool(result.get("ok")),
            "error": result.get("error"),
            "source": source,
            "decision_id": decision_id,
            "elapsed_ms": result.get("elapsed_ms"),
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
            # 日志失败不能影响回答；轨迹仍在返回值的 agent_trace 中。
            pass

    # ------------------------------------------------------------------
    # 便捷接口
    # ------------------------------------------------------------------
    def call_tool(self, name: str, **kwargs: Any) -> Dict[str, Any]:
        return self.registry.execute(name, **kwargs)

    def tool_specs(self) -> List[Dict[str, Any]]:
        return self.registry.specs()


def _compact_args(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """避免轨迹写入过长的原始文本。"""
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
