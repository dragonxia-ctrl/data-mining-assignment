# -*- coding: utf-8 -*-
"""可审计的 Agent：工具注册、规则规划、重试/降级、Semantica 决策记录。

设计边界（很重要）
------------------
- Agent 只调用知识库检索、计算、求解与图查询工具；
- **不调用大模型**，也不允许模型生成数值、页码或引文；
- 最终答案仍由 `services` 的确定性流程产生，并通过 `verify.py` 校验。

因此 Agent 的作用是“编排 + 审计”，不是“自由推理”。
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from .config import ROOT
from .services import AssistantService


class ToolError(ValueError):
    """工具参数或执行错误。"""


@dataclass
class Tool:
    """一个可调用工具的元数据与处理器。

    `parameters` 是简化的 JSON Schema：`{参数名: {type, required, description}}`。
    每次调用都会检查必填参数，捕获异常并返回统一结构。
    """
    name: str
    description: str
    parameters: Dict[str, Dict[str, Any]]
    handler: Callable[..., Any]
    category: str = "general"

    def spec(self) -> Dict[str, Any]:
        """返回工具说明，供 CLI/调试展示。"""
        return {"name": self.name, "description": self.description,
                "parameters": self.parameters, "category": self.category}

    def invoke(self, **kwargs: Any) -> Dict[str, Any]:
        """执行工具：参数检查 -> 调用 -> 异常捕获 -> 统一结果。"""
        # 1) 必填参数检查
        missing = [name for name, spec in self.parameters.items() if spec.get("required") and name not in kwargs]
        if missing:
            return self._result(False, None, f"缺少工具参数：{', '.join(missing)}", None)

        started = time.perf_counter()
        try:
            data = self.handler(**kwargs)
            # 2) 统一结果结构：handler 可能已经返回 {ok,data,error,source}，
            #    也可能只返回业务字典（如 calculate 的结果），两种都兼容。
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
    """工具注册表：按名字注册、查找、执行，并可导出全部 spec。"""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if not tool.name:
            raise ToolError("工具名不能为空")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def execute(self, name: str, **kwargs: Any) -> Dict[str, Any]:
        """按名字执行工具；未知工具返回结构化错误而不是抛异常。"""
        tool = self.get(name)
        if not tool:
            return {"ok": False, "data": None, "error": f"未知工具：{name}", "source": None, "tool": name}
        return tool.invoke(**kwargs)

    def specs(self) -> List[Dict[str, Any]]:
        return [tool.spec() for tool in self._tools.values()]

    def names(self) -> List[str]:
        return list(self._tools.keys())


class Agent:
    """最多 8 步的确定性工具 Agent。

    一次 `run()`：
    1. 解析问题；
    2. 按意图生成工具计划（检索/详情/求解/计算/解释）；
    3. 逐步执行，单步失败重试一次；
    4. 调用 `AssistantService.answer` 生成最终答案；
    5. 把每个工具调用和最终回答写入 Semantica ContextGraph 决策记录。
    """

    def __init__(self, service: Optional[AssistantService] = None, root: Path | None = None,
                 max_steps: int = 8):
        self.root = Path(root or ROOT)
        self.service = service or AssistantService(self.root)
        self.kb = self.service.kb
        self.max_steps = max_steps
        self.registry = ToolRegistry()
        self._register_tools()
        self.last_trace: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------
    def _register_tools(self) -> None:
        """注册 8 个确定性工具（检索/详情/计算/求解/列表/解释/原文/图路径）。"""
        self.registry.register(Tool(
            "search_formula",
            "检索公式：Semantica VectorStore 语义检索 + 领域别名/目标加权 + ContextGraph 图邻居。",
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
            "retrieve_context",
            "检索资料汇编分块（Semantica VectorStore + ContextGraph 图扩展），返回页码、章节与原文。",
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

    # ------------------------------------------------------------------
    # 工具实现：全部直接调用业务层/知识层，不经过 LLM
    # ------------------------------------------------------------------
    def _tool_search_formula(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        rows = self.service.search_formulas(query, top_k=top_k)
        return {"ok": True, "data": rows, "error": None,
                "source": {"document": "摄影光学与曝光计算资料汇编",
                           "pages": sorted({int(r["page"]) for r in rows}),
                           "semantica": "VectorStore + ContextGraph"}}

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

    def _tool_retrieve_context(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        rows = self.service.kb.search(query, top_k=top_k, expand=True)
        return {"ok": bool(rows), "data": rows, "error": None if rows else "没有命中分块",
                "source": {"pages": sorted({int(r["page"]) for r in rows})}}

    def _tool_graph_path(self, source: str, target: str, max_hops: int = 4) -> Dict[str, Any]:
        result = self.service.kb.graph_path(source, target, max_hops=max_hops)
        return {"ok": bool(result.get("ok")), "data": result, "error": result.get("error"),
                "source": {"path": result.get("path", [])}}

    # ------------------------------------------------------------------
    # Agent 运行
    # ------------------------------------------------------------------
    def run(self, question: str, context: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """执行一次完整的“规划 -> 工具调用 -> 回答 -> 审计”流程。"""
        started = time.perf_counter()
        run_id = uuid.uuid4().hex[:12]
        self.last_trace = []
        tool_summaries: List[Dict[str, Any]] = []
        parsed = None
        try:
            # 1) 解析一次，供规划与最终回答复用。
            parsed = self.service.parse_question(question, context=context)
            plan = self._plan(parsed)

            # 2) 逐步执行计划；超过 max_steps 就停止（防止异常问题导致死循环）。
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
                    "decision_id": result.get("decision_id"),
                })

            # 3) 最终答案仍由业务层确定性流程生成（工具调用不直接拼答案）。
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
            "max_steps": self.max_steps, "planner": "rule-based deterministic planner",
        }
        answer["elapsed_ms"] = elapsed_ms

        # 4) 把最终回答写入 Semantica 决策记录，并建立工具决策 -> 最终决策的因果边。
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
        for summary in tool_summaries:
            tool_decision = summary.get("decision_id")
            if tool_decision and decision_id:
                self.kb.add_causal_relationship(tool_decision, decision_id, "INFLUENCED")

        # 5) 记录最终轨迹（内存 trace），供 CLI --trace 与批次日志使用。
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
        """按意图生成工具计划（规则式，不调用 LLM 规划器）。"""
        intent = getattr(parsed, "intent", "refusal")
        question = getattr(parsed, "question", "")
        formula_id = getattr(parsed, "formula_id", None)
        target = getattr(parsed, "target_symbol", "")
        plan: List[tuple] = []

        if intent == "concept":
            # 概念：变量 -> 解释变量 + 检索原文；公式 -> 读取公式；否则检索。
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
            # 公式查询：检索 + 详情。
            plan.append(("检索公式", "search_formula", {"query": question, "top_k": 5}))
            if formula_id:
                plan.append(("读取公式", "formula_detail", {"formula_id": formula_id}))

        elif intent == "calculate":
            # 计算：检索 + （跨公式求解 或 单公式计算）。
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
            # 其他（含拒答）：只做一次轻量检索留痕，不调用计算工具。
            plan.append(("尝试检索", "search_formula", {"query": question, "top_k": 3}))
        return plan[: self.max_steps]

    def _execute_traced(self, run_id: str, step_name: str, tool_name: str,
                        kwargs: Dict[str, Any], question: str) -> Dict[str, Any]:
        """执行一个工具，最多尝试 2 次，并写入 trace 与决策记录。"""
        attempts = 0
        result = None
        while attempts < 2:
            attempts += 1
            result = self.registry.execute(tool_name, **kwargs)
            if result.get("ok"):
                break
            # 参数错误不重试；内部/未知错误重试一次。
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
        result["decision_id"] = decision_id
        return result

    def _record_decision(self, category: str, scenario: str, reasoning: str,
                         outcome: str, confidence: float, entities: List[str],
                         metadata: Optional[Dict[str, Any]] = None) -> str:
        """写 Semantica 决策记录；审计失败不影响回答。"""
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

    # ------------------------------------------------------------------
    # 便捷接口
    # ------------------------------------------------------------------
    def call_tool(self, name: str, **kwargs: Any) -> Dict[str, Any]:
        """直接调用某工具（测试/调试用），不经过规划器。"""
        return self.registry.execute(name, **kwargs)

    def tool_specs(self) -> List[Dict[str, Any]]:
        return self.registry.specs()


def _compact_args(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """压缩工具参数，避免长文本把 trace/决策记录撑爆。"""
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
