# -*- coding: utf-8 -*-
"""通用 Tool / ToolRegistry / DecisionAgent。

每个工具声明参数并统一返回 ``{"ok", "data", "error", "source"}``；
Agent 捕获异常、把轨迹写入 logs/agent_trace.jsonl，并通过
``SemanticaKB.record_decision`` 把每次工具调用记入 Semantica ContextGraph。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from .config import LOGS_DIR, dish_node_id, venue_node_id
from .services import DecisionService
from .semantica_kb import SemanticaKB


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Tool:
    name: str
    description: str
    parameters: Dict[str, Dict[str, Any]]
    handler: Callable[..., Dict[str, Any]]

    def required_parameters(self) -> List[str]:
        return [key for key, spec in self.parameters.items() if spec.get("required")]

    def schema(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class ToolRegistry:
    """工具注册表：名称唯一、可列出 schema、可按名调用。"""

    def __init__(self):
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if not isinstance(tool, Tool):
            raise TypeError("只能注册 Tool 实例")
        if not tool.name or tool.name in self._tools:
            raise ValueError(f"工具名称重复或为空：{tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"未知工具：{name}")
        return self._tools[name]

    def names(self) -> List[str]:
        return sorted(self._tools)

    def schemas(self) -> List[Dict[str, Any]]:
        return [self._tools[name].schema() for name in self.names()]

    def __len__(self) -> int:
        return len(self._tools)


class DecisionAgent:
    """带异常捕获、最多 6 步、轨迹和 Semantica 决策审计的 Agent。"""

    def __init__(
        self,
        service: DecisionService,
        kb: Optional[SemanticaKB] = None,
        trace_path: Optional[Path] = None,
        max_steps: int = 6,
    ):
        self.service = service
        self.kb = kb or service.kb
        self.max_steps = int(max_steps)
        if not 1 <= self.max_steps <= 6:
            raise ValueError("Agent 最多允许 6 步")
        self.trace_path = Path(trace_path) if trace_path else service.root / "logs" / "agent_trace.jsonl"
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry = ToolRegistry()
        self._register_tools()

    # ------------------------------------------------------------------
    # 工具实现
    # ------------------------------------------------------------------
    def _register_tools(self) -> None:
        self.registry.register(Tool(
            name="recommend",
            description="按过敏原、忌口、预算、辣度与黑名单硬过滤后，给出 2-3 个带可解释理由的推荐。",
            parameters={
                "query": {"type": "string", "required": False,
                          "description": "中文需求，如“想吃清淡的，15 块以内，不要香菜”。"},
                "count": {"type": "integer", "required": False, "description": "推荐数量，2 或 3。"},
                "budget": {"type": "number", "required": False, "description": "显式预算覆盖（元）。"},
                "spicy_tolerance": {"type": "integer", "required": False, "description": "辣度耐受 0-3。"},
                "allergens": {"type": "array", "required": False, "description": "额外过敏原，只增不减。"},
                "avoid_ingredients": {"type": "array", "required": False, "description": "额外忌口配料，只增不减。"},
                "goals": {"type": "array", "required": False, "description": "目标标签。"},
            },
            handler=self._tool_recommend,
        ))
        self.registry.register(Tool(
            name="explain_dish",
            description="解释一道菜的配料、过敏原、图校验结果和是否满足当前硬约束。",
            parameters={
                "dish_id": {"type": "string", "required": True, "description": "菜品编号，如 D01。"},
            },
            handler=self._tool_explain_dish,
        ))
        self.registry.register(Tool(
            name="rate_dish",
            description="给菜品打 1-5 星；窗口最近 5 次评分中 ≥2 次 ≤2 星会拉黑该窗口。",
            parameters={
                "dish_id": {"type": "string", "required": True, "description": "菜品编号。"},
                "stars": {"type": "integer", "required": True, "description": "1-5 星整数。"},
                "comment": {"type": "string", "required": False, "description": "可选评价。"},
            },
            handler=self._tool_rate_dish,
        ))
        self.registry.register(Tool(
            name="rate_venue",
            description="直接给窗口/店铺打 1-5 星，并评估最近 5 次窗口评分窗口的拉黑条件。",
            parameters={
                "venue_id": {"type": "string", "required": True, "description": "窗口/店铺编号。"},
                "stars": {"type": "integer", "required": True, "description": "1-5 星整数。"},
                "comment": {"type": "string", "required": False, "description": "可选评价。"},
            },
            handler=self._tool_rate_venue,
        ))
        self.registry.register(Tool(
            name="update_preferences",
            description="显式更新偏好；过敏原和忌口只增不减，反馈学习绝不自动调用本工具。",
            parameters={
                "changes": {"type": "object", "required": True,
                            "description": "可更新 budget、spicy_tolerance、goals、allergens 等。"},
            },
            handler=self._tool_update_preferences,
        ))
        self.registry.register(Tool(
            name="search_menu",
            description="按关键词、窗口、标签、最高价检索菜单；配料与过敏原来自 Semantica 图。",
            parameters={
                "query": {"type": "string", "required": False, "description": "关键词。"},
                "venue_id": {"type": "string", "required": False, "description": "窗口/店铺编号。"},
                "tag": {"type": "string", "required": False, "description": "标签，如 清淡。"},
                "max_price": {"type": "number", "required": False, "description": "最高价格。"},
                "limit": {"type": "integer", "required": False, "description": "返回条数，1-50。"},
            },
            handler=self._tool_search_menu,
        ))
        self.registry.register(Tool(
            name="make_order_slip",
            description="把推荐或指定菜品整理为点单清单，包含总价、窗口和过敏/忌口备注。",
            parameters={
                "dish_ids": {"type": "array", "required": False, "description": "菜品编号列表；省略则用最近一次推荐。"},
                "note": {"type": "string", "required": False, "description": "额外备注。"},
            },
            handler=self._tool_make_order_slip,
        ))
        self.registry.register(Tool(
            name="show_history",
            description="显示最近的推荐历史、评分、黑名单和审计记录。",
            parameters={
                "limit": {"type": "integer", "required": False, "description": "条数，1-100。"},
            },
            handler=self._tool_show_history,
        ))

    @staticmethod
    def _shape(ok: bool, data: Any, error: Optional[str], source: str) -> Dict[str, Any]:
        return {"ok": bool(ok), "data": data, "error": error, "source": source}

    def _tool_recommend(self, query: str = "", count: int = 3,
                        budget: Optional[float] = None,
                        spicy_tolerance: Optional[int] = None,
                        allergens: Optional[List[str]] = None,
                        avoid_ingredients: Optional[List[str]] = None,
                        goals: Optional[List[str]] = None) -> Dict[str, Any]:
        overrides: Dict[str, Any] = {}
        if budget is not None:
            overrides["budget"] = budget
        if spicy_tolerance is not None:
            overrides["spicy_tolerance"] = spicy_tolerance
        if allergens is not None:
            overrides["allergens"] = allergens
        if avoid_ingredients is not None:
            overrides["avoid_ingredients"] = avoid_ingredients
        if goals is not None:
            overrides["goals"] = goals
        data = self.service.recommend(query=query, count=count, overrides=overrides or None)
        return self._shape(True, data, None, data["source"])

    def _tool_explain_dish(self, dish_id: str) -> Dict[str, Any]:
        data = self.service.explain_dish(dish_id)
        return self._shape(True, data, None, data["source"])

    def _tool_rate_dish(self, dish_id: str, stars: int, comment: str = "") -> Dict[str, Any]:
        data = self.service.rate_dish(dish_id, stars, comment)
        return self._shape(True, data, None, data["source"])

    def _tool_rate_venue(self, venue_id: str, stars: int, comment: str = "") -> Dict[str, Any]:
        data = self.service.rate_venue(venue_id, stars, comment)
        return self._shape(True, data, None, data["source"])

    def _tool_update_preferences(self, changes: Dict[str, Any]) -> Dict[str, Any]:
        data = self.service.update_preferences(changes)
        return self._shape(True, data, None, "SQLite preferences + audit log")

    def _tool_search_menu(self, query: str = "", venue_id: Optional[str] = None,
                          tag: Optional[str] = None, max_price: Optional[float] = None,
                          limit: int = 10) -> Dict[str, Any]:
        data = self.service.search_menu(
            query=query, venue_id=venue_id, tag=tag, max_price=max_price, limit=limit,
        )
        return self._shape(True, data, None, data["source"])

    def _tool_make_order_slip(self, dish_ids: Optional[List[str]] = None,
                              note: str = "") -> Dict[str, Any]:
        data = self.service.make_order_slip(dish_ids=dish_ids, note=note)
        return self._shape(True, data, None, data["source"])

    def _tool_show_history(self, limit: int = 20) -> Dict[str, Any]:
        data = self.service.history(limit=limit)
        return self._shape(True, data, None, "SQLite history + ratings + audit")

    # ------------------------------------------------------------------
    # 执行、轨迹与决策审计
    # ------------------------------------------------------------------
    @staticmethod
    def _summarize(data: Any) -> Any:
        if not isinstance(data, dict):
            return str(data)[:300]
        summary: Dict[str, Any] = {}
        if "recommendations" in data:
            summary["recommendations"] = [
                {"dish_id": r.get("dish_id"), "name": r.get("name"), "score": r.get("score")}
                for r in data.get("recommendations") or []
            ]
            summary["no_result"] = data.get("no_result")
        if "feedback" in data:
            summary["feedback"] = data.get("feedback")
        if "order_id" in data:
            summary["order_id"] = data["order_id"]
            summary["total"] = data.get("total")
        if "items" in data and isinstance(data.get("items"), list):
            summary["items"] = [i.get("dish_id") for i in data["items"][:10]]
        if "name" in data and "dish_id" in data:
            summary["dish"] = {"dish_id": data.get("dish_id"), "name": data.get("name")}
        if "blacklist" in data:
            summary["blacklist"] = data["blacklist"]
        if "recommendation_history" in data:
            summary["history_count"] = len(data["recommendation_history"])
        return summary or {key: type(value).__name__ for key, value in data.items()}

    def _extract_entities(self, tool_name: str, kwargs: Dict[str, Any],
                          result: Dict[str, Any]) -> List[str]:
        entities: List[str] = []
        data = result.get("data") if isinstance(result.get("data"), dict) else {}
        for rec in data.get("recommendations") or []:
            if rec.get("dish_id"):
                entities.append(dish_node_id(str(rec["dish_id"])))
            if rec.get("venue_id"):
                entities.append(venue_node_id(str(rec["venue_id"])))
        if data.get("dish_id"):
            entities.append(dish_node_id(str(data["dish_id"])))
        if data.get("venue_id"):
            entities.append(venue_node_id(str(data["venue_id"])))
        for item in data.get("items") or []:
            if isinstance(item, dict) and item.get("dish_id"):
                entities.append(dish_node_id(str(item["dish_id"])))
        if kwargs.get("dish_id"):
            entities.append(dish_node_id(str(kwargs["dish_id"])))
        if kwargs.get("venue_id"):
            entities.append(venue_node_id(str(kwargs["venue_id"])))
        if tool_name == "make_order_slip" and kwargs.get("dish_ids"):
            entities.extend(dish_node_id(str(x)) for x in kwargs["dish_ids"])
        return list(dict.fromkeys(entities))[:30]

    def _audit_decision(self, tool_name: str, kwargs: Dict[str, Any],
                        result: Dict[str, Any]) -> str:
        ok = bool(result.get("ok"))
        entities = self._extract_entities(tool_name, kwargs, result)
        args_preview = json.dumps(kwargs, ensure_ascii=False, default=str)[:600]
        if ok:
            outcome = f"ok; tool={tool_name}; result={json.dumps(self._summarize(result.get('data')), ensure_ascii=False, default=str)[:600]}"
            reasoning = f"执行工具 {tool_name}。参数摘要：{args_preview}。工具返回 ok=True。"
            confidence = 0.92
        else:
            outcome = f"error; tool={tool_name}; error={str(result.get('error'))[:500]}"
            reasoning = f"工具 {tool_name} 执行失败，Agent 已捕获异常并返回结构化错误。参数：{args_preview}。"
            confidence = 0.25
        try:
            return self.kb.record_decision(
                category="agent_tool_call",
                scenario=f"tool:{tool_name}",
                reasoning=reasoning,
                outcome=outcome,
                confidence=confidence,
                entities=entities,
            )
        except Exception:
            return ""

    def _write_trace(self, record: Dict[str, Any]) -> None:
        try:
            with self.trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass

    def call_tool(self, tool_name: str, **kwargs: Any) -> Dict[str, Any]:
        started = time.perf_counter()
        normalized: Dict[str, Any]
        try:
            tool = self.registry.get(tool_name)
            unknown = set(kwargs) - set(tool.parameters)
            if unknown:
                raise TypeError(f"工具 {tool_name} 不接受参数：{sorted(unknown)}")
            missing = [name for name in tool.required_parameters() if name not in kwargs]
            if missing:
                raise ValueError(f"工具 {tool_name} 缺少必填参数：{missing}")
            result = tool.handler(**kwargs)
            if not isinstance(result, dict) or set(result) != {"ok", "data", "error", "source"}:
                raise RuntimeError(f"工具 {tool_name} 返回值未遵循 {{ok,data,error,source}} 协议")
            normalized = result
        except Exception as exc:
            normalized = self._shape(False, None, f"{exc.__class__.__name__}: {exc}", "agent")
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        decision_id = self._audit_decision(tool_name, kwargs, normalized)
        trace = {
            "timestamp": _now(),
            "tool": tool_name,
            "arguments": kwargs,
            "ok": normalized["ok"],
            "error": normalized["error"],
            "source": normalized["source"],
            "latency_ms": latency_ms,
            "result_summary": self._summarize(normalized.get("data")),
            "decision_id": decision_id,
        }
        self._write_trace(trace)
        normalized["source"] = normalized["source"] or "agent"
        return normalized

    def run_plan(self, plan: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """按顺序执行计划，最多 6 步；任一步失败则停止但保留完整轨迹。"""
        if not isinstance(plan, (list, tuple)):
            return self._shape(False, None, "plan 必须是列表", "agent")
        if len(plan) > self.max_steps:
            return self._shape(
                False, None,
                f"计划包含 {len(plan)} 步，超过 Agent 最多 {self.max_steps} 步的限制", "agent",
            )
        results = []
        for index, step in enumerate(plan, 1):
            if not isinstance(step, dict):
                results.append({"step": index, "ok": False, "error": "计划步骤必须是字典"})
                break
            tool_name = step.get("tool") or step.get("name")
            params = step.get("params") or {}
            if not tool_name:
                results.append({"step": index, "ok": False, "error": "计划步骤缺少 tool"})
                break
            result = self.call_tool(str(tool_name), **params)
            results.append({
                "step": index,
                "tool": tool_name,
                "ok": result["ok"],
                "data": result["data"],
                "error": result["error"],
                "source": result["source"],
            })
            if not result["ok"]:
                break
        return self._shape(
            all(item.get("ok") for item in results) and len(results) > 0,
            {"steps": results, "executed_steps": len(results)},
            None if results and all(item.get("ok") for item in results) else "计划中有步骤失败",
            "DecisionAgent",
        )

    def trace_records(self, limit: int = 50) -> List[Dict[str, Any]]:
        if not self.trace_path.exists():
            return []
        rows = []
        for line in self.trace_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows[-limit:]

    def tool_schemas(self) -> List[Dict[str, Any]]:
        return self.registry.schemas()
