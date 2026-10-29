# -*- coding: utf-8 -*-
"""轻量工具型 Agent：Tool / ToolRegistry / Agent。

Agent 不依赖外部大模型，用可解释的规则把自然语言请求路由到工具；
每次调用都会记录 trace，并通过 Semantica ContextGraph.record_decision 写入审计决策。
"""
from __future__ import annotations

import json
import re
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from .config import LOG_DIR
from .pipeline import Pipeline


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., Any]
    parameters: Dict[str, str] = field(default_factory=dict)

    def to_spec(self) -> Dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def specs(self) -> List[Dict[str, Any]]:
        return [t.to_spec() for t in self._tools.values()]

    def invoke(self, name: str, **kwargs: Any) -> Any:
        tool = self.get(name)
        if not tool:
            raise KeyError(f"未知工具：{name}")
        return tool.func(**kwargs)


class Agent:
    MAX_STEPS = 6

    def __init__(self, pipeline: Pipeline, trace_path: Optional[Path] = None):
        self.pipeline = pipeline
        self.registry = ToolRegistry()
        self.trace_path = Path(trace_path) if trace_path else LOG_DIR / "agent_trace.jsonl"
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.last_result: Dict[str, Any] = {}
        self._register_tools()

    # ------------------------------------------------------------------
    def _register_tools(self) -> None:
        svc = self.pipeline.service
        self.registry.register(Tool(
            "ingest_chat", "导入新的群聊文本文件并增量重建知识库",
            lambda path: self.pipeline.ingest_incremental([Path(path)]),
            {"path": "群聊 txt 文件路径"},
        ))
        self.registry.register(Tool(
            "list_items", "按类别、状态、价格、时间筛选条目（默认仅在售/在招/报名中）",
            lambda **kw: svc.list_items(**kw),
            {"category": "类别", "status": "状态", "min_price": "最低价",
             "max_price": "最高价", "since": "起始时间", "until": "结束时间",
             "include_sold": "是否包含已下架", "limit": "数量上限"},
        ))
        self.registry.register(Tool(
            "search_items", "用自然语言或别名模糊搜索条目，默认只返回仍在售的",
            lambda **kw: svc.search_items(**kw),
            {"query": "搜索词", "category": "类别", "max_price": "最高价",
             "include_sold": "是否包含已出", "limit": "数量上限"},
        ))
        self.registry.register(Tool(
            "item_detail", "查看单个条目的详情、图邻居和 Semantica 溯源链",
            lambda key: svc.item_detail(key),
            {"key": "条目 ID 或标题"},
        ))
        self.registry.register(Tool(
            "draft_message", "生成询价 / 问详情 / 活动报名消息草稿",
            lambda key, kind="inquiry": svc.draft_message(key, kind),
            {"key": "条目 ID 或标题", "kind": "inquiry / detail / signup"},
        ))
        self.registry.register(Tool(
            "stats", "群聊信息总览：条目数、成交率、价格分布、图规模",
            lambda: svc.stats(),
        ))

    # ------------------------------------------------------------------
    def run(self, tool_name: str, **kwargs: Any) -> Dict[str, Any]:
        started = time.time()
        call: Dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "tool": tool_name,
            "arguments": kwargs,
        }
        try:
            result = self.registry.invoke(tool_name, **kwargs)
            elapsed = round((time.time() - started) * 1000, 2)
            call.update({
                "ok": True, "elapsed_ms": elapsed,
                "result_summary": self._summarize(result),
            })
            self.last_result = result if isinstance(result, dict) else {"items": result}
            entity_ids = self._entity_ids(result)
            decision_id = self.pipeline.kb.record_decision(
                category="agent_tool",
                scenario=f"{tool_name}",
                reasoning=f"arguments={json.dumps(kwargs, ensure_ascii=False, default=str)}",
                outcome=f"ok; {self._summarize(result)}",
                confidence=0.9,
                entities=entity_ids,
            )
            call["decision_id"] = decision_id
            return {
                "ok": True, "data": result, "result": result,
                "error": None, "source": "Semantica 0.7.0 (ContextGraph / ProvenanceManager)",
                "tool": tool_name, "arguments": kwargs,
                "elapsed_ms": elapsed, "decision_id": decision_id, "trace": call,
            }
        except Exception as exc:  # 所有工具异常都被捕获并写入 trace
            elapsed = round((time.time() - started) * 1000, 2)
            err = f"{type(exc).__name__}: {exc}"
            decision_id = self.pipeline.kb.record_decision(
                category="agent_tool_error", scenario=tool_name,
                reasoning=f"arguments={json.dumps(kwargs, ensure_ascii=False, default=str)}",
                outcome=err, confidence=0.1, entities=[],
            )
            call.update({
                "ok": False, "elapsed_ms": elapsed, "error": err,
                "traceback": traceback.format_exc(limit=2), "decision_id": decision_id,
            })
            return {
                "ok": False, "data": None, "result": None, "error": err,
                "source": "Semantica 0.7.0 (ContextGraph / ProvenanceManager)",
                "tool": tool_name, "arguments": kwargs,
                "elapsed_ms": elapsed, "decision_id": decision_id, "trace": call,
            }
        finally:
            with self.trace_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(call, ensure_ascii=False, default=str) + "\n")

    def run_plan(self, steps: Sequence[tuple]) -> Dict[str, Any]:
        """执行最多 6 步工具计划；任一步失败即停止并保留已执行轨迹。"""
        if len(steps) > self.MAX_STEPS:
            return {
                "ok": False, "data": None, "error": f"计划步数超过上限 {self.MAX_STEPS}",
                "source": "Semantica 0.7.0", "steps": [],
            }
        results = []
        for name, kwargs in steps:
            res = self.run(name, **(kwargs or {}))
            results.append(res)
            if not res.get("ok"):
                break
        last = results[-1] if results else {}
        return {
            "ok": bool(results) and all(r.get("ok") for r in results),
            "data": last.get("data") if results else None,
            "error": last.get("error") if results else "空计划",
            "source": "Semantica 0.7.0 (ContextGraph / ProvenanceManager)",
            "steps": results,
        }

    @staticmethod
    def _summarize(result: Any) -> str:
        if isinstance(result, list):
            return f"{len(result)} 条记录"
        if isinstance(result, dict):
            for key in ("text", "items_total", "message", "title", "item_title"):
                if key in result:
                    return f"{key}={result[key]}"
            if "items" in result:
                return f"{len(result['items'])} 条记录"
            return f"dict keys={list(result)[:8]}"
        return str(result)[:120]

    @staticmethod
    def _entity_ids(result: Any) -> List[str]:
        ids: List[str] = []
        if isinstance(result, dict):
            if result.get("item_id"):
                ids.append(str(result["item_id"]))
            for it in result.get("items", [])[:8]:
                if it.get("item_id"):
                    ids.append(str(it["item_id"]))
        elif isinstance(result, list):
            for it in result[:8]:
                if isinstance(it, dict) and it.get("item_id"):
                    ids.append(str(it["item_id"]))
        return list(dict.fromkeys(ids))

    # ------------------------------------------------------------------
    def handle(self, text: str) -> Dict[str, Any]:
        """把一句自然语言请求路由到工具，返回统一结构。"""
        text = (text or "").strip()
        if not text:
            return self.run("stats")
        if re.search(r"统计|总览|概览|多少条|成交率|价格分布|数据情况", text):
            return self.run("stats")
        if re.search(r"询价|问价|怎么问|话术|草稿|帮我问|砍价", text):
            key = self._guess_item_key(text)
            kind = "signup" if "报名" in text else ("detail" if "详情" in text else "inquiry")
            return self.run("draft_message", key=key, kind=kind)
        if re.search(r"详情|介绍|成色|在哪|溯源|来源", text):
            return self.run("item_detail", key=self._guess_item_key(text))
        if re.search(r"在售|列表|有哪些|列出|还有哪些|空闲", text):
            category = next((c for c in ("二手书", "二手物品", "招聘", "活动", "拼单") if c in text), None)
            return self.run("list_items", category=category)
        # 其余都当搜索，保留原句让别名规范化和图扩展处理
        return self.run("search_items", query=text)

    def _guess_item_key(self, text: str) -> str:
        quoted = re.search(r"[「“\"《]([^」”\"》]{1,30})[」”\"》]", text)
        if quoted:
            return quoted.group(1)
        if self.last_result:
            if self.last_result.get("item_id"):
                return str(self.last_result["item_id"])
            items = self.last_result.get("items") if isinstance(self.last_result, dict) else None
            if items:
                return str(items[0].get("item_id", ""))
        return text
