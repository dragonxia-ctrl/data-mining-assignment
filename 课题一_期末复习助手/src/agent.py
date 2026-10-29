# -*- coding: utf-8 -*-
"""轻量智能体：Tool / ToolRegistry / Agent。

Agent 只做确定性的意图路由与工具编排，不伪造事实。最多 6 步；
每一步写入 logs/agent_trace.jsonl；每次 run 都调用
``SemanticaKB.record_decision`` 将决策写入 ContextGraph。
"""
from __future__ import annotations

import inspect
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .config import LOGS_DIR, MAX_AGENT_STEPS
from .services import NO_RESULT_TEXT, ReviewService


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _preview(value: Any, limit: int = 180) -> str:
    if isinstance(value, str):
        text = value
    elif isinstance(value, dict):
        text = str(value.get("answer") or value.get("error") or "")
        if not text:
            text = json.dumps(value, ensure_ascii=False)[:limit]
    elif isinstance(value, (list, tuple)):
        text = f"list[{len(value)}]"
        if value and isinstance(value[0], dict):
            first = value[0]
            text += " " + str(first.get("question") or first.get("concept") or "")
    else:
        text = str(value)
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[:limit - 1] + "…"


@dataclass
class Tool:
    name: str
    description: str
    parameters: Dict[str, str]
    handler: Callable[..., Any]

    def schema(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if not tool.name or not callable(tool.handler):
            raise ValueError("tool 必须有 name 和可调用 handler")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"未知工具：{name}")
        return self._tools[name]

    def names(self) -> List[str]:
        return list(self._tools)

    def schemas(self) -> List[Dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def execute(self, name: str, **kwargs: Any) -> Dict[str, Any]:
        start = time.perf_counter()
        try:
            tool = self.get(name)
            sig = inspect.signature(tool.handler)
            accepts_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if not accepts_kwargs:
                allowed = set(sig.parameters)
                unknown = set(kwargs) - allowed
                if unknown:
                    raise TypeError(f"工具 {name} 不接受参数：{', '.join(sorted(unknown))}")
            data = tool.handler(**kwargs)
            source = ""
            if isinstance(data, dict):
                source = str(data.get("source") or "")
            return {
                "ok": True, "tool": name, "data": data, "error": "",
                "source": source,
                "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
            }
        except Exception as exc:  # 工具异常不终止 Agent，记录后继续
            return {
                "ok": False, "tool": name, "data": None,
                "error": f"{type(exc).__name__}: {exc}", "source": "",
                "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
            }


class Agent:
    def __init__(self, service: ReviewService,
                 trace_path: Optional[Path] = None,
                 max_steps: int = MAX_AGENT_STEPS):
        self.service = service
        self.trace_path = Path(trace_path) if trace_path else LOGS_DIR / "agent_trace.jsonl"
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_steps = max(1, int(max_steps))
        self.registry = ToolRegistry()
        self._register_tools()

    # ------------------------------------------------------------------
    # 工具注册
    # ------------------------------------------------------------------
    def _register_tools(self) -> None:
        s = self.service
        self.registry.register(Tool(
            "ingest", "清空并重建 Semantica 知识图谱（FileIngestor/TextSplitter/GraphBuilder）",
            {"rebuild": "bool，默认 True"}, s.build_knowledge,
        ))
        self.registry.register(Tool(
            "search", "BM25 + Semantica ContextGraph 一跳扩展检索原文",
            {"query": "str", "top_k": "int，默认 5"}, s.search,
        ))
        self.registry.register(Tool(
            "get_outline", "按讲次生成复习提纲（结合重点排序）",
            {}, s.review_outline,
        ))
        self.registry.register(Tool(
            "generate_quiz", "依据知识图谱自动生成填空/选择/简答题",
            {"n": "int，默认 10", "seed": "int，默认 42", "types": "list[str]，可选"},
            s.generate_quiz,
        ))
        self.registry.register(Tool(
            "submit_answer", "对单题判分并写入 SQLite 错题本",
            {"question": "dict，完整题目", "user_answer": "str"}, s.submit_answer,
        ))
        self.registry.register(Tool(
            "get_wrongbook", "读取错题本（错误次数与最近一次错误）",
            {}, s.wrongbook,
        ))
        self.registry.register(Tool(
            "locate_concept", "定位概念所在讲次/小节/原文，并返回 Semantica 溯源；问答型输入走同一入口",
            {"query": "str，概念或自然语言问题"}, self._locate_or_answer,
        ))
        self.registry.register(Tool(
            "explain_importance", "解释知识点重点分（提及/中心性/往年题）",
            {"concept": "str，可选；为空时返回总榜前五"}, self._explain_importance,
        ))

    def _locate_or_answer(self, query: str) -> Dict[str, Any]:
        """同一入口兼顾“XX在哪”与先修/关系型问答，所有路径均带出处。"""
        qa_markers = ("先修", "之前", "依赖", "关系", "区别", "是什么", "为什么", "怎么")
        if any(marker in (query or "") for marker in qa_markers):
            return self.service.answer_question(query)
        return self.service.locate_concept(query)

    def _explain_importance(self, concept: str = "") -> Dict[str, Any]:
        if (concept or "").strip():
            return self.service.explain_importance(concept)
        data = self.service.importance()
        top = data["items"][:5]
        lines = [
            f"{row['rank']}. {row['concept']}：{row['score']:.4f}"
            for row in top
        ]
        return {
            "found": True,
            "answer": "当前综合重点分前五名：\n" + "\n".join(lines),
            "items": top, "weights": data["weights"],
            "formula": data["formula"], "source": data["source"],
        }

    def available_tools(self) -> List[Dict[str, Any]]:
        return self.registry.schemas()

    # ------------------------------------------------------------------
    # 规划
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_number(text: str, default: int = 10) -> int:
        match = re.search(r"(\d+)\s*(?:道|题|个)", text)
        if not match:
            match = re.search(r"(\d+)", text)
        if not match:
            return default
        value = int(match.group(1))
        return max(1, min(value, 30))

    def _extract_seed(self, text: str) -> int:
        match = re.search(r"(?:seed|随机种子)\s*[=:：]?\s*(\d+)", text, re.IGNORECASE)
        return int(match.group(1)) if match else 42

    def plan(self, task: str, tool: Optional[str] = None,
             kwargs: Optional[Dict[str, Any]] = None) -> List[Tuple[str, Dict[str, Any]]]:
        task = (task or "").strip()
        if tool:
            return [(tool, dict(kwargs or {}))]
        lower = task.lower()
        if any(k in lower for k in ("构建知识图谱", "重建图谱", "重新建图", "ingest", "build")):
            return [("ingest", {"rebuild": True})]
        if any(k in task for k in ("提纲", "复习路线", "outline", "章节安排")):
            return [("get_outline", {})]
        if any(k in lower for k in ("出题", "出几道", "练习", "测验", "quiz", "题来")) or re.search(r"(出|生成|来|做)\s*\d*\s*道?\s*题", task):
            return [("generate_quiz", {
                "n": self._extract_number(task, 10),
                "seed": self._extract_seed(task),
            })]
        if any(k in task for k in ("错题", "wrongbook", "做错的")):
            return [("get_wrongbook", {})]
        if any(k in task for k in ("重点", "最重要", "重要性", "为什么重要", "排名", "排行", "排序依据", "importance", "考点排行")):
            concepts = self.service._mentions_in_text(task)
            return [("explain_importance", {"concept": concepts[0] if concepts else ""})]
        if any(k in task for k in ("在哪", "哪一讲", "哪一节", "原文", "出处", "定位", "locate", "第几讲")):
            return [("locate_concept", {"query": task})]
        if any(k in lower for k in ("检索", "search", "查找资料", "查一下", "搜一下", "搜索资料")):
            return [("search", {"query": task, "top_k": 5})]
        concepts = self.service._mentions_in_text(task)
        if concepts:
            return [("locate_concept", {"query": task})]
        if task:
            return [("search", {"query": task, "top_k": 5})]
        return [("get_outline", {})]

    # ------------------------------------------------------------------
    # trace / 决策
    # ------------------------------------------------------------------
    def _append_trace(self, record: Dict[str, Any]) -> None:
        try:
            with self.trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _trace_tool(self, run_id: str, step: int, task: str,
                    name: str, args: Dict[str, Any],
                    result: Dict[str, Any]) -> None:
        self._append_trace({
            "time": _now(), "run_id": run_id, "step": step, "task": task,
            "tool": name,
            "args": {k: (v if isinstance(v, (str, int, float, bool, list)) else type(v).__name__)
                     for k, v in args.items()},
            "ok": bool(result.get("ok")),
            "elapsed_ms": result.get("elapsed_ms"),
            "source": result.get("source", ""),
            "error": result.get("error", ""),
            "result_preview": _preview(result.get("data")),
        })

    def _record_decision(self, task: str, steps: List[Dict[str, Any]],
                         final: Dict[str, Any], ok: bool) -> str:
        try:
            reasoning = "；".join(
                f"step{s['step']} {s['tool']} -> {'ok' if s['ok'] else s['error']}"
                for s in steps
            ) or "no tool executed"
            outcome = _preview(final, 300) if final else "无结果"
            entities = self.service._mentions_in_text(task)[:8]
            return self.service.kb.record_decision(
                category="agent_run",
                scenario=task[:500],
                reasoning=reasoning[:1500],
                outcome=outcome,
                confidence=0.85 if ok else 0.25,
                entities=entities,
            )
        except Exception:
            return ""

    # ------------------------------------------------------------------
    # 运行
    # ------------------------------------------------------------------
    def run(self, task: str, tool: Optional[str] = None,
            **kwargs: Any) -> Dict[str, Any]:
        run_id = f"run-{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
        started = time.perf_counter()
        planned = self.plan(task, tool, kwargs)
        truncated = len(planned) > self.max_steps
        planned = planned[:self.max_steps]
        steps: List[Dict[str, Any]] = []
        final: Any = None
        final_result: Optional[Dict[str, Any]] = None
        for index, (name, args) in enumerate(planned, 1):
            result = self.registry.execute(name, **args)
            self._trace_tool(run_id, index, task, name, args, result)
            data = result.get("data")
            steps.append({
                "step": index, "tool": name, "ok": bool(result.get("ok")),
                "error": result.get("error", ""),
                "source": result.get("source", ""),
                "elapsed_ms": result.get("elapsed_ms"),
                "answer": _preview(data),
            })
            final_result = result
            final = data
            if not result.get("ok"):
                break
        ok = bool(final_result and final_result.get("ok"))
        decision_id = self._record_decision(task, steps, final if ok else {
            "error": final_result.get("error") if final_result else "未规划工具"
        }, ok)
        output = {
            "ok": ok,
            "task": task,
            "steps": steps,
            "result": final,
            "error": "" if ok else (final_result.get("error") if final_result else "未规划工具"),
            "source": final_result.get("source", "") if final_result else "",
            "decision_id": decision_id,
            "run_id": run_id,
            "truncated": truncated,
            "max_steps": self.max_steps,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
            "trace_path": str(self.trace_path),
        }
        self._append_trace({
            "time": _now(), "run_id": run_id, "task": task,
            "event": "final", "ok": ok, "decision_id": decision_id,
            "steps": len(steps), "elapsed_ms": output["elapsed_ms"],
        })
        return output

    def run_tool(self, name: str, **kwargs: Any) -> Dict[str, Any]:
        """显式执行单个工具（仍写 trace 与决策）。"""
        return self.run(f"显式工具调用：{name}", tool=name, **kwargs)
