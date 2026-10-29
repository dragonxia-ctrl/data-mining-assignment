# -*- coding: utf-8 -*-
"""轻量工具调用 Agent（不依赖外部 LLM，可离线复现）。

流程：意图识别 -> 选择工具 -> 执行（最多 6 步）-> 生成中文答复 -> 记录轨迹
-> 调用 Semantica ContextGraph.record_decision 写入决策审计。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from .config import AGENT_TRACE_PATH, PAGES_V2_DIR, SOURCES_V2_PATH
from .services import CampusService, Profile, query_terms


@dataclass
class Tool:
    name: str
    description: str
    parameters: Dict[str, Any]
    handler: Callable[..., Any]

    def schema(self) -> Dict[str, Any]:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": self.parameters,
        }}

    def run(self, **kwargs: Any) -> Any:
        required = self.parameters.get("required") or []
        missing = [k for k in required if k not in kwargs]
        if missing:
            raise ValueError(f"工具 {self.name} 缺少参数：{', '.join(missing)}")
        return self.handler(**kwargs)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"工具重复注册：{tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"未知工具：{name}")
        return self._tools[name]

    def names(self) -> List[str]:
        return sorted(self._tools)

    def schemas(self) -> List[Dict[str, Any]]:
        return [self._tools[n].schema() for n in self.names()]

    def call(self, name: str, **kwargs: Any) -> Any:
        return self.get(name).run(**kwargs)


def _clean_search_query(query: str) -> str:
    q = (query or "").strip()
    patterns = [
        r"请帮我查一下", r"我想了解", r"想问一下", r"麻烦", r"帮我", r"请问", r"请",
        r"查一下", r"查一查", r"搜索", r"查找", r"看看",
        r"有没有", r"有什么", r"有哪些", r"最近", r"适合我的", r"适合我",
        r"相关通知", r"相关", r"通知", r"需要什么材料", r"要带什么材料",
        r"需要准备", r"参加", r"准备", r"报名材料", r"材料", r"详情",
        r"原文", r"链接", r"地点", r"联系人",
        r"请给出通知编号和原文依据", r"通知编号", r"原文依据", r"给出", r"编号", r"依据",
        r"什么时候截止", r"什么时候举行", r"什么时候", r"是什么时候", r"是什么",
        r"在哪里", r"怎么", r"如何", r"截止时间", r"截止", r"的",
    ]
    for p in patterns:
        q = re.sub(p, " ", q)
    q = re.sub(r"\s+", " ", q).strip(" ，。？?！!")
    return q or query.strip()


class Agent:
    def __init__(self, service: CampusService, kb, trace_path: str | Path = AGENT_TRACE_PATH,
                 max_steps: int = 6, now: Optional[datetime] = None):
        self.service = service
        self.kb = kb
        self.profile = service.profile
        self.now = now or service.now
        self.max_steps = max_steps
        self.trace_path = Path(trace_path)
        self.registry = ToolRegistry()
        self._register_tools()

    # ------------------------------------------------------------------
    def _register_tools(self) -> None:
        self.registry.register(Tool(
            "sync_sources", "同步最新一批通知（v2），执行哈希比对并返回字段级变化。",
            {"type": "object", "properties": {}, "required": []},
            lambda: self.service.sync(PAGES_V2_DIR, SOURCES_V2_PATH),
        ))
        self.registry.register(Tool(
            "check_changes", "检查通知变化，仅返回与画像相关的提醒。",
            {"type": "object", "properties": {}, "required": []},
            lambda: self.service.check_changes(PAGES_V2_DIR, SOURCES_V2_PATH),
        ))
        self.registry.register(Tool(
            "list_relevant", "按画像硬过滤并按相关性排序，返回相关通知。",
            {"type": "object", "properties": {"limit": {"type": "integer", "minimum": 1,
                                                        "maximum": 20}},
             "required": []},
            lambda limit=8: self.service.list_relevant(limit=int(limit)),
        ))
        self.registry.register(Tool(
            "notice_detail", "查询单条通知详情，包含字段、材料、原文链接与 Semantica 溯源。",
            {"type": "object", "properties": {"key": {"type": "string"}},
             "required": ["key"]},
            lambda key: self.service.notice_detail(str(key)),
        ))
        self.registry.register(Tool(
            "make_todo", "按截止时间生成待办清单，并导出 Markdown 与 ICS。",
            {"type": "object", "properties": {}, "required": []},
            self.service.make_todo,
        ))
        self.registry.register(Tool(
            "search_notices", "BM25 + Semantica 图扩展检索通知，返回命中片段。",
            {"type": "object", "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 10}},
             "required": ["query"]},
            lambda query, top_k=5: self.service.search_notices(
                str(query), top_k=int(top_k), respect_profile=True),
        ))

    # ------------------------------------------------------------------
    def _plan(self, query: str) -> List[Dict[str, Any]]:
        q = (query or "").strip()
        if not q:
            return [{"tool": "list_relevant", "args": {"limit": 8}}]
        if re.search(r"变化|变更|更新|监测|新增|改了|过期", q):
            return [{"tool": "check_changes", "args": {}},
                    {"tool": "list_relevant", "args": {"limit": 8}}]
        if re.search(r"待办|清单|要做|需要做什么|to-?do", q, re.I):
            return [{"tool": "make_todo", "args": {}}]
        if re.search(r"同步|抓取|拉取|最新通知", q):
            return [{"tool": "sync_sources", "args": {}},
                    {"tool": "list_relevant", "args": {"limit": 8}}]
        if re.search(r"详情|原文|材料|地点|联系人|截止|什么时候|报名要求|需要带|面向", q):
            key = _clean_search_query(q)
            return [{"tool": "search_notices", "args": {"query": key, "top_k": 3}},
                    {"tool": "notice_detail", "args": {"key": "__first__"}}]
        if re.search(r"相关|推荐|适合|匹配|竞赛|实习|考研|讲座|考试|奖学金|双选会|推免", q):
            return [{"tool": "list_relevant", "args": {"limit": 8}}]
        return [{"tool": "search_notices",
                 "args": {"query": _clean_search_query(q), "top_k": 5}}]

    # ------------------------------------------------------------------
    def run(self, query: str, record_decision: bool = True) -> Dict[str, Any]:
        started = datetime.now().isoformat(timespec="seconds")
        plan = self._plan(query)
        steps: List[Dict[str, Any]] = []
        results: Dict[str, Any] = {}
        errors: List[str] = []
        used_entities: List[str] = []
        last_search: List[Dict[str, Any]] = []

        for i, action in enumerate(plan[: self.max_steps], 1):
            name = action["tool"]
            args = dict(action.get("args") or {})
            if args.get("key") == "__first__":
                if not last_search:
                    steps.append({"step": i, "tool": name, "arguments": args,
                                  "ok": False, "error": "前置检索无结果，跳过详情查询",
                                  "timestamp": datetime.now().isoformat(timespec="seconds")})
                    errors.append("前置检索无结果")
                    continue
                args["key"] = str(last_search[0]["notice_id"])
            step: Dict[str, Any] = {
                "step": i, "tool": name, "arguments": args,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
            try:
                result = self.registry.call(name, **args)
                if name == "search_notices":
                    last_search = list(result or [])
                results[name] = result
                step["ok"] = True
                step["result_summary"] = self._summarize(name, result)
                if name == "list_relevant":
                    used_entities.extend(str(n.get("notice_id")) for n in (result or []))
                elif name == "search_notices":
                    used_entities.extend(str(n.get("notice_id")) for n in (result or []))
                elif name == "notice_detail" and result:
                    used_entities.append(str((result.get("notice") or {}).get("notice_id")))
                elif name in ("check_changes", "sync_sources"):
                    used_entities.extend(str(c.get("notice_id")) for c in
                                         (result.get("changes") or []) if c.get("notice_id"))
            except Exception as exc:  # noqa: BLE001 - 工具异常要进入轨迹
                step["ok"] = False
                step["error"] = f"{type(exc).__name__}: {exc}"
                errors.append(step["error"])
            steps.append(step)
            self._append_trace({"started": started, "query": query, **step})

        answer = self._answer(query, results, errors)
        decision_id = ""
        if record_decision:
            decision_id = self._record_decision(query, steps, results, errors)
        return {
            "query": query, "answer": answer, "steps": steps,
            "tool_calls": [s["tool"] for s in steps],
            "errors": errors, "decision_id": decision_id,
            "entities": sorted(set(e for e in used_entities if e)),
            "results": results, "timestamp": started,
        }

    def _summarize(self, name: str, result: Any) -> Any:
        if name in ("sync_sources", "check_changes"):
            return {"extracted": result.get("extracted"), "failed": result.get("failed"),
                    "changes": len(result.get("changes") or []),
                    "alerts": len(result.get("alerts") or []),
                    "ignored": len(result.get("ignored") or [])}
        if name == "list_relevant":
            return [{"notice_id": r.get("notice_id"), "title": r.get("title"),
                     "score": r.get("match_score")} for r in (result or [])]
        if name == "search_notices":
            return [{"notice_id": r.get("notice_id"), "title": r.get("title"),
                     "score": r.get("match_score")} for r in (result or [])]
        if name == "make_todo":
            return {"count": result.get("count"), "markdown": result.get("markdown"),
                    "ics": result.get("ics")}
        if name == "notice_detail":
            if not result:
                return None
            notice = result.get("notice") or {}
            return {"notice_id": notice.get("notice_id"), "title": notice.get("title"),
                    "provenance": len(result.get("provenance") or [])}
        return {"type": type(result).__name__}

    def _answer(self, query: str, results: Dict[str, Any], errors: List[str]) -> str:
        if "check_changes" in results:
            data = results["check_changes"]
            alerts = data.get("alerts") or []
            ignored = data.get("ignored") or []
            lines = [f"已检查最新通知：共 {data.get('extracted', 0)} 条，"
                     f"识别 {len(data.get('changes') or [])} 处内容变化，"
                     f"其中与画像相关 {len(alerts)} 条，已过滤无关 {len(ignored)} 条。"]
            for c in alerts[:8]:
                lines.append(f"- 【{c.get('change_type')}】{c.get('title')}：{c.get('description')}")
            if len(alerts) > 8:
                lines.append(f"- 另有 {len(alerts) - 8} 条相关变化，详见 monitor 输出。")
            if ignored:
                lines.append("- 已忽略：" + "；".join(
                    str(c.get("description")) for c in ignored[:3]))
            if "list_relevant" in results:
                lines.append("更新后与画像相关的有效通知共 "
                             f"{len(results['list_relevant'])} 条。")
            return "\n".join(lines)
        if "sync_sources" in results:
            data = results["sync_sources"]
            return (f"同步完成：解析 {data.get('extracted', 0)} 条，"
                    f"失败 {data.get('failed', 0)} 条，"
                    f"变化 {len(data.get('changes') or [])} 处，"
                    f"相关提醒 {len(data.get('alerts') or [])} 条。")
        if "make_todo" in results:
            data = results["make_todo"]
            items = data.get("items") or []
            lines = [f"已生成待办清单，共 {len(items)} 项，按截止时间排序："]
            for it in items[:8]:
                mat = "、".join(it.get("materials") or []) or "无明确材料"
                lines.append(f"- {it.get('deadline_display')}｜{it.get('title')}｜材料：{mat}")
            if data.get("markdown"):
                lines.append(f"Markdown：{data['markdown']}")
            if data.get("ics"):
                lines.append(f"ICS 日历：{data['ics']}")
            return "\n".join(lines)
        if "notice_detail" in results:
            detail = results["notice_detail"]
            if not detail:
                return "没有找到匹配的通知。"
            n = detail["notice"]
            ev = detail.get("evaluation") or {}
            prov = detail.get("provenance") or []
            lines = [
                f"《{n.get('title')}》",
                f"- 发布单位：{n.get('organization') or '未注明'}",
                f"- 面向对象：{n.get('audience_text') or '未限定'}",
                f"- 截止时间：{ev.get('deadline_display') or '未注明'}（{ev.get('status')}）",
                f"- 所需材料：{'、'.join(n.get('materials') or []) or '无明确材料要求'}",
                f"- 地点：{n.get('location') or '未注明'}",
                f"- 联系人：{n.get('contact') or '未注明'}",
                f"- 原文：{n.get('url')}",
            ]
            if prov:
                lines.append(f"- Semantica 溯源：{prov[0].get('quote', '')}"
                             f"（{prov[0].get('location', '')}）→ {prov[0].get('url', '')}")
            return "\n".join(lines)
        if "list_relevant" in results:
            items = results["list_relevant"] or []
            lines = [f"按画像（{self.profile.summary()}）筛选出 {len(items)} 条有效相关通知："]
            for n in items[:8]:
                lines.append(
                    f"- [{n.get('notice_id')}] {n.get('title')}"
                    f"（匹配 {n.get('match_score')}，截止 {n.get('deadline_display')}）"
                )
                lines.append(f"  理由：{n.get('reason_text')}")
            return "\n".join(lines)
        if "search_notices" in results:
            items = results["search_notices"] or []
            if not items:
                return "没有检索到匹配的通知（已在当前画像的受众范围内检索）。"
            lines = [f"检索到 {len(items)} 条结果："]
            for r in items[:5]:
                extra = "，已过期" if r.get("is_expired") else ""
                lines.append(f"- [{r.get('notice_id')}] {r.get('title')}"
                             f"（{r.get('status')}{extra}）")
                lines.append(f"  {r.get('snippet')}")
                lines.append(f"  原文：{r.get('url')}")
            return "\n".join(lines)
        if errors:
            return "工具执行失败：" + "；".join(errors)
        return "暂未找到可执行的工具路径，请换一种问法。"

    def _record_decision(self, query: str, steps: Sequence[Dict[str, Any]],
                         results: Dict[str, Any], errors: Sequence[str]) -> str:
        entities: List[str] = []
        for s in steps:
            summary = s.get("result_summary")
            if isinstance(summary, list):
                for row in summary:
                    if isinstance(row, dict) and row.get("notice_id"):
                        entities.append(str(row["notice_id"]))
            elif isinstance(summary, dict) and summary.get("notice_id"):
                entities.append(str(summary["notice_id"]))
        tools = "、".join(s["tool"] for s in steps)
        outcome = "；".join(f"{k}: {len(v) if isinstance(v, list) else 'ok'}"
                            for k, v in results.items())[:500] or "无结果"
        reasoning = (f"根据问题“{query}”选择工具链 {tools}；"
                     f"共执行 {len(steps)} 步，错误 {len(errors)} 个；结果摘要：{outcome}")
        try:
            return self.kb.record_decision(
                category="campus_notice_query", scenario=query,
                reasoning=reasoning, outcome=outcome,
                confidence=0.90 if not errors else 0.60,
                entities=sorted(set(entities)),
            )
        except Exception:
            return ""

    def _append_trace(self, record: Dict[str, Any]) -> None:
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def reset_trace(self) -> None:
        if self.trace_path.exists():
            self.trace_path.unlink()
