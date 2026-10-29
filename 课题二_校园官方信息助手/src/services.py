# -*- coding: utf-8 -*-
"""校园通知业务层。

- 画像硬过滤（受众 / 过期 / 未发布）与相关性打分（受众、兴趣、紧急度、完整度）；
- 待办清单（按截止日期、材料、原文链接），Markdown / ICS 导出；
- 变化监测（内容哈希 + 字段级 diff，只提醒相关变化）；
- 检索与详情（BM25 + Semantica ContextGraph 图扩展）。
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .config import (
    ACTION_BY_TOPIC, COMPLETENESS_FIELDS, EXPORTS_DIR, INTEREST_TOPICS,
    PAGES_DIR, PAGES_V2_DIR, PROFILE_PATH, PROJECT_ROOT, SCORE_WEIGHTS,
    SOURCES_PATH, SOURCES_V2_PATH, parse_now,
)
from .extract import (
    KNOWN_MAJORS, Notice, build_all_entities, extract_notice,
    format_datetime_cn,
)
from .semantica_kb import SemanticaKB
from .store import NoticeStore, notice_status

OPEN_TERMS = ["全体", "全校", "所有", "各学院", "不限专业", "专业不限", "年级不限"]

QUERY_STOPWORDS = [
    "请问", "请教", "告诉我", "帮我", "帮忙", "我想问", "我想", "想问",
    "最近", "有什么", "有哪些", "哪些", "哪个", "怎么", "如何", "是否",
    "可以", "能不能", "需不需要", "需要", "要带", "带什么", "什么",
    "什么时候", "几点", "截止", "时间", "通知", "相关", "关于",
    "生成", "待办", "清单", "提醒", "变化", "监测", "适合", "符合",
    "原文", "链接", "详情", "信息", "内容", "安排", "要求", "情况",
    "进行", "以及", "还有", "一个", "这个", "那个", "两周", "这周", "下周",
    "专业", "年级", "学生", "本科生", "大三", "大四", "大二", "大一",
    "材料", "报名", "预报名", "申请", "提交", "参加", "准备", "需要准备",
    "还能", "举行", "举办", "我", "是", "想", "要", "的", "吗",
    "呢", "呀", "啊", "请", "帮", "查看", "了解", "告诉",
]

QUERY_SYNONYMS = {
    "保研": ["推免", "推荐免试"],
    "考研": ["推免", "研究生"],
    "期末": ["期末考试"],
    "双选": ["双选会"],
    "奖学金": ["励志奖学金"],
}


@dataclass
class Profile:
    name: str
    major: str
    grade: str
    degree: str
    college: str = ""
    interests: List[str] = field(default_factory=list)
    enrollment_year: int = 2024
    class_label: str = "2024级"
    graduation_year: int = 2028
    note: str = ""

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Profile":
        return cls(
            name=data.get("name", "示例同学"), major=data.get("major", ""),
            grade=data.get("grade", ""), degree=data.get("degree", ""),
            college=data.get("college", ""), interests=list(data.get("interests") or []),
            enrollment_year=int(data.get("enrollment_year", 2024)),
            class_label=data.get("class_label", f"{data.get('enrollment_year', 2024)}级"),
            graduation_year=int(data.get("graduation_year", 2028)),
            note=data.get("note", ""),
        )

    @classmethod
    def load(cls, path: str | Path = PROFILE_PATH) -> "Profile":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def audience_terms(self) -> List[str]:
        raw = [self.major, self.degree, self.grade, self.class_label,
               f"{self.graduation_year}届", "全体学生"]
        out: List[str] = []
        for t in raw:
            if t and t not in out:
                out.append(t)
        return out

    def summary(self) -> str:
        return f"{self.major} / {self.grade} / {self.degree}；兴趣：{'、'.join(self.interests) or '未设置'}"


# ---------------------------------------------------------------------------
# 时间与字段工具
# ---------------------------------------------------------------------------
def _parse_dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def deadline_info(notice: Dict[str, Any], now: datetime) -> Dict[str, Any]:
    deadline = _parse_dt(notice.get("deadline"))
    if deadline is None:
        return {"has_deadline": False, "days_left": None, "overdue_days": None,
                "urgency": 0.30, "is_expired": False,
                "display": "未注明截止时间", "reason": "通知未注明截止时间"}
    delta = (deadline - now).total_seconds() / 86400.0
    if delta < 0:
        overdue = max(1, int(math.floor(-delta)))
        return {"has_deadline": True, "days_left": 0, "overdue_days": overdue,
                "urgency": 0.0, "is_expired": True,
                "display": format_datetime_cn(notice.get("deadline")),
                "reason": f"已过期 {overdue} 天"}
    days = max(0, int(math.ceil(delta)))
    if days <= 3:
        urgency, reason = 1.0, f"距截止仅 {days} 天，优先处理"
    elif days <= 7:
        urgency, reason = 0.85, f"距截止 {days} 天，较紧急"
    elif days <= 14:
        urgency, reason = 0.65, f"距截止 {days} 天"
    elif days <= 30:
        urgency, reason = 0.40, f"距截止 {days} 天"
    elif days <= 60:
        urgency, reason = 0.20, f"距截止 {days} 天"
    else:
        urgency, reason = 0.10, f"距截止 {days} 天，时间较宽裕"
    return {"has_deadline": True, "days_left": days, "overdue_days": 0,
            "urgency": urgency, "is_expired": False,
            "display": format_datetime_cn(notice.get("deadline")), "reason": reason}


def completeness(notice: Dict[str, Any]) -> Dict[str, Any]:
    present: List[str] = []
    missing: List[str] = []
    for name in COMPLETENESS_FIELDS:
        value = notice.get(name)
        if name == "materials":
            ok = bool(value)
        elif name == "url":
            ok = str(value or "").startswith("http")
        elif name in ("audience", "audience_text"):
            ok = bool(value)
        else:
            ok = bool(str(value or "").strip())
        (present if ok else missing).append(name)
    total = len(COMPLETENESS_FIELDS)
    return {"score": round(len(present) / total, 4), "present": present,
            "missing": missing, "total": total}


# ---------------------------------------------------------------------------
# 画像匹配
# ---------------------------------------------------------------------------
def audience_matches(notice_or_text: Dict[str, Any] | str, profile: Profile) -> Dict[str, Any]:
    if isinstance(notice_or_text, str):
        text = notice_or_text
        terms: List[str] = []
    else:
        text = str(notice_or_text.get("audience_text") or "")
        terms = list(notice_or_text.get("audience_terms") or [])
    combined = (text + " " + " ".join(terms)).strip()
    if not combined:
        return {"matched": True, "score": 1.0, "matched_terms": [],
                "reason": "通知未限定受众，按公开通知处理", "conflicts": []}
    open_flag = any(k in combined for k in OPEN_TERMS)
    majors = [m for m in KNOWN_MAJORS if m and m in combined]
    other_majors = [m for m in majors if m != profile.major]
    has_my_major = profile.major in combined
    has_ug = "本科生" in combined or "本科" in combined
    has_grad = "研究生" in combined or "硕士" in combined or "博士" in combined
    matched_terms: List[str] = []
    conflicts: List[str] = []

    if other_majors and not has_my_major and not open_flag:
        conflicts.append("仅面向" + "、".join(other_majors) + "等专业")
    if profile.degree == "本科生" and has_grad and not has_ug and not open_flag:
        conflicts.append("仅面向研究生")
    grades = [g for g in ("大一", "大二", "大三", "大四") if g in combined]
    profile_grades = {profile.grade}
    other_grades = [g for g in grades if g not in profile_grades]
    if other_grades and profile.grade not in combined and not open_flag:
        conflicts.append("仅面向" + "、".join(other_grades))
    years = re.findall(r"20\d{2}级", combined)
    profile_years = {profile.class_label}
    other_years = [y for y in years if y not in profile_years]
    if other_years and profile.class_label not in combined and not open_flag:
        conflicts.append("仅面向" + "、".join(other_years))
    classes = re.findall(r"20\d{2}届", combined)
    profile_class = f"{profile.graduation_year}届"
    other_classes = [c for c in classes if c != profile_class]
    if other_classes and profile_class not in combined and not open_flag:
        conflicts.append("仅面向" + "、".join(other_classes))

    for t in (profile.major, profile.degree, profile.grade, profile.class_label,
              f"{profile.graduation_year}届"):
        if t and t in combined:
            matched_terms.append(t)
    if open_flag:
        matched_terms.append("全体/不限")

    if conflicts:
        return {"matched": False, "score": 0.0, "matched_terms": matched_terms,
                "reason": "受众不匹配：" + "；".join(dict.fromkeys(conflicts)),
                "conflicts": list(dict.fromkeys(conflicts))}
    if has_my_major:
        reason = f"受众匹配：通知明确面向{profile.major}等专业"
    elif matched_terms:
        reason = "受众匹配：命中" + "、".join(matched_terms)
    else:
        reason = "受众匹配：通知面向本科生/公开对象"
    return {"matched": True, "score": 1.0, "matched_terms": matched_terms,
            "reason": reason, "conflicts": []}


def interest_matches(notice: Dict[str, Any], profile: Profile) -> Dict[str, Any]:
    topics = list(notice.get("topics") or [])
    title = str(notice.get("title") or "")
    summary = str(notice.get("summary") or "")
    hits: List[Dict[str, Any]] = []
    for interest in profile.interests:
        mapping = INTEREST_TOPICS.get(interest, {})
        best = 0.0
        hit_topics: List[str] = []
        for topic, weight in mapping.items():
            if topic in topics:
                best = max(best, float(weight))
                hit_topics.append(topic)
            elif topic and topic in (title + summary):
                best = max(best, float(weight) * 0.8)
                hit_topics.append(topic)
        if best > 0:
            hits.append({"interest": interest, "score": round(best, 4),
                         "topics": list(dict.fromkeys(hit_topics))})
    if not hits:
        return {"score": 0.0, "matches": [],
                "reason": f"未命中兴趣（通知主题：{'、'.join(topics) or '未分类'}）"}
    hits.sort(key=lambda x: (-x["score"], x["interest"]))
    score = min(1.0, hits[0]["score"] + 0.05 * (len(hits) - 1))
    reason = "兴趣命中：" + "、".join(f"{h['interest']}（{'+'.join(h['topics'])}）" for h in hits)
    return {"score": round(score, 4), "matches": hits, "reason": reason}


def score_notice(notice: Dict[str, Any], profile: Profile, now: datetime,
                 graph_candidate: bool = False) -> Dict[str, Any]:
    aud = audience_matches(notice, profile)
    interest = interest_matches(notice, profile)
    dlinfo = deadline_info(notice, now)
    comp = completeness(notice)
    status = notice_status(notice, now)
    eligible = bool(aud["matched"] and status == "active")
    score = (
        SCORE_WEIGHTS["audience"] * aud["score"]
        + SCORE_WEIGHTS["interest"] * interest["score"]
        + SCORE_WEIGHTS["urgency"] * dlinfo["urgency"]
        + SCORE_WEIGHTS["completeness"] * comp["score"]
    )
    if not aud["matched"]:
        score = 0.0
    components = [
        {"dimension": "受众", "score": round(aud["score"], 4),
         "weight": SCORE_WEIGHTS["audience"], "reason": aud["reason"]},
        {"dimension": "兴趣", "score": round(interest["score"], 4),
         "weight": SCORE_WEIGHTS["interest"], "reason": interest["reason"]},
        {"dimension": "紧急度", "score": round(dlinfo["urgency"], 4),
         "weight": SCORE_WEIGHTS["urgency"], "reason": dlinfo["reason"]},
        {"dimension": "完整度", "score": round(comp["score"], 4),
         "weight": SCORE_WEIGHTS["completeness"],
         "reason": f"关键字段完整 {len(comp['present'])}/{comp['total']}"
                   + (f"，缺少：{'、'.join(comp['missing'])}" if comp["missing"] else "")},
    ]
    if status == "expired":
        components.append({"dimension": "有效期", "score": 0.0, "weight": 0.0,
                           "reason": f"已过期（截止 {dlinfo['display']}）"})
    elif status == "future":
        components.append({"dimension": "有效期", "score": 0.0, "weight": 0.0,
                           "reason": f"尚未发布（发布时间 {notice.get('posted_at')}）"})
    match_reasons = [c["reason"] for c in components]
    return {
        "audience_matched": aud["matched"], "audience": aud,
        "interest": interest, "deadline": dlinfo, "completeness": comp,
        "components": components, "match_score": round(float(score), 4),
        "match_reasons": match_reasons, "status": status,
        "eligible": eligible, "is_expired": status == "expired",
        "days_left": dlinfo["days_left"],
        "deadline_display": dlinfo["display"],
        "graph_candidate": bool(graph_candidate),
        "reason_text": "；".join(match_reasons),
    }


# ---------------------------------------------------------------------------
# 检索词处理
# ---------------------------------------------------------------------------
def query_terms(query: str) -> List[str]:
    q = (query or "").lower().strip()
    if not q:
        return []
    expanded = q
    for key, syns in QUERY_SYNONYMS.items():
        if key in expanded:
            expanded += " " + " ".join(syns)
    for stop in sorted(QUERY_STOPWORDS, key=len, reverse=True):
        expanded = expanded.replace(stop, " ")
    tokens: List[str] = []
    for run in re.findall(r"[a-z0-9_./-]+", expanded):
        if len(run) >= 2:
            tokens.append(run)
    for run in re.findall(r"[一-鿿]+", expanded):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    if not tokens:
        for run in re.findall(r"[一-鿿]+", q):
            tokens.extend(run[i:i + 2] for i in range(max(0, len(run) - 1)))
            if len(run) == 1:
                tokens.append(run)
    seen: set[str] = set()
    out: List[str] = []
    for t in tokens:
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _notice_text(notice: Dict[str, Any]) -> str:
    parts = [
        str(notice.get("title") or ""), str(notice.get("summary") or ""),
        str(notice.get("category") or ""), " ".join(notice.get("topics") or []),
        str(notice.get("audience_text") or ""), " ".join(notice.get("materials") or []),
    ]
    return " ".join(parts)


# ---------------------------------------------------------------------------
# 服务类
# ---------------------------------------------------------------------------
class CampusService:
    def __init__(self, root: str | Path, kb: SemanticaKB, store: NoticeStore,
                 profile: Profile, now: Optional[datetime] = None):
        self.root = Path(root)
        self.kb = kb
        self.store = store
        self.profile = profile
        self.now = now or parse_now()
        self.last_sync_errors: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 构建 / 同步
    # ------------------------------------------------------------------
    def load_sources(self, path: str | Path) -> List[Dict[str, Any]]:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"数据源清单必须是 JSON 数组：{path}")
        for i, row in enumerate(data):
            if not isinstance(row, dict) or not row.get("url") or not row.get("file"):
                raise ValueError(f"数据源第 {i + 1} 条缺少 url/file：{row}")
        return data

    def _display_path(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(PROJECT_ROOT).as_posix()
        except (ValueError, OSError):
            return path.name

    def _extract_sources(self, pages_dir: str | Path, sources: Sequence[Dict[str, Any]],
                         base_year: int) -> Tuple[List[Notice], List[Dict[str, Any]]]:
        pages_dir = Path(pages_dir)
        notices: List[Notice] = []
        errors: List[Dict[str, Any]] = []
        for src in sources:
            path = pages_dir / str(src.get("file", ""))
            if not path.exists():
                errors.append({"file": str(path), "id": src.get("id"),
                               "error": "文件不存在"})
                continue
            try:
                notice = extract_notice(
                    path, url=str(src.get("url", "")), source_id=src.get("id"),
                    category=str(src.get("category", "")),
                    publisher=str(src.get("publisher", "")),
                    source_file=self._display_path(path), base_year=base_year,
                )
                notices.append(notice)
            except Exception as exc:  # noqa: BLE001 - 单条失败不中断
                errors.append({"file": str(path), "id": src.get("id"),
                               "error": f"{type(exc).__name__}: {exc}"})
        return notices, errors

    def build_knowledge(self, pages_dir: str | Path = PAGES_DIR,
                        sources_file: str | Path = SOURCES_PATH,
                        reset: bool = True) -> Dict[str, Any]:
        if reset:
            self.kb.reset()
            self.store.reset()
        sources = self.load_sources(sources_file)
        notices, errors = self._extract_sources(pages_dir, sources, self.now.year)
        self.last_sync_errors = errors
        for notice in notices:
            self.store.upsert_notice(notice.to_dict(), self.now)
        graph = self._rebuild_graph()
        self.store.set_meta("last_sync", self.now.isoformat(timespec="seconds"))
        return {
            "sources": len(sources), "extracted": len(notices),
            "failed": len(errors), "errors": errors, "graph": graph,
            "knowledge_files": self.knowledge_files(),
        }

    def _rebuild_graph(self) -> Dict[str, Any]:
        notices_dict = self.store.all_notices()
        if not notices_dict:
            raise ValueError("业务库中没有通知，无法重建 Semantica 图")
        notices = [Notice.from_dict(d) for d in notices_dict]
        self.kb.reset()
        chunk_errors: List[str] = []
        for n in notices:
            path = self.root / n.source_file
            try:
                self.kb.ingest_html_file(
                    path, doc_id=n.notice_id, title=n.title, url=n.url,
                    display_source=n.source_file, category=n.category,
                )
            except Exception as exc:  # 单文件切块失败不阻断建图
                chunk_errors.append(f"{n.notice_id}: {type(exc).__name__}: {exc}")
        entities, relationships = build_all_entities(notices)
        self.kb.build(entities, relationships)
        self.store.set_meta("last_sync", self.now.isoformat(timespec="seconds"))
        stats = self.kb.stats()
        stats["chunk_errors"] = chunk_errors
        return stats

    def sync(self, pages_dir: str | Path = PAGES_DIR,
             sources_file: str | Path = SOURCES_PATH) -> Dict[str, Any]:
        sources = self.load_sources(sources_file)
        notices, errors = self._extract_sources(pages_dir, sources, self.now.year)
        self.last_sync_errors = errors
        run_changes: List[Dict[str, Any]] = []
        ignored: List[Dict[str, Any]] = []
        for notice in notices:
            current = notice.to_dict()
            result = self.store.upsert_notice(current, self.now)
            if not result["changed"]:
                continue
            if result["created"]:
                changes = diff_notice(None, current, self.now)
            else:
                changes = diff_notice(result["previous"], current, self.now)
            eval_result = score_notice(current, self.profile, self.now)
            relevant = bool(eval_result["audience_matched"] and eval_result["status"] != "future")
            for change in changes:
                change["relevant"] = relevant
                change["notice_id"] = notice.notice_id
                change["url"] = notice.url
                change["title"] = notice.title
                change["old_hash"] = result["previous"].get("content_hash", "") if result["previous"] else ""
                change["new_hash"] = result["hash"]
                inserted = self.store.insert_change(
                    url=notice.url, notice_id=notice.notice_id,
                    change_type=change["change_type"], field=change.get("field", ""),
                    old_value=change.get("old_value", ""), new_value=change.get("new_value", ""),
                    old_hash=change["old_hash"], new_hash=change["new_hash"],
                    detected_at=self.now.isoformat(timespec="seconds"),
                    relevant=relevant, payload=change.get("payload") or {},
                )
                if inserted:
                    run_changes.append(change)
                    if not relevant:
                        ignored.append(change)
        graph: Dict[str, Any] = {}
        graph_error = ""
        try:
            graph = self._rebuild_graph()
        except Exception as exc:  # 保留业务库与变化事件，图错误单独报告
            graph_error = f"{type(exc).__name__}: {exc}"
        self.store.set_meta("last_sync", self.now.isoformat(timespec="seconds"))
        alerts = [c for c in run_changes if c.get("relevant")]
        return {
            "sources": len(sources), "extracted": len(notices), "failed": len(errors),
            "errors": errors, "changes": run_changes, "alerts": alerts,
            "ignored": ignored, "graph": graph, "graph_error": graph_error,
            "knowledge_files": self.knowledge_files(),
        }

    def check_changes(self, pages_dir: str | Path = PAGES_V2_DIR,
                      sources_file: str | Path = SOURCES_V2_PATH) -> Dict[str, Any]:
        return self.sync(pages_dir, sources_file)

    def knowledge_files(self) -> List[str]:
        directory = self.kb.knowledge_dir
        if not directory.exists():
            return []
        return sorted(p.name for p in directory.iterdir() if p.is_file())

    # ------------------------------------------------------------------
    # 相关通知
    # ------------------------------------------------------------------
    def list_relevant(self, limit: Optional[int] = None, include_expired: bool = False,
                      min_score: float = 0.0) -> List[Dict[str, Any]]:
        notices = self.store.all_notices()
        candidates = set(self.kb.notices_for_audience_terms(self.profile.audience_terms()))
        out: List[Dict[str, Any]] = []
        for notice in notices:
            nid = str(notice.get("notice_id"))
            ev = score_notice(notice, self.profile, self.now, graph_candidate=nid in candidates)
            if not ev["audience_matched"]:
                continue
            if ev["status"] == "future":
                continue
            if ev["status"] == "expired" and not include_expired:
                continue
            if ev["match_score"] < min_score:
                continue
            item = dict(notice)
            item.update({
                "match_score": ev["match_score"], "match_reasons": ev["match_reasons"],
                "reason_text": ev["reason_text"], "evaluation": ev,
                "days_left": ev["days_left"], "deadline_display": ev["deadline_display"],
                "is_expired": ev["is_expired"], "graph_candidate": ev["graph_candidate"],
            })
            out.append(item)
        out.sort(key=lambda x: (
            0 if not x["is_expired"] else 1,
            -float(x["match_score"]),
            x.get("deadline") or "9999-12-31T23:59:59",
        ))
        return out[:limit] if limit else out

    def evaluate_notice(self, notice: Dict[str, Any]) -> Dict[str, Any]:
        candidates = set(self.kb.notices_for_audience_terms(self.profile.audience_terms()))
        return score_notice(notice, self.profile, self.now,
                            graph_candidate=str(notice.get("notice_id")) in candidates)

    # ------------------------------------------------------------------
    # 待办
    # ------------------------------------------------------------------
    def make_todo(self, export: bool = True,
                  output_dir: str | Path = EXPORTS_DIR) -> Dict[str, Any]:
        relevant = self.list_relevant(include_expired=False)
        items = todo_items(relevant, self.profile, self.now)
        md_path = Path(output_dir) / "todo.md"
        ics_path = Path(output_dir) / "todo.ics"
        result: Dict[str, Any] = {"items": items, "count": len(items),
                                  "markdown": "", "ics": ""}
        if export:
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(todo_to_markdown(items, self.profile, self.now), encoding="utf-8")
            ics_path.write_text(todo_to_ics(items, self.now), encoding="utf-8")
            result["markdown"] = str(md_path)
            result["ics"] = str(ics_path)
        return result

    # ------------------------------------------------------------------
    # 检索 / 详情
    # ------------------------------------------------------------------
    def search_notices(self, query: str, top_k: int = 5,
                       respect_profile: bool = True) -> List[Dict[str, Any]]:
        q = (query or "").strip()
        if not q:
            return []
        notices = self.store.all_notices()
        by_id = {str(n.get("notice_id")): n for n in notices}
        by_source = {str(n.get("source_file") or "").replace("\\", "/"): n for n in notices}
        # 直接按 notice_id / URL / 精确标题查询
        direct = self.store.get_notice(q)
        if direct:
            return [self._search_item(direct, 100.0, 1.0, [q], "按通知编号/链接直接命中")]
        exact = [n for n in notices if q == str(n.get("title") or "")]
        if exact:
            return [self._search_item(exact[0], 95.0, 1.0, [q], "标题精确命中")]

        terms = query_terms(q)
        if not terms:
            return []
        chunks = self.kb.search(q, top_k=max(12, top_k * 4), expand=True)
        agg: Dict[str, Dict[str, Any]] = {}
        for ch in chunks:
            notice = by_id.get(str(ch.get("doc_id") or "")) or by_source.get(
                str(ch.get("source") or "").replace("\\", "/"))
            if not notice:
                continue
            nid = str(notice.get("notice_id"))
            text = _notice_text(notice)
            matched = [t for t in terms if t in text]
            coverage = len(matched) / max(1, len(terms))
            title = str(notice.get("title") or "")
            title_hit = q in title or title in q
            if not matched and not title_hit:
                continue
            # 两个词只命中一个（如“医学/实习”只命中“实习”）不应算相关。
            if coverage < 0.6 and len(terms) >= 2 and not title_hit:
                continue
            score = float(ch.get("score") or 0.0) + coverage * 12.0 + (6.0 if title_hit else 0.0)
            entry = agg.setdefault(nid, {"notice": notice, "score": score,
                                         "coverage": coverage, "matched": set(),
                                         "snippet": ch.get("text", "")})
            entry["score"] = max(entry["score"], score)
            entry["coverage"] = max(entry["coverage"], coverage)
            entry["matched"].update(matched)
            if ch.get("score", 0) >= 0:
                if len(ch.get("text", "")) > 0 and not entry.get("snippet"):
                    entry["snippet"] = ch.get("text", "")

        results: List[Dict[str, Any]] = []
        for nid, entry in agg.items():
            notice = entry["notice"]
            if respect_profile:
                aud = audience_matches(notice, self.profile)
                if not aud["matched"]:
                    continue
            ev = score_notice(notice, self.profile, self.now)
            reasons = [f"关键词命中：{'、'.join(sorted(entry['matched'])) or q}"]
            if ev["status"] == "expired":
                reasons.append(f"该通知已过期（截止 {ev['deadline_display']}）")
            else:
                reasons.append(ev["audience"]["reason"])
            results.append(self._search_item(
                notice, entry["score"], entry["coverage"], sorted(entry["matched"]),
                "；".join(reasons), snippet=entry.get("snippet", ""),
                evaluation=ev,
            ))
        results.sort(key=lambda x: -float(x["match_score"]))
        return results[:top_k]

    def _search_item(self, notice: Dict[str, Any], score: float, coverage: float,
                     matched: List[str], reason: str, snippet: str = "",
                     evaluation: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        ev = evaluation or score_notice(notice, self.profile, self.now)
        snippet = re.sub(r"\s+", " ", snippet or (notice.get("summary") or ""))[:180]
        return {
            "notice_id": notice.get("notice_id"), "title": notice.get("title"),
            "url": notice.get("url"), "category": notice.get("category"),
            "topics": notice.get("topics") or [], "deadline": notice.get("deadline"),
            "deadline_display": format_datetime_cn(notice.get("deadline")),
            "status": ev["status"], "is_expired": ev["is_expired"],
            "match_score": round(float(score), 4), "coverage": round(float(coverage), 4),
            "matched_terms": matched, "match_reasons": [reason],
            "snippet": snippet, "notice": notice, "evaluation": ev,
        }

    def notice_detail(self, key: str) -> Optional[Dict[str, Any]]:
        notice = self.store.get_notice(key)
        if not notice:
            found = self.search_notices(key, top_k=1)
            if not found:
                return None
            notice = found[0]["notice"]
        ev = self.evaluate_notice(notice)
        nid = str(notice.get("notice_id"))
        neighbors = self.kb.neighbors(nid, hops=1)
        by_relation: Dict[str, List[Dict[str, Any]]] = {}
        for n in neighbors:
            by_relation.setdefault(str(n.get("relationship") or "RELATED"), []).append({
                "id": n.get("id"), "name": n.get("content"), "type": n.get("type"),
                "weight": n.get("weight"),
                "quote": (n.get("metadata") or {}).get("quote", ""),
            })
        entity_ids = [nid, f"deadline:{nid}"]
        if notice.get("organization"):
            entity_ids.append(f"org:{notice['organization']}")
        entity_ids.extend([f"aud:{t}" for t in (notice.get("audience_terms") or [])[:2]])
        entity_ids.extend([f"mat:{m}" for m in (notice.get("materials") or [])[:2]])
        entity_ids.extend([f"topic:{t}" for t in (notice.get("topics") or [])[:1]])
        provenance: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for eid in entity_ids:
            if eid in seen:
                continue
            seen.add(eid)
            lineage = self.kb.provenance(eid)
            chain = lineage.get("lineage_chain") or []
            if not chain:
                continue
            row = chain[0]
            src = str(row.get("source_document") or "")
            if not src.startswith("http"):
                # 若 source 不是 URL，回退到实体元数据中的 url
                node = self.kb.find_node(eid)
                src = str(((node or {}).get("metadata") or {}).get("url") or src)
            provenance.append({
                "entity_id": eid, "url": src,
                "location": row.get("source_location", ""),
                "quote": row.get("source_quote", ""),
                "confidence": row.get("confidence", 1.0),
            })
        return {
            "notice": notice, "evaluation": ev, "neighbors": neighbors,
            "relations": by_relation, "provenance": provenance,
            "field_evidence": notice.get("evidence") or {},
        }

    def provenance(self, entity: str) -> Dict[str, Any]:
        return self.kb.provenance(entity)

    # ------------------------------------------------------------------
    # 统计
    # ------------------------------------------------------------------
    def stats(self) -> Dict[str, Any]:
        graph = self.kb.stats()
        relevant = self.list_relevant(include_expired=False)
        all_notices = self.store.all_notices()
        expired = [n for n in all_notices if notice_status(n, self.now) == "expired"]
        future = [n for n in all_notices if notice_status(n, self.now) == "future"]
        return {
            "profile": {"name": self.profile.name, "major": self.profile.major,
                        "grade": self.profile.grade, "degree": self.profile.degree,
                        "interests": self.profile.interests},
            "now": self.now.isoformat(timespec="seconds"),
            "graph": {"entities": graph.get("entities", 0),
                      "relationships": graph.get("relationships", 0),
                      "chunks": graph.get("chunks", 0),
                      "metrics": graph.get("metrics", {}),
                      "top_nodes": graph.get("top_nodes", [])[:8],
                      "build_error": graph.get("build_error", "")},
            "store": self.store.stats(),
            "relevant_count": len(relevant),
            "expired_count": len(expired),
            "future_count": len(future),
            "relevant_ids": [n.get("notice_id") for n in relevant],
            "knowledge_files": self.knowledge_files(),
        }


# ---------------------------------------------------------------------------
# 变化 diff
# ---------------------------------------------------------------------------
def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return "、".join(str(v) for v in value)
    return str(value)


def diff_notice(previous: Optional[Dict[str, Any]], current: Dict[str, Any],
                now: datetime) -> List[Dict[str, Any]]:
    if previous is None:
        return [{
            "change_type": "new_notice", "field": "", "old_value": "",
            "new_value": current.get("title", ""), "payload": {},
            "description": "新增通知：" + str(current.get("title", "")),
        }]
    changes: List[Dict[str, Any]] = []

    def add(change_type: str, field: str, old: Any, new: Any, description: str,
            payload: Optional[Dict[str, Any]] = None) -> None:
        changes.append({"change_type": change_type, "field": field,
                        "old_value": _fmt(old), "new_value": _fmt(new),
                        "description": description, "payload": payload or {}})

    simple_fields = [
        ("title", "title_changed", "标题"),
        ("category", "category_changed", "类别"),
        ("organization", "organization_changed", "发布单位"),
        ("posted_at", "posted_changed", "发布时间"),
        ("event_time", "event_time_changed", "活动时间"),
        ("location", "location_changed", "地点"),
        ("contact", "contact_changed", "联系人"),
        ("audience_text", "audience_changed", "面向对象"),
        ("summary", "summary_changed", "摘要"),
    ]
    for field_name, change_type, label in simple_fields:
        old = previous.get(field_name)
        new = current.get(field_name)
        if _fmt(old) != _fmt(new):
            add(change_type, field_name, old, new, f"{label}变更：{_fmt(old) or '空'} → {_fmt(new) or '空'}")

    old_materials = list(previous.get("materials") or [])
    new_materials = list(current.get("materials") or [])
    if set(old_materials) != set(new_materials):
        added = [m for m in new_materials if m not in old_materials]
        removed = [m for m in old_materials if m not in new_materials]
        parts = []
        if added:
            parts.append("新增" + "、".join(added))
        if removed:
            parts.append("移除" + "、".join(removed))
        add("materials_changed", "materials", "、".join(old_materials), "、".join(new_materials),
            "材料变更：" + "；".join(parts),
            {"added": added, "removed": removed})

    old_deadline = _parse_dt(previous.get("deadline"))
    new_deadline = _parse_dt(current.get("deadline"))
    if _fmt(previous.get("deadline")) != _fmt(current.get("deadline")):
        add("deadline_changed", "deadline",
            format_datetime_cn(previous.get("deadline")), format_datetime_cn(current.get("deadline")),
            f"截止时间变更：{format_datetime_cn(previous.get('deadline'))} → "
            f"{format_datetime_cn(current.get('deadline'))}")
    if new_deadline and new_deadline < now and (old_deadline is None or old_deadline >= now):
        add("expired", "status", "有效", "已过期",
            f"通知已截止（截止 {format_datetime_cn(current.get('deadline'))}）")

    if str(previous.get("content_hash") or "") != str(current.get("content_hash") or "") and not changes:
        add("content_changed", "content_hash", previous.get("content_hash"),
            current.get("content_hash"), "通知正文内容有更新（字段未变）")
    return changes


# ---------------------------------------------------------------------------
# 待办与导出
# ---------------------------------------------------------------------------
def todo_items(relevant: Sequence[Dict[str, Any]], profile: Profile,
               now: datetime) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for row in relevant:
        if row.get("is_expired"):
            continue
        topics = list(row.get("topics") or [])
        action = ACTION_BY_TOPIC.get(topics[0], "查看通知并按要求办理") if topics else "查看通知并按要求办理"
        days = row.get("days_left")
        if days is None:
            priority = "普通"
        elif days <= 3:
            priority = "紧急"
        elif days <= 7:
            priority = "高"
        else:
            priority = "普通"
        items.append({
            "notice_id": row.get("notice_id"), "title": row.get("title"),
            "url": row.get("url"), "organization": row.get("organization"),
            "topic": topics[0] if topics else "",
            "action": action, "materials": list(row.get("materials") or []),
            "deadline": row.get("deadline"),
            "deadline_display": format_datetime_cn(row.get("deadline")),
            "days_left": days, "priority": priority,
            "match_score": row.get("match_score"),
        })
    items.sort(key=lambda x: (x.get("deadline") or "9999-12-31T23:59:59",
                              -float(x.get("match_score") or 0)))
    return items


def todo_to_markdown(items: Sequence[Dict[str, Any]], profile: Profile,
                     now: datetime) -> str:
    lines = [
        "# 校园通知待办清单", "",
        f"> 生成时间：{now.strftime('%Y-%m-%d %H:%M')}　|　"
        f"画像：{profile.major} / {profile.grade} / {profile.degree}",
        "> 数据说明：本清单基于**合成示例数据**生成，链接均指向 `https://www.example.edu.cn/...`。", "",
        f"共 {len(items)} 项待办，按截止时间排序。", "",
    ]
    if items:
        lines += ["| # | 截止时间 | 事项 | 要准备的材料 | 原文链接 |",
                  "|---:|---|---|---|---|"]
        for i, item in enumerate(items, 1):
            materials = "、".join(item["materials"]) or "无明确材料要求"
            title = str(item["title"]).replace("|", "｜")
            lines.append(
                f"| {i} | {item['deadline_display']} | {title} | {materials} | "
                f"[原文]({item['url']}) |"
            )
        lines += ["", "## 逐项说明", ""]
        for i, item in enumerate(items, 1):
            lines += [
                f"### {i}. {item['title']}", "",
                f"- [ ] **待办**：{item['action']}",
                f"- **截止**：{item['deadline_display']}（{item['priority']}）",
                f"- **材料**：{'、'.join(item['materials']) or '无明确材料要求'}",
                f"- **发布单位**：{item['organization'] or '未注明'}",
                f"- **原文**：{item['url']}", "",
            ]
    else:
        lines.append("当前没有与画像匹配且未过期的通知。")
    lines.append("")
    return "\n".join(lines)


def _ics_escape(text: str) -> str:
    return (str(text or "").replace("\\", "\\\\").replace(";", "\\;")
            .replace(",", "\\,").replace("\r", "").replace("\n", "\\n"))


def _ics_fold(line: str, limit: int = 73) -> List[str]:
    out: List[str] = []
    current = ""
    size = 0
    for ch in line:
        b = len(ch.encode("utf-8"))
        if size + b > limit and current:
            out.append(current)
            current = " " + ch
            size = 1 + b
        else:
            current += ch
            size += b
    out.append(current)
    return out


def todo_to_ics(items: Sequence[Dict[str, Any]], now: datetime) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = [
        "BEGIN:VCALENDAR", "VERSION:2.0",
        "PRODID:-//Campus Official Info Assistant//CN",
        "CALSCALE:GREGORIAN", "METHOD:PUBLISH",
        "X-WR-CALNAME:校园通知待办",
    ]
    for item in items:
        deadline = _parse_dt(item.get("deadline"))
        if not deadline:
            continue
        dtstart = deadline.strftime("%Y%m%dT%H%M%S")
        dtend = (deadline + timedelta(hours=1)).strftime("%Y%m%dT%H%M%S")
        desc = (f"待办：{item['action']}\n材料：{'、'.join(item['materials']) or '无'}\n"
                f"原文：{item['url']}")
        lines += [
            "BEGIN:VEVENT",
            f"UID:{item['notice_id']}@campus.example.edu.cn",
            f"DTSTAMP:{stamp}",
            f"DTSTART:{dtstart}",
            f"DTEND:{dtend}",
            f"SUMMARY:{_ics_escape('截止：' + str(item['title']))}",
            f"DESCRIPTION:{_ics_escape(desc)}",
            f"URL:{item['url']}",
            "BEGIN:VALARM", "TRIGGER:-PT24H", "ACTION:DISPLAY",
            "DESCRIPTION:校园通知截止提醒", "END:VALARM",
            "END:VEVENT",
        ]
    lines.append("END:VCALENDAR")
    folded: List[str] = []
    for line in lines:
        folded.extend(_ics_fold(line))
    return "\r\n".join(folded) + "\r\n"
