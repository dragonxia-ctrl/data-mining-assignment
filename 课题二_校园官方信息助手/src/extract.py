# -*- coding: utf-8 -*-
"""校园通知领域抽取器。

职责边界：本模块只做中文规则/正则抽取，产出 Notice 字段、evidence 以及
Semantica 兼容的 entities / relationships。图的构建、实体合并、中心性、查询、
溯源与导出全部由 ``src/semantica_kb.py`` 调用 Semantica 完成。

说明：Semantica 内置 NER 依赖英文 spaCy 模型，对中文通知几乎抽不到实体，
因此这里用标准库 HTMLParser + 规则完成领域抽取，再把结果交给 GraphBuilder。
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .config import OTHER_MAJORS, TOPIC_KEYWORDS

KNOWN_MAJORS = [
    "软件工程", "计算机科学与技术", "人工智能", "网络工程", "数据科学与大数据技术",
    "信息安全", "物联网工程", "电子信息工程", "自动化", "通信工程",
] + OTHER_MAJORS

_BLOCK_TAGS = {"h1", "h2", "h3", "p", "li"}
_SKIP_TAGS = {"nav", "header", "footer", "script", "style", "noscript"}

_FULL_DATE_RE = re.compile(
    r"(?P<year>20\d{2})\s*[年./\-]\s*(?P<month>\d{1,2})\s*[月./\-]\s*(?P<day>\d{1,2})\s*日?"
)
_MONTH_DAY_RE = re.compile(r"(?<![\d年])(?P<month>\d{1,2})\s*月\s*(?P<day>\d{1,2})\s*日")
_TIME_RE = re.compile(r"(?P<hour>\d{1,2})\s*(?:T|[:：时点])\s*(?P<minute>\d{1,2})?")


# ---------------------------------------------------------------------------
# 时间归一化
# ---------------------------------------------------------------------------
def _clean_dt_text(text: str) -> str:
    text = (text or "").replace("　", " ").replace("\xa0", " ")
    text = re.sub(r"[（(]\s*星期[一二三四五六日天]\s*[)）]", " ", text)
    text = re.sub(r"星期[一二三四五六日天]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_datetime(text: str, base_year: int = 2026, end_of_day: bool = False) -> Optional[str]:
    """把中文/ISO 日期时间归一化为 ``YYYY-MM-DDTHH:MM:SS``。

    支持 ``2026年11月15日``、``11月15日前``、``2026-11-15 17:00``、
    ``2026/11/15``、``2026年11月15日17时00分`` 等写法。
    """
    if not text:
        return None
    cleaned = _clean_dt_text(text)
    m = _FULL_DATE_RE.search(cleaned)
    if m:
        year, month, day = int(m.group("year")), int(m.group("month")), int(m.group("day"))
        search_from = m.end()
    else:
        m = _MONTH_DAY_RE.search(cleaned)
        if not m:
            return None
        year, month, day = base_year, int(m.group("month")), int(m.group("day"))
        search_from = m.end()
    hour, minute = (23, 59) if end_of_day else (0, 0)
    # 只在日期后的小窗口里找时间，避免把年份/月份误当成时间。
    window = cleaned[search_from:search_from + 18]
    tm = _TIME_RE.search(window)
    if tm:
        h = int(tm.group("hour"))
        mi = int(tm.group("minute") or 0)
        if 0 <= h <= 23 and 0 <= mi <= 59:
            hour, minute = h, mi
    try:
        return datetime(year, month, day, hour, minute, 0).isoformat(timespec="seconds")
    except ValueError:
        return None


def normalize_deadline(text: str, base_year: int = 2026) -> Optional[str]:
    """截止时间：日期-only 视为当天 23:59（例如“11月15日前”）。"""
    return normalize_datetime(text, base_year=base_year, end_of_day=True)


def format_datetime_cn(iso: Optional[str]) -> str:
    if not iso:
        return "未注明"
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return iso
    return dt.strftime("%Y-%m-%d %H:%M")


# ---------------------------------------------------------------------------
# HTML 解析
# ---------------------------------------------------------------------------
@dataclass
class Block:
    tag: str
    text: str
    index: int
    section: str = ""
    start: int = 0
    end: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {"tag": self.tag, "text": self.text, "index": self.index,
                "section": self.section, "start": self.start, "end": self.end}


class _Collector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: List[str] = []
        self.meta: Dict[str, str] = {}
        self.blocks: List[Block] = []
        self._stack: List[Dict[str, Any]] = []
        self._skip_depth = 0
        self._current_section = ""

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag = tag.lower()
        if tag == "meta":
            attrs_d = {k.lower(): (v or "") for k, v in attrs}
            name = attrs_d.get("name") or attrs_d.get("property") or ""
            if name:
                self.meta[name.lower()] = attrs_d.get("content", "")
            return
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "br":
            if self._stack:
                self._stack[-1]["parts"].append(" ")
            return
        if tag in _BLOCK_TAGS or tag == "title":
            self._stack.append({"tag": tag, "parts": []})

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if tag in _BLOCK_TAGS or tag == "title":
            if self._stack and self._stack[-1]["tag"] == tag:
                self._flush(self._stack.pop())
            else:
                # 容错：关闭一个未匹配的块标签时，回退到最近的同名块。
                for i in range(len(self._stack) - 1, -1, -1):
                    if self._stack[i]["tag"] == tag:
                        node = self._stack.pop(i)
                        self._flush(node)
                        break

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._stack:
            self._stack[-1]["parts"].append(data)

    def _flush(self, node: Dict[str, Any]) -> None:
        text = clean_text("".join(node["parts"]))
        if not text:
            return
        tag = node["tag"]
        if tag == "title":
            self.title_parts.append(text)
            return
        if tag in ("h2", "h3"):
            self._current_section = text
            section = text
        elif tag == "h1":
            section = "标题"
        else:
            section = self._current_section
        self.blocks.append(Block(tag=tag, text=text, index=len(self.blocks), section=section))


def clean_text(text: str) -> str:
    text = (text or "").replace("﻿", "").replace("​", "")
    text = text.replace("　", " ").replace("\xa0", " ")
    text = re.sub(r"[\t\r\n ]+", " ", text)
    return text.strip()


def parse_html(html: str) -> Dict[str, Any]:
    collector = _Collector()
    collector.feed(html)
    collector.close()
    blocks = collector.blocks
    parts: List[str] = []
    cursor = 0
    for b in blocks:
        if parts:
            cursor += 1  # 换行符
        b.start = cursor
        b.end = cursor + len(b.text)
        cursor = b.end
        parts.append(b.text)
    body_text = "\n".join(parts)
    title = _pick_title(collector.title_parts, blocks)
    return {"title": title, "meta": collector.meta, "blocks": blocks, "body_text": body_text}


def _pick_title(title_parts: List[str], blocks: Sequence[Block]) -> str:
    for b in blocks:
        if b.tag == "h1":
            return b.text
    if title_parts:
        raw = title_parts[0]
        return re.split(r"\s*[-_|｜—]\s*", raw, maxsplit=1)[0].strip()
    return ""


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------
@dataclass
class Evidence:
    field: str
    quote: str
    url: str
    location: str
    start: int = 0
    end: int = 0
    value: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"field": self.field, "quote": self.quote, "url": self.url,
                "location": self.location, "start": self.start, "end": self.end,
                "value": self.value}


@dataclass
class Notice:
    notice_id: str
    title: str
    url: str
    source_file: str
    category: str = ""
    organization: str = ""
    posted_at: Optional[str] = None
    posted_text: str = ""
    deadline: Optional[str] = None
    deadline_text: str = ""
    event_time: Optional[str] = None
    event_text: str = ""
    audience: List[str] = field(default_factory=list)
    audience_text: str = ""
    audience_terms: List[str] = field(default_factory=list)
    materials: List[str] = field(default_factory=list)
    materials_text: str = ""
    location: str = ""
    contact: str = ""
    summary: str = ""
    body_text: str = ""
    content_hash: str = ""
    topics: List[str] = field(default_factory=list)
    evidence: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "notice_id": self.notice_id, "title": self.title, "url": self.url,
            "source_file": self.source_file, "category": self.category,
            "organization": self.organization, "posted_at": self.posted_at,
            "posted_text": self.posted_text, "deadline": self.deadline,
            "deadline_text": self.deadline_text, "event_time": self.event_time,
            "event_text": self.event_text, "audience": self.audience,
            "audience_text": self.audience_text, "audience_terms": self.audience_terms,
            "materials": self.materials, "materials_text": self.materials_text,
            "location": self.location, "contact": self.contact,
            "summary": self.summary, "body_text": self.body_text,
            "content_hash": self.content_hash, "topics": self.topics,
            "evidence": self.evidence,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Notice":
        allowed = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in allowed})

    def field_value(self, name: str) -> Any:
        return getattr(self, name, None)


# ---------------------------------------------------------------------------
# 字段抽取
# ---------------------------------------------------------------------------
def _ev(field_name: str, block: Block, url: str, quote: Optional[str] = None,
        value: str = "") -> Evidence:
    q = quote if quote is not None else block.text
    start, end = block.start, block.end
    if quote and quote in block.text:
        offset = block.text.find(quote)
        start = block.start + offset
        end = start + len(quote)
    return Evidence(field=field_name, quote=q, url=url,
                    location=f"{block.tag}[{block.index}]", start=start, end=end, value=value)


def _find_section(blocks: Sequence[Block], keywords: Sequence[str],
                  exclude: Sequence[str] = ()) -> Tuple[Optional[Block], List[Block]]:
    for i, b in enumerate(blocks):
        if b.tag not in ("h2", "h3"):
            continue
        if not any(k in b.text for k in keywords):
            continue
        if any(x in b.text for x in exclude):
            continue
        items: List[Block] = []
        for nb in blocks[i + 1:]:
            if nb.tag in ("h2", "h3"):
                break
            items.append(nb)
        return b, items
    return None, []


def _extract_posted(meta: Dict[str, str], blocks: Sequence[Block], url: str,
                    base_year: int) -> Tuple[Optional[str], str, List[Dict[str, Any]]]:
    for key in ("publishdate", "pubdate", "date", "publish_date", "updated"):
        raw = meta.get(key)
        if raw:
            iso = normalize_datetime(raw, base_year=base_year)
            if iso:
                return iso, raw, [Evidence("posted_at", raw, url, f"meta[name={key}]", value=iso).to_dict()]
    for b in blocks:
        m = re.search(r"(?:发布时间|发布日期|更新时间)[：:]\s*([^　 ]+(?:[日号])?(?:\s*\d{1,2}[:：]\d{2})?)", b.text)
        if m:
            raw = m.group(1)
            iso = normalize_datetime(raw, base_year=base_year)
            if iso:
                return iso, b.text, [_ev("posted_at", b, url, quote=m.group(0), value=iso).to_dict()]
    return None, "", []


def _extract_deadline(blocks: Sequence[Block], url: str, base_year: int
                      ) -> Tuple[Optional[str], str, List[Dict[str, Any]]]:
    deadline_blocks = [b for b in blocks if "截止" in b.text and _FULL_DATE_RE.search(b.text) or
                       ("截止" in b.text and _MONTH_DAY_RE.search(b.text))]
    candidates: List[Block] = deadline_blocks
    if not candidates:
        candidates = [b for b in blocks if re.search(r"(?:请于|须于|务必于).{0,40}?前", b.text)
                      and (_FULL_DATE_RE.search(b.text) or _MONTH_DAY_RE.search(b.text))]
    for b in candidates:
        iso = normalize_deadline(b.text, base_year=base_year)
        if iso:
            return iso, b.text, [_ev("deadline", b, url, value=iso).to_dict()]
    return None, "", []


def _extract_event(blocks: Sequence[Block], url: str, base_year: int
                   ) -> Tuple[Optional[str], str, List[Dict[str, Any]]]:
    for b in blocks:
        if "截止" in b.text or "发布" in b.text:
            continue
        m = re.search(
            r"(?:活动|讲座|比赛|考试|宣讲会|宣讲|双选会|工作坊|实习|项目)时间[：:]\s*([^。；\n]+)", b.text)
        if not m:
            continue
        iso = normalize_datetime(m.group(1), base_year=base_year)
        if iso:
            return iso, b.text, [_ev("event_time", b, url, quote=m.group(0), value=iso).to_dict()]
    return None, "", []


def _extract_audience(blocks: Sequence[Block], url: str) -> Tuple[str, List[str], str, List[Dict[str, Any]]]:
    heading, items = _find_section(blocks, ["对象", "条件", "范围", "面向", "资格"])
    texts: List[str] = []
    evidences: List[Dict[str, Any]] = []
    if heading is not None:
        for b in items:
            if b.tag == "p" and b.text:
                texts.append(b.text)
                evidences.append(_ev("audience", b, url).to_dict())
                if len(texts) >= 2:
                    break
    if not texts:
        for b in blocks:
            m = re.search(r"(?:面向对象|参加对象|参赛对象|申请对象|报名对象|参会对象|征集对象|申报对象)[：:]\s*([^。\n]+)", b.text)
            if m:
                texts.append(m.group(1))
                evidences.append(_ev("audience", b, url, quote=m.group(1)).to_dict())
                break
    audience_text = "；".join(t.strip("；。 ") for t in texts if t.strip("；。 "))
    audience = [x.strip("；。 ") for x in re.split(r"[；;。]", audience_text) if x.strip("；。 ")]
    terms = derive_audience_terms(audience_text)
    return audience_text, audience, "; ".join(terms), evidences


def derive_audience_terms(text: str) -> List[str]:
    text = text or ""
    terms: List[str] = []
    # “推荐免试研究生 / 研究生招生”是项目名称，不代表受众是研究生。
    degree_text = text.replace("推荐免试研究生", "推荐免试").replace("研究生招生", "招生")
    for major in KNOWN_MAJORS:
        if major and major in text and major not in terms:
            terms.append(major)
    if "本科生" in text or "本科" in text:
        terms.append("本科生")
    if "研究生" in degree_text or "硕士" in degree_text or "博士" in degree_text:
        terms.append("研究生")
    for grade in ("大一", "大二", "大三", "大四"):
        if grade in text:
            terms.append(grade)
    for m in re.findall(r"20\d{2}级", text):
        if m not in terms:
            terms.append(m)
    for m in re.findall(r"20\d{2}届", text):
        if m not in terms:
            terms.append(m)
    if any(k in text for k in ("全体", "全校", "各学院", "所有")):
        terms.append("全体学生")
    if "家庭经济困难" in text:
        terms.append("家庭经济困难学生")
    # 去重并保持顺序
    seen: set[str] = set()
    out: List[str] = []
    for t in terms:
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def clean_material(item: str) -> str:
    s = (item or "").strip().strip("。；;，, ")
    s = re.sub(r"^\s*(?:\d+[.、)]|[（(]\d+[)）]|[①-⑩])\s*", "", s)
    s = s.strip("《》“”\"'‘’ ")
    s = re.sub(r"（[^）]*）|\([^)]*\)", "", s)
    s = s.strip("《》“”\"'‘’ 。；;，, ")
    return re.sub(r"\s+", " ", s).strip()


def _split_material_item(text: str) -> List[str]:
    text = text.strip().strip("。；; ")
    if not text or re.search(r"无需|不需要|不需|不提交|无材料|没有材料", text):
        return []
    quoted = re.findall(r"《([^》]{2,60})》", text)
    if len(quoted) >= 2:
        return quoted
    cleaned = clean_material(text)
    if cleaned in {"无", "无需", "无材料", "略"} or len(cleaned) < 2:
        return []
    return [cleaned]


def _extract_materials(blocks: Sequence[Block], url: str) -> Tuple[List[str], str, List[Dict[str, Any]]]:
    heading, items = _find_section(blocks, ["材料", "资料"], exclude=["材料要求及说明"])
    raw: List[Tuple[str, Block]] = []
    evidences: List[Dict[str, Any]] = []
    skip_materials = False
    if heading is not None:
        for b in items:
            if b.tag == "li":
                raw.append((b.text, b))
            elif b.tag == "p":
                if re.search(r"无需|不需要|不需提交|不再接受|无材料", b.text):
                    skip_materials = True
                    evidences.append(_ev("materials", b, url, quote=b.text).to_dict())
                    continue
                m = re.search(r"(?:材料|资料)[：:]\s*(.+)", b.text)
                if m:
                    raw.append((m.group(1), b))
                elif len(b.text) <= 80 and not b.text.endswith("。") and "请" not in b.text:
                    raw.append((b.text, b))
    if not raw and not skip_materials:
        for b in blocks:
            m = re.search(r"(?:报名|提交|申请|申报|需准备|携带)(?:材料|资料)[：:]\s*(.+)", b.text)
            if m:
                raw.append((m.group(1), b))
                break
    materials: List[str] = []
    seen: set[str] = set()
    for text, b in raw:
        for name in _split_material_item(text):
            if name and name not in seen:
                seen.add(name)
                materials.append(name)
            if name:
                evidences.append(_ev("materials", b, url, quote=b.text, value=name).to_dict())
    if skip_materials:
        materials = []
    materials_text = "、".join(materials)
    return materials, materials_text, evidences


def _extract_location(blocks: Sequence[Block], url: str) -> Tuple[str, List[Dict[str, Any]]]:
    for b in blocks:
        m = re.search(r"(?:活动地点|讲座地点|考试地点|举办地点|报到地点|地点)[：:]\s*([^。\n]+)", b.text)
        if m:
            value = m.group(1).strip("。； ")
            return value, [_ev("location", b, url, quote=m.group(1).strip(), value=value).to_dict()]
    return "", []


def _extract_contact(blocks: Sequence[Block], url: str) -> Tuple[str, List[Dict[str, Any]]]:
    # 优先真实的联系人/电话行，避免把“发送至联系邮箱”这类正文误当联系方式。
    for b in blocks:
        if re.search(r"联系人[：:]|咨询电话[：:]|联系电话[：:]", b.text):
            return b.text, [_ev("contact", b, url).to_dict()]
    for b in blocks:
        if "发送至" in b.text or "交至" in b.text:
            continue
        if re.search(r"(?:电话|邮箱|电子邮件)[：:]", b.text):
            return b.text, [_ev("contact", b, url).to_dict()]
    return "", []


def _extract_organization(meta: Dict[str, str], blocks: Sequence[Block], publisher: str,
                          url: str) -> Tuple[str, List[Dict[str, Any]]]:
    if publisher:
        return publisher, [Evidence("organization", publisher, url, "sources.json:publisher",
                                    value=publisher).to_dict()]
    for key in ("publisher", "source", "author"):
        if meta.get(key):
            return meta[key], [Evidence("organization", meta[key], url, f"meta[name={key}]").to_dict()]
    for b in blocks:
        m = re.search(r"(?:发布单位|主办单位|来源)[：:]\s*([^　 \n。]+)", b.text)
        if m:
            return m.group(1), [_ev("organization", b, url, quote=m.group(0)).to_dict()]
    return "", []


def _extract_summary(blocks: Sequence[Block], url: str) -> Tuple[str, List[Dict[str, Any]]]:
    for b in blocks:
        if b.tag != "p":
            continue
        if "发布" in b.text or "来源" in b.text:
            continue
        if len(b.text) < 15:
            continue
        if re.search(r"(截止|材料|对象|地点|联系人)[：:]", b.text):
            continue
        summary = b.text if len(b.text) <= 220 else b.text[:220] + "…"
        return summary, [_ev("summary", b, url, quote=b.text).to_dict()]
    return "", []


def infer_topics(title: str, summary: str, category: str) -> List[str]:
    scores: Dict[str, float] = {}
    if category:
        scores[category] = scores.get(category, 0) + 2.0
    for topic, keywords in TOPIC_KEYWORDS.items():
        for kw in keywords:
            if kw and kw in (title or ""):
                scores[topic] = scores.get(topic, 0) + 3.0
            if kw and kw in (summary or ""):
                scores[topic] = scores.get(topic, 0) + 1.0
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    topics: List[str] = []
    for topic, _ in ordered:
        if topic not in topics:
            topics.append(topic)
    if category and category not in topics:
        topics.insert(0, category)
    return topics[:3]


def extract_notice(path: str | Path, url: str, source_id: Optional[str] = None,
                   category: str = "", publisher: str = "",
                   source_file: Optional[str] = None,
                   base_year: int = 2026) -> Notice:
    path = Path(path)
    html = path.read_text(encoding="utf-8-sig", errors="replace")
    parsed = parse_html(html)
    blocks: Sequence[Block] = parsed["blocks"]
    meta: Dict[str, str] = parsed["meta"]
    sid = source_id or path.stem
    display_source = source_file or str(path).replace("\\", "/")

    title = parsed["title"] or path.stem
    title_block = next((b for b in blocks if b.tag == "h1"), None)
    evidence: Dict[str, List[Dict[str, Any]]] = {}
    if title_block:
        evidence["title"] = [_ev("title", title_block, url, quote=title_block.text).to_dict()]
    else:
        evidence["title"] = [Evidence("title", title, url, "title").to_dict()]

    posted_at, posted_text, posted_ev = _extract_posted(meta, blocks, url, base_year)
    if posted_ev:
        evidence["posted_at"] = posted_ev
    deadline, deadline_text, deadline_ev = _extract_deadline(blocks, url, base_year)
    if deadline_ev:
        evidence["deadline"] = deadline_ev
    event_time, event_text, event_ev = _extract_event(blocks, url, base_year)
    if event_ev:
        evidence["event_time"] = event_ev
    audience_text, audience, audience_terms_text, audience_ev = _extract_audience(blocks, url)
    if audience_ev:
        evidence["audience"] = audience_ev
    materials, materials_text, material_ev = _extract_materials(blocks, url)
    if material_ev:
        evidence["materials"] = material_ev
    location, location_ev = _extract_location(blocks, url)
    if location_ev:
        evidence["location"] = location_ev
    contact, contact_ev = _extract_contact(blocks, url)
    if contact_ev:
        evidence["contact"] = contact_ev
    organization, org_ev = _extract_organization(meta, blocks, publisher, url)
    if org_ev:
        evidence["organization"] = org_ev
    summary, summary_ev = _extract_summary(blocks, url)
    if summary_ev:
        evidence["summary"] = summary_ev

    topics = infer_topics(title, summary, category)
    body_text = parsed["body_text"]
    content_hash = hashlib.sha256(
        re.sub(r"\s+", " ", body_text).strip().encode("utf-8")
    ).hexdigest()

    return Notice(
        notice_id=sid, title=title, url=url, source_file=display_source,
        category=category, organization=organization,
        posted_at=posted_at, posted_text=posted_text,
        deadline=deadline, deadline_text=deadline_text,
        event_time=event_time, event_text=event_text,
        audience=audience, audience_text=audience_text,
        audience_terms=derive_audience_terms(audience_text),
        materials=materials, materials_text=materials_text,
        location=location, contact=contact, summary=summary,
        body_text=body_text, content_hash=content_hash, topics=topics,
        evidence=evidence,
    )


def extract_all(pages_dir: str | Path, sources: Sequence[Dict[str, Any]],
                source_prefix: str = "", base_year: int = 2026
                ) -> Tuple[List[Notice], List[Dict[str, Any]]]:
    """批量抽取；单文件失败不中断，返回 (notices, errors)。"""
    pages_dir = Path(pages_dir)
    notices: List[Notice] = []
    errors: List[Dict[str, Any]] = []
    for src in sources:
        path = pages_dir / src.get("file", "")
        try:
            display = (Path(source_prefix) / src.get("file", "")).as_posix() if source_prefix else path.as_posix()
            notices.append(extract_notice(
                path, url=src.get("url", ""), source_id=src.get("id"),
                category=src.get("category", ""), publisher=src.get("publisher", ""),
                source_file=display, base_year=base_year,
            ))
        except Exception as exc:  # noqa: BLE001 - 单条失败不阻断批处理
            errors.append({"file": str(path), "id": src.get("id"), "error": f"{type(exc).__name__}: {exc}"})
    return notices, errors


# ---------------------------------------------------------------------------
# Semantica 兼容的实体/关系
# ---------------------------------------------------------------------------
def _first_evidence(notice: Notice, field_name: str) -> Dict[str, Any]:
    rows = notice.evidence.get(field_name) or []
    return rows[0] if rows else {}


def _meta(notice: Notice, field_name: str, quote: Optional[str] = None) -> Dict[str, Any]:
    ev = _first_evidence(notice, field_name)
    return {
        "source": notice.source_file,
        "url": notice.url,
        "page": 1,
        "section": field_name,
        "quote": quote if quote is not None else (ev.get("quote") or ""),
        "location": ev.get("location") or "",
        "posted_at": notice.posted_at or "",
        "category": notice.category,
    }


def notice_to_entities(notice: Notice) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """把一条通知转换为 GraphBuilder 需要的 entities / relationships。"""
    entities: List[Dict[str, Any]] = []
    relationships: List[Dict[str, Any]] = []

    def entity(eid: str, name: str, etype: str, confidence: float,
               field_name: str, quote: Optional[str] = None,
               extra: Optional[Dict[str, Any]] = None) -> None:
        md = _meta(notice, field_name, quote=quote)
        if extra:
            md.update(extra)
        entities.append({"id": eid, "name": name, "type": etype,
                         "confidence": confidence, "metadata": md})

    def relation(target: str, rtype: str, confidence: float, field_name: str,
                 quote: Optional[str] = None) -> None:
        md = _meta(notice, field_name, quote=quote)
        relationships.append({"source": notice.notice_id, "target": target, "type": rtype,
                              "confidence": confidence, "metadata": md})

    entity(notice.notice_id, notice.title, "NOTICE", 0.99, "title")
    # 截止时间节点的 name 必须带 notice_id：GraphBuilder 的相似度合并会把
    # 不同通知中相近的日期（如 2026-11-20 / 2026-11-22）误判为同一实体。
    deadline_name = (f"{notice.notice_id} 截止 "
                     f"{format_datetime_cn(notice.deadline)}")
    entity(f"deadline:{notice.notice_id}", deadline_name,
           "DEADLINE", 0.98, "deadline", extra={"deadline": notice.deadline or ""})
    relation(f"deadline:{notice.notice_id}", "DUE_AT", 0.98, "deadline")

    if notice.organization:
        oid = f"org:{notice.organization}"
        entity(oid, notice.organization, "ORGANIZATION", 0.92, "organization")
        relation(oid, "PUBLISHED_BY", 0.92, "organization")

    terms = notice.audience_terms or derive_audience_terms(notice.audience_text)
    for term in terms:
        aid = f"aud:{term}"
        entity(aid, term, "AUDIENCE", 0.90, "audience")
        relation(aid, "FOR_AUDIENCE", 0.90, "audience")

    for material in notice.materials:
        name = clean_material(material)
        if not name:
            continue
        mid = f"mat:{name}"
        entity(mid, name, "MATERIAL", 0.94, "materials", quote=material)
        relation(mid, "REQUIRES", 0.94, "materials", quote=material)

    for topic in notice.topics:
        tid = f"topic:{topic}"
        entity(tid, topic, "TOPIC", 0.86, "summary", quote=topic)
        relation(tid, "ABOUT", 0.86, "summary", quote=topic)

    return entities, relationships


def build_all_entities(notices: Sequence[Notice]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    entities: List[Dict[str, Any]] = []
    relationships: List[Dict[str, Any]] = []
    for notice in notices:
        e, r = notice_to_entities(notice)
        entities.extend(e)
        relationships.extend(r)
    return entities, relationships
