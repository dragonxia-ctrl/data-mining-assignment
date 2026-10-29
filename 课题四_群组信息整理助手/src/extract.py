# -*- coding: utf-8 -*-
"""群聊领域抽取：解析、脱敏、别名规范化、字段与状态识别。

设计说明
--------
Semantica 的内置 NER 依赖 spaCy 英文模型，本机没有中文模型，直接对中文群聊
抽取会得到空结果。因此领域抽取由本模块的规则/词表完成，输出 Semantica
兼容的 entities / relationships；图的构建、实体合并、中心性、查询、溯源
仍全部交给 Semantica。
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# 领域词表
# ---------------------------------------------------------------------------
BOOK_ALIASES: Dict[str, List[str]] = {
    "高等数学上册": ["高等数学上册", "高等数学 上册", "高数上册", "高数上", "高数（上）", "高数(上)"],
    "高等数学下册": ["高等数学下册", "高数下册", "高数下"],
    "线性代数": ["线性代数", "线代"],
    "概率论与数理统计": ["概率论与数理统计", "概率统计", "概率论", "概统"],
    "大学物理": ["大学物理", "大物"],
    "数据结构": ["数据结构"],
    "考研英语真题": ["考研英语真题", "英语真题"],
    "计算机网络": ["计算机网络", "计网"],
    "马克思主义基本原理": ["马克思主义基本原理", "马原"],
    "管理学原理": ["管理学原理", "管理学"],
}

GOODS = [
    "自行车", "台灯", "吹风机", "收纳箱", "电饭煲", "键盘", "显示器", "吉他",
    "篮球", "行李箱", "计算器", "耳机", "电风扇", "小冰箱", "打印机", "插座",
    "洗衣机", "书架", "床垫",
]

JOB_ALIASES: Dict[str, List[str]] = {
    "前端开发实习生": ["前端开发实习生", "前端实习生"],
    "运营实习生": ["运营实习生"],
    "校园大使": ["校园大使"],
    "兼职家教": ["兼职家教", "家教"],
    "数据分析实习生": ["数据分析实习生"],
    "新媒体运营兼职": ["新媒体运营兼职", "新媒体运营"],
}

ACTIVITY_ALIASES: Dict[str, List[str]] = {
    "中秋读书分享会": ["中秋读书分享会", "读书会"],
    "校园编程马拉松": ["校园编程马拉松", "编程马拉松"],
    "求职经验分享会": ["求职经验分享会"],
    "开源技术分享会": ["开源技术分享会"],
    "英语角": ["英语角"],
}

GROUP_ALIASES: Dict[str, List[str]] = {
    "打印纸拼单": ["打印纸拼单", "打印纸"],
    "奶茶拼单": ["奶茶拼单", "奶茶"],
    "洗衣液拼单": ["洗衣液拼单", "洗衣液"],
}

LOCATIONS = [
    "图书馆三楼报告厅", "创新创业中心", "教学楼B203", "教学楼A101",
    "图书馆一楼", "图书馆", "东区3号楼", "东区", "西区宿舍", "西区",
    "北区宿舍", "北区", "南门", "三食堂", "菜鸟驿站", "线上", "腾讯会议",
]

DEMAND_RE = re.compile(r"求购|收一个|收个|蹲一本|求一本|有没有人出|有人出[^，。]{0,12}吗|谁有[^，。]{0,12}闲置|想收")
JOB_RE = re.compile(r"招聘|招兼职|招人|实习生|兼职|岗位|薪资|公司[:：]|日结|简历|家教")
ACTIVITY_RE = re.compile(r"活动|讲座|分享会|马拉松|读书会|英语角|报名|时间[:：]|地点[:：]")
GROUP_RE = re.compile(r"拼单|拼团|成团|还差\s*\d+\s*人|每人|一起买")
SELL_RE = re.compile(r"出|卖|转|闲置|清仓|甩")

COMMENT_RE = re.compile(r"还在|快出|要出|可以刀|可小刀|急出|可以试|可试|可以出|还在的|价格可谈|有需要|谢谢|恭喜")
COMMENT_JOB_RE = re.compile(r"还在|还有名额|欢迎投递|可以报名|还可|名额")
COMMENT_ACT_RE = re.compile(r"还有名额|名额有限|报名还可以|抓紧|听起来|开始报名")
COMMENT_GROUP_RE = re.compile(r"还差|人齐|报名")

CONDITION_RE = re.compile(r"全新|九五成新|九成新|九成|八成新|八成|七成新|七成|六成新|六成|五成新|五成")
NOTES_RE = re.compile(r"有少量笔记|少量笔记|有笔记|无笔记|重点笔记|笔记很全|有重点笔记")

PRICE_RE = re.compile(r"[¥￥]\s*(\d+(?:\.\d+)?)|(?<![\d.])(\d+(?:\.\d+)?)\s*(?:元|块钱|块)(?!\s*(?:/|每)?\s*(?:天|小时|时|次|一次))")
PRICE_SIMPLE_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?=出|拿走|包邮)")
SALARY_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*[-~到]\s*(\d+(?:\.\d+)?)\s*[kK]"
    r"|(\d+(?:\.\d+)?)\s*[kK]\b"
    r"|(\d+(?:\.\d+)?)\s*元\s*/\s*(天|小时|时)"
    r"|(\d+(?:\.\d+)?)\s*元\s*(一次|每小时|每天)"
    r"|(日结|月结)"
)
HEADCOUNT_RE = re.compile(r"(?:招|招聘)?\s*(\d+)\s*人")
DEADLINE_RE = re.compile(r"截止(?:时间)?[:：]?\s*(\d{1,2}月\d{1,2}日|\d{4}-\d{2}-\d{2})")
COMPANY_RE = re.compile(r"公司[:：]\s*([^，。,\s]+)")
EVENT_TIME_RE = re.compile(r"时间[:：]\s*([^，。,\n]+)")
EVENT_LOCATION_RE = re.compile(r"地点[:：]\s*([^，。,\n]+)")
GROUP_MISSING_RE = re.compile(r"还差\s*(\d+)\s*人")
EDITION_RE = re.compile(r"(同济)?\s*第\s*([一二三四五六七八九十\d])\s*版")

PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
WECHAT_RE = re.compile(r"((?:微信|weixin|WeChat|wechat|vx|VX|wx|WX)\s*[:：]?\s*)([A-Za-z][-_A-Za-z0-9]{4,19})")
QQ_RE = re.compile(r"((?:QQ|qq|扣扣)\s*[:：]?\s*)(\d{5,11})")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
AT_RE = re.compile(r"@([一-鿿A-Za-z0-9_]{1,20})")

CHAT_LINE_RE = re.compile(
    r"^\s*\[?(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2})\]?\s+(.{1,30}?)[：:]\s*(.*?)\s*$"
)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class RawMessage:
    timestamp: str
    sender: str
    text: str
    line_no: int
    source_file: str = ""


@dataclass
class ItemMention:
    canonical: str
    kind: str                     # book / goods / job / activity / group
    alias: str
    edition: str = ""
    price: Optional[float] = None
    price_text: str = ""
    condition: str = ""
    notes: str = ""
    segment: str = ""

    @property
    def title(self) -> str:
        return f"{self.canonical} {self.edition}".strip() if self.edition else self.canonical

    def to_dict(self) -> Dict[str, Any]:
        return {
            "canonical": self.canonical, "kind": self.kind, "alias": self.alias,
            "edition": self.edition, "title": self.title, "price": self.price,
            "price_text": self.price_text, "condition": self.condition,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------
def parse_chat_line(line: str, line_no: int = 0, source_file: str = "") -> Optional[RawMessage]:
    """解析一行，支持 ``[2026-09-03 10:12] 昵称: 内容`` 与无方括号格式。"""
    m = CHAT_LINE_RE.match(line)
    if not m:
        return None
    date_s, time_s, sender, text = m.groups()
    timestamp = f"{date_s} {time_s}"
    try:
        datetime.strptime(timestamp, "%Y-%m-%d %H:%M")
    except ValueError:
        return None
    sender = sender.strip()
    text = text.strip()
    if not sender or not text:
        return None
    return RawMessage(timestamp=timestamp, sender=sender, text=text,
                      line_no=line_no, source_file=source_file)


def parse_chat_text(text: str, source_file: str = "") -> Tuple[List[RawMessage], List[Dict[str, Any]]]:
    messages: List[RawMessage] = []
    errors: List[Dict[str, Any]] = []
    for i, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        msg = parse_chat_line(line, line_no=i, source_file=source_file)
        if msg is None:
            errors.append({"line_no": i, "line": line[:120], "reason": "无法识别为聊天记录行"})
        else:
            messages.append(msg)
    return messages, errors


def parse_chat_file(path: Path) -> Tuple[List[RawMessage], List[Dict[str, Any]]]:
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    return parse_chat_text(text, source_file=path.name)


# ---------------------------------------------------------------------------
# 隐私脱敏
# ---------------------------------------------------------------------------
def hash_sender(raw_name: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}|{raw_name}".encode("utf-8")).hexdigest()[:16]


def alias_name(index: int) -> str:
    """0 -> 用户A, 25 -> 用户Z, 26 -> 用户AA。"""
    if index < 0:
        index = 0
    letters = ""
    n = index
    while True:
        letters = chr(ord("A") + n % 26) + letters
        n = n // 26 - 1
        if n < 0:
            break
    return f"用户{letters}"


def mask_text(text: str, alias_lookup: Optional[Dict[str, str]] = None) -> Tuple[str, Dict[str, int]]:
    """手机号 / 微信 / QQ / 邮箱 / @昵称 打码。返回脱敏文本与计数。"""
    counts = {"phone": 0, "wechat": 0, "qq": 0, "email": 0, "mention": 0}
    alias_lookup = alias_lookup or {}

    def _phone(m: re.Match) -> str:
        counts["phone"] += 1
        s = m.group(1)
        return f"{s[:3]}****{s[-4:]}"

    text = PHONE_RE.sub(_phone, text)

    def _wechat(m: re.Match) -> str:
        counts["wechat"] += 1
        return f"{m.group(1)}***"

    text = WECHAT_RE.sub(_wechat, text)

    def _qq(m: re.Match) -> str:
        counts["qq"] += 1
        return f"{m.group(1)}***"

    text = QQ_RE.sub(_qq, text)

    def _email(m: re.Match) -> str:
        counts["email"] += 1
        return "***@***"

    text = EMAIL_RE.sub(_email, text)

    def _mention(m: re.Match) -> str:
        counts["mention"] += 1
        name = m.group(1)
        return f"@{alias_lookup.get(name, '某用户')}"

    text = AT_RE.sub(_mention, text)
    return text, counts


def extract_contact_labels(masked_text: str) -> str:
    labels: List[str] = []
    if "微信" in masked_text or re.search(r"\bvx\b", masked_text, re.I):
        labels.append("微信")
    if re.search(r"QQ|qq", masked_text):
        labels.append("QQ")
    if re.search(r"1\d{2}\*{4}\d{4}", masked_text):
        labels.append("手机")
    return "/".join(labels)


# ---------------------------------------------------------------------------
# 别名与物品提及
# ---------------------------------------------------------------------------
def _build_mention_index() -> List[Tuple[str, str, str]]:
    rows: List[Tuple[str, str, str]] = []
    for canonical, aliases in BOOK_ALIASES.items():
        for a in aliases:
            rows.append((a, canonical, "book"))
    for g in GOODS:
        rows.append((g, g, "goods"))
    for canonical, aliases in JOB_ALIASES.items():
        for a in aliases:
            rows.append((a, canonical, "job"))
    for canonical, aliases in ACTIVITY_ALIASES.items():
        for a in aliases:
            rows.append((a, canonical, "activity"))
    for canonical, aliases in GROUP_ALIASES.items():
        for a in aliases:
            rows.append((a, canonical, "group"))
    # 长别名优先，避免“高数上册”被“高数上”截断
    rows.sort(key=lambda x: (-len(x[0]), x[0]))
    return rows


MENTION_INDEX = _build_mention_index()


def _cn_number(s: str) -> int:
    mapping = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
               "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    if s.isdigit():
        return int(s)
    return mapping.get(s, 0)


def parse_edition(text: str) -> str:
    m = EDITION_RE.search(text or "")
    if not m:
        return ""
    publisher = "同济" if m.group(1) else ""
    num = _cn_number(m.group(2))
    if not num:
        return ""
    return f"{publisher}第{num}版"


def parse_price(text: str) -> Tuple[Optional[float], str]:
    m = PRICE_RE.search(text or "")
    if m:
        raw = m.group(1) or m.group(2)
        price = float(raw)
        price_text = m.group(0).strip()
        return price, price_text
    m = PRICE_SIMPLE_RE.search(text or "")
    if m:
        price = float(m.group(1))
        return price, f"{m.group(1)}元"
    return None, ""


def parse_condition(text: str) -> Tuple[str, str]:
    cond = ""
    m = CONDITION_RE.search(text or "")
    if m:
        c = m.group(0)
        if c == "九五成新":
            cond = "九五成新"
        elif c.startswith("全新"):
            cond = "全新"
        elif "九成" in c:
            cond = "九成新"
        elif "八成" in c:
            cond = "八成新"
        elif "七成" in c:
            cond = "七成新"
        elif "六成" in c:
            cond = "六成新"
        elif "五成" in c:
            cond = "五成新"
        else:
            cond = c
    notes = ""
    n = NOTES_RE.search(text or "")
    if n:
        notes = n.group(0)
    return cond, notes


def parse_location(text: str) -> str:
    for loc in LOCATIONS:
        if loc in (text or ""):
            return loc
    return ""


def _segments(text: str) -> List[str]:
    return [s for s in re.split(r"[，,。；;！!？?\n]", text or "") if s.strip()]


def _segment_for(text: str, start: int) -> str:
    pos = 0
    for seg in _segments(text):
        idx = text.find(seg, pos)
        if idx < 0:
            continue
        if idx <= start < idx + len(seg):
            return seg
        pos = idx + len(seg)
    return text


def extract_item_mentions(text: str) -> List[ItemMention]:
    """从一句话中找出所有领域物品/岗位/活动/拼单提及。"""
    text = text or ""
    spans: List[Tuple[int, int, str, str, str]] = []
    occupied: List[Tuple[int, int]] = []
    for alias, canonical, kind in MENTION_INDEX:
        start = 0
        while True:
            idx = text.find(alias, start)
            if idx < 0:
                break
            end = idx + len(alias)
            if not any(idx < e and end > s for s, e in occupied):
                spans.append((idx, end, canonical, kind, alias))
                occupied.append((idx, end))
            start = idx + 1
    spans.sort(key=lambda x: x[0])

    mentions: List[ItemMention] = []
    seen: set = set()
    for idx, end, canonical, kind, alias in spans:
        if canonical in seen:
            continue
        seen.add(canonical)
        seg = _segment_for(text, idx)
        if kind == "book":
            edition = parse_edition(text)
        else:
            edition = ""
        price = None
        price_text = ""
        cond = ""
        notes = ""
        if len(spans) == 1:
            price, price_text = parse_price(text)
            cond, notes = parse_condition(text)
        else:
            price, price_text = parse_price(seg)
            cond, notes = parse_condition(seg)
            if price is None and len([s for s in spans if s[2] == canonical]) == 1:
                price, price_text = parse_price(text)
                if not cond:
                    cond, notes = parse_condition(text)
        mentions.append(ItemMention(
            canonical=canonical, kind=kind, alias=alias, edition=edition,
            price=price, price_text=price_text, condition=cond, notes=notes,
            segment=seg,
        ))
    return mentions


def canonicalize_query(query: str) -> Tuple[str, List[str]]:
    """把查询中的别名替换成规范名，返回 (扩展查询, 命中规范名)。"""
    q = query or ""
    hits: List[str] = []
    # 长别名优先替换
    for alias, canonical, _kind in MENTION_INDEX:
        if alias in q:
            if canonical not in hits:
                hits.append(canonical)
            q = q.replace(alias, canonical)
    return q, hits


def normalize_item_name(raw: str) -> Tuple[str, str]:
    """返回 (规范名, 版次)。无法识别时返回清洗后的原串。"""
    mentions = extract_item_mentions(raw)
    if mentions:
        m = mentions[0]
        return m.title, m.edition
    cleaned = re.sub(r"^(?:出|卖|转|求购|收)\s*", "", (raw or "").strip())
    cleaned = re.sub(r"^[一本个台张把件辆套]\s*", "", cleaned)
    return cleaned[:30], ""


# ---------------------------------------------------------------------------
# 状态识别
# ---------------------------------------------------------------------------
STATUS_RULES: List[Tuple[str, re.Pattern]] = [
    ("reserved", re.compile(r"已定|已订|被预定|预定了|有人要了")),
    ("full", re.compile(r"已招满|招满了|招满|满员|已满|招到人了")),
    ("closed", re.compile(r"已结束|活动结束|结束了|报名已截止|截止报名了")),
    ("sold", re.compile(r"(?<!恭喜)(?<!祝贺)(?:(?:已|已经|刚刚|刚|都|也)\s*)?(?:出掉|出了|卖掉了|卖了|已出|已卖|售罄|卖完)")),
]


def detect_status(text: str) -> Optional[Dict[str, str]]:
    t = (text or "").strip()
    if not t:
        return None
    # 疑问句不当作状态更新
    if re.search(r"(吗|呢)[？?]?$", t) or t.endswith("？") or t.endswith("?"):
        return None
    # “快出了 / 要出了 / 准备出了”是将来时，不当作已完成
    if re.search(r"(?:快|要|将|马上|准备|即将)\s*(?:出|卖)", t):
        return None
    for status, pattern in STATUS_RULES:
        m = pattern.search(t)
        if m:
            return {"status": status, "phrase": m.group(0).strip()}
    return None


# ---------------------------------------------------------------------------
# 字段抽取与分类
# ---------------------------------------------------------------------------
def parse_salary(text: str) -> str:
    m = SALARY_RE.search(text or "")
    if not m:
        return ""
    return m.group(0).strip()


def _is_demand(text: str) -> bool:
    return bool(DEMAND_RE.search(text or ""))


def _is_job(text: str) -> bool:
    return bool(JOB_RE.search(text or ""))


def _is_activity(text: str) -> bool:
    return bool(ACTIVITY_RE.search(text or ""))


def _is_group(text: str) -> bool:
    return bool(GROUP_RE.search(text or ""))


def _has_sell_verb(text: str) -> bool:
    return bool(SELL_RE.search(text or ""))


def extract_fields(text: str) -> Dict[str, Any]:
    """对单条（已脱敏）消息抽取所有字段。"""
    text = text or ""
    status = detect_status(text)
    mentions = extract_item_mentions(text)
    price, price_text = parse_price(text)
    condition, notes = parse_condition(text)
    location = parse_location(text)
    salary = parse_salary(text)
    company = (COMPANY_RE.search(text).group(1).strip() if COMPANY_RE.search(text) else "")
    headcount = None
    mh = HEADCOUNT_RE.search(text)
    if mh and "还差" not in text:
        try:
            headcount = int(mh.group(1))
        except ValueError:
            headcount = None
    deadline = (DEADLINE_RE.search(text).group(1) if DEADLINE_RE.search(text) else "")
    event_time = (EVENT_TIME_RE.search(text).group(1).strip() if EVENT_TIME_RE.search(text) else "")
    event_location = (EVENT_LOCATION_RE.search(text).group(1).strip() if EVENT_LOCATION_RE.search(text) else "")
    missing = None
    mg = GROUP_MISSING_RE.search(text)
    if mg:
        try:
            missing = int(mg.group(1))
        except ValueError:
            missing = None
    contact = extract_contact_labels(text)
    return {
        "status": status,
        "status_intent": status["status"] if status else "",
        "status_phrase": status["phrase"] if status else "",
        "mentions": mentions,
        "item_name": mentions[0].title if mentions else "",
        "price": price,
        "price_text": price_text,
        "condition": condition,
        "notes": notes,
        "location": location,
        "salary": salary,
        "company": company,
        "headcount": headcount,
        "deadline": deadline,
        "event_time": event_time,
        "event_location": event_location,
        "missing": missing,
        "contact": contact,
        "sell_verb": _has_sell_verb(text),
        "demand": _is_demand(text),
        "job": _is_job(text),
        "activity": _is_activity(text),
        "group": _is_group(text),
    }


def detect_category(text: str, fields: Dict[str, Any]) -> str:
    t = text or ""
    status = fields.get("status")
    price = fields.get("price")
    mentions = fields.get("mentions") or []
    kinds = {m.kind for m in mentions}
    if status and price is None:
        return "状态"
    if fields.get("demand"):
        return "求购"
    if fields.get("job") and ("job" in kinds or "招聘" in t or "招" in t):
        return "招聘"
    if fields.get("activity") and ("activity" in kinds or "活动" in t):
        return "活动"
    if fields.get("group") and ("group" in kinds or "拼单" in t):
        return "拼单"
    if "book" in kinds and (price is not None or fields.get("sell_verb")):
        return "二手书"
    if "goods" in kinds and (price is not None or fields.get("sell_verb")):
        return "二手物品"
    if "job" in kinds:
        return "招聘"
    if "activity" in kinds:
        return "活动"
    if "group" in kinds:
        return "拼单"
    if status:
        return "状态"
    if fields.get("sell_verb") and ("book" in kinds or "goods" in kinds):
        return "二手物品"
    return "闲聊"


def is_listing_message(text: str, category: str, fields: Dict[str, Any]) -> bool:
    if category in ("状态", "求购", "闲聊"):
        return False
    if not fields.get("mentions"):
        return False
    t = text or ""
    if category in ("二手书", "二手物品"):
        if fields.get("price") is not None:
            return True
        return bool(fields.get("sell_verb")) and not COMMENT_RE.search(t)
    if category == "招聘":
        has_fields = any(fields.get(k) for k in ("salary", "headcount", "deadline", "company"))
        return bool(has_fields) and not COMMENT_JOB_RE.search(t)
    if category == "活动":
        if fields.get("event_time") or fields.get("event_location"):
            return True
        return ("报名" in t) and not COMMENT_ACT_RE.search(t)
    if category == "拼单":
        return bool(fields.get("price") is not None or "每人" in t or "成团" in t)
    return False


def extract_message(text: str, timestamp: str = "", sender_alias: str = "") -> Dict[str, Any]:
    """完整抽取一条消息，返回可入库的扁平字典。"""
    fields = extract_fields(text)
    category = detect_category(text, fields)
    listing = is_listing_message(text, category, fields)
    mentions = fields.get("mentions") or []
    items = [m.to_dict() for m in mentions]
    fields.update({
        "category": category,
        "listing": listing,
        "items": items,
        "timestamp": timestamp,
        "sender_alias": sender_alias,
    })
    return fields


def edition_compatible(a: str, b: str) -> bool:
    if not a or not b:
        return True
    return a == b


def item_group_key(category: str, canonical: str, edition: str) -> str:
    group_category = category
    if category in ("二手书", "二手物品"):
        group_category = "物品"
    return f"{group_category}|{canonical}|{edition or '-'}"


def seller_item_key(category: str, canonical: str, edition: str) -> str:
    base = f"{canonical} {edition}".strip() if edition else canonical
    return f"{category}|{base}"
