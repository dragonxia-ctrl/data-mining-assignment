# -*- coding: utf-8 -*-
"""领域业务层：状态匹配、在售列表、筛选、搜索、导出、统计、消息草稿。

知识读取全部走 SemanticaKB（GraphBuilder 产出的 kg.json + ContextGraph）。
SQLite 只负责消息、状态事件和待确认队列。
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .extract import (
    BOOK_ALIASES, JOB_ALIASES, ACTIVITY_ALIASES, GROUP_ALIASES,
    canonicalize_query, detect_status, edition_compatible, extract_item_mentions,
    normalize_item_name, parse_edition,
)
from .semantica_kb import SemanticaKB
from .store import ChatStore

ACTIVE_STATUSES = {"available"}
ITEM_CATEGORIES = ["二手书", "二手物品", "招聘", "活动", "拼单"]
ALL_CATEGORIES = ITEM_CATEGORIES + ["求购", "状态", "闲聊"]

STATUS_FILTER_ALIASES = {
    "在售": "available", "在招": "available", "报名中": "available", "拼单中": "available",
    "available": "available", "active": "available",
    "已出": "sold", "已卖": "sold", "出了": "sold", "sold": "sold",
    "已定": "reserved", "reserved": "reserved",
    "已招满": "full", "满员": "full", "full": "full",
    "已结束": "closed", "结束": "closed", "closed": "closed",
    "all": "all", "全部": "all",
}

STATUS_NODE_LABEL = {
    "available": "在售/在招/报名中",
    "sold": "已出",
    "reserved": "已定",
    "full": "已招满/满员",
    "closed": "已结束",
}


def make_item_id(seller_alias: str, category: str, canonical: str, edition: str) -> str:
    key = f"{seller_alias}|{category}|{canonical}|{edition}".encode("utf-8")
    h = hashlib.sha1(key).hexdigest()[:8]
    short = seller_alias.replace("用户", "u")
    return f"item:{short}:{h}"


def status_label_for(category: str, status: str) -> str:
    if status == "available":
        return {
            "二手书": "在售", "二手物品": "在售", "招聘": "在招",
            "活动": "报名中", "拼单": "拼单中",
        }.get(category, "可用")
    if status == "sold":
        return "已出"
    if status == "reserved":
        return "已定"
    if status == "full":
        return "已招满" if category == "招聘" else "已满员"
    if status == "closed":
        return "已结束"
    return status


def normalize_status_filter(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    return STATUS_FILTER_ALIASES.get(str(value).strip(), str(value).strip())


def aliases_for(canonical: str) -> List[str]:
    for table in (BOOK_ALIASES, JOB_ALIASES, ACTIVITY_ALIASES, GROUP_ALIASES):
        if canonical in table:
            return list(dict.fromkeys(table[canonical] + [canonical]))
    return [canonical]


def _parse_dt(value: str) -> Optional[datetime]:
    try:
        return datetime.strptime((value or "")[:16], "%Y-%m-%d %H:%M")
    except Exception:
        return None


class GroupChatService:
    def __init__(self, kb: SemanticaKB, store: ChatStore):
        self.kb = kb
        self.store = store
        self.last_status_report: Dict[str, Any] = {}
        self.last_items: List[Dict[str, Any]] = []
        self.last_dedupe_report: Dict[str, Any] = {}

    # ==================================================================
    # 物品聚合（临时组，用于状态匹配与去重输入）
    # ==================================================================
    def _group_category(self, category: str) -> str:
        return "物品" if category in ("二手书", "二手物品") else category

    def _build_provisional_groups(self, messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        raw: List[Dict[str, Any]] = []
        for msg in messages:
            if not msg.get("is_listing"):
                continue
            items = msg.get("items_json") or []
            if not items:
                continue
            for idx, it in enumerate(items):
                canonical = it.get("canonical") or msg.get("item_name") or ""
                if not canonical:
                    continue
                edition = it.get("edition") or ""
                raw.append({
                    "listing_id": f"L:{msg['message_id']}:{idx}",
                    "message_id": msg["message_id"],
                    "timestamp": msg["timestamp"],
                    "sender_alias": msg["sender_alias"],
                    "category": msg.get("category") or "",
                    "canonical_title": canonical,
                    "edition": edition,
                    "title": f"{canonical} {edition}".strip() if edition else canonical,
                    "price": it.get("price", msg.get("price")),
                    "condition": it.get("condition") or msg.get("condition") or "",
                    "notes": it.get("notes") or "",
                    "location": msg.get("location") or "",
                    "contact": msg.get("contact") or "",
                    "job_title": msg.get("job_title") or "",
                    "company": msg.get("company") or "",
                    "salary": msg.get("salary") or "",
                    "headcount": msg.get("headcount"),
                    "deadline": msg.get("deadline") or "",
                    "event_time": msg.get("event_time") or "",
                    "event_location": msg.get("event_location") or "",
                    "missing": msg.get("missing"),
                    "text": msg.get("text") or "",
                    "source": msg.get("source_file") or "",
                    "line_no": msg.get("line_no") or 0,
                    "status": "available",
                })

        buckets: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
        for listing in raw:
            buckets[(listing["sender_alias"], self._group_category(listing["category"]),
                     listing["canonical_title"])].append(listing)

        groups: List[Dict[str, Any]] = []
        for (seller, group_cat, canonical), rows in buckets.items():
            editions = sorted({r["edition"] for r in rows if r["edition"]})
            if len(editions) <= 1:
                edition = editions[0] if editions else ""
                subgroups = [(edition, rows)]
            else:
                subgroups = []
                for ed in editions:
                    subgroups.append((ed, [r for r in rows if r["edition"] == ed]))
                empty = [r for r in rows if not r["edition"]]
                if empty:
                    subgroups.append(("", empty))
            for edition, sub in subgroups:
                if not sub:
                    continue
                category = sub[0]["category"]
                item_id = make_item_id(seller, category, canonical, edition)
                sub_sorted = sorted(sub, key=lambda r: (r["timestamp"], r["listing_id"]))
                prices = [float(r["price"]) for r in sub if r["price"] is not None]
                condition = next((r["condition"] for r in sub if r["condition"]), "")
                location = next((r["location"] for r in sub if r["location"]), "")
                contact = next((r["contact"] for r in sub if r["contact"]), "")
                title = f"{canonical} {edition}".strip() if edition else canonical
                for r in sub:
                    r["provisional_item_id"] = item_id
                    r["title"] = title
                groups.append({
                    "item_id": item_id,
                    "seller_alias": seller,
                    "category": category,
                    "group_category": group_cat,
                    "canonical_title": canonical,
                    "edition": edition,
                    "title": title,
                    "display_name": f"{title}（{seller}）",
                    "price": min(prices) if prices else None,
                    "price_min": min(prices) if prices else None,
                    "price_max": max(prices) if prices else None,
                    "prices": sorted(prices),
                    "condition": condition,
                    "location": location,
                    "contact": contact,
                    "status": "available",
                    "status_label": status_label_for(category, "available"),
                    "listings": sub_sorted,
                    "listing_ids": [r["listing_id"] for r in sub_sorted],
                    "message_ids": list(dict.fromkeys(r["message_id"] for r in sub_sorted)),
                    "first_seen": sub_sorted[0]["timestamp"],
                    "last_seen": sub_sorted[-1]["timestamp"],
                    "source": sub_sorted[0]["source"],
                    "line_no": sub_sorted[0]["line_no"],
                    "quote": sub_sorted[0]["text"],
                    "aliases": aliases_for(canonical),
                    "status_events": [],
                })
        groups.sort(key=lambda g: (g["first_seen"], g["item_id"]))
        return groups

    # ==================================================================
    # 状态匹配
    # ==================================================================
    def resolve_statuses(self) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        self.store.clear_derived()
        messages = self.store.list_messages()
        groups = self._build_provisional_groups(messages)
        by_id = {g["item_id"]: g for g in groups}
        status_msgs = [m for m in messages if m.get("status_intent")]
        report: Dict[str, Any] = {
            "status_messages": len(status_msgs),
            "applied": 0,
            "pending": 0,
            "events": [],
            "pending_items": [],
        }
        for msg in status_msgs:
            intent = msg["status_intent"]
            ts = msg["timestamp"]
            sender = msg["sender_alias"]
            text = msg["text"]
            mentioned = {m.canonical for m in extract_item_mentions(text)}
            candidates = [
                g for g in groups
                if g["canonical_title"] in mentioned and g["first_seen"] <= ts
            ]
            target = None
            method = ""
            reason = ""
            if candidates:
                if len(candidates) == 1:
                    target = candidates[0]
                    method = "mention"
                else:
                    same_seller = [g for g in candidates if g["seller_alias"] == sender]
                    if len(same_seller) == 1:
                        target = same_seller[0]
                        method = "mention_same_seller"
                    else:
                        reason = f"提及的条目对应 {len(candidates)} 个候选，无法确定唯一目标"
            if target is None and reason == "":
                same_active = [
                    g for g in groups
                    if g["seller_alias"] == sender and g["status"] == "available"
                    and g["first_seen"] <= ts
                ]
                same_active.sort(key=lambda g: g["last_seen"], reverse=True)
                if len(same_active) == 1:
                    target = same_active[0]
                    method = "same_seller_recent"
                elif len(same_active) == 0:
                    reason = "该发送者没有在售中的条目"
                else:
                    t0, t1 = _parse_dt(same_active[0]["last_seen"]), _parse_dt(same_active[1]["last_seen"])
                    gap = (t0 - t1).total_seconds() if (t0 and t1) else 0
                    if gap < 30 * 60:
                        reason = f"同一卖家有 {len(same_active)} 个在售条目，最近两条间隔不足 30 分钟，无法区分"
                    else:
                        target = same_active[0]
                        method = "same_seller_recent"

            if target is not None:
                target["status"] = intent
                target["status_label"] = status_label_for(target["category"], intent)
                target["status_events"].append({
                    "message_id": msg["message_id"], "timestamp": ts,
                    "sender_alias": sender, "status": intent, "text": text,
                    "method": method,
                })
                self.store.add_status_event(
                    message_id=msg["message_id"], timestamp=ts, sender_alias=sender,
                    status=intent, target_item_id=target["item_id"],
                    target_item_title=target["display_name"], method=method,
                    confidence=0.95 if method.startswith("mention") else 0.8,
                    applied=True, note="",
                )
                self.store.update_message_status(msg["message_id"], target["status_label"])
                report["applied"] += 1
                report["events"].append({
                    "message_id": msg["message_id"], "timestamp": ts,
                    "status": intent, "target": target["display_name"],
                    "method": method, "applied": True,
                })
            else:
                cand_brief = [
                    {"item_id": g["item_id"], "title": g["display_name"], "status": g["status"]}
                    for g in (candidates or groups)
                    if g["seller_alias"] == sender
                ][:6]
                reason = reason or "无法匹配到条目"
                self.store.add_pending(
                    message_id=msg["message_id"], timestamp=ts, sender_alias=sender,
                    text=text, reason=reason, candidates=cand_brief,
                )
                self.store.add_status_event(
                    message_id=msg["message_id"], timestamp=ts, sender_alias=sender,
                    status=intent, method="unmatched", confidence=0.0,
                    applied=False, note=reason,
                )
                report["pending"] += 1
                report["pending_items"].append({
                    "message_id": msg["message_id"], "timestamp": ts,
                    "text": text, "reason": reason,
                })

        # 把已匹配的状态回填到 group
        for g in groups:
            g["status_events"] = [e for e in g.get("status_events", []) if e.get("applied", True)]
        self.last_status_report = report
        return groups, report

    # ==================================================================
    # 构建最终物品（Semantica 同卖家去重）
    # ==================================================================
    def _flatten_listings(self, groups: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for g in groups:
            for r in g["listings"]:
                out.append({
                    "id": r["listing_id"],
                    "name": g["title"],
                    "type": "Item",
                    "confidence": 0.9,
                    "metadata": {
                        "seller": g["seller_alias"],
                        "canonical": g["canonical_title"],
                        "edition": g["edition"],
                        "category": g["category"],
                        "provisional_item_id": g["item_id"],
                        "message_id": r["message_id"],
                        "timestamp": r["timestamp"],
                        "price": r["price"],
                    },
                })
        return out

    def build_final_items(self, groups: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        groups = list(groups)
        status_by_id = {
            g["item_id"]: (g["status"], g["status_label"], g.get("status_events", []))
            for g in groups
        }
        group_by_id = {g["item_id"]: g for g in groups}
        listing_map: Dict[str, Dict[str, Any]] = {}
        for g in groups:
            for r in g["listings"]:
                listing_map[r["listing_id"]] = r

        payload_listings = self._flatten_listings(groups)
        if payload_listings:
            merged_entities, dedupe_report = self.kb.dedupe_seller_listings(payload_listings)
        else:
            merged_entities, dedupe_report = [], {
                "method": "DuplicateDetector + EntityMerger（无输入）",
                "merged_groups": 0, "merged_listings": 0, "output_listings": 0,
            }
        self.last_dedupe_report = dedupe_report

        items: List[Dict[str, Any]] = []
        for ent in merged_entities:
            meta = ent.get("metadata") or {}
            source_ids = meta.get("source_listing_ids") or [str(ent.get("id"))]
            listings = [listing_map[sid] for sid in source_ids if sid in listing_map]
            if not listings:
                continue
            seller = meta.get("seller") or listings[0]["sender_alias"]
            canonical = meta.get("canonical") or listings[0]["canonical_title"]
            edition = meta.get("edition") or ""
            category = listings[0]["category"]
            item_id = make_item_id(seller, category, canonical, edition)
            status, status_label, status_events = status_by_id.get(item_id, ("available", status_label_for(category, "available"), []))
            if item_id not in status_by_id:
                # 去重组的 item_id 与临时组不一致时，按源 listing 的临时组回退
                for r in listings:
                    pid = r.get("provisional_item_id")
                    if pid in status_by_id:
                        status, status_label, status_events = status_by_id[pid]
                        break
            listings = sorted(listings, key=lambda r: (r["timestamp"], r["listing_id"]))
            prices = [float(r["price"]) for r in listings if r["price"] is not None]
            conditions = [r["condition"] for r in listings if r["condition"]]
            locations = [r["location"] for r in listings if r["location"]]
            contacts = [r["contact"] for r in listings if r["contact"]]
            title = f"{canonical} {edition}".strip() if edition else canonical
            item = {
                "item_id": item_id,
                "title": title,
                "display_name": f"{title}（{seller}）",
                "canonical_title": canonical,
                "edition": edition,
                "seller_alias": seller,
                "category": category,
                "price": min(prices) if prices else None,
                "price_min": min(prices) if prices else None,
                "price_max": max(prices) if prices else None,
                "prices": sorted(prices),
                "condition": conditions[0] if conditions else "",
                "location": locations[0] if locations else "",
                "contact": "/".join(dict.fromkeys(contacts)),
                "company": next((r.get("company") for r in listings if r.get("company")), ""),
                "salary": next((r.get("salary") for r in listings if r.get("salary")), ""),
                "headcount": next((r.get("headcount") for r in listings if r.get("headcount") is not None), None),
                "deadline": next((r.get("deadline") for r in listings if r.get("deadline")), ""),
                "event_time": next((r.get("event_time") for r in listings if r.get("event_time")), ""),
                "event_location": next((r.get("event_location") for r in listings if r.get("event_location")), ""),
                "missing": next((r.get("missing") for r in listings if r.get("missing") is not None), None),
                "job_title": canonical if category == "招聘" else "",
                "status": status,
                "status_label": status_label,
                "listings": listings,
                "listing_ids": [r["listing_id"] for r in listings],
                "message_ids": list(dict.fromkeys(r["message_id"] for r in listings)),
                "first_seen": listings[0]["timestamp"],
                "last_seen": listings[-1]["timestamp"],
                "source": listings[0]["source"],
                "line_no": listings[0]["line_no"],
                "quote": listings[0]["text"],
                "aliases": aliases_for(canonical),
                "merge_count": max(0, len(listings) - 1),
                "status_events": status_events,
            }
            items.append(item)
        items.sort(key=lambda x: (x["category"], x["first_seen"], x["item_id"]))
        self.last_items = items
        return items, dedupe_report

    # ==================================================================
    # 建图数据
    # ==================================================================
    def build_graph_payload(self, items: Sequence[Dict[str, Any]],
                            messages: Sequence[Dict[str, Any]],
                            dedupe_report: Optional[Dict[str, Any]] = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        entities: List[Dict[str, Any]] = []
        relationships: List[Dict[str, Any]] = []
        seen_rel: set = set()

        def add_rel(source: str, target: str, rtype: str, confidence: float = 0.9,
                    metadata: Optional[Dict[str, Any]] = None) -> None:
            key = (source, target, rtype)
            if key in seen_rel or not source or not target:
                return
            seen_rel.add(key)
            relationships.append({
                "source": source, "target": target, "type": rtype,
                "confidence": float(confidence), "metadata": metadata or {},
            })

        sellers = sorted({m["sender_alias"] for m in messages})
        seller_meta: Dict[str, Dict[str, Any]] = {}
        for m in messages:
            s = m["sender_alias"]
            if s not in seller_meta:
                seller_meta[s] = {
                    "source": m.get("source_file", ""),
                    "location": f"line {m.get('line_no', 0)} | {m.get('timestamp', '')}",
                    "quote": m.get("text", ""),
                    "first_seen": m.get("timestamp", ""),
                }
        for s in sellers:
            meta = dict(seller_meta.get(s, {}))
            entities.append({
                "id": f"seller:{s}", "name": s, "type": "Seller",
                "confidence": 0.95, "metadata": meta,
            })

        categories = sorted({m.get("category") for m in messages if m.get("category")})
        for cat in categories:
            entities.append({
                "id": f"category:{cat}", "name": cat, "type": "Category",
                "confidence": 0.9, "metadata": {"source": "domain-lexicon", "quote": cat},
            })

        message_by_id = {m["message_id"]: m for m in messages}
        for m in messages:
            entities.append({
                "id": f"msg:{m['message_id']}",
                "name": f"消息 #{m['message_id']}",
                "type": "Message",
                "confidence": 0.9,
                "metadata": {
                    "message_id": m["message_id"],
                    "timestamp": m["timestamp"],
                    "sender_alias": m["sender_alias"],
                    "category": m.get("category", ""),
                    "status_intent": m.get("status_intent", ""),
                    "source": m.get("source_file", ""),
                    "page": m.get("line_no", 0),
                    "location": f"line {m.get('line_no', 0)}",
                    "quote": m.get("text", ""),
                },
            })
            add_rel(f"msg:{m['message_id']}", f"seller:{m['sender_alias']}", "POSTED_BY", 0.9,
                    {"source": m.get("source_file", ""), "quote": m.get("text", "")})

        status_keys = sorted({it["status"] for it in items}) or ["available"]
        for key in status_keys:
            entities.append({
                "id": f"status:{key}", "name": STATUS_NODE_LABEL.get(key, key),
                "type": "Status", "confidence": 0.95,
                "metadata": {"status": key, "source": "status-rules"},
            })

        item_by_id: Dict[str, Dict[str, Any]] = {}
        for it in items:
            lineage: List[Dict[str, Any]] = []
            for r in it["listings"]:
                lineage.append({
                    "source": r.get("source", ""),
                    "location": f"line {r.get('line_no', 0)} | {r.get('timestamp', '')} | msg:{r.get('message_id', '')}",
                    "quote": r.get("text", ""),
                    "message_id": r.get("message_id", ""),
                    "timestamp": r.get("timestamp", ""),
                    "confidence": 0.9,
                })
            for ev in it.get("status_events", []):
                msg = message_by_id.get(ev.get("message_id", ""))
                lineage.append({
                    "source": (msg or {}).get("source_file", it.get("source", "")),
                    "location": f"line {(msg or {}).get('line_no', 0)} | {ev.get('timestamp', '')} | msg:{ev.get('message_id', '')}",
                    "quote": (msg or {}).get("text", ev.get("text", "")),
                    "message_id": ev.get("message_id", ""),
                    "timestamp": ev.get("timestamp", ""),
                    "confidence": 0.95,
                })
            metadata = {
                "item_id": it["item_id"],
                "title": it["title"],
                "canonical_title": it["canonical_title"],
                "edition": it["edition"],
                "seller": it["seller_alias"],
                "seller_alias": it["seller_alias"],
                "category": it["category"],
                "status": it["status"],
                "status_label": it["status_label"],
                "price": it["price"],
                "price_min": it["price_min"],
                "price_max": it["price_max"],
                "prices": it["prices"],
                "condition": it["condition"],
                "location": it["location"],
                "contact": it["contact"],
                "listing_ids": it["listing_ids"],
                "message_ids": it["message_ids"],
                "first_seen": it["first_seen"],
                "last_seen": it["last_seen"],
                "source": it["source"],
                "page": it["line_no"],
                "location_line": f"line {it['line_no']}",
                "quote": it["quote"],
                "aliases": it["aliases"],
                "merge_count": it["merge_count"],
                "source_listing_ids": it.get("source_listing_ids") or it["listing_ids"],
                "lineage": lineage,
                "company": it.get("company", ""),
                "salary": it.get("salary", ""),
                "headcount": it.get("headcount"),
                "deadline": it.get("deadline", ""),
                "event_time": it.get("event_time", ""),
                "event_location": it.get("event_location", ""),
                "missing": it.get("missing"),
                "job_title": it.get("job_title", ""),
                "search_text": " ".join([it["title"], it["canonical_title"], " ".join(it["aliases"]),
                                          it["seller_alias"], it["category"], it["status_label"],
                                          it["location"], it["condition"]]),
            }
            # 补充 listing 上的岗位/活动字段
            for r in it["listings"]:
                meta_src = r.get("meta_extra") or {}
                for k, v in meta_src.items():
                    if v not in (None, "") and not metadata.get(k):
                        metadata[k] = v
            entities.append({
                "id": it["item_id"],
                "name": it["display_name"],
                "type": "Item",
                "confidence": 0.92,
                "metadata": metadata,
            })
            item_by_id[it["item_id"]] = it
            add_rel(it["item_id"], f"seller:{it['seller_alias']}", "POSTED_BY", 0.95,
                    {"source": it["source"], "quote": it["quote"]})
            add_rel(it["item_id"], f"category:{it['category']}", "IN_CATEGORY", 0.95,
                    {"source": it["source"], "quote": it["quote"]})
            add_rel(it["item_id"], f"status:{it['status']}", "HAS_STATUS", 0.95,
                    {"source": it["source"], "quote": it["status_label"]})
            for mid in it["message_ids"]:
                msg = message_by_id.get(mid)
                if msg:
                    add_rel(it["item_id"], f"msg:{mid}", "MENTIONED_IN", 0.95,
                            {"source": msg.get("source_file", ""),
                             "quote": msg.get("text", ""),
                             "timestamp": msg.get("timestamp", "")})
            for ev in it.get("status_events", []):
                mid = ev.get("message_id")
                msg = message_by_id.get(mid or "")
                if msg:
                    add_rel(it["item_id"], f"msg:{mid}", "MENTIONED_IN", 0.9,
                            {"source": msg.get("source_file", ""),
                             "quote": msg.get("text", ""),
                             "timestamp": msg.get("timestamp", "")})

        # 同款不同卖家（或不同版次）之间建立 SIMILAR_TO
        by_title: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_title[it["canonical_title"]].append(it)
        for canonical, group in by_title.items():
            if len(group) < 2:
                continue
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    a, b = group[i], group[j]
                    add_rel(a["item_id"], b["item_id"], "SIMILAR_TO", 0.8,
                            {"reason": f"same canonical title: {canonical}"})
                    add_rel(b["item_id"], a["item_id"], "SIMILAR_TO", 0.8,
                            {"reason": f"same canonical title: {canonical}"})

        return entities, relationships

    # ==================================================================
    # 查询：列表 / 搜索 / 详情
    # ==================================================================
    def _match_category(self, item_cat: str, query_cat: Optional[str]) -> bool:
        if not query_cat:
            return True
        q = str(query_cat).strip()
        return q == "all" or q == item_cat or q in item_cat or item_cat in q

    def _filter_items(self, items: Sequence[Dict[str, Any]], category: Optional[str] = None,
                      status: Optional[str] = None, min_price: Optional[float] = None,
                      max_price: Optional[float] = None, since: Optional[str] = None,
                      until: Optional[str] = None, include_sold: bool = False,
                      limit: Optional[int] = None) -> List[Dict[str, Any]]:
        status_key = normalize_status_filter(status)
        out: List[Dict[str, Any]] = []
        for it in items:
            if not self._match_category(it.get("category", ""), category):
                continue
            if status_key and status_key != "all":
                if it.get("status") != status_key:
                    continue
            elif not include_sold and it.get("status") != "available":
                continue
            price = it.get("price")
            if min_price is not None or max_price is not None:
                if price is None:
                    continue
                if min_price is not None and price < float(min_price):
                    continue
                if max_price is not None and price > float(max_price):
                    continue
            if since and (it.get("first_seen") or "") < since:
                continue
            if until and (it.get("first_seen") or "") > until:
                continue
            out.append(it)
        out.sort(key=lambda x: (x.get("first_seen", ""), x.get("item_id", "")), reverse=True)
        if limit:
            out = out[:int(limit)]
        return out

    def list_items(self, category: Optional[str] = None, status: Optional[str] = None,
                   min_price: Optional[float] = None, max_price: Optional[float] = None,
                   since: Optional[str] = None, until: Optional[str] = None,
                   include_sold: bool = False, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        items = self.kb.items()
        return self._filter_items(items, category, status, min_price, max_price,
                                  since, until, include_sold, limit)

    def search_items(self, query: str, category: Optional[str] = None,
                     max_price: Optional[float] = None, min_price: Optional[float] = None,
                     include_sold: bool = False, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        query = (query or "").strip()
        if not query:
            return []
        canon_q, hits = canonicalize_query(query)
        terms: List[str] = [query]
        if canon_q and canon_q != query:
            terms.append(canon_q)
        terms.extend(hits)
        terms.extend(m.canonical for m in extract_item_mentions(query))
        # 去掉过长的问句噪声，但保留原句用于 bigram
        terms = list(dict.fromkeys(t for t in terms if t))
        results = self.kb.search_items(terms, include_sold=include_sold, top_k=100)
        # 过滤 + 价格
        out: List[Dict[str, Any]] = []
        for it in results:
            if not self._match_category(it.get("category", ""), category):
                continue
            p = it.get("price")
            if max_price is not None and (p is None or p > float(max_price)):
                continue
            if min_price is not None and (p is None or p < float(min_price)):
                continue
            it = dict(it)
            it["source"] = "Semantica.ContextGraph"
            out.append(it)
        out.sort(key=lambda x: (-(x.get("score") or 0), x.get("first_seen", "")))
        if limit:
            out = out[:int(limit)]
        return out

    def _resolve_item(self, key: str, prefer_active: bool = True) -> Optional[Dict[str, Any]]:
        key = (key or "").strip()
        if not key:
            return None
        items = self.kb.items()
        for it in items:
            if key in (it["item_id"], it["title"], it["name"]):
                return it
        matches = [it for it in items if key and (key in it["title"] or it["title"] in key)]
        if not matches:
            return None
        if len(matches) == 1:
            return matches[0]
        if prefer_active:
            active = [it for it in matches if it["status"] == "available"]
            if active:
                return sorted(active, key=lambda x: x.get("first_seen", ""))[0]
        return sorted(matches, key=lambda x: x.get("first_seen", ""))[0]

    def item_detail(self, key: str) -> Optional[Dict[str, Any]]:
        item = self._resolve_item(key)
        if not item:
            return None
        detail = dict(item)
        detail["neighbors"] = self.kb.graph_neighbors_brief(item["item_id"])
        detail["status_via_context_graph"] = self.kb.status_from_neighbors(item["item_id"])
        lineage = self.kb.provenance(item["item_id"])
        detail["provenance"] = lineage
        chain = (lineage or {}).get("lineage_chain") or []
        detail["provenance_chain"] = [
            {
                "source_document": e.get("source_document"),
                "source_location": e.get("source_location"),
                "source_quote": e.get("source_quote"),
                "confidence": e.get("confidence"),
                "timestamp": e.get("timestamp"),
            }
            for e in chain
        ]
        detail["source"] = "Semantica.ContextGraph + ProvenanceManager"
        return detail

    # ==================================================================
    # 草拟消息
    # ==================================================================
    def draft_message(self, key: str, kind: str = "inquiry") -> Dict[str, Any]:
        item = self._resolve_item(key)
        if not item:
            raise ValueError(f"未找到条目：{key}")
        title = item["title"]
        price = item.get("price")
        price_s = f"{price:g} 元" if price is not None else "你标的价钱"
        if kind == "detail":
            cond = item.get("condition") or "成色"
            loc = item.get("location") or "取货地点"
            text = (
                f"同学你好，想了解一下《{title}》。请问现在的成色是{cond}吗？"
                f"方便说一下{loc}具体怎么取吗？如果没问题我想尽快看看，谢谢！"
            )
        elif kind == "signup":
            if item.get("category") != "活动":
                raise ValueError("报名草稿只适用于活动类条目")
            when = item.get("event_time") or "活动时间"
            where = item.get("event_location") or "活动地点"
            text = (
                f"同学你好，我想报名参加「{title}」。"
                f"我看到时间是{when}，地点在{where}，请问现在还有名额吗？需要准备什么材料？谢谢！"
            )
        else:
            text = (
                f"同学你好，请问《{title}》还在吗？我在群里看到你发的信息，"
                f"{price_s}方便的话可以小刀吗？我可以在约定地点自取，谢谢！"
            )
        return {
            "text": text,
            "kind": kind,
            "item_id": item["item_id"],
            "item_title": title,
            "source": "Semantica.ContextGraph",
        }

    # ==================================================================
    # 统计
    # ==================================================================
    def stats(self) -> Dict[str, Any]:
        items = self.kb.items()
        status_counts = Counter(it["status"] for it in items)
        category_counts: Dict[str, Dict[str, int]] = {}
        for cat in ITEM_CATEGORIES:
            total = sum(1 for it in items if it["category"] == cat)
            active = sum(1 for it in items if it["category"] == cat and it["status"] == "available")
            if total:
                category_counts[cat] = {"total": total, "active": active}
        for it in items:
            c = it["category"]
            if c not in category_counts:
                category_counts[c] = {
                    "total": sum(1 for x in items if x["category"] == c),
                    "active": sum(1 for x in items if x["category"] == c and x["status"] == "available"),
                }
        second_hand = [it for it in items if it["category"] in ("二手书", "二手物品")]
        sh_sold = sum(1 for it in second_hand if it["status"] == "sold")
        sh_reserved = sum(1 for it in second_hand if it["status"] == "reserved")
        sh_available = sum(1 for it in second_hand if it["status"] == "available")
        denom = sh_sold + sh_reserved + sh_available
        sold_rate = (sh_sold / denom) if denom else 0.0
        prices = [float(it["price"]) for it in second_hand if it.get("price") is not None]
        buckets = {"0-20": 0, "20-50": 0, "50-100": 0, "100-300": 0, "300+": 0}
        for p in prices:
            if p < 20:
                buckets["0-20"] += 1
            elif p < 50:
                buckets["20-50"] += 1
            elif p < 100:
                buckets["50-100"] += 1
            elif p < 300:
                buckets["100-300"] += 1
            else:
                buckets["300+"] += 1
        price_stats = {
            "count": len(prices),
            "min": min(prices) if prices else None,
            "max": max(prices) if prices else None,
            "avg": round(sum(prices) / len(prices), 2) if prices else None,
            "median": round(statistics.median(prices), 2) if prices else None,
            "buckets": buckets,
        }
        graph = self.kb.stats()
        pending = self.store.list_pending()
        return {
            "items_total": len(items),
            "active_total": status_counts.get("available", 0),
            "status_counts": dict(status_counts),
            "category_counts": category_counts,
            "sold_rate_second_hand": round(sold_rate, 4),
            "second_hand": {
                "sold": sh_sold, "reserved": sh_reserved, "available": sh_available,
            },
            "price_distribution": price_stats,
            "graph": {
                "entities": graph.get("entities", 0),
                "relationships": graph.get("relationships", 0),
                "metrics": graph.get("metrics", {}),
                "top_nodes": graph.get("top_nodes", [])[:8],
            },
            "pending_status": len(pending),
            "pending": pending,
            "store": self.store.stats(),
            "dedupe": self.kb.build_report.get("dedupe", self.last_dedupe_report),
            "source": "Semantica.ContextGraph + SQLite(status events)",
        }

    # ==================================================================
    # 导出
    # ==================================================================
    EXPORT_COLUMNS = [
        "item_id", "title", "category", "price", "condition", "seller_alias",
        "status_label", "location", "first_seen", "company", "salary", "event_time",
    ]

    def export_items_csv(self, path: Path, items: Optional[Sequence[Dict[str, Any]]] = None) -> str:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = list(items if items is not None else self.kb.items())
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.EXPORT_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for it in rows:
                writer.writerow({k: it.get(k, "") for k in self.EXPORT_COLUMNS})
        return str(path)

    def export_items_markdown(self, path: Path, items: Optional[Sequence[Dict[str, Any]]] = None) -> str:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = list(items if items is not None else self.kb.items())
        lines = [
            "| 条目 | 类别 | 价格 | 成色 | 卖家 | 状态 | 地点 | 时间 |",
            "|---|---|---:|---|---|---|---|---|",
        ]
        for it in rows:
            price = "" if it.get("price") is None else f"{it['price']:g}"
            lines.append(
                f"| {it.get('display_name') or it.get('title')} | {it.get('category')} | {price} | "
                f"{it.get('condition') or ''} | {it.get('seller_alias')} | {it.get('status_label')} | "
                f"{it.get('location') or ''} | {it.get('first_seen') or ''} |"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return str(path)

    # ==================================================================
    # 去重指标（评测用）
    # ==================================================================
    def duplicate_entry_rate(self) -> float:
        items = self.kb.items()
        if not items:
            return 0.0
        keys = [(it.get("canonical_title"), it.get("seller_alias")) for it in items]
        return round(1.0 - len(set(keys)) / len(keys), 4)
