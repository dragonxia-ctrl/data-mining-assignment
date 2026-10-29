# -*- coding: utf-8 -*-
"""构建流水线：原始群聊 -> 脱敏 -> SQLite -> 状态匹配 -> Semantica 去重/建图 -> 导出。"""
from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .config import (
    DB_PATH, PROJECT_ROOT, SALT, discover_raw_files, ensure_dirs,
)
from .extract import extract_message, hash_sender, mask_text, parse_chat_file
from .semantica_kb import SemanticaKB
from .services import GroupChatService
from .store import ChatStore


@dataclass
class IngestStats:
    files: int = 0
    parsed_lines: int = 0
    stored_messages: int = 0
    new_messages: int = 0
    duplicates: int = 0
    unparsed: int = 0
    privacy: Dict[str, int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "files": self.files, "parsed_lines": self.parsed_lines,
            "stored_messages": self.stored_messages,
            "new_messages": self.new_messages, "duplicates": self.duplicates,
            "unparsed": self.unparsed, "privacy": self.privacy or {},
        }


class Pipeline:
    def __init__(self, root: Path = PROJECT_ROOT, db_path: Optional[Path] = None):
        self.root = Path(root)
        ensure_dirs()
        self.processed_dir = self.root / "data" / "processed"
        self.masked_dir = self.processed_dir / "masked"
        self.export_dir = self.processed_dir / "exports"
        self.log_dir = self.root / "logs"
        for p in (self.processed_dir, self.masked_dir, self.export_dir, self.log_dir):
            p.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path) if db_path else DB_PATH
        self.kb = SemanticaKB(self.root, namespace="campus_group_chat")
        self.store = ChatStore(self.db_path, SALT)
        self.service = GroupChatService(self.kb, self.store)
        self.last_summary: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.kb.reset()
        self.store.reset()
        for p in (self.masked_dir, self.export_dir):
            if p.exists():
                for f in p.iterdir():
                    if f.is_file():
                        f.unlink()

    # ------------------------------------------------------------------
    def _collect(self, paths: Sequence[Path]) -> Tuple[List[Dict[str, Any]], IngestStats]:
        """解析所有文件并预分配别名；先收集再脱敏，保证 @昵称 也能稳定映射。"""
        stats = IngestStats(privacy={"phone": 0, "wechat": 0, "qq": 0, "email": 0, "mention": 0})
        raw_records: List[Dict[str, Any]] = []
        for path in paths:
            path = Path(path)
            if not path.exists():
                continue
            stats.files += 1
            messages, errors = parse_chat_file(path)
            stats.unparsed += len(errors)
            for msg in messages:
                stats.parsed_lines += 1
                raw_records.append({
                    "raw": msg, "path": path,
                })
        raw_to_alias: Dict[str, str] = {}
        for rec in raw_records:
            raw = rec["raw"]
            if raw.sender not in raw_to_alias:
                _h, alias = self.store.ensure_sender(raw.sender, raw.timestamp)
                raw_to_alias[raw.sender] = alias
        for rec in raw_records:
            raw = rec["raw"]
            alias = raw_to_alias[raw.sender]
            masked, counts = mask_text(raw.text, raw_to_alias)
            for k, v in counts.items():
                stats.privacy[k] = stats.privacy.get(k, 0) + v
            rec["alias"] = alias
            rec["masked"] = masked
            rec["_privacy"] = counts
            rec["sender_hash"] = hash_sender(raw.sender, SALT)
        return raw_records, stats

    def ingest_paths(self, paths: Sequence[Path], reset: bool = False) -> IngestStats:
        if reset:
            self.reset()
        paths = [Path(p) for p in paths if Path(p).exists()]
        records, stats = self._collect(paths)
        masked_by_file: Dict[Path, List[str]] = {}
        for rec in records:
            raw = rec["raw"]
            masked = rec["masked"]
            ts = raw.timestamp
            text_hash = hashlib.sha256(masked.encode("utf-8")).hexdigest()[:20]
            message_id = hashlib.sha1(
                f"{ts}|{rec['sender_hash']}|{text_hash}".encode("utf-8")
            ).hexdigest()[:12]
            extracted = extract_message(masked, timestamp=ts, sender_alias=rec["alias"])
            items = extracted.get("items") or []
            record = {
                "message_id": message_id,
                "timestamp": ts,
                "sender_hash": rec["sender_hash"],
                "sender_alias": rec["alias"],
                "text": masked,
                "text_hash": text_hash,
                "source_file": raw.source_file or rec["path"].name,
                "line_no": raw.line_no,
                "seq": raw.line_no,
                "category": extracted.get("category", ""),
                "is_listing": 1 if extracted.get("listing") else 0,
                "status_intent": extracted.get("status_intent", ""),
                "status_phrase": extracted.get("status_phrase", ""),
                "item_name": extracted.get("item_name", ""),
                "items_json": items,
                "price": extracted.get("price"),
                "price_text": extracted.get("price_text", ""),
                "condition": extracted.get("condition", ""),
                "location": extracted.get("location", ""),
                "job_title": extracted.get("item_name", "") if extracted.get("category") == "招聘" else "",
                "company": extracted.get("company", ""),
                "salary": extracted.get("salary", ""),
                "headcount": extracted.get("headcount"),
                "deadline": extracted.get("deadline", ""),
                "activity_title": extracted.get("item_name", "") if extracted.get("category") == "活动" else "",
                "event_time": extracted.get("event_time", ""),
                "event_location": extracted.get("event_location", ""),
                "contact": extracted.get("contact", ""),
                "extra_json": {
                    "notes": extracted.get("notes", ""),
                    "sell_verb": extracted.get("sell_verb"),
                    "demand": extracted.get("demand"),
                    "job": extracted.get("job"),
                    "activity": extracted.get("activity"),
                    "group": extracted.get("group"),
                    "unknown": extracted.get("missing"),
                    "privacy_hits": rec.get("_privacy", {}),
                },
                "base_status": "",
                "status": "",
            }
            inserted = self.store.add_message(record)
            stats.stored_messages += 1
            if inserted:
                stats.new_messages += 1
            else:
                stats.duplicates += 1
            masked_by_file.setdefault(rec["path"], []).append(
                f"[{ts}] {rec['alias']}: {masked}"
            )
        stats.privacy["duplicates"] = stats.duplicates
        # 写出脱敏语料，Semantica FileIngestor 只读取脱敏文件
        for path, lines in masked_by_file.items():
            out = self.masked_dir / f"{path.stem}_masked.txt"
            out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return stats

    # ------------------------------------------------------------------
    def _ingest_masked_files(self) -> List[Dict[str, Any]]:
        existing = {c.doc_id for c in self.kb.chunks}
        out: List[Dict[str, Any]] = []
        for path in sorted(self.masked_dir.glob("*_masked.txt")):
            if path.stem in existing:
                continue
            chunks = self.kb.ingest_file(path, doc_id=path.stem, title=path.stem)
            out.append({"file": path.name, "chunks": len(chunks)})
        return out

    # ------------------------------------------------------------------
    def rebuild(self, ingest_chunks: bool = True) -> Dict[str, Any]:
        chunk_stats = self._ingest_masked_files() if ingest_chunks else []
        groups, status_report = self.service.resolve_statuses()
        items, dedupe_report = self.service.build_final_items(groups)
        messages = self.store.list_messages()
        entities, relationships = self.service.build_graph_payload(items, messages, dedupe_report)
        composite_report = {
            **dedupe_report,
            "status_resolution": {
                "status_messages": status_report.get("status_messages", 0),
                "applied": status_report.get("applied", 0),
                "pending": status_report.get("pending", 0),
                "methods": dict(Counter(
                    e.get("method") for e in status_report.get("events", [])
                )),
            },
        }
        self.kb.build(entities, relationships, dedupe_report=composite_report)
        csv_path = self.service.export_items_csv(self.export_dir / "items.csv")
        md_path = self.service.export_items_markdown(self.export_dir / "items.md")
        knowledge_files = []
        for name in ("kg.json", "context_graph.json", "provenance.db",
                     "chunks.jsonl", "build_report.json"):
            p = self.kb.knowledge_dir / name
            knowledge_files.append({
                "name": name, "exists": p.exists(),
                "size": p.stat().st_size if p.exists() else 0,
            })
        summary = {
            "messages": len(messages),
            "senders": len({m["sender_alias"] for m in messages}),
            "items": len(items),
            "entities": len(self.kb.kg.get("entities", [])),
            "relationships": len(self.kb.kg.get("relationships", [])),
            "status": status_report,
            "dedupe": dedupe_report,
            "categories": dict(Counter(m.get("category") for m in messages)),
            "listing_messages": sum(1 for m in messages if m.get("is_listing")),
            "knowledge_files": knowledge_files,
            "chunks": len(self.kb.chunks),
            "chunk_import": chunk_stats,
            "exports": {"csv": csv_path, "markdown": md_path},
            "graph_build": self.kb.build_report,
        }
        (self.processed_dir / "build_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.last_summary = summary
        return summary

    # ------------------------------------------------------------------
    def build(self, raw_paths: Optional[Sequence[Path]] = None) -> Dict[str, Any]:
        """全量重建：先清空，再导入固定原始文件（或指定文件）。"""
        self.reset()
        paths = list(raw_paths) if raw_paths else discover_raw_files()
        stats = self.ingest_paths(paths, reset=False)
        summary = self.rebuild(ingest_chunks=True)
        summary["ingest"] = stats.to_dict()
        (self.processed_dir / "build_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.last_summary = summary
        return summary

    # ------------------------------------------------------------------
    def ingest_incremental(self, paths: Sequence[Path]) -> Dict[str, Any]:
        """增量导入：保留已有数据，按 (timestamp,sender_hash,text_hash) 幂等去重。"""
        stats = self.ingest_paths(paths, reset=False)
        summary = self.rebuild(ingest_chunks=True)
        summary["ingest"] = stats.to_dict()
        (self.processed_dir / "build_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.last_summary = summary
        return summary
