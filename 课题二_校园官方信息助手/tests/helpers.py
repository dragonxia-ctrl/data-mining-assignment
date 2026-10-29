# -*- coding: utf-8 -*-
"""测试共享夹具：真实抽取 v1/v2 HTML，构造临时 SQLite 与临时 Semantica 根目录。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (PAGES_DIR, PAGES_V2_DIR, PROFILE_PATH, PROJECT_ROOT,  # noqa: E402
                        SOURCES_PATH, SOURCES_V2_PATH, parse_now)
from src.extract import extract_notice  # noqa: E402
from src.services import CampusService, Profile  # noqa: E402
from src.store import NoticeStore  # noqa: E402


def load_sources(path: Path = SOURCES_PATH) -> List[Dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def extract_pages(pages_dir: Path = PAGES_DIR,
                  sources_path: Path = SOURCES_PATH) -> List[Any]:
    notices = []
    for src in load_sources(sources_path):
        path = Path(pages_dir) / src["file"]
        notices.append(extract_notice(
            path, url=src["url"], source_id=src.get("id"),
            category=src.get("category", ""), publisher=src.get("publisher", ""),
            source_file=str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            base_year=2026,
        ))
    return notices


def seed_store(store: NoticeStore, notices: List[Any], now=None) -> None:
    now = now or parse_now()
    for n in notices:
        store.upsert_notice(n.to_dict(), now)


def make_service(tmp_dir: Path, notices: List[Any],
                 v2_notices: Optional[List[Any]] = None) -> CampusService:
    """构造临时服务；不启动 Semantica 图（供纯业务逻辑测试使用）。"""
    from src.semantica_kb import SemanticaKB
    kb = SemanticaKB(tmp_dir / "kbroot")
    store = NoticeStore(tmp_dir / "test.db")
    seed_store(store, notices)
    now = parse_now()
    svc = CampusService(PROJECT_ROOT, kb, store, Profile.load(PROFILE_PATH), now)
    return svc


class FakeKB:
    """只实现业务层用到的图召回接口，避免纯逻辑测试反复建图。"""

    def __init__(self, notice_ids: List[str]):
        self.notice_ids = notice_ids

    def notices_for_audience_terms(self, terms):
        return list(self.notice_ids)

    def stats(self):
        return {"entities": 0, "relationships": 0, "chunks": 0,
                "metrics": {}, "top_nodes": [], "build_error": ""}
