# -*- coding: utf-8 -*-
"""测试共享环境：用临时目录构建一次真实 Semantica 知识库，避免污染项目数据。"""
from __future__ import annotations

import atexit
import tempfile
from pathlib import Path
from typing import Any, Dict, Tuple

from src.agent import Agent
from src.config import RAW_FILES
from src.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_CACHE: Dict[str, Any] = {}


def get_env() -> Tuple[Pipeline, Dict[str, Any]]:
    if "pipeline" not in _CACHE:
        tmp = tempfile.TemporaryDirectory(prefix="group_chat_test_")
        root = Path(tmp.name)
        pipeline = Pipeline(root=root, db_path=root / "data" / "test_state.db")
        raw_paths = [p for p in RAW_FILES if p.exists()]
        summary = pipeline.build(raw_paths=raw_paths)
        _CACHE.update({
            "tmp": tmp, "root": root, "pipeline": pipeline, "summary": summary,
            "agent": Agent(pipeline, trace_path=root / "logs" / "agent_trace.jsonl"),
        })
        atexit.register(tmp.cleanup)
    return _CACHE["pipeline"], _CACHE["summary"]


def get_agent() -> Agent:
    get_env()
    return _CACHE["agent"]
