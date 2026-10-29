# -*- coding: utf-8 -*-
"""项目路径与常量配置。不包含任何机器专属绝对路径。"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
KNOWLEDGE_DIR = DATA_DIR / "knowledge"
ALIASES_PATH = DATA_DIR / "aliases.json"
DB_PATH = DATA_DIR / "review_state.db"
LOGS_DIR = PROJECT_ROOT / "logs"
EVAL_DIR = PROJECT_ROOT / "eval"
DOCS_DIR = PROJECT_ROOT / "docs"

IMPORTANCE_WEIGHTS = {
    "mention": 0.4,
    "centrality": 0.3,
    "exam": 0.3,
}

SEMANTICA_NAMESPACE = "data_structures_final_review"
MAX_AGENT_STEPS = 6
QUIZ_TYPES = ("fill", "choice", "short")
SOURCE_LECTURE_PREFIX = "第"
NO_RESULT_TEXT = "资料中没有找到相关知识点。"


def ensure_runtime_dirs() -> None:
    for path in (KNOWLEDGE_DIR, LOGS_DIR, EVAL_DIR):
        path.mkdir(parents=True, exist_ok=True)
