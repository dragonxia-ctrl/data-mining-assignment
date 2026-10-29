# -*- coding: utf-8 -*-
"""项目路径与运行配置。所有路径均相对于项目根目录，不依赖机器绝对路径。"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MASKED_DIR = PROCESSED_DIR / "masked"
EXPORT_DIR = PROCESSED_DIR / "exports"
KNOWLEDGE_DIR = DATA_DIR / "knowledge"
LOG_DIR = PROJECT_ROOT / "logs"
DB_PATH = PROCESSED_DIR / "chat_state.db"
EVAL_DIR = PROJECT_ROOT / "eval"
DOCS_DIR = PROJECT_ROOT / "docs"

# 群主/用户哈希加盐。仅是演示用固定盐，保证同一昵称多次运行映射到同一别名。
SALT = os.environ.get("GROUP_CHAT_SALT", "campus-group-chat-2026-demo-salt")

# 主文件优先，保证用户别名按主群聊中首次出现的顺序稳定分配。
RAW_FILES = [
    RAW_DIR / "chat_2026_09.txt",
    RAW_DIR / "chat_2026_09_jobs.txt",
    RAW_DIR / "chat_2026_09_activity.txt",
]


def ensure_dirs() -> None:
    for p in (RAW_DIR, PROCESSED_DIR, MASKED_DIR, EXPORT_DIR, KNOWLEDGE_DIR, LOG_DIR,
              EVAL_DIR, DOCS_DIR):
        p.mkdir(parents=True, exist_ok=True)


def discover_raw_files(extra_dir: Path | None = None) -> list[Path]:
    """按固定优先级发现群聊文件，额外的导入目录按文件名排序。"""
    ordered: list[Path] = []
    for p in RAW_FILES:
        if p.exists():
            ordered.append(p)
    if extra_dir:
        extra_dir = Path(extra_dir)
        if extra_dir.is_dir():
            for p in sorted(extra_dir.glob("*.txt")):
                if p not in ordered:
                    ordered.append(p)
    return ordered
