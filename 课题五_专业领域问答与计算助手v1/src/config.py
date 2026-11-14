# -*- coding: utf-8 -*-
"""项目路径与全局常量。"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANUAL_PATH = RAW_DIR / "library" / "摄影曝光与景深计算手册.md"
FORMULAS_PATH = RAW_DIR / "formulas.json"
KNOWLEDGE_DIR = DATA_DIR / "knowledge"
LOG_DIR = ROOT / "logs"
EVAL_DIR = ROOT / "eval"
DOCS_DIR = ROOT / "docs"

NAMESPACE = "photography-exposure-dof"
MANUAL_TITLE = "摄影曝光与景深计算手册"
MANUAL_DOC_ID = "摄影曝光与景深计算手册"
DOCUMENT_NAME = "摄影曝光与景深计算手册.md"

KNOWLEDGE_FILES = [
    "kg.json",
    "kg.ttl",
    "kg.graphml",
    "context_graph.json",
    "provenance.db",
    "chunks.jsonl",
]

SYNTHETIC_NOTICE = (
    "本回答依据课程自编的合成示例手册《摄影曝光与景深计算手册》；"
    "公式页码为示例页码，不代表正式出版物，也不替代专业教材或器材说明书。"
)

DOMAIN_NAME = "摄影曝光与景深计算"
