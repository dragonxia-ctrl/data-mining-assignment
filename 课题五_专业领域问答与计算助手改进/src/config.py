# -*- coding: utf-8 -*-
"""项目路径、领域常量与运行配置。"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
LIBRARY_DIR = RAW_DIR / "library"
MANUAL_PATH = LIBRARY_DIR / "摄影光学与曝光计算资料汇编.md"
MANUAL_HTML_PATH = LIBRARY_DIR / "摄影光学与曝光计算资料汇编.html"
MANUAL_PDF_PATH = LIBRARY_DIR / "摄影光学与曝光计算资料汇编.pdf"
SOURCES_PATH = RAW_DIR / "sources.json"
FORMULAS_PATH = RAW_DIR / "formulas.json"
KNOWLEDGE_DIR = DATA_DIR / "knowledge"
LOG_DIR = ROOT / "logs"
EVAL_DIR = ROOT / "eval"
DOCS_DIR = ROOT / "docs"

NAMESPACE = "photography-optics-exposure"
DOMAIN_NAME = "摄影光学与曝光计算"
MANUAL_TITLE = "摄影光学与曝光计算资料汇编"
MANUAL_DOC_ID = "摄影光学与曝光计算资料汇编"
DOCUMENT_NAME = "摄影光学与曝光计算资料汇编.md"
MANUAL_VERSION = "v2.0"
ACCESS_DATE = "2026-10-29"
LICENSE = "CC BY-SA 4.0（汇编文字与代码分别见 LICENSE-NOTICE.md）"

KNOWLEDGE_FILES = [
    "kg.json",
    "kg.ttl",
    "kg.graphml",
    "kg_entities.csv",
    "kg_relationships.csv",
    "context_graph.json",
    "provenance.db",
    "chunks.jsonl",
    "build_report.json",
    "extraction_backup.json",
]

DATA_NOTICE = (
    "本回答依据项目组整理的《摄影光学与曝光计算资料汇编》第 {page} 页；"
    "汇编文字依据公开权威资料编写，公式为标准光学近似，实际镜头/器材可能存在差异。"
)
DATA_NOTICE_SHORT = (
    "依据《摄影光学与曝光计算资料汇编》；公式为标准光学近似，实际器材可能有差异。"
)

# ----------------------------------------------------------------------
# 检索与回答阈值（可在 eval/tune_thresholds.py 中重新标定）
# ----------------------------------------------------------------------
RETRIEVAL_MIN_SCORE = 2.2          # 低于此分视为知识库外
RETRIEVAL_AMBIGUITY_MARGIN = 0.12  # 前两名相对差小于此值视为歧义
CONCEPT_MIN_CHUNK_SCORE = 0.8
SOLVER_MAX_DEPTH = 4
SOLVER_MAX_STATES = 6000
SOLVER_SCAN_POINTS = 240
SOLVER_BISECTION_ITERS = 90

# ----------------------------------------------------------------------
# 可选 LLM（OpenAI 兼容或 Anthropic 兼容）；不在代码中保存任何密钥
# ----------------------------------------------------------------------
LLM_BASE_URL = os.environ.get("LLM_BASE_URL") or os.environ.get("ANTHROPIC_BASE_URL", "")
LLM_API_KEY = os.environ.get("LLM_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN", "")
LLM_MODEL = os.environ.get("LLM_MODEL") or os.environ.get("ANTHROPIC_MODEL", "")
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "anthropic-compatible")
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "90"))
LLM_MAX_RETRIES = int(os.environ.get("LLM_MAX_RETRIES", "2"))
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0"))
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "1200"))
LLM_ENABLED = bool(LLM_BASE_URL and LLM_API_KEY and LLM_MODEL)

# ----------------------------------------------------------------------
# 运行限制
# ----------------------------------------------------------------------
MAX_QUESTION_CHARS = 2000
MAX_BATCH_ITEMS = 5000
DEFAULT_BATCH_WORKERS = 1
DEFAULT_BATCH_RETRIES = 2
