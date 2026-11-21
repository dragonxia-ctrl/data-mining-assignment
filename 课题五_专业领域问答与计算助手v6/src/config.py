# -*- coding: utf-8 -*-
"""项目路径、领域常量与运行配置。

本模块是“配置的唯一入口”：
- 所有路径都从项目根目录推导，保证在任意工作目录下运行都不会找错文件；
- 检索/求解阈值集中放在这里，方便调参；
- **导入本模块时会用 python-dotenv 自动读取项目根目录的 `.env`**，因此运行
  `eval/run_llm_baseline.py` 时不需要手动执行 `set -a; source .env` 或设置
  PowerShell 环境变量。

`load_dotenv(override=True)` 的语义：**`.env` 中的设置优先**，会覆盖同名
进程环境变量；`.env` 里没有的键才继续沿用命令行/系统环境变量。这样只维护
一份 `.env` 就能稳定复现实验配置，临时切换模型时再在 `.env` 中改即可。
主系统（检索、计算、拒答、自校验、60 题评测）完全不依赖 LLM，也不依赖
`.env` 是否存在。
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

# ----------------------------------------------------------------------
# 路径常量
# ----------------------------------------------------------------------
# ROOT 指向 `课题五_..._v6/`，即 src/ 的上一级。
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"                 # 数据总目录
RAW_DIR = DATA_DIR / "raw"               # 人工维护的原始资料
LIBRARY_DIR = RAW_DIR / "library"        # 资料汇编正文
MANUAL_PATH = LIBRARY_DIR / "摄影光学与曝光计算资料汇编.md"
SOURCES_PATH = RAW_DIR / "sources.json"  # 上游来源元数据（URL/修订号）
FORMULAS_PATH = RAW_DIR / "formulas.json"  # 32 张结构化公式卡
LOG_DIR = ROOT / "logs"                  # 运行日志
EVAL_DIR = ROOT / "eval"                 # 评测脚本与结果

# ----------------------------------------------------------------------
# 自动加载 .env（python-dotenv）
# ----------------------------------------------------------------------
ENV_FILE = ROOT / ".env"
if ENV_FILE.exists():
    # override=True：.env 中的设置优先，覆盖同名进程环境变量。
    load_dotenv(dotenv_path=ENV_FILE, override=True, encoding="utf-8-sig")
    _ENV_FILE_VALUES = dotenv_values(dotenv_path=ENV_FILE, encoding="utf-8-sig")
    ENV_FILE_LOADED: Path | None = ENV_FILE
    # 列出 .env 中实际配置了非空值的键（只报告键名，绝不输出值）。
    ENV_KEYS_LOADED = [
        key for key, value in _ENV_FILE_VALUES.items()
        if value not in (None, "")
    ]
else:
    ENV_FILE_LOADED = None
    ENV_KEYS_LOADED = []

# 资料在回答中的统一称呼与文档 id。
MANUAL_TITLE = "摄影光学与曝光计算资料汇编"
MANUAL_DOC_ID = "摄影光学与曝光计算资料汇编"
DOCUMENT_NAME = "摄影光学与曝光计算资料汇编.md"

# 构建后 `data/knowledge/` 下应存在的文件/目录；CLI 的 build 输出会逐项检查。
KNOWLEDGE_FILES = [
    "kg.json",
    "kg.ttl",
    "context_graph.json",
    "provenance.db",
    "chunks.jsonl",
    "build_report.json",
    "vector_store",
]

# ----------------------------------------------------------------------
# 检索与回答阈值
# ----------------------------------------------------------------------
RETRIEVAL_MIN_SCORE = 2.2          # 检索最高分低于此值：视为知识库外
RETRIEVAL_AMBIGUITY_MARGIN = 0.12  # 前两名相对差小于此值：视为“目标有歧义”
CONCEPT_MIN_CHUNK_SCORE = 0.8      # 概念解释时，分块检索的最低可接受分
SOLVER_MAX_DEPTH = 4              # 跨公式求解最多 4 步
SOLVER_MAX_STATES = 6000          # 优先队列最多展开 6000 个状态，防止组合爆炸
SOLVER_SCAN_POINTS = 240          # 数值反解在变量范围内扫描 240 个点
SOLVER_BISECTION_ITERS = 90       # 找到变号区间后二分 90 次

# ----------------------------------------------------------------------
# 可选 LLM（OpenAI 兼容或 Anthropic 兼容）
# ----------------------------------------------------------------------
# 读取顺序：
#   1. 项目根目录 `.env`（python-dotenv 以 override=True 加载，优先级最高）；
#   2. 进程环境变量（`.env` 中没有的键才使用）；
#   3. 代码中的空字符串/默认值。
# 本项目不会在代码里保存任何密钥，也不把密钥写入日志。
LLM_BASE_URL = os.environ.get("LLM_BASE_URL") or os.environ.get("ANTHROPIC_BASE_URL", "")
LLM_API_KEY = os.environ.get("LLM_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN", "")
LLM_MODEL = os.environ.get("LLM_MODEL") or os.environ.get("ANTHROPIC_MODEL", "")
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "anthropic-compatible")
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "90"))
LLM_MAX_RETRIES = int(os.environ.get("LLM_MAX_RETRIES", "2"))
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0"))
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "1200"))

# ----------------------------------------------------------------------
# 运行限制
# ----------------------------------------------------------------------
MAX_QUESTION_CHARS = 2000  # 超过此长度的输入直接判为 invalid，避免解析器被拖垮
