# -*- coding: utf-8 -*-
"""项目入口：python main.py <command>。"""
from __future__ import annotations

import sys
from pathlib import Path

# 允许从项目根目录直接运行，而不依赖安装为包
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
