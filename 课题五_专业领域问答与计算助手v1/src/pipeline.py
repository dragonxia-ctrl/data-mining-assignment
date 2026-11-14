# -*- coding: utf-8 -*-
"""构建入口：只负责编排，知识图谱本身由 SemanticaKB 完成。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

from .config import ROOT
from .semantica_kb import SemanticaKB


def build_project(root: Path | None = None) -> Tuple[SemanticaKB, Dict[str, Any]]:
    kb = SemanticaKB(Path(root or ROOT))
    report = kb.build_from_source()
    return kb, report
