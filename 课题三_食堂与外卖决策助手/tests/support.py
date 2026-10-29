# -*- coding: utf-8 -*-
"""unittest 共享夹具：在项目内临时目录构建一次真实 Semantica 图。

图构建较重（FileIngestor/TextSplitter/GraphBuilder/ContextGraph），因此所有
测试共享同一份只读图；每个测试使用独立的 SQLite 业务库，避免评分与黑名单
相互污染。需要写图 metadata 的测试会复制一份知识文件再修改。
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, Tuple

from src.extract import build_knowledge_base
from src.semantica_kb import SemanticaKB
from src.services import DecisionService
from src.store import AppStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
SANDBOX = TESTS_DIR / "_sandbox"
shutil.rmtree(SANDBOX, ignore_errors=True)
SANDBOX.mkdir(parents=True, exist_ok=True)

SHARED_ROOT = SANDBOX / "shared"
(SHARED_ROOT / "data").mkdir(parents=True, exist_ok=True)
shutil.copytree(PROJECT_ROOT / "data" / "raw", SHARED_ROOT / "data" / "raw")
(SHARED_ROOT / "logs").mkdir(parents=True, exist_ok=True)

_BOOTSTRAP_STORE = AppStore(SHARED_ROOT / "data" / "bootstrap.db")
SHARED_KB = SemanticaKB(SHARED_ROOT, namespace="canteen_delivery_test")
BUILT: Dict[str, Any] = build_knowledge_base(
    SHARED_ROOT,
    kb=SHARED_KB,
    ratings_summary=_BOOTSTRAP_STORE.all_dish_rating_summary(),
)
MENU = BUILT["menu"]
PREFERENCES = BUILT["preferences"]
VALIDATION = BUILT["validation"]


def make_service(name: str, **kwargs: Any) -> DecisionService:
    """为单个测试创建独立 SQLite 状态库，共享已构建的 Semantica 图。"""
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
    store = AppStore(SANDBOX / f"store_{safe_name}.db")
    return DecisionService(
        SHARED_ROOT,
        kb=SHARED_KB,
        store=store,
        menu=MENU,
        preferences=PREFERENCES,
        auto_build=False,
        **kwargs,
    )


def copy_shared_project(name: str, with_graph: bool = True) -> Path:
    """复制原始数据与（可选）知识文件，供需要写图的测试使用。"""
    root = SANDBOX / f"copy_{name}"
    shutil.rmtree(root, ignore_errors=True)
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    shutil.copytree(PROJECT_ROOT / "data" / "raw", root / "data" / "raw")
    if with_graph:
        shutil.copytree(SHARED_ROOT / "data" / "knowledge", root / "data" / "knowledge")
    return root


def fresh_graph_project(name: str) -> Tuple[Path, SemanticaKB, Dict[str, Any]]:
    """完整重建一份独立图，用于验证“从零构建”而不依赖共享图。"""
    root = SANDBOX / f"fresh_{name}"
    shutil.rmtree(root, ignore_errors=True)
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    shutil.copytree(PROJECT_ROOT / "data" / "raw", root / "data" / "raw")
    store = AppStore(root / "data" / "state.db")
    kb = SemanticaKB(root, namespace="canteen_delivery_fresh")
    built = build_knowledge_base(
        root, kb=kb, ratings_summary=store.all_dish_rating_summary(),
    )
    return root, kb, built
