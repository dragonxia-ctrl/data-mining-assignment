# -*- coding: utf-8 -*-
"""课题三 食堂与外卖决策助手：全局配置。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
KNOWLEDGE_DIR = PROJECT_ROOT / "data" / "knowledge"
LOGS_DIR = PROJECT_ROOT / "logs"

MENU_PATH = RAW_DIR / "menu.json"
PREFERENCES_PATH = RAW_DIR / "preferences.json"
RATINGS_PATH = RAW_DIR / "ratings.json"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "app_state.db"

# 软打分默认权重；可通过 DecisionService(scoring_weights=...) 覆盖。
DEFAULT_SCORING_WEIGHTS: Dict[str, float] = {
    "taste": 0.20,
    "price": 0.16,
    "bayesian": 0.18,
    "nutrition": 0.16,
    "freshness": 0.10,
    "feedback": 0.20,
}

# 贝叶斯评分先验：适合展示“评论少的新菜不因单个五星冲顶”的收缩效果。
RATING_PRIOR_MEAN = 4.0
RATING_PRIOR_COUNT = 8.0

CORE_TAGS = ("清淡", "辣", "高蛋白", "素食", "主食", "饮品")
ALLOWED_VENUE_TYPES = ("canteen", "delivery")
DISH_NODE_PREFIX = "DISH:"
VENUE_NODE_PREFIX = "VENUE:"
INGREDIENT_NODE_PREFIX = "ING:"
ALLERGEN_NODE_PREFIX = "ALLERGEN:"
TAG_NODE_PREFIX = "TAG:"


def load_json(path: Path, default: Any = None) -> Any:
    """读取 UTF-8 JSON；失败时返回 default（调用方决定是否视为硬错误）。"""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        if default is not None:
            return default
        raise


def write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def dish_node_id(dish_id: str) -> str:
    return f"{DISH_NODE_PREFIX}{dish_id}"


def venue_node_id(venue_id: str) -> str:
    return f"{VENUE_NODE_PREFIX}{venue_id}"


def relative_source(root: Path, path: Path) -> str:
    """尽量输出相对项目根目录的来源路径，便于迁移。"""
    root, path = Path(root).resolve(), Path(path).resolve()
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))
