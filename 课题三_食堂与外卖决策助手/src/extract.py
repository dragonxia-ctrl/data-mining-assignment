# -*- coding: utf-8 -*-
"""领域抽取：把合成菜单转换成 Semantica 兼容的实体/关系与可检索文本。

分工说明
--------
Semantica 0.7.0 的默认 NER 依赖英文 spaCy 模型，中文菜单直接送进去几乎抽不到
有效实体。因此本模块只承担“领域中文规则抽取”：从结构化菜单生成
``entities`` / ``relationships`` 以及便于 TextSplitter 切块的说明文本；
实体合并、建图、中心性、图查询、溯源与导出仍全部由 Semantica 完成。
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .config import (
    ALLERGEN_NODE_PREFIX,
    ALLOWED_VENUE_TYPES,
    CORE_TAGS,
    DISH_NODE_PREFIX,
    INGREDIENT_NODE_PREFIX,
    MENU_PATH,
    PREFERENCES_PATH,
    RATINGS_PATH,
    RAW_DIR,
    TAG_NODE_PREFIX,
    VENUE_NODE_PREFIX,
    load_json,
    relative_source,
    write_json,
)


class MenuDataError(ValueError):
    """菜单结构或领域约束不满足项目要求。"""


class MenuExtractor:
    """合成菜单的读取、校验、文档化与规则抽取。"""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.raw_dir = self.root / "data" / "raw"
        self.menu_path = self.raw_dir / "menu.json"
        self.preferences_path = self.raw_dir / "preferences.json"
        self.ratings_path = self.raw_dir / "ratings.json"

    # ------------------------------------------------------------------
    # 读取与校验
    # ------------------------------------------------------------------
    def load_menu(self) -> Dict[str, Any]:
        menu = load_json(self.menu_path)
        if not isinstance(menu, dict) or "dishes" not in menu or "venues" not in menu:
            raise MenuDataError("menu.json 必须包含 venues 与 dishes 两个数组")
        return menu

    def load_preferences(self) -> Dict[str, Any]:
        prefs = load_json(self.preferences_path)
        if not isinstance(prefs, dict):
            raise MenuDataError("preferences.json 必须是 JSON 对象")
        return prefs

    def load_ratings(self) -> List[Dict[str, Any]]:
        rows = load_json(self.ratings_path, default=[])
        if not isinstance(rows, list):
            raise MenuDataError("ratings.json 必须是 JSON 数组（可为空）")
        return rows

    def load_rating_summary(self) -> Dict[str, Dict[str, float]]:
        """把原始 ratings.json 汇总成 dish -> {avg,count}，用于重建图时回填。"""
        grouped: Dict[str, List[int]] = defaultdict(list)
        for row in self.load_ratings():
            if not isinstance(row, dict) or row.get("target_type") != "dish":
                continue
            tid = str(row.get("target_id", ""))
            stars = row.get("stars")
            if tid and isinstance(stars, (int, float)) and 1 <= float(stars) <= 5:
                grouped[tid].append(int(stars))
        return {
            tid: {"avg": round(sum(vals) / len(vals), 3), "count": len(vals)}
            for tid, vals in grouped.items()
            if vals
        }

    def validate_menu(self, menu: Dict[str, Any]) -> Dict[str, Any]:
        """校验题目硬性数据要求，并返回可用于文档的统计摘要。"""
        venues = menu.get("venues") or []
        dishes = menu.get("dishes") or []
        errors: List[str] = []
        venue_ids = set()
        canteen_count = delivery_count = 0
        for venue in venues:
            if not isinstance(venue, dict) or not venue.get("id") or not venue.get("name"):
                errors.append("存在缺少 id/name 的窗口")
                continue
            vid = str(venue["id"])
            if vid in venue_ids:
                errors.append(f"窗口 id 重复：{vid}")
            venue_ids.add(vid)
            vtype = venue.get("type")
            if vtype not in ALLOWED_VENUE_TYPES:
                errors.append(f"窗口 {vid} 的 type 非法：{vtype}")
            if vtype == "canteen":
                canteen_count += 1
            elif vtype == "delivery":
                delivery_count += 1
        if len(venues) < 6:
            errors.append("至少需要 6 个窗口/店铺")
        if canteen_count < 3 or delivery_count < 3:
            errors.append("至少需要 3 个食堂窗口和 3 个外卖店铺")
        if len(dishes) < 30:
            errors.append("菜单至少需要 30 道菜")

        dish_ids = set()
        tag_counter: Counter = Counter()
        allergen_counter: Counter = Counter()
        cilantro_count = 0
        unknown_count = 0
        bad_prices: List[str] = []
        for dish in dishes:
            if not isinstance(dish, dict) or not dish.get("id") or not dish.get("name"):
                errors.append("存在缺少 id/name 的菜品")
                continue
            did = str(dish["id"])
            if did in dish_ids:
                errors.append(f"菜品 id 重复：{did}")
            dish_ids.add(did)
            if dish.get("venue_id") not in venue_ids:
                errors.append(f"{did} 的 venue_id 不存在：{dish.get('venue_id')}")
            price = dish.get("price")
            if not isinstance(price, (int, float)) or not (5 <= float(price) <= 40):
                errors.append(f"{did} 的价格不在 5-40 元：{price}")
                bad_prices.append(did)
            spicy = dish.get("spicy")
            if not isinstance(spicy, int) or not (0 <= spicy <= 3):
                errors.append(f"{did} 的辣度非法：{spicy}")
            if not isinstance(dish.get("ingredients"), list) or not dish.get("ingredients"):
                errors.append(f"{did} 缺少配料")
            if not isinstance(dish.get("tags"), list):
                errors.append(f"{did} 缺少 tags")
            tags = [str(t) for t in dish.get("tags") or []]
            tag_counter.update(tags)
            status = dish.get("allergen_status", "known")
            allergens = [str(a) for a in dish.get("allergens") or []]
            if status == "unknown":
                unknown_count += 1
            else:
                for allergen in allergens:
                    allergen_counter[allergen] += 1
                ingredient_allergens = {
                    str(a)
                    for ing in dish.get("ingredients") or []
                    for a in (ing.get("allergens") or [])
                }
                if set(allergens) != ingredient_allergens:
                    errors.append(
                        f"{did} 的 allergens 与配料中的过敏原不一致："
                        f"{sorted(allergens)} != {sorted(ingredient_allergens)}"
                    )
            ingredient_names = [
                str(ing.get("name", ""))
                for ing in dish.get("ingredients") or []
                if isinstance(ing, dict)
            ]
            if any("香菜" in name for name in ingredient_names):
                cilantro_count += 1

        if any(tag not in tag_counter for tag in CORE_TAGS):
            errors.append("标签覆盖不足，必须包含：" + "、".join(CORE_TAGS))
        if allergen_counter.get("花生", 0) < 3:
            errors.append("至少需要 3 道含花生菜品（用于过敏安全演示）")
        if cilantro_count < 3:
            errors.append("至少需要 3 道含香菜菜品（用于忌口演示）")
        if unknown_count < 2:
            errors.append("至少需要 2 道过敏原未知菜品")
        if errors:
            raise MenuDataError("菜单校验失败：\n- " + "\n- ".join(errors))

        return {
            "venues": len(venues),
            "canteens": canteen_count,
            "delivery": delivery_count,
            "dishes": len(dishes),
            "price_min": min(float(d["price"]) for d in dishes),
            "price_max": max(float(d["price"]) for d in dishes),
            "tags": dict(tag_counter),
            "peanut_dishes": [str(d["id"]) for d in dishes if "花生" in (d.get("allergens") or [])],
            "cilantro_dishes": [
                str(d["id"])
                for d in dishes
                if any("香菜" in str(i.get("name", "")) for i in d.get("ingredients") or [])
            ],
            "unknown_allergen_dishes": [
                str(d["id"]) for d in dishes if d.get("allergen_status") == "unknown"
            ],
            "bad_prices": bad_prices,
        }

    # ------------------------------------------------------------------
    # 语义图输入（Dish / Venue / Ingredient / Allergen / Tag）
    # ------------------------------------------------------------------
    def _source_meta(self, section: str, quote: str) -> Dict[str, Any]:
        return {
            "source": relative_source(self.root, self.menu_path),
            "page": 1,
            "section": section,
            "quote": quote,
        }

    @staticmethod
    def _rel(source: str, target: str, rel_type: str, metadata: Dict[str, Any],
             confidence: float = 0.99) -> Dict[str, Any]:
        return {
            "source": source,
            "target": target,
            "type": rel_type,
            "confidence": confidence,
            "metadata": metadata,
        }

    def extract_entities_relationships(
        self,
        menu: Dict[str, Any],
        ratings_summary: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> Dict[str, Any]:
        """输出 Semantica GraphBuilder 需要的 entities/relationships。

        同一个配料、过敏原或标签会在多道菜中出现，故意保留重复实体条目，
        由 ``GraphBuilder(merge_entities=True)`` 完成合并；这一步是本项目真实
        使用 Semantica 实体消解能力的证据。
        """
        ratings_summary = ratings_summary or {}
        venues = {str(v["id"]): v for v in menu.get("venues", [])}
        entities: List[Dict[str, Any]] = []
        relationships: List[Dict[str, Any]] = []
        seen_relationship_keys = set()

        def add_entity(prefix: str, raw_id: str, name: str, etype: str,
                       section: str, quote: str, extra: Optional[Dict[str, Any]] = None) -> str:
            node_id = f"{prefix}{raw_id}"
            meta = self._source_meta(section, quote)
            meta.update(extra or {})
            entities.append({
                "id": node_id,
                "name": name,
                "type": etype,
                "confidence": 0.99,
                "metadata": meta,
            })
            return node_id

        def add_rel(src: str, dst: str, rtype: str, section: str, quote: str,
                    confidence: float = 0.99) -> None:
            key = (src, dst, rtype)
            if key in seen_relationship_keys:
                return
            seen_relationship_keys.add(key)
            relationships.append(self._rel(
                src, dst, rtype, self._source_meta(section, quote), confidence=confidence,
            ))

        # 窗口 / 店铺
        for vid, venue in venues.items():
            quote = (
                f"{venue.get('name')}（{venue.get('type')}，{venue.get('location', '')}）"
                f"营业时间 {venue.get('hours', '')}"
            )
            add_entity(
                VENUE_NODE_PREFIX, vid, str(venue.get("name")), "Venue",
                f"venues/{vid}", quote,
                {
                    "venue_type": venue.get("type"),
                    "location": venue.get("location"),
                    "hours": venue.get("hours"),
                    "delivery_fee": venue.get("delivery_fee", 0.0),
                },
            )

        for dish in menu.get("dishes", []):
            did = str(dish["id"])
            dish_name = str(dish["name"])
            venue = venues.get(str(dish.get("venue_id")), {})
            section = f"dishes/{did}"
            quote = str(dish.get("description") or dish_name)
            node_id = f"{DISH_NODE_PREFIX}{did}"
            user_summary = ratings_summary.get(did) or {}
            dish_meta = {
                "venue_id": dish.get("venue_id"),
                "price": float(dish.get("price", 0)),
                "spicy": int(dish.get("spicy", 0)),
                "tags": list(dish.get("tags") or []),
                "allergen_status": dish.get("allergen_status", "known"),
                "declared_allergens": list(dish.get("allergens") or []),
                "available": bool(dish.get("available", True)),
                "menu_rating": float(dish.get("rating", 0)),
                "menu_rating_count": int(dish.get("rating_count", 0)),
                "protein_g": float(dish.get("protein_g", 0)),
                "vegetable_g": float(dish.get("vegetable_g", 0)),
                "freshness": float(dish.get("freshness", 0)),
                "venue_name": venue.get("name"),
            }
            if user_summary:
                dish_meta["user_rating_avg"] = float(user_summary.get("avg", 0))
                dish_meta["user_rating_count"] = int(user_summary.get("count", 0))
            add_entity(DISH_NODE_PREFIX, did, dish_name, "Dish", section, quote, dish_meta)
            add_rel(node_id, f"{VENUE_NODE_PREFIX}{dish.get('venue_id')}", "SERVED_AT",
                    section, f"{dish_name} 由 {venue.get('name')} 提供。")

            for tag in dish.get("tags") or []:
                tag = str(tag)
                tag_id = add_entity(
                    TAG_NODE_PREFIX, tag, tag, "Tag", "tags", f"合成菜单标签：{tag}",
                    {"tag": tag},
                )
                add_rel(node_id, tag_id, "HAS_TAG", section, f"{dish_name} 标签：{tag}。")

            for ing in dish.get("ingredients") or []:
                if not isinstance(ing, dict) or not ing.get("name"):
                    continue
                ing_name = str(ing["name"])
                ing_id = add_entity(
                    INGREDIENT_NODE_PREFIX, ing_name, ing_name, "Ingredient",
                    section, f"{dish_name} 的配料：{ing_name}。",
                    {"menu_name": ing_name},
                )
                add_rel(node_id, ing_id, "CONTAINS", section,
                        f"{dish_name} 含配料 {ing_name}。")
                if dish.get("allergen_status", "known") == "unknown":
                    continue
                for allergen in ing.get("allergens") or []:
                    allergen = str(allergen)
                    allergen_id = add_entity(
                        ALLERGEN_NODE_PREFIX, allergen, allergen, "Allergen",
                        "allergen-taxonomy", f"合成过敏原词表：{allergen}。",
                        {"allergen": allergen},
                    )
                    add_rel(ing_id, allergen_id, "HAS_ALLERGEN", section,
                            f"配料 {ing_name} 标注过敏原 {allergen}。")

        return {
            "entities": entities,
            "relationships": relationships,
            "stats": {
                "raw_entity_entries": len(entities),
                "raw_relationships": len(relationships),
                "unique_entity_ids": len({str(e["id"]) for e in entities}),
                "entity_types": dict(Counter(str(e["type"]) for e in entities)),
                "relationship_types": dict(Counter(str(r["type"]) for r in relationships)),
            },
        }

    def menu_documents(self, menu: Dict[str, Any]) -> List[Dict[str, Any]]:
        """为 TextSplitter 生成可检索的菜单说明，每道菜一个文档。"""
        venues = {str(v["id"]): v for v in menu.get("venues", [])}
        docs = []
        for dish in menu.get("dishes", []):
            did = str(dish["id"])
            venue = venues.get(str(dish.get("venue_id")), {})
            status = dish.get("allergen_status", "known")
            ingredients = "、".join(
                str(ing.get("name")) for ing in dish.get("ingredients") or []
                if isinstance(ing, dict)
            )
            allergens = "、".join(str(a) for a in dish.get("allergens") or []) or "无已知过敏原"
            text = (
                f"# {dish.get('name')}（{did}）\n"
                f"窗口或店铺：{venue.get('name', '')}（{venue.get('type', '')}，{venue.get('location', '')}）。\n"
                f"价格：{float(dish.get('price', 0)):.1f} 元；辣度：{dish.get('spicy')}；"
                f"可售：{'是' if dish.get('available', True) else '否'}；"
                f"标签：{'、'.join(str(t) for t in dish.get('tags') or [])}。\n"
                f"配料：{ingredients}。\n"
                f"过敏原标注：{allergens}；过敏原状态：{status}。\n"
                f"简介：{dish.get('description', '')}\n"
            )
            docs.append({
                "doc_id": f"dish-{did}",
                "title": f"合成菜单｜{dish.get('name')}",
                "text": text,
                "source": relative_source(self.root, self.menu_path),
                "section": f"dishes/{did}",
                "quote": str(dish.get("description") or dish.get("name")),
                "metadata": {"dish_id": did, "venue_id": dish.get("venue_id"), "synthetic": True},
            })
        return docs

    def preference_document(self, prefs: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "doc_id": "preferences-demo-user",
            "title": "合成偏好档案",
            "text": (
                "# 合成用户偏好档案\n"
                f"过敏原：{'、'.join(prefs.get('allergens') or []) or '无'}。\n"
                f"忌口配料：{'、'.join(prefs.get('avoid_ingredients') or []) or '无'}。\n"
                f"辣度耐受：{prefs.get('spicy_tolerance', 0)}；预算：{prefs.get('budget', 0)} 元。\n"
                f"目标：{'、'.join(prefs.get('goals') or []) or '无'}。\n"
                "说明：偏好为合成数据，过敏与忌口必须人工确认。\n"
            ),
            "source": relative_source(self.root, self.preferences_path),
            "section": "preferences",
            "quote": "合成偏好档案，花生过敏、不吃香菜。",
            "metadata": {"synthetic": True, "user_id": prefs.get("user_id", "demo-user")},
        }


def build_knowledge_base(
    root: Path,
    kb: Optional[Any] = None,
    ratings_summary: Optional[Dict[str, Dict[str, float]]] = None,
    similarity_threshold: float = 0.85,
) -> Dict[str, Any]:
    """完整的“读入 -> 切块 -> 抽取 -> Semantica 建图”构建入口。"""
    root = Path(root).resolve()
    extractor = MenuExtractor(root)
    menu = extractor.load_menu()
    preferences = extractor.load_preferences()
    validation = extractor.validate_menu(menu)
    if ratings_summary is None:
        ratings_summary = extractor.load_rating_summary()

    if kb is None:
        from .semantica_kb import SemanticaKB
        kb = SemanticaKB(root, namespace="canteen_delivery")

    kb.reset()
    ingested_files: List[str] = []
    # 硬性要求：原始文件先经过 Semantica FileIngestor。
    for path in (extractor.menu_path, extractor.preferences_path, extractor.ratings_path):
        if not path.exists():
            continue
        try:
            kb.ingest_file(path, doc_id=f"raw-{path.stem}", title=f"原始文件 {path.name}",
                           section="raw")
            ingested_files.append(relative_source(root, path))
        except Exception as exc:  # 单文件失败不阻断；仍保留后续结构化抽取
            kb.ingest_text(
                path.read_text(encoding="utf-8", errors="replace"),
                doc_id=f"raw-{path.stem}", title=f"原始文件 {path.name}",
                source=relative_source(root, path), section="raw-fallback",
            )
            ingested_files.append(f"{relative_source(root, path)} (fallback: {exc.__class__.__name__})")

    # 可读菜单文档，由 Semantica TextSplitter 切块，供图扩展检索使用。
    for doc in extractor.menu_documents(menu):
        kb.ingest_text(
            text=doc["text"], doc_id=doc["doc_id"], title=doc["title"],
            source=doc["source"], page=1, section=doc["section"],
            metadata=doc["metadata"],
        )
    pref_doc = extractor.preference_document(preferences)
    kb.ingest_text(
        text=pref_doc["text"], doc_id=pref_doc["doc_id"], title=pref_doc["title"],
        source=pref_doc["source"], page=1, section=pref_doc["section"],
        metadata=pref_doc["metadata"],
    )

    extraction = extractor.extract_entities_relationships(menu, ratings_summary)
    raw_path = kb.knowledge_dir / "raw_extraction.json"
    write_json(raw_path, {
        "entities": extraction["entities"],
        "relationships": extraction["relationships"],
        "stats": extraction["stats"],
        "synthetic": True,
    })
    try:
        kb.build(
            extraction["entities"], extraction["relationships"],
            similarity_threshold=similarity_threshold,
        )
    except Exception as exc:
        raise RuntimeError(
            "Semantica GraphBuilder 建图失败；原始抽取结果已保留在 "
            f"{raw_path}。原因：{exc}"
        ) from exc

    return {
        "kb": kb,
        "menu": menu,
        "preferences": preferences,
        "validation": validation,
        "ingested_files": ingested_files,
        "extraction_stats": extraction["stats"],
        "raw_extraction_path": str(raw_path),
    }


def load_menu_bundle(root: Path) -> Dict[str, Any]:
    """不构建图时读取菜单、偏好和校验摘要。"""
    extractor = MenuExtractor(root)
    menu = extractor.load_menu()
    return {
        "menu": menu,
        "preferences": extractor.load_preferences(),
        "validation": extractor.validate_menu(menu),
    }
