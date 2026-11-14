# -*- coding: utf-8 -*-
"""摄影曝光与景深领域的规则抽取器。

Semantica 自带的中文 NER 依赖英文 spaCy 模型，本机没有中文模型，因此中文
公式、变量、单位、适用条件与来源由本模块用结构化公式卡和规则显式抽取。
输出严格采用 Semantica `GraphBuilder` 接受的数据形状；图的构建、实体合并、
中心性、查询、溯源和导出仍全部交给 Semantica。
"""
from __future__ import annotations

import json
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from .config import DOCUMENT_NAME, FORMULAS_PATH, MANUAL_PATH, ROOT

FORMULA_TYPES = {"FORMULA", "VARIABLE", "UNIT", "CONDITION", "SOURCE"}

UNIT_LABELS = {
    "f-number": "光圈 f-number（无量纲）",
    "s": "秒（s）",
    "EV": "曝光值（EV）",
    "ISO": "感光度（ISO）",
    "mm": "毫米（mm）",
    "m": "米（m）",
    "um": "微米（μm）",
    "rad": "弧度（rad）",
    "dimensionless": "无量纲",
}


class FormulaDataError(ValueError):
    """公式卡或手册数据不满足内置一致性要求。"""


def load_formulas(path: Path | None = None) -> List[Dict[str, Any]]:
    path = Path(path or FORMULAS_PATH)
    if not path.exists():
        raise FormulaDataError(f"公式卡文件不存在：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    cards = data.get("formulas", [])
    if not isinstance(cards, list) or not cards:
        raise FormulaDataError("formulas.json 中没有 formulas 数组")
    seen: set[str] = set()
    required = {"id", "name", "expression", "output_symbol", "variables", "conditions", "source", "example", "keywords"}
    for card in cards:
        missing = required - set(card)
        if missing:
            raise FormulaDataError(f"公式卡 {card.get('id', '?')} 缺少字段：{sorted(missing)}")
        if card["id"] in seen:
            raise FormulaDataError(f"公式 id 重复：{card['id']}")
        seen.add(card["id"])
        symbols = {v["symbol"] for v in card["variables"]}
        if card["output_symbol"] not in symbols:
            raise FormulaDataError(f"{card['id']} 的输出变量不在 variables 中")
        if not card.get("conditions"):
            raise FormulaDataError(f"{card['id']} 没有适用条件")
        if not card.get("source", {}).get("page"):
            raise FormulaDataError(f"{card['id']} 没有来源页码")
    return cards


def validate_against_manual(cards: Iterable[Dict[str, Any]], manual_path: Path | None = None) -> None:
    """确认每张公式卡的来源引文确实出现在手册中。"""
    manual_path = Path(manual_path or MANUAL_PATH)
    if not manual_path.exists():
        raise FormulaDataError(f"手册不存在：{manual_path}")
    text = manual_path.read_text(encoding="utf-8")
    missing = []
    for card in cards:
        quote = card["source"].get("quote", "")
        if quote and quote not in text:
            missing.append(f"{card['id']}: {quote}")
    if missing:
        raise FormulaDataError("以下来源引文未出现在手册中：" + " | ".join(missing))


def _source_path() -> str:
    try:
        return str(MANUAL_PATH.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(MANUAL_PATH)


def _source_meta(card: Dict[str, Any]) -> Dict[str, Any]:
    src = card["source"]
    return {
        "source": _source_path(),
        "document": src.get("document", DOCUMENT_NAME),
        "chapter": src.get("chapter", ""),
        "section": src.get("section", ""),
        "page": int(src.get("page", 1)),
        "quote": src.get("quote", ""),
    }


def _add_unique(seq: List[str], value: str) -> None:
    if value not in seq:
        seq.append(value)


def build_graph_payload(cards: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """把公式卡转换成 Semantica entities / relationships。

    实体类型固定为 FORMULA / VARIABLE / UNIT / CONDITION / SOURCE；关系类型为
    HAS_VARIABLE / IN_UNIT / APPLIES_WHEN / CITES / RELATED_TO。
    """
    entities: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    relationships: "OrderedDict[Tuple[str, str, str], Dict[str, Any]]" = OrderedDict()

    var_index: Dict[str, Dict[str, Any]] = {}
    cond_index: Dict[str, Dict[str, Any]] = {}
    source_index: Dict[str, Dict[str, Any]] = {}
    unit_seen: set[str] = set()

    def add_entity(entity: Dict[str, Any]) -> None:
        eid = str(entity["id"])
        if eid not in entities:
            entities[eid] = entity
        else:
            # 同一实体在不同公式中重复出现时，只补全缺失的元数据。
            old = entities[eid].setdefault("metadata", {})
            for key, value in (entity.get("metadata") or {}).items():
                old.setdefault(key, value)

    def add_relationship(source: str, target: str, rtype: str, confidence: float,
                         metadata: Dict[str, Any] | None = None) -> None:
        key = (source, target, rtype)
        if key not in relationships:
            relationships[key] = {
                "source": source,
                "target": target,
                "type": rtype,
                "confidence": float(confidence),
                "metadata": metadata or {},
            }

    # 先收集变量、条件、单位与来源，便于去重和统计。
    for card in cards:
        meta = _source_meta(card)
        for var in card["variables"]:
            vid = f"VAR:{var['symbol']}:{var['unit']}"
            if vid not in var_index:
                var_index[vid] = {
                    "id": vid,
                    "symbol": var["symbol"],
                    "name": var.get("name", var["symbol"]),
                    "unit": var["unit"],
                    "min": float(var["min"]),
                    "max": float(var["max"]),
                    "roles": [],
                    "formula_ids": [],
                    "aliases": list(var.get("aliases", [])),
                    "description": var.get("description", ""),
                    "meta": meta,
                }
            entry = var_index[vid]
            entry["min"] = min(entry["min"], float(var["min"]))
            entry["max"] = max(entry["max"], float(var["max"]))
            _add_unique(entry["roles"], var["role"])
            _add_unique(entry["formula_ids"], card["id"])
            for alias in var.get("aliases", []):
                _add_unique(entry["aliases"], alias)

        for cond in card["conditions"]:
            cid = f"COND:{cond['id']}"
            if cid not in cond_index:
                cond_index[cid] = {
                    "id": cid,
                    "condition_id": cond["id"],
                    "text": cond["text"],
                    "meta": meta,
                }

        page = int(card["source"]["page"])
        sid = f"SOURCE:P{page:02d}"
        if sid not in source_index:
            source_index[sid] = {
                "id": sid,
                "name": f"手册第{page}页 · {card['source'].get('section', '')}",
                "page": page,
                "chapter": card["source"].get("chapter", ""),
                "section": card["source"].get("section", ""),
                "quote": card["source"].get("quote", ""),
            }

        for var in card["variables"]:
            unit = var["unit"]
            if unit not in unit_seen:
                unit_seen.add(unit)
                uid = f"UNIT:{unit}"
                add_entity({
                    "id": uid,
                    "name": UNIT_LABELS.get(unit, unit),
                    "type": "UNIT",
                    "confidence": 0.99,
                    "metadata": {
                        "unit": unit,
                        "label": UNIT_LABELS.get(unit, unit),
                        "source": _source_path(),
                        "page": page,
                    },
                })

    # 公式实体
    for card in cards:
        meta = _source_meta(card)
        fid = f"FORMULA:{card['id']}"
        add_entity({
            "id": fid,
            "name": card["name"],
            "type": "FORMULA",
            "confidence": 0.98,
            "metadata": {
                "formula_id": card["id"],
                "name": card["name"],
                "display": card.get("display", card["expression"]),
                "expression": card["expression"],
                "output_symbol": card["output_symbol"],
                "aliases": list(card.get("aliases", [])),
                "keywords": list(card.get("keywords", [])),
                "related": list(card.get("related", [])),
                "source": meta["source"],
                "document": meta["document"],
                "chapter": meta["chapter"],
                "section": meta["section"],
                "page": meta["page"],
                "quote": meta["quote"],
            },
        })

    # 变量实体
    for vid, entry in var_index.items():
        meta = entry["meta"]
        add_entity({
            "id": vid,
            "name": f"{entry['symbol']}（{entry['name']}）",
            "type": "VARIABLE",
            "confidence": 0.97,
            "metadata": {
                "symbol": entry["symbol"],
                "label": entry["name"],
                "unit": entry["unit"],
                "min": entry["min"],
                "max": entry["max"],
                "roles": entry["roles"],
                "formula_ids": entry["formula_ids"],
                "aliases": entry["aliases"],
                "description": entry["description"],
                "source": meta["source"],
                "document": meta["document"],
                "chapter": meta["chapter"],
                "section": meta["section"],
                "page": meta["page"],
                "quote": meta["quote"],
            },
        })

    # 条件实体
    for cid, entry in cond_index.items():
        meta = entry["meta"]
        add_entity({
            "id": cid,
            "name": entry["text"],
            "type": "CONDITION",
            "confidence": 0.95,
            "metadata": {
                "condition_id": entry["condition_id"],
                "text": entry["text"],
                "source": meta["source"],
                "document": meta["document"],
                "chapter": meta["chapter"],
                "section": meta["section"],
                "page": meta["page"],
                "quote": meta["quote"],
            },
        })

    # 来源实体
    for sid, entry in source_index.items():
        add_entity({
            "id": sid,
            "name": entry["name"],
            "type": "SOURCE",
            "confidence": 0.99,
            "metadata": {
                "source": _source_path(),
                "document": DOCUMENT_NAME,
                "page": entry["page"],
                "chapter": entry["chapter"],
                "section": entry["section"],
                "quote": entry["quote"],
            },
        })

    # 关系：公式—变量、变量—单位、公式—单位、公式—条件、公式—来源、公式—公式
    for card in cards:
        fid = f"FORMULA:{card['id']}"
        page = int(card["source"]["page"])
        quote = card["source"].get("quote", "")
        source_id = f"SOURCE:P{page:02d}"
        add_relationship(fid, source_id, "CITES", 0.99, {
            "formula_id": card["id"], "page": page, "section": card["source"].get("section", ""),
            "quote": quote, "source": _source_path(),
        })

        for var in card["variables"]:
            vid = f"VAR:{var['symbol']}:{var['unit']}"
            uid = f"UNIT:{var['unit']}"
            add_relationship(fid, vid, "HAS_VARIABLE", 0.98, {
                "formula_id": card["id"], "symbol": var["symbol"], "role": var["role"],
                "page": page, "source": _source_path(),
            })
            add_relationship(vid, uid, "IN_UNIT", 0.99, {
                "symbol": var["symbol"], "unit": var["unit"], "page": page,
            })

        out_vars = [v for v in card["variables"] if v["symbol"] == card["output_symbol"]]
        if out_vars:
            uid = f"UNIT:{out_vars[0]['unit']}"
            add_relationship(fid, uid, "IN_UNIT", 0.99, {
                "formula_id": card["id"], "kind": "output_unit", "unit": out_vars[0]["unit"],
                "page": page,
            })

        for cond in card["conditions"]:
            add_relationship(fid, f"COND:{cond['id']}", "APPLIES_WHEN", 0.96, {
                "formula_id": card["id"], "condition_id": cond["id"], "text": cond["text"],
                "page": page, "source": _source_path(),
            })

    valid_ids = {f"FORMULA:{c['id']}" for c in cards}
    for card in cards:
        fid = f"FORMULA:{card['id']}"
        for rel in card.get("related", []):
            target = f"FORMULA:{rel}"
            if target in valid_ids:
                add_relationship(fid, target, "RELATED_TO", 0.82, {
                    "reason": "公式卡声明为相关公式", "page": int(card["source"]["page"]),
                    "source": _source_path(),
                })

    return list(entities.values()), list(relationships.values())


def extraction_summary(cards: List[Dict[str, Any]], entities: List[Dict[str, Any]],
                       relationships: List[Dict[str, Any]]) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    for e in entities:
        counts[e["type"]] = counts.get(e["type"], 0) + 1
    rel_counts: Dict[str, int] = {}
    for r in relationships:
        rel_counts[r["type"]] = rel_counts.get(r["type"], 0) + 1
    return {
        "formulas": len(cards),
        "entities": len(entities),
        "relationships": len(relationships),
        "entity_types": counts,
        "relationship_types": rel_counts,
        "source_pages": sorted({int(c["source"]["page"]) for c in cards}),
    }
