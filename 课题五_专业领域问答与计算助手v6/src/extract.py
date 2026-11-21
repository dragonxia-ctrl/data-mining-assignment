# -*- coding: utf-8 -*-
"""摄影光学与曝光领域的规则抽取器。

Semantica 自带的中文 NER 依赖英文 spaCy 模型，本机没有中文模型，因此中文
公式、变量、单位、条件、类别、常数与来源由本模块用结构化公式卡和规则显式
抽取。输出严格采用 Semantica `GraphBuilder` 接受的数据形状；图的构建、实体
合并、校验、中心性、社区、查询、溯源和导出仍全部交给 Semantica。

实体类型：FORMULA / VARIABLE / UNIT / CONDITION / SOURCE / CATEGORY / CONSTANT
关系类型：HAS_VARIABLE / IN_UNIT / APPLIES_WHEN / CITES / RELATED_TO /
          BELONGS_TO / USES_CONSTANT / DEPENDS_ON
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from semantica.kg import GraphBuilder

from .calc import expression_symbols
from .config import DOCUMENT_NAME, FORMULAS_PATH, MANUAL_PATH, ROOT
from .units import normalize_unit

# 变量角色/类别在展示时的中文标签。
ROLE_LABELS = {
    "input": "输入", "output": "输出", "derived": "派生",
    "dependency": "依赖", "constant": "常数",
}
CATEGORY_LABELS = {
    "曝光": "曝光与感光度", "滤镜": "ND 滤镜", "闪光": "闪光与平方反比",
    "拍摄": "拍摄与星空", "景深": "超焦距与景深", "微距": "微距与皮腔",
    "画幅": "画幅与视场", "衍射": "衍射与艾里斑",
}

# 资料汇编的结构标记
PAGE_MARKER_RE = re.compile(r"<!--\s*page:\s*(\d+)\s*-->", re.IGNORECASE)
SOURCE_MARKER_RE = re.compile(r"<!--\s*source:\s*([^>]+?)\s*-->", re.IGNORECASE)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


class FormulaDataError(ValueError):
    """公式卡或手册数据不满足内置一致性要求。"""


def split_manual_pages(text: str) -> Dict[int, str]:
    """按 `<!-- page: N -->` 标记把汇编切成 {页码: 正文}。"""
    matches = list(PAGE_MARKER_RE.finditer(text))
    pages: Dict[int, str] = {}
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        pages[int(m.group(1))] = text[start:end]
    return pages


def load_formulas(path: Path | None = None) -> List[Dict[str, Any]]:
    """读取并严格校验 `formulas.json`。

    校验内容：
    - 必需字段齐全、id 不重复；
    - 变量符号不重复、输出变量在 variables 中；
    - 每张卡有适用条件、来源页码/引文/URL/修订号；
    - 表达式引用的符号都已声明；
    - 变量范围 min < max；constant 必须有 default；
    - 依赖公式存在，input_map 两端符号合法。
    """
    path = Path(path or FORMULAS_PATH)
    if not path.exists():
        raise FormulaDataError(f"公式卡文件不存在：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    cards = data.get("formulas", [])
    if not isinstance(cards, list) or not cards:
        raise FormulaDataError("formulas.json 中没有 formulas 数组")

    seen: set[str] = set()
    required = {
        "id", "name", "category", "expression", "output_symbol", "variables",
        "conditions", "source", "example", "keywords",
    }
    for card in cards:
        cid = card.get("id", "?")
        missing = required - set(card)
        if missing:
            raise FormulaDataError(f"公式卡 {cid} 缺少字段：{sorted(missing)}")
        if cid in seen:
            raise FormulaDataError(f"公式 id 重复：{cid}")
        seen.add(cid)

        variables = card["variables"]
        symbols = [v["symbol"] for v in variables]
        if len(symbols) != len(set(symbols)):
            raise FormulaDataError(f"{cid} 的变量符号重复")
        if card["output_symbol"] not in symbols:
            raise FormulaDataError(f"{cid} 的输出变量不在 variables 中")
        if not card.get("conditions"):
            raise FormulaDataError(f"{cid} 没有适用条件")

        source = card.get("source", {})
        if not source.get("page"):
            raise FormulaDataError(f"{cid} 没有来源页码")
        if not source.get("quote"):
            raise FormulaDataError(f"{cid} 没有来源引文")
        if not source.get("url"):
            raise FormulaDataError(f"{cid} 没有上游 URL")
        if not source.get("revision"):
            raise FormulaDataError(f"{cid} 没有上游修订号")

        # 表达式只能引用已声明变量或数学常量。
        known = set(symbols) | {"pi", "e", "tau"}
        unknown = [s for s in expression_symbols(card["expression"]) if s not in known]
        if unknown:
            raise FormulaDataError(f"{cid} 表达式引用了未声明符号：{unknown}")

        for v in variables:
            if v.get("role") not in ROLE_LABELS:
                raise FormulaDataError(f"{cid} 变量 {v.get('symbol')} 的 role 非法")
            if float(v["min"]) >= float(v["max"]):
                raise FormulaDataError(f"{cid} 变量 {v['symbol']} 的 min 必须小于 max")
            if v.get("role") == "constant" and "default" not in v:
                raise FormulaDataError(f"{cid} 常数 {v['symbol']} 缺少 default")
        for c in card["conditions"]:
            if not c.get("id") or not c.get("text"):
                raise FormulaDataError(f"{cid} 的适用条件缺少 id/text")

    # 依赖公式必须存在，且 input_map 两端符号合法。
    by_id = {c["id"]: c for c in cards}
    for card in cards:
        for symbol, dep in (card.get("depends_on") or {}).items():
            dep_card = by_id.get(dep.get("formula_id"))
            if not dep_card:
                raise FormulaDataError(f"{card['id']} 依赖不存在的公式 {dep.get('formula_id')}")
            current_symbols = {v["symbol"] for v in card["variables"]}
            dep_symbols = {v["symbol"] for v in dep_card["variables"]}
            for dep_symbol, current_symbol in (dep.get("input_map") or {}).items():
                if dep_symbol not in dep_symbols:
                    raise FormulaDataError(
                        f"{card['id']} 的 input_map 键 {dep_symbol} 不在 {dep_card['id']} 中"
                    )
                if current_symbol not in current_symbols:
                    raise FormulaDataError(
                        f"{card['id']} 的 input_map 值 {current_symbol} 不在 {card['id']} 中"
                    )
    return cards


def validate_against_manual(cards: Iterable[Dict[str, Any]], manual_path: Path | None = None) -> None:
    """确认每张公式卡的来源引文确实出现在对应汇编页中。"""
    manual_path = Path(manual_path or MANUAL_PATH)
    if not manual_path.exists():
        raise FormulaDataError(f"手册不存在：{manual_path}")
    text = manual_path.read_text(encoding="utf-8")
    pages = split_manual_pages(text)
    if not pages:
        raise FormulaDataError("手册没有 <!-- page: N --> 页标记")
    missing: List[str] = []
    for card in cards:
        source = card["source"]
        page = int(source["page"])
        if page not in pages:
            missing.append(f"{card['id']}: 页码 {page} 不存在")
            continue
        quote = str(source.get("quote", "")).strip()
        if quote and quote not in pages[page]:
            missing.append(f"{card['id']}: 引文不在第 {page} 页：{quote[:40]}")
    if missing:
        raise FormulaDataError("以下来源引文未在手册对应页中出现：" + " | ".join(missing))


def _source_path() -> str:
    """返回资料汇编相对项目根目录的路径（统一用 / 分隔）。"""
    try:
        return str(MANUAL_PATH.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(MANUAL_PATH)


def _source_meta(card: Dict[str, Any]) -> Dict[str, Any]:
    """把公式卡 source 字段展开成实体 metadata。"""
    src = card["source"]
    return {
        "source": _source_path(),
        "document": src.get("document", DOCUMENT_NAME),
        "chapter": src.get("chapter", ""),
        "section": src.get("section", ""),
        "page": int(src.get("page", 1)),
        "quote": src.get("quote", ""),
        "url": src.get("url", ""),
        "revision": src.get("revision", ""),
        "upstream_quote": src.get("upstream_quote", ""),
        "upstream_zh": src.get("upstream_zh", ""),
    }


def _add_relationship(relationships: Dict[Tuple[str, str, str], Dict[str, Any]],
                      source: str, target: str, rtype: str, confidence: float,
                      metadata: Dict[str, Any] | None = None) -> None:
    """按 (source, target, type) 去重添加关系；重复时保留第一次。"""
    key = (source, target, rtype)
    if key not in relationships:
        relationships[key] = {
            "source": source, "target": target, "type": rtype,
            "confidence": float(confidence), "metadata": metadata or {},
        }


def _merge_by_id(entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """按实体 ID 合并；列表字段取并集，标量字段保留首次出现的值。"""
    merged: Dict[str, Dict[str, Any]] = {}
    for entity in entities:
        entity_id = str(entity.get("id") or entity.get("name"))
        if entity_id not in merged:
            merged[entity_id] = entity
            continue
        target = merged[entity_id]
        target_meta = target.setdefault("metadata", {})
        for key, value in (entity.get("metadata") or {}).items():
            if isinstance(value, list):
                existing = target_meta.setdefault(key, [])
                for item in value:
                    if item not in existing:
                        existing.append(item)
            else:
                target_meta.setdefault(key, value)
    return list(merged.values())


def build_graph_payload(cards: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """把公式卡转换成 Semantica entities / relationships。

    实体合并与同名词条去重交给 Semantica GraphBuilder(merge_entities=True)；
    本函数只负责把公式卡中的领域字段（formula_ids、roles、min/max、aliases 等）
    展开成原始实体。
    """
    raw_entities: List[Dict[str, Any]] = []
    # 变量实体的全局范围/出现次数/规范名称：同一 symbol+unit 在多张卡出现时合并。
    var_bounds: Dict[str, Tuple[float, float]] = {}
    var_occurrences: Dict[str, int] = {}
    var_names: Dict[str, str] = {}
    unit_seen: set[str] = set()
    unit_labels = {
        "f-number": "光圈 f-number（无量纲）", "s": "秒（s）", "EV": "曝光值（EV）",
        "ISO": "感光度（ISO）", "mm": "毫米（mm）", "m": "米（m）",
        "um": "微米（μm）", "deg": "度（°）", "lux": "勒克斯（lx）",
        "cd/m2": "坎德拉每平方米（cd/m²）", "dimensionless": "无量纲",
    }

    for card in cards:
        meta = _source_meta(card)
        page = int(card["source"]["page"])
        fid = f"FORMULA:{card['id']}"

        # 1) 公式实体
        raw_entities.append({
            "id": fid, "name": card["name"], "type": "FORMULA", "confidence": 0.98,
            "metadata": {
                "formula_id": card["id"], "name": card["name"],
                "display": card.get("display", card["expression"]),
                "expression": card["expression"], "output_symbol": card["output_symbol"],
                "aliases": list(card.get("aliases", [])), "keywords": list(card.get("keywords", [])),
                "related": list(card.get("related", [])), "category": card.get("category", ""),
                "tags": list(card.get("tags", [])),
                "source": meta["source"], "document": meta["document"],
                "chapter": meta["chapter"], "section": meta["section"],
                "page": meta["page"], "quote": meta["quote"],
                "url": meta["url"], "revision": meta["revision"],
                "upstream_quote": meta["upstream_quote"], "upstream_zh": meta["upstream_zh"],
            },
        })

        # 2) 变量实体（同一 symbol+unit 会出现多次，由 GraphBuilder 合并）
        for var in card["variables"]:
            unit = normalize_unit(var["unit"])
            vid = f"VAR:{var['symbol']}:{unit}"
            occurrence = var_occurrences.get(vid, 0) + 1
            var_occurrences[vid] = occurrence
            # 首次出现用规范 ID，后续重复用临时后缀；GraphBuilder 按 name 合并后会保留首个规范 ID。
            entity_id = vid if occurrence == 1 else f"{vid}#{occurrence}"
            canonical_name = var_names.setdefault(
                vid, f"{var['symbol']}（{var.get('name', var['symbol'])}）"
            )
            lo, hi = float(var["min"]), float(var["max"])
            if vid in var_bounds:
                old_lo, old_hi = var_bounds[vid]
                var_bounds[vid] = (min(old_lo, lo), max(old_hi, hi))
            else:
                var_bounds[vid] = (lo, hi)
            raw_entities.append({
                "id": entity_id, "name": canonical_name,
                "type": "VARIABLE", "confidence": 0.97,
                "metadata": {
                    "symbol": var["symbol"], "label": var.get("name", var["symbol"]),
                    "unit": unit, "min": lo, "max": hi, "roles": [var["role"]],
                    "formula_ids": [card["id"]], "aliases": list(var.get("aliases", [])),
                    "description": var.get("description", ""), "source": meta["source"],
                    "document": meta["document"], "chapter": meta["chapter"],
                    "section": meta["section"], "page": meta["page"], "quote": meta["quote"],
                },
            })

            # 3) 单位实体（每个单位只建一次）
            if unit not in unit_seen:
                unit_seen.add(unit)
                label = unit_labels.get(unit, unit)
                raw_entities.append({
                    "id": f"UNIT:{unit}", "name": label, "type": "UNIT", "confidence": 0.99,
                    "metadata": {"unit": unit, "label": label, "source": _source_path(), "page": page},
                })

        # 4) 条件实体
        for cond in card["conditions"]:
            raw_entities.append({
                "id": f"COND:{cond['id']}", "name": cond["text"], "type": "CONDITION",
                "confidence": 0.95,
                "metadata": {
                    "condition_id": cond["id"], "text": cond["text"],
                    "formula_ids": [card["id"]], "source": meta["source"],
                    "document": meta["document"], "chapter": meta["chapter"],
                    "section": meta["section"], "page": meta["page"], "quote": meta["quote"],
                },
            })

        # 5) 来源实体（按页码）
        raw_entities.append({
            "id": f"SOURCE:P{page:02d}",
            "name": f"汇编第{page}页 · {card['source'].get('section', '')}",
            "type": "SOURCE", "confidence": 0.99,
            "metadata": {
                "source": _source_path(), "document": DOCUMENT_NAME, "page": page,
                "chapter": card["source"].get("chapter", ""),
                "section": card["source"].get("section", ""),
                "quote": card["source"].get("quote", ""),
                "url": card["source"].get("url", ""),
                "revision": card["source"].get("revision", ""),
                "upstream_quote": card["source"].get("upstream_quote", ""),
                "formula_ids": [card["id"]],
            },
        })

        # 6) 类别实体
        cat = card.get("category", "其他")
        raw_entities.append({
            "id": f"CATEGORY:{cat}", "name": CATEGORY_LABELS.get(cat, cat),
            "type": "CATEGORY", "confidence": 0.98,
            "metadata": {"category": cat, "formula_ids": [card["id"]]},
        })

        # 7) 常数实体（K、2.44、500 等）
        for var in card["variables"]:
            if var.get("role") != "constant":
                continue
            symbol = var["symbol"]
            key = f"{symbol}={var.get('default')}"
            raw_entities.append({
                "id": f"CONSTANT:{key}",
                "name": f"{symbol} = {var.get('default')} {normalize_unit(var.get('unit', ''))}".strip(),
                "type": "CONSTANT", "confidence": 0.99,
                "metadata": {
                    "symbol": symbol, "value": var.get("default"),
                    "unit": normalize_unit(var.get("unit", "")),
                    "description": var.get("description", ""), "formula_ids": [card["id"]],
                },
            })

    # 变量实体交给 Semantica GraphBuilder(merge_entities=True) 合并：同一
    # symbol+unit 的重复实体按 name 合并，列表字段取并集。CONDITION/SOURCE
    # 必须按 ID 保留独立实体，因为不同条件可能共享同一句说明，不同来源页
    # 可能共享同一页名。
    raw_variables = [entity for entity in raw_entities if entity.get("type") == "VARIABLE"]
    if raw_variables:
        merged_graph = GraphBuilder(
            merge_entities=True,
            entity_resolution_strategy="exact",
            entity_resolution={"similarity_threshold": 1.0},
        ).build({"entities": raw_variables, "relationships": []})
        resolved_variables = list(merged_graph.get("entities", []))
    else:
        resolved_variables = []
    other_entities = [entity for entity in raw_entities if entity.get("type") != "VARIABLE"]
    entities = _merge_by_id(other_entities + resolved_variables)

    # GraphBuilder 对 min/max 取第一个值；这里按原始变量定义修正为全局范围。
    for entity in entities:
        if entity.get("type") != "VARIABLE":
            continue
        bounds = var_bounds.get(str(entity.get("id")))
        if bounds:
            metadata = entity.setdefault("metadata", {})
            metadata["min"], metadata["max"] = bounds

    # 8) 关系
    relationships: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for card in cards:
        fid = f"FORMULA:{card['id']}"
        page = int(card["source"]["page"])
        quote = card["source"].get("quote", "")
        source_id = f"SOURCE:P{page:02d}"

        # 公式 -> 来源页
        _add_relationship(relationships, fid, source_id, "CITES", 0.99, {
            "formula_id": card["id"], "page": page, "section": card["source"].get("section", ""),
            "quote": quote, "url": card["source"].get("url", ""),
            "revision": card["source"].get("revision", ""), "source": _source_path(),
        })
        # 公式 -> 类别
        _add_relationship(relationships, fid, f"CATEGORY:{card.get('category', '其他')}", "BELONGS_TO", 0.98, {
            "formula_id": card["id"], "category": card.get("category", ""),
        })

        # 公式 -> 变量、变量 -> 单位、公式 -> 常数
        for var in card["variables"]:
            unit = normalize_unit(var["unit"])
            vid = f"VAR:{var['symbol']}:{unit}"
            uid = f"UNIT:{unit}"
            _add_relationship(relationships, fid, vid, "HAS_VARIABLE", 0.98, {
                "formula_id": card["id"], "symbol": var["symbol"], "role": var["role"],
                "page": page, "source": _source_path(),
            })
            _add_relationship(relationships, vid, uid, "IN_UNIT", 0.99, {
                "symbol": var["symbol"], "unit": unit, "page": page,
            })
            if var.get("role") == "constant":
                key = f"{var['symbol']}={var.get('default')}"
                _add_relationship(relationships, fid, f"CONSTANT:{key}", "USES_CONSTANT", 0.99, {
                    "formula_id": card["id"], "symbol": var["symbol"], "value": var.get("default"),
                })

        # 公式输出单位
        out_vars = [v for v in card["variables"] if v["symbol"] == card["output_symbol"]]
        if out_vars:
            uid = f"UNIT:{normalize_unit(out_vars[0]['unit'])}"
            _add_relationship(relationships, fid, uid, "IN_UNIT", 0.99, {
                "formula_id": card["id"], "kind": "output_unit",
                "unit": normalize_unit(out_vars[0]["unit"]), "page": page,
            })

        # 公式 -> 适用条件
        for cond in card["conditions"]:
            _add_relationship(relationships, fid, f"COND:{cond['id']}", "APPLIES_WHEN", 0.96, {
                "formula_id": card["id"], "condition_id": cond["id"], "text": cond["text"],
                "page": page, "source": _source_path(),
            })

        # 公式 -> 依赖公式（派生变量）
        for symbol, dep in (card.get("depends_on") or {}).items():
            _add_relationship(relationships, fid, f"FORMULA:{dep['formula_id']}", "DEPENDS_ON", 0.97, {
                "formula_id": card["id"], "derived_symbol": symbol,
                "input_map": dep.get("input_map", {}),
            })

    # 公式之间的 RELATED_TO（只连到真实存在的公式）
    valid_ids = {f"FORMULA:{c['id']}" for c in cards}
    for card in cards:
        fid = f"FORMULA:{card['id']}"
        for rel in card.get("related", []):
            if rel == card["id"]:
                continue
            target = f"FORMULA:{rel}"
            if target in valid_ids:
                _add_relationship(relationships, fid, target, "RELATED_TO", 0.82, {
                    "reason": "公式卡声明为相关公式", "page": int(card["source"]["page"]),
                    "source": _source_path(),
                })

    return entities, list(relationships.values())


def extraction_summary(cards: List[Dict[str, Any]], entities: List[Dict[str, Any]],
                       relationships: List[Dict[str, Any]]) -> Dict[str, Any]:
    """汇总抽取结果（实体/关系类型计数、类别、来源页、常数），写入 build_report。"""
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
        "categories": sorted({c.get("category", "") for c in cards}),
        "source_pages": sorted({int(c["source"]["page"]) for c in cards}),
        "constants": sorted({v["symbol"] for c in cards for v in c["variables"] if v.get("role") == "constant"}),
    }
