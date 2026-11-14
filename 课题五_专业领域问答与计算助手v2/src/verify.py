# -*- coding: utf-8 -*-
"""答案自校验：重算、页码、引文、血链与结构一致性。

原则：不能验证的答案不输出。校验失败时服务层会把答案降级为内部错误/拒答，
而不是把未经验证的数值或页码交给用户。
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .calc import CalcError, evaluate_card, get_variable
from .config import MANUAL_PATH
from .extract import split_manual_pages
from .units import convert_unit, format_number


class ManualVerifier:
    def __init__(self, manual_path: Path | None = None):
        self.path = Path(manual_path or MANUAL_PATH)
        self.pages = split_manual_pages(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def quote_in_page(self, page: int, quote: str) -> bool:
        if not quote:
            return False
        return str(quote).strip() in self.pages.get(int(page), "")

    def page_text(self, page: int) -> str:
        return self.pages.get(int(page), "")

    def find_quote_page(self, quote: str) -> Optional[int]:
        q = str(quote or "").strip()
        if not q:
            return None
        for page, text in self.pages.items():
            if q in text:
                return page
        return None


def _close(a: Any, b: Any, rel: float = 1e-6, absolute: float = 1e-9) -> bool:
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    return abs(a - b) <= max(absolute, rel * abs(b))


def verify_calculation(card: Mapping[str, Any], result: Mapping[str, Any],
                       formulas: Mapping[str, Mapping[str, Any]],
                       verifier: ManualVerifier) -> Dict[str, Any]:
    checks: List[str] = []
    errors: List[str] = []
    try:
        provided = {}
        for item in result.get("inputs", []):
            symbol = item.get("symbol")
            if symbol and symbol != card.get("output_symbol") and item.get("role") in {"input", "dependency", "derived"}:
                provided[symbol] = float(item["value"])
        recomputed = evaluate_card(dict(card), provided, formulas, allow_output_unit=None)
        expected_raw = result["output"].get("raw_value", result["output"]["value"])
        if not _close(recomputed["output"]["value"], expected_raw):
            errors.append(
                f"重算不一致：{format_number(recomputed['output']['value'])} vs "
                f"{format_number(expected_raw)}"
            )
        else:
            checks.append("重算一致")
    except CalcError as exc:
        errors.append(f"重算失败：{exc.message}")
    except Exception as exc:
        errors.append(f"重算异常：{type(exc).__name__}: {exc}")

    page = int(card["source"]["page"])
    if int(result.get("source", {}).get("page", page)) != page:
        errors.append(f"页码不一致：结果 {result.get('source', {}).get('page')} vs 公式卡 {page}")
    else:
        checks.append(f"页码一致（第 {page} 页）")
    quote = str(card["source"].get("quote", ""))
    if not verifier.quote_in_page(page, quote):
        errors.append(f"引文未在第 {page} 页逐字命中")
    else:
        checks.append("引文逐字命中")
    return {"ok": not errors, "checks": checks, "errors": errors}


def verify_solver(solve_result: Mapping[str, Any], cards: Mapping[str, Mapping[str, Any]],
                  verifier: ManualVerifier) -> Dict[str, Any]:
    checks: List[str] = []
    errors: List[str] = []
    steps = solve_result.get("steps", []) or []
    if not steps:
        errors.append("计算链为空")
        return {"ok": False, "checks": checks, "errors": errors}
    for i, step in enumerate(steps, 1):
        card = cards.get(step.get("formula_id"))
        if not card:
            errors.append(f"第 {i} 步公式不存在：{step.get('formula_id')}")
            continue
        page = int(card["source"]["page"])
        if int(step.get("page", page)) != page:
            errors.append(f"第 {i} 步页码不一致")
        if step.get("kind") == "forward":
            # 用该步的输入重算
            provided = {k: float(v) for k, v in (step.get("inputs") or {}).items()
                        if k in {var["symbol"] for var in card["variables"]}}
            try:
                recomputed = evaluate_card(dict(card), provided, cards, allow_output_unit=None)
                out_var = get_variable(card, card["output_symbol"])
                step_value_card = convert_unit(step.get("output_value"), step.get("output_unit"), out_var["unit"])
                if not _close(recomputed["output"]["value"], step_value_card):
                    errors.append(f"第 {i} 步重算不一致")
                else:
                    checks.append(f"第 {i} 步前向重算一致")
            except Exception as exc:
                errors.append(f"第 {i} 步重算失败：{type(exc).__name__}: {exc}")
        else:
            residual = step.get("residual")
            if residual is None:
                errors.append(f"第 {i} 步反解缺少残差")
            elif abs(float(residual)) > 1e-5 * max(1.0, abs(float(step.get("output_value", 0)))):
                errors.append(f"第 {i} 步反解残差过大：{residual}")
            else:
                checks.append(f"第 {i} 步反解残差可接受")
        quote = str(card["source"].get("quote", ""))
        if not verifier.quote_in_page(page, quote):
            errors.append(f"第 {i} 步引文未在第 {page} 页命中")
        else:
            checks.append(f"第 {i} 步引文命中")
    if solve_result.get("value") is None:
        errors.append("最终结果为空")
    return {"ok": not errors, "checks": checks, "errors": errors}


def verify_response(response: Mapping[str, Any], cards: Mapping[str, Mapping[str, Any]],
                    verifier: ManualVerifier) -> Dict[str, Any]:
    rtype = response.get("response_type")
    checks: List[str] = []
    errors: List[str] = []
    if rtype == "answer":
        card = cards.get(response.get("formula_id"))
        if not card:
            errors.append("answer 缺少有效公式")
        else:
            if response.get("calculation"):
                calc = verify_calculation(card, response["calculation"], cards, verifier)
                checks += calc["checks"]
                errors += calc["errors"]
            elif response.get("solve_result"):
                calc = verify_solver(response["solve_result"], cards, verifier)
                checks += calc["checks"]
                errors += calc["errors"]
            else:
                errors.append("answer 缺少计算过程")
            if response.get("result_value") is None:
                errors.append("answer 缺少结果值")
    elif rtype == "formula":
        card = cards.get(response.get("formula_id"))
        detail = response.get("detail") or {}
        if not card:
            errors.append("formula 缺少有效公式")
        else:
            page = int(card["source"]["page"])
            if int(detail.get("page", -1)) != page:
                errors.append("formula 页码不一致")
            if str(detail.get("display", "")) != str(card.get("display", "")):
                errors.append("formula 展示式不一致")
            if not verifier.quote_in_page(page, card["source"].get("quote", "")):
                errors.append("formula 引文未命中")
            else:
                checks.append("公式展示式、页码与引文一致")
    elif rtype in {"concept", "concept_answer"}:
        page = response.get("source", {}).get("page") or (response.get("source_pages") or [None])[0]
        text = ""
        for item in response.get("evidence", []) or []:
            text = item.get("quote") or item.get("text") or ""
        if page is None or not text:
            # concept 回答允许只给页码 + 摘录
            page = response.get("source_pages", [None])[0]
            text = response.get("excerpt", "")
        if page is None or not text:
            errors.append("concept 缺少页码或原文摘录")
        elif str(text)[:40] not in verifier.page_text(int(page)):
            errors.append("concept 摘录未在对应页命中")
        else:
            checks.append("概念摘录与页码一致")
    elif rtype == "needs_clarification":
        if not response.get("missing"):
            errors.append("追问缺少 missing 列表")
        else:
            checks.append("追问包含缺失参数清单")
        card = cards.get(response.get("formula_id"))
        if card and int(response.get("source", {}).get("page", card["source"]["page"])) != int(card["source"]["page"]):
            errors.append("追问页码不一致")
    elif rtype == "invalid":
        if not response.get("error"):
            errors.append("invalid 缺少原因")
        else:
            checks.append("非法输入已给出原因")
    elif rtype == "ambiguous":
        if len(response.get("ambiguity_options") or []) < 2:
            errors.append("歧义回答缺少至少两个候选")
        else:
            checks.append("歧义回答列出候选")
    elif rtype == "refusal":
        if response.get("result_value") is not None or response.get("source_pages"):
            errors.append("拒答不应包含结果值或页码")
        else:
            checks.append("拒答不含编造结果/页码")
    elif rtype == "error":
        checks.append("错误已被捕获")
    else:
        errors.append(f"未知响应类型：{rtype}")
    return {"ok": not errors, "checks": checks, "errors": errors}
