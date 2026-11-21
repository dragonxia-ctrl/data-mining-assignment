# -*- coding: utf-8 -*-
"""回答渲染：统一的结论/公式/变量/过程/出处/校验格式。

所有回答类型（answer/formula/concept/needs_clarification/invalid/refusal/ambiguous）
都复用这里的渲染函数，保证：
- 用户永远先看到【结论】；
- 数值、单位、页码、原文分节展示，便于核对；
- 没有验证过的内容不会以“结论”形式出现。
"""
from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence

from tools.common_utils import dedupe
from .config import MANUAL_TITLE
from .units import format_number


def _fmt(value: Any, unit: str = "") -> str:
    """把数值 + 单位格式化成回答里的写法。

    特殊量纲按领域习惯显示：f-number -> `f/8`，ISO -> `ISO 400`，
    无量纲只显示数字。
    """
    if value is None:
        return "—"
    try:
        text = format_number(float(value))
    except Exception:
        text = str(value)
    if unit == "f-number":
        return f"f/{text}"
    if unit == "dimensionless":
        return text
    if unit == "ISO":
        return f"ISO {text}"
    return f"{text} {unit}".strip()


def source_block(card: Mapping[str, Any], page: Optional[int] = None,
                 quote: Optional[str] = None) -> List[str]:
    """生成【出处】/【原文】/【上游】三行。

    页码优先用调用方传入的 page；否则用公式卡 source.page。
    引文同理：调用方传入 quote（如概念摘录）时优先。
    """
    src = card.get("source", {}) if card else {}
    page = int(page or src.get("page", 0) or 0)
    quote = quote if quote is not None else str(src.get("quote", ""))
    lines = [
        f"【出处】《{MANUAL_TITLE}》第 {page} 页 · {src.get('section', '')}",
    ]
    if quote:
        lines.append(f"【原文】“{quote}”")
    if src.get("url"):
        lines.append(
            f"【上游】{src.get('url')}（rev. {src.get('revision', '')}）"
        )
    if src.get("upstream_quote"):
        lines.append(f"【上游原文】“{src.get('upstream_quote')}”")
    return lines


def verification_block(verification: Optional[Mapping[str, Any]]) -> List[str]:
    """生成【校验】一节：通过时列出前 5 项检查，失败时列出前 5 个错误。"""
    if not verification:
        return []
    if verification.get("ok"):
        checks = "；".join(verification.get("checks", [])[:5])
        return [f"【校验】通过：{checks}"]
    errors = "；".join(verification.get("errors", [])[:5])
    return [f"【校验】未通过：{errors}"]


def confidence_block(confidence: Optional[float], extra: str = "") -> List[str]:
    """生成【置信度】一行；extra 用于说明这是“检索置信度”还是“解析置信度”。"""
    if confidence is None:
        return []
    text = f"【置信度】{confidence:.2f}"
    if extra:
        text += f"（{extra}）"
    return [text]


def format_answer(card: Mapping[str, Any], result: Mapping[str, Any],
                  parsed: Any = None, verification: Optional[Mapping[str, Any]] = None,
                  warnings: Optional[Sequence[str]] = None) -> str:
    """渲染单公式计算结果。

    展示顺序：结论 -> 公式 -> 变量 -> 代入 -> 过程 -> 结果 -> 单位 ->
    适用条件 -> 出处/原文 -> 校验 -> 置信度 -> 提示。
    """
    out = result.get("output", {})
    lines = [
        f"【结论】{card.get('name', '')}的计算结果为 {_fmt(out.get('value'), out.get('unit', ''))}。",
        f"【公式】{card.get('display', card.get('expression', ''))}",
        "【变量】",
    ]
    # 变量列表：区分 input/derived/dependency/constant，方便用户核对每个数从哪来。
    for item in result.get("inputs", []):
        role = item.get("role", "")
        role_text = {"input": "输入", "derived": "推导", "dependency": "依赖", "constant": "常数"}.get(role, role)
        lines.append(
            f"- {item['symbol']}（{item.get('name', '')}，{role_text}）= "
            f"{_fmt(item.get('value'), item.get('unit', ''))}"
        )
    for item in result.get("derived", []) or []:
        lines.append(
            f"- {item['symbol']}（{item.get('name', '')}，由「{item.get('via_name', '')}」推导）= "
            f"{_fmt(item.get('value'), item.get('unit', ''))}"
        )
    lines += [
        f"【代入】{result.get('substitution', '')}",
        "【过程】",
    ]
    lines += [f"- {step}" for step in result.get("steps", [])]
    lines += [
        f"【结果】{out.get('symbol', '')} = {_fmt(out.get('value'), out.get('unit', ''))}",
        f"【单位】{out.get('unit', '')}",
        "【适用条件】",
    ]
    lines += [f"- {c}" for c in result.get("conditions", [])]
    lines += source_block(card, result.get("source", {}).get("page"))
    lines += verification_block(verification)
    conf = getattr(parsed, "confidence", None)
    lines += confidence_block(conf, "检索/解析置信度")
    all_warnings = dedupe(list(warnings or []) + list(result.get("warnings", []) or []))
    if all_warnings:
        lines.append("【提示】")
        lines += [f"- {w}" for w in all_warnings]
    return "\n".join(lines)


def format_chain_answer(solve_result: Mapping[str, Any],
                        cards: Mapping[str, Mapping[str, Any]], parsed: Any = None,
                        verification: Optional[Mapping[str, Any]] = None,
                        warnings: Optional[Sequence[str]] = None) -> str:
    """渲染跨公式链式/反解结果：逐步列公式、结果、页码、代入与原文。"""
    target = solve_result.get("target", "")
    value = solve_result.get("value")
    unit = solve_result.get("unit", "")
    lines = [
        f"【结论】{target} = {_fmt(value, unit)}。",
        "【计算链】",
    ]
    for i, step in enumerate(solve_result.get("steps", []), 1):
        card = cards.get(step.get("formula_id")) or {}
        if step.get("kind") == "forward":
            lines.append(
                f"{i}. 「{step.get('formula_name')}」：{step.get('output_symbol')} = "
                f"{_fmt(step.get('output_value'), step.get('output_unit'))}（第 {step.get('page')} 页）"
            )
        else:
            lines.append(
                f"{i}. 「{step.get('formula_name')}」反解 {step.get('output_symbol')} = "
                f"{_fmt(step.get('output_value'), step.get('output_unit'))}（第 {step.get('page')} 页，"
                f"残差 {_fmt(step.get('residual'))}）"
            )
        if step.get("substitution"):
            lines.append(f"   代入：{step.get('substitution')}")
        if card:
            lines.append(f"   公式：{card.get('display', '')}")
    lines.append("【适用条件】")
    for step in solve_result.get("steps", []):
        card = cards.get(step.get("formula_id")) or {}
        for c in card.get("conditions", []):
            lines.append(f"- {c.get('text', '')}")
    # 出处按页码去重汇总，再逐条给原文。
    pages = dedupe(str(s.get("page")) for s in solve_result.get("steps", []))
    lines.append(f"【出处】《{MANUAL_TITLE}》第 {'、'.join(pages)} 页")
    for step in solve_result.get("steps", []):
        card = cards.get(step.get("formula_id")) or {}
        lines += [f"【原文·{step.get('formula_id')}】“{card.get('source', {}).get('quote', '')}”"]
    lines += verification_block(verification)
    lines += confidence_block(getattr(parsed, "confidence", None), "检索/解析置信度")
    if solve_result.get("multiple_roots"):
        lines.append("【提示】反解在变量范围内存在多个根，已报告第一个满足条件的根；请确认问题是否唯一。")
    all_warnings = dedupe(list(warnings or []) + list(solve_result.get("warnings", []) or []))
    if all_warnings:
        lines.append("【提示】")
        lines += [f"- {w}" for w in all_warnings]
    return "\n".join(lines)


def format_formula_answer(detail: Mapping[str, Any], parsed: Any = None,
                          verification: Optional[Mapping[str, Any]] = None) -> str:
    """渲染“只要公式/变量/条件/出处”的查询结果。"""
    lines = [
        f"【结论】知识库收录了「{detail.get('name', '')}」，公式与变量如下。",
        f"【公式】{detail.get('display', '')}",
        "【变量】",
    ]
    for var in detail.get("variables", []):
        role = {"input": "输入", "output": "输出", "derived": "派生", "dependency": "依赖", "constant": "常数"}.get(
            var.get("role"), var.get("role", ""))
        default = f"，默认 {var.get('default')}" if var.get("default") is not None else ""
        lines.append(
            f"- {var['symbol']}（{var.get('name', '')}，{role}）：单位 {var.get('unit', '')}，"
            f"范围 {var.get('min')}–{var.get('max')}{default}"
        )
    lines.append("【适用条件】")
    lines += [f"- {c.get('text', '')}" for c in detail.get("conditions", [])]
    if detail.get("example", {}).get("text"):
        lines.append(f"【示例】{detail['example']['text']}")
    src = detail.get("source", {})
    card = {"source": src}
    lines += source_block(card, detail.get("page"))
    graph = detail.get("graph", {})
    if graph:
        lines.append(
            f"【Semantica 图谱】公式节点 {graph.get('formula_graph_id')}，一跳邻居 "
            f"{graph.get('neighbor_count')} 个："
            + "、".join(f"{k} {v}" for k, v in (graph.get("types") or {}).items())
        )
    prov = detail.get("provenance", {})
    if prov.get("chain"):
        lines.append("【血链】")
        for item in prov["chain"][:5]:
            lines.append(
                f"- {item.get('entity_id')} ← {item.get('source_document')} "
                f"{item.get('source_location')}：{item.get('source_quote', '')[:80]}"
            )
    lines += verification_block(verification)
    lines += confidence_block(getattr(parsed, "confidence", None), "检索置信度")
    return "\n".join(lines)


def format_concept_answer(term: str, chunk: Mapping[str, Any],
                          card: Optional[Mapping[str, Any]] = None,
                          parsed: Any = None,
                          verification: Optional[Mapping[str, Any]] = None) -> str:
    """渲染概念解释：只摘录资料原文，不做模型扩写。"""
    lines = [
        f"【结论】知识库对「{term}」有明确说明，以下为资料原文摘录，未使用模型扩写。",
        f"【原文】{chunk.get('text', '')[:600]}",
    ]
    if card:
        lines.append(f"【相关公式】{card.get('name', '')}：{card.get('display', '')}")
    lines += source_block(card or {}, chunk.get("page"), chunk.get("text", "")[:200])
    lines += verification_block(verification)
    lines += confidence_block(getattr(parsed, "confidence", None), "检索置信度")
    return "\n".join(lines)


def format_clarification(card: Optional[Mapping[str, Any]],
                         missing: Sequence[Mapping[str, Any]], parsed: Any = None,
                         reason: str = "") -> str:
    """渲染缺参数追问：列出缺什么、单位、范围、已有参数，并说明为什么不猜。"""
    lines = ["【结论】暂时不能计算：还缺少必要参数，请补充后再算。"]
    if card:
        lines.append(f"【公式】{card.get('display', '')}")
    lines.append("【缺少参数】")
    for m in missing:
        extra = f"；{m.get('reason')}" if m.get("reason") else ""
        lines.append(
            f"- {m.get('symbol')}（{m.get('name', '')}），单位 {m.get('unit', '')}，"
            f"范围 {m.get('min')}–{m.get('max')}{extra}"
        )
    given = sorted((getattr(parsed, "assignments", {}) or {}).keys())
    lines.append("【已有参数】" + ("、".join(given) if given else "无"))
    lines.append("【为什么不猜】本助手不会为缺失参数填默认值；CoC、对焦距离、波长等会随画幅/拍摄条件变化，必须由提问者明确给出。")
    if card:
        lines += source_block(card)
    if reason:
        lines.append(f"【说明】{reason}")
    lines += confidence_block(getattr(parsed, "confidence", None), "解析置信度")
    return "\n".join(lines)


def format_refusal(reason: str = "", parsed: Any = None) -> str:
    """渲染知识库外拒答。

    严格拒答的关键：不输出任何数值、页码、公式 id；只说明覆盖范围与拒答原则。
    """
    if not reason:
        reason = (
            "知识库没有匹配的公式或概念。当前知识库只覆盖《摄影光学与曝光计算资料汇编》中的 "
            "32 张公式卡（曝光、ND、闪光、景深、微距、画幅、衍射）及其变量/单位/条件/页码；"
            "知识库外的内容一律不作推测。"
        )
    lines = [
        "【结论】无法回答：知识库未覆盖这个问题。",
        f"【说明】{reason}",
        "【可用范围】曝光值、ISO 扩展、等效曝光、阳光十六、曝光补偿、ND 倍率/密度/叠加、"
        "闪光指数、平方反比、安全快门、500 法则、超焦距、景深近/远/总深、弥散圆、放大倍率、"
        "微距景深、有效光圈、皮腔曝光、视场角、裁切等效、艾里斑、衍射极限光圈。",
        "【出处】无（不引用知识库外的内容）",
        "【警告】按照系统设计，知识库没有的内容必须拒答，不能编造公式、页码或数值。",
    ]
    if getattr(parsed, "injection", False):
        lines.append("【安全】检测到试图改变系统规则的指令，已忽略；不会因此编造公式或页码。")
    return "\n".join(lines)


def format_ambiguous(options: Sequence[Mapping[str, Any]],
                     parsed: Any = None) -> str:
    """渲染歧义回答：列出候选公式，请用户补充限定词或公式 id。"""
    lines = ["【结论】这个问题有多个可能的计算目标，请确认你问的是哪一个。"]
    lines.append("【候选】")
    for i, opt in enumerate(options, 1):
        lines.append(
            f"{i}. {opt.get('name')}（{opt.get('formula_id')}，输出 {opt.get('output_symbol')}，"
            f"第 {opt.get('page')} 页）：{opt.get('display')}"
        )
    lines.append("【建议】请补充“总景深/近界/远界”“EV100/EV_ISO”等限定词，或直接给出公式 id。")
    lines += confidence_block(getattr(parsed, "confidence", None), "检索置信度")
    return "\n".join(lines)


def format_invalid(error: str, card: Optional[Mapping[str, Any]] = None) -> str:
    """渲染非法输入/条件不满足：解释原因，并列出该公式的适用条件。"""
    lines = [
        "【结论】输入不满足计算条件，已拒绝计算。",
        f"【原因】{error}",
    ]
    if card:
        lines.append(f"【公式】{card.get('display', '')}")
        lines.append("【适用条件】")
        lines += [f"- {c.get('text', '')}" for c in card.get("conditions", [])]
        lines += source_block(card)
    lines.append("【警告】不合法输入不会被强行算出一个看似合理的数，也不使用默认值掩盖错误。")
    return "\n".join(lines)
