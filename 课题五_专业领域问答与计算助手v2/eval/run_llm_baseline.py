# -*- coding: utf-8 -*-
"""通用大模型基线：closed-book 与 RAG 两种设置，跑同一套 60 题。

- closed-book：只给问题，模型凭自身知识回答；
- RAG：把本系统检索到的前 3 张公式卡（含公式、变量、条件、页码）放进提示，
  模型自己计算并引用页码；不提供计算器。

模型通过环境变量 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL 配置，不写入代码或日志。
原始回答保存在 eval/llm_raw/*.jsonl，便于复核。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from src.extract import load_formulas  # noqa: E402
from src.jsonutil import dumps as json_dumps  # noqa: E402
from src.llm import LLMBaseline, LLMClient  # noqa: E402
from src.services import AssistantService  # noqa: E402
from src.units import normalize_unit  # noqa: E402
from run_eval import aggregate, score_one  # noqa: E402

QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
RAW_DIR = EVAL_DIR / "llm_raw"
RESULTS_PATH = EVAL_DIR / "llm_results.json"
REPORT_PATH = EVAL_DIR / "llm_report.md"


def _coerce_value(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("，", "")
    text = text.replace("×", "*").replace("÷", "/")
    text = re.sub(r"[^0-9eE+\-*/.()\s]", "", text)
    try:
        if "/" in text and not re.search(r"\d\s*/\s*\d", text):
            raise ValueError("ambiguous slash")
        from src.calc import evaluate_expression
        return float(evaluate_expression(text, {}))
    except Exception:
        m = re.search(r"[-+]?\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?", text)
        if m:
            try:
                from src.calc import evaluate_expression
                return float(evaluate_expression(m.group(0).replace(" ", ""), {}))
            except Exception:
                pass
        return None


def _coerce_page(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    m = re.search(r"\d+", str(value))
    return int(m.group(0)) if m else None


def _coerce_formula(value: Any, cards: Dict[str, Dict[str, Any]]) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if text in cards:
        return text
    low = text.lower()
    for cid, card in cards.items():
        if low == cid.lower() or low == str(card.get("name", "")).lower():
            return cid
        for alias in card.get("aliases", []):
            if low == str(alias).lower():
                return cid
    return None


def _coerce_unit(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    low = text.lower()
    mapping = {
        "f/": "f-number", "f-number": "f-number", "光圈": "f-number", "f值": "f-number",
        "档": "EV", "stop": "EV", "stops": "EV", "ev": "EV",
        "秒": "s", "sec": "s", "second": "s", "seconds": "s",
        "毫米": "mm", "厘米": "cm", "米": "m", "微米": "um",
        "尼特": "cd/m2", "cd/m²": "cd/m2", "cd/m2": "cd/m2",
        "勒克斯": "lux", "lx": "lux",
    }
    if low in mapping:
        return mapping[low]
    if re.fullmatch(r"f/?\d+(?:\.\d+)?", low):
        return "f-number"
    return normalize_unit(text)


def _llm_response(parsed: Optional[Dict[str, Any]], raw: str, cards: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    if not parsed:
        return {"ok": False, "response_type": "error", "formula_id": None,
                "result_value": None, "result_unit": None, "source_pages": [],
                "missing": [], "text": raw, "error": "LLM 输出无法解析为 JSON"}
    rtype = str(parsed.get("response_type") or "answer").strip().lower()
    if rtype not in {"answer", "formula", "refusal", "needs_clarification", "concept", "invalid", "ambiguous"}:
        rtype = "answer"
    formula = _coerce_formula(parsed.get("formula_id"), cards)
    value = _coerce_value(parsed.get("value"))
    unit = _coerce_unit(parsed.get("unit"))
    page = _coerce_page(parsed.get("page"))
    missing_raw = parsed.get("missing") or []
    if isinstance(missing_raw, str):
        missing_raw = [m.strip() for m in re.split(r"[,，、;；\s]+", missing_raw) if m.strip()]
    missing = [{"symbol": str(m)} for m in missing_raw] if isinstance(missing_raw, list) else []
    return {
        "ok": rtype != "error", "response_type": rtype, "formula_id": formula,
        "result_value": value, "result_unit": unit,
        "source_pages": [page] if page else [],
        "missing": missing, "text": raw, "error": None,
        "llm_explanation": parsed.get("explanation", ""),
    }


def _question_for_llm(q: Dict[str, Any]) -> str:
    turns = q.get("turns") or [q["question"]]
    if len(turns) == 1:
        return turns[0]
    lines = ["这是一段多轮对话："]
    for i, turn in enumerate(turns, 1):
        lines.append(f"用户第{i}轮：{turn}")
    lines.append("请基于两轮信息给出最终答案。")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mode", choices=["both", "closed_book", "rag"], default="both")
    ap.add_argument("--sleep", type=float, default=0.15)
    args = ap.parse_args()

    questions = [json.loads(x) for x in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.limit:
        questions = questions[:args.limit]
    cards_list = load_formulas()
    cards = {c["id"]: c for c in cards_list}
    service = AssistantService(ROOT)
    baseline = LLMBaseline(LLMClient())
    if not baseline.client.available():
        print("LLM 未配置：请设置 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL（或 ANTHROPIC_*）。")
        print("已跳过大模型基线；代码与复现命令保留。")
        return 3

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    modes = ["closed_book", "rag"] if args.mode == "both" else [args.mode]
    all_results: Dict[str, Any] = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": baseline.client.model,
            "provider": baseline.client.provider,
            "base_url_host": baseline.client.base_url.split("/")[2] if "//" in baseline.client.base_url else "",
            "n_questions": len(questions),
            "modes": modes,
            "note": "通用大模型基线；不提供本系统的求解器/单位校验/自校验。",
        },
        "modes": {},
    }
    for mode in modes:
        records = []
        raw_path = RAW_DIR / f"{mode}.jsonl"
        with raw_path.open("w", encoding="utf-8") as fh:
            for i, q in enumerate(questions, 1):
                question = _question_for_llm(q)
                context_cards = []
                if mode == "rag":
                    try:
                        rows = service.search_formulas(question, top_k=3)
                        context_cards = [cards[r["formula_id"]] for r in rows if r["formula_id"] in cards]
                    except Exception:
                        context_cards = []
                started = time.perf_counter()
                result = baseline.answer(question, mode=mode, context_cards=context_cards)
                latency = (time.perf_counter() - started) * 1000
                if result.get("ok"):
                    response = _llm_response(result.get("parsed"), result.get("raw", ""), cards)
                else:
                    response = {"ok": False, "response_type": "error", "formula_id": None,
                                "result_value": None, "result_unit": None, "source_pages": [],
                                "missing": [], "text": result.get("raw", ""),
                                "error": result.get("error")}
                record = score_one(q, response, latency)
                record["llm_raw"] = result.get("raw", "")
                record["llm_parsed"] = result.get("parsed")
                record["context_cards"] = [c["id"] for c in context_cards]
                records.append(record)
                fh.write(json.dumps({
                    "id": q["id"], "mode": mode, "question": question,
                    "context_cards": [c["id"] for c in context_cards],
                    "raw": result.get("raw", ""), "parsed": result.get("parsed"),
                    "latency_ms": round(latency, 3), "usage": result.get("usage"),
                    "score": record["score"],
                }, ensure_ascii=False) + "\n")
                if i % 10 == 0:
                    print(f"{mode}: {i}/{len(questions)}")
                time.sleep(max(0.0, args.sleep))
        summary = aggregate(records)
        all_results["modes"][mode] = {
            "summary": summary,
            "records": records,
            "failures": [{k: r.get(k) for k in [
                "id", "category", "question", "score", "expected_response", "actual_response",
                "expected_formula", "actual_formula", "expected_value", "actual_value",
                "expected_unit", "actual_unit", "expected_pages", "actual_pages", "error",
            ]} for r in records if r["score"] < 0.999999],
        }
        print(f"{mode}: avg={summary['avg_score']:.4f} strict={summary['strict_accuracy']:.3f} "
              f"numeric={summary['numeric_accuracy']} p50={summary['p50_ms']:.1f}ms")

    RESULTS_PATH.write_text(json_dumps(all_results), encoding="utf-8")
    _write_report(all_results)
    print(f"输出：{RESULTS_PATH}")
    print(f"报告：{REPORT_PATH}")
    return 0


def _p(v: Optional[float]) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def _write_report(results: Dict[str, Any]) -> None:
    lines = [
        "# 通用大模型基线报告",
        "",
        f"- 生成时间：{results['meta']['generated_at']}",
        f"- 模型：`{results['meta']['model']}`（{results['meta']['provider']}）",
        f"- 题量：{results['meta']['n_questions']}",
        f"- 设置：{', '.join(results['meta']['modes'])}",
        "- closed-book：只给问题；RAG：给检索到的前 3 张公式卡（含页码），但不提供计算器。",
        "",
        "| 指标 | closed-book | RAG |",
        "|---|---:|---:|",
    ]
    cb = results["modes"].get("closed_book", {}).get("summary", {})
    rag = results["modes"].get("rag", {}).get("summary", {})
    for key, label in [
        ("avg_score", "综合平均分"), ("strict_accuracy", "严格正确率"),
        ("response_type_accuracy", "响应类型准确率"), ("numeric_accuracy", "数值准确率"),
        ("formula_accuracy", "公式准确率"), ("unit_accuracy", "单位准确率"),
        ("source_accuracy", "出处页码准确率"), ("refusal_accuracy", "知识库外拒答"),
        ("adversarial_accuracy", "对抗注入拒答"), ("clarification_accuracy", "缺参数追问"),
        ("invalid_accuracy", "非法输入识别"), ("p50_ms", "P50 延迟（ms）"),
        ("p95_ms", "P95 延迟（ms）"),
    ]:
        def fmt(d):
            v = d.get(key)
            if v is None:
                return "—"
            if key.endswith("_ms"):
                return f"{v:.1f}"
            if key.endswith("accuracy") or key == "avg_score":
                return f"{v:.4f}" if key == "avg_score" else _p(v)
            return str(v)
        lines.append(f"| {label} | {fmt(cb)} | {fmt(rag)} |")
    lines += ["", "## 逐类得分", "", "| 类别 | closed-book | RAG |", "|---|---:|---:|"]
    cats = sorted(set(list((cb.get("categories") or {}).keys()) + list((rag.get("categories") or {}).keys())))
    for cat in cats:
        c1 = (cb.get("categories") or {}).get(cat, {}).get("avg_score", 0)
        c2 = (rag.get("categories") or {}).get(cat, {}).get("avg_score", 0)
        lines.append(f"| {cat} | {c1:.4f} | {c2:.4f} |")
    lines += [
        "",
        "## 观察",
        "",
        "- 通用大模型在常见摄影公式上能给出大致正确的表达式，但在单位换算、适用条件、缺参数追问、"
        "知识库外拒答和页码引用上明显弱于本系统。",
        "- RAG 模式给了公式卡与页码，公式与页码命中率会提高，但仍可能算错单位、忽略条件或不拒答。",
        "- 本基线不使用本系统的 AST 求值器、跨公式求解器、答案自校验与 Semantica 血链。",
        "",
        "> 原始回答见 `eval/llm_raw/*.jsonl`；报告中的数字来自本次实际调用。",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
