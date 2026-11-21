# -*- coding: utf-8 -*-
"""通用大模型基线：两种设置，跑同一套 60 题。

- 闭卷（closed-book）：只给问题，模型凭自身知识回答；不给任何资料或计算器。
- 开卷（RAG）：把本系统检索到的前 3 张公式卡（含公式、变量、条件、页码）
  放进提示，模型自己计算并引用页码；仍然不提供计算器。

内部模式键与原始文件名仍保留 `closed_book` / `rag`，便于与历史结果兼容；
终端输出和实验记录统一显示为“闭卷（closed-book）”与“开卷（RAG）”。

配置方式（v6 起无需手动设置环境变量）
------------------------------------
把 `LLM_BASE_URL / LLM_API_KEY / LLM_MODEL` 写进项目根目录 `.env` 即可；
`src.config` 在导入时会用 python-dotenv 自动读取 `.env`，且 `.env` 中的设置优先
（会覆盖同名进程环境变量）。**配置不同的大模型就能得到不同大模型的基线结果**：
换模型只需修改 `.env` 中的 `LLM_MODEL / LLM_BASE_URL / LLM_API_KEY` 后重跑本脚本。
模型密钥不会被写入代码或日志；
`logs/llm_calls.jsonl` 只记录提示哈希/耗时/用量。
原始回答保存在 `eval/llm_raw/*.jsonl`，便于复核。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

# 注意：导入 src.* 会触发 src.config，从而自动加载项目根目录 .env。
from src.config import ENV_FILE_LOADED, ENV_KEYS_LOADED, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL  # noqa: E402
from src.extract import load_formulas  # noqa: E402
from src.jsonutil import dumps as json_dumps  # noqa: E402
from src.llm import LLMBaseline, LLMClient  # noqa: E402
from src.services import AssistantService  # noqa: E402
from src.units import normalize_unit  # noqa: E402
from run_eval import aggregate, score_one  # noqa: E402

QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
RAW_DIR = EVAL_DIR / "llm_raw"
RESULTS_PATH = EVAL_DIR / "llm_results.json"

# 内部模式键 -> 给人看的模式名；JSON 与文件名继续用内部键，避免破坏兼容性。
MODE_LABELS = {
    "closed_book": "闭卷（closed-book）",
    "rag": "开卷（RAG）",
}


def _coerce_value(value: Any) -> Optional[float]:
    """把 LLM 返回的 value 转成 float；容忍字符串、分数与常见单位符号。"""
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
        # 从文本中抽第一个数字/分数作为兜底。
        m = re.search(r"[-+]?\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?", text)
        if m:
            try:
                from src.calc import evaluate_expression
                return float(evaluate_expression(m.group(0).replace(" ", ""), {}))
            except Exception:
                pass
        return None


def _coerce_page(value: Any) -> Optional[int]:
    """把 LLM 返回的 page 转成 int；提取第一个整数。"""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    m = re.search(r"\d+", str(value))
    return int(m.group(0)) if m else None


def _coerce_formula(value: Any, cards: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """把 LLM 返回的公式名/别名对齐到知识库公式 id；对不上返回 None。"""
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
    """归一化 LLM 返回的单位；中文/英文常见写法都覆盖。"""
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
    """把 LLM 的 JSON 输出对齐成与主系统相同的响应结构，便于统一评分。"""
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
    """把多轮题拼成一段对话文本；单轮题原样返回。"""
    turns = q.get("turns") or [q["question"]]
    if len(turns) == 1:
        return turns[0]
    lines = ["这是一段多轮对话："]
    for i, turn in enumerate(turns, 1):
        lines.append(f"用户第{i}轮：{turn}")
    lines.append("请基于两轮信息给出最终答案。")
    return "\n".join(lines)


def main() -> int:
    """运行闭卷（closed-book）与开卷（RAG）两个基线并把结果写到 eval/。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mode", choices=["both", "closed_book", "rag"], default="both",
                    help="both=两种都跑；closed_book=闭卷（只给问题）；rag=开卷（给检索资料卡）")
    ap.add_argument("--sleep", type=float, default=0.15)
    args = ap.parse_args()

    questions = [json.loads(x) for x in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.limit:
        questions = questions[:args.limit]
    cards_list = load_formulas()
    cards = {c["id"]: c for c in cards_list}
    service = AssistantService(ROOT)
    baseline = LLMBaseline(LLMClient())

    # 打印配置来源（只显示键名，不显示值），方便确认 .env 已自动生效。
    if ENV_FILE_LOADED is not None:
        print(f"已自动读取 .env：{ENV_FILE_LOADED}（{len(ENV_KEYS_LOADED)} 个配置项生效，.env 优先）")
        if ENV_KEYS_LOADED:
            print("  本次由 .env 生效的键：" + "、".join(ENV_KEYS_LOADED))
    else:
        print("未找到项目根目录 .env；将只使用进程环境变量。")

    if not baseline.client.available():
        missing = [name for name, value in [
            ("LLM_BASE_URL", LLM_BASE_URL), ("LLM_API_KEY", LLM_API_KEY), ("LLM_MODEL", LLM_MODEL)
        ] if not value]
        print("LLM 未配置：缺少 " + "、".join(missing) + "。")
        print("请在项目根目录 `.env` 中写入 LLM_*（程序会自动读取），或设置同名环境变量。")
        print("已跳过大模型基线；代码与复现命令保留。")
        return 3

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    modes = ["closed_book", "rag"] if args.mode == "both" else [args.mode]
    print("将运行：" + "、".join(MODE_LABELS[m] for m in modes))
    all_results: Dict[str, Any] = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": baseline.client.model,
            "provider": baseline.client.provider,
            "base_url_host": baseline.client.base_url.split("/")[2] if "//" in baseline.client.base_url else "",
            "n_questions": len(questions),
            "modes": modes,
            "mode_labels": MODE_LABELS,
            "note": "通用大模型基线；闭卷只给问题，开卷给检索资料卡；不提供本系统的求解器/单位校验/自校验。",
        },
        "modes": {},
    }

    for mode in modes:
        records = []
        raw_path = RAW_DIR / f"{mode}.jsonl"
        with raw_path.open("w", encoding="utf-8") as fh:
            for i, q in enumerate(questions, 1):
                question = _question_for_llm(q)

                # 开卷（RAG）：用本系统检索前 3 张公式卡作为上下文（不提供计算器）。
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

                # 用与主系统完全相同的评分函数打分。
                record = score_one(q, response, latency)
                record["llm_raw"] = result.get("raw", "")
                record["llm_parsed"] = result.get("parsed")
                record["context_cards"] = [c["id"] for c in context_cards]
                records.append(record)

                # 逐题原始回答落盘，便于复核（不写密钥）。
                fh.write(json.dumps({
                    "id": q["id"], "mode": mode, "question": question,
                    "context_cards": [c["id"] for c in context_cards],
                    "raw": result.get("raw", ""), "parsed": result.get("parsed"),
                    "latency_ms": round(latency, 3), "usage": result.get("usage"),
                    "score": record["score"],
                }, ensure_ascii=False) + "\n")

                if i % 10 == 0:
                    print(f"{MODE_LABELS[mode]}: {i}/{len(questions)}")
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
        print(f"{MODE_LABELS[mode]}: avg={summary['avg_score']:.4f} strict={summary['strict_accuracy']:.3f} "
              f"numeric={summary['numeric_accuracy']} p50={summary['p50_ms']:.1f}ms")

    RESULTS_PATH.write_text(json_dumps(all_results), encoding="utf-8")
    print(f"输出：{RESULTS_PATH}")
    print(f"原始回答：{RAW_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
