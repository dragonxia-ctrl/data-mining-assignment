# -*- coding: utf-8 -*-
"""运行 60 题评测：完整系统 vs 仅关键词基线。

完整系统：Semantica 图召回 + 画像硬过滤 + 有效期 + 字段抽取 + 溯源 + 变化监测。
基线：只做关键词匹配，不做受众过滤、过期过滤、时间推理、溯源与变化 diff。
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EVAL_DIR))

import build_eval_set  # noqa: E402

from src.agent import _clean_search_query  # noqa: E402
from src.config import (DB_PATH, PAGES_DIR, PAGES_V2_DIR, PROFILE_PATH,  # noqa: E402
                        SOURCES_PATH, SOURCES_V2_PATH, parse_now)
from src.semantica_kb import SemanticaKB  # noqa: E402
from src.services import CampusService, Profile, query_terms  # noqa: E402
from src.store import NoticeStore  # noqa: E402

RESULTS_PATH = EVAL_DIR / "results.json"
REPORT_PATH = EVAL_DIR / "report.md"
EXPIRED_IDS = {"p05", "p07"}
WRONG_AUDIENCE_IDS = {"p08", "p11"}


def load_eval_set(path: Path = EVAL_DIR / "eval_set.jsonl") -> List[Dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if len(rows) != 60:
        raise ValueError(f"评测集应为 60 条，实际 {len(rows)} 条")
    return rows


# ----------------------------------------------------------------------
# 完整系统
# ----------------------------------------------------------------------
def setup() -> tuple[CampusService, Dict[str, Any]]:
    now = parse_now()
    kb = SemanticaKB(ROOT)
    store = NoticeStore(DB_PATH)
    profile = Profile.load(PROFILE_PATH)
    service = CampusService(ROOT, kb, store, profile, now)
    print("构建 v1 知识库 ...")
    build_result = service.build_knowledge(PAGES_DIR, SOURCES_PATH, reset=True)
    print(f"  v1: 抽取 {build_result['extracted']} 条，图实体 "
          f"{build_result['graph'].get('entities')}，关系 {build_result['graph'].get('relationships')}")
    print("同步 v2（产生变化事件）...")
    sync_result = service.check_changes(PAGES_V2_DIR, SOURCES_V2_PATH)
    print(f"  v2: 抽取 {sync_result['extracted']} 条，变化 {len(sync_result['changes'])} 处，"
          f"相关提醒 {len(sync_result['alerts'])} 条，图实体 "
          f"{sync_result['graph'].get('entities')}，关系 {sync_result['graph'].get('relationships')}")
    meta = {
        "v1": {"notices": build_result["extracted"],
               "entities": build_result["graph"].get("entities"),
               "relationships": build_result["graph"].get("relationships"),
               "chunks": build_result["graph"].get("chunks")},
        "v2": {"notices": sync_result["extracted"],
               "entities": sync_result["graph"].get("entities"),
               "relationships": sync_result["graph"].get("relationships"),
               "chunks": sync_result["graph"].get("chunks"),
               "changes": len(sync_result["changes"]),
               "alerts": len(sync_result["alerts"]),
               "ignored": len(sync_result["ignored"])},
    }
    return service, meta


def full_result(service: CampusService, row: Dict[str, Any]) -> Dict[str, Any]:
    task = row.get("task")
    q = row.get("question", "")
    if task == "relevant":
        items = service.list_relevant(limit=12)
        return {"ids": [str(n["notice_id"]) for n in items],
                "statuses": {str(n["notice_id"]): n["evaluation"]["status"] for n in items},
                "provenance": all(bool(n.get("evidence")) for n in items) if items else False}
    if task == "todo":
        items = service.make_todo(export=False)["items"]
        return {"ids": [str(n["notice_id"]) for n in items],
                "statuses": {str(n["notice_id"]): "active" for n in items},
                "provenance": all(bool(n.get("url")) for n in items) if items else False}
    if task == "changes":
        types = set(row.get("change_types") or [])
        rows = [c for c in service.store.get_changes(relevant_only=True)
                if not types or c.get("change_type") in types]
        ids: List[str] = []
        for c in rows:
            nid = str(c.get("notice_id") or "")
            if nid and nid not in ids:
                ids.append(nid)
        return {"ids": ids, "statuses": {}, "provenance": bool(rows)}

    cleaned = _clean_search_query(q)
    results = service.search_notices(cleaned, top_k=6, respect_profile=True)
    if task == "expired":
        results = [r for r in results if r.get("is_expired")]
    ids = [str(r["notice_id"]) for r in results]
    statuses = {str(r["notice_id"]): r.get("status", "") for r in results}
    prov = False
    if results:
        prov = all(bool((r.get("notice") or {}).get("evidence")) for r in results)
    return {"ids": ids, "statuses": statuses, "provenance": prov}


# ----------------------------------------------------------------------
# 仅关键词基线
# ----------------------------------------------------------------------
def _baseline_score(notice: Dict[str, Any], terms: Sequence[str]) -> float:
    title = str(notice.get("title") or "")
    summary = str(notice.get("summary") or "")
    body = str(notice.get("body_text") or "")
    materials = " ".join(notice.get("materials") or [])
    audience = str(notice.get("audience_text") or "")
    score = 0.0
    for t in terms:
        score += title.count(t) * 5.0
        score += summary.count(t) * 2.0
        score += body.count(t) * 1.0
        score += materials.count(t) * 1.0
        score += audience.count(t) * 0.5
    return score


def baseline_result(service: CampusService, row: Dict[str, Any]) -> Dict[str, Any]:
    notices = service.store.all_notices()
    terms = query_terms(_clean_search_query(row.get("question", "")))
    if not terms:
        return {"ids": [], "statuses": {}, "provenance": False}
    scored = []
    for n in notices:
        s = _baseline_score(n, terms)
        if s > 0:
            scored.append((s, str(n.get("notice_id"))))
    scored.sort(key=lambda x: (-x[0], x[1]))
    ids = [nid for _, nid in scored[:6]]
    return {"ids": ids, "statuses": {}, "provenance": False}


# ----------------------------------------------------------------------
# 指标
# ----------------------------------------------------------------------
def score_row(row: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    expected = [str(x) for x in (row.get("expected_notice_ids") or [])]
    ids = [str(x) for x in (result.get("ids") or [])]
    task = row.get("task")
    if not expected:
        top1 = 1.0 if not ids else 0.0
        top3 = top1
        mrr = top1
        exact = top1
    elif len(expected) == 1:
        top1 = 1.0 if ids[:1] == expected else 0.0
        top3 = 1.0 if expected[0] in ids[:3] else 0.0
        mrr = 1.0 / (ids.index(expected[0]) + 1) if expected[0] in ids else 0.0
        exact = top1
    else:
        top1 = 1.0 if ids and ids[0] in expected else 0.0
        top3 = len(set(expected) & set(ids[:3])) / len(expected)
        mrr = 0.0
        for i, nid in enumerate(ids):
            if nid in expected:
                mrr = 1.0 / (i + 1)
                break
        exact = 1.0 if set(ids) == set(expected) else 0.0
    status_ok = None
    if row.get("expected_status"):
        top_status = result.get("statuses", {}).get(ids[0]) if ids else ""
        status_ok = bool(top_status == row["expected_status"])
    return {
        "expected": expected, "returned": ids,
        "top1": top1, "top3": top3, "mrr": mrr, "exact": exact,
        "status_ok": status_ok,
        "wrong_audience": sum(1 for nid in ids if nid in WRONG_AUDIENCE_IDS),
        "expired_leak": sum(1 for nid in ids if nid in EXPIRED_IDS
                            and task not in ("expired", "changes")),
        "provenance": 1.0 if result.get("provenance") else 0.0,
    }


def _percentile(values: Sequence[float], p: float) -> float:
    """最近秩百分位，足够用于演示规模的小样本延迟统计。"""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    index = int(round((p / 100.0) * (len(ordered) - 1)))
    index = max(0, min(len(ordered) - 1, index))
    return round(ordered[index], 2)


def _timed_call(fn, service: CampusService, row: Dict[str, Any]
                ) -> Tuple[Dict[str, Any], float, str]:
    """执行一次答题并记录毫秒延迟；异常不中断整批评测。"""
    started = time.perf_counter()
    error = ""
    try:
        result = fn(service, row)
    except Exception as exc:  # noqa: BLE001 - 评测需要记录单题失败
        result = {"ids": [], "statuses": {}, "provenance": False}
        error = f"{type(exc).__name__}: {exc}"
    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return result, latency_ms, error


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    status_rows = [r for r in rows if r["status_ok"] is not None]
    prov_rows = [r for r in rows if r["returned"] and r["expected"]]
    top3_rows = [r for r in rows if len(r["expected"]) <= 1]
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    return {
        "questions": n,
        "answer_accuracy": round(sum(r["exact"] for r in rows) / n, 4),
        "top1_accuracy": round(sum(r["top1"] for r in rows) / n, 4),
        "top3_recall": round(sum(r["top3"] for r in top3_rows) / max(1, len(top3_rows)), 4),
        "mrr": round(sum(r["mrr"] for r in rows) / n, 4),
        "status_accuracy": round(sum(1 for r in status_rows if r["status_ok"]) / max(1, len(status_rows)), 4),
        "provenance_coverage": round(sum(r["provenance"] for r in prov_rows) / max(1, len(prov_rows)), 4),
        "wrong_audience_hits": sum(r["wrong_audience"] for r in rows),
        "expired_leak_hits": sum(r["expired_leak"] for r in rows),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 2),
        "p50_latency_ms": _percentile([r["latency_ms"] for r in rows], 50),
        "p95_latency_ms": _percentile([r["latency_ms"] for r in rows], 95),
        "errors": sum(1 for r in rows if r.get("error")),
        "by_task": {task: {
            "questions": len(items),
            "answer_accuracy": round(sum(x["exact"] for x in items) / len(items), 4),
            "top1_accuracy": round(sum(x["top1"] for x in items) / len(items), 4),
        } for task, items in sorted(by_task.items())},
    }


def main() -> int:
    build_eval_set.build()
    eval_rows = load_eval_set()
    service, meta = setup()
    full_rows, base_rows = [], []
    for row in eval_rows:
        fr, full_ms, full_error = _timed_call(full_result, service, row)
        br, base_ms, base_error = _timed_call(baseline_result, service, row)
        full_score = score_row(row, fr)
        base_score = score_row(row, br)
        full_rows.append({
            "id": row["id"], "task": row["task"], **full_score,
            "score": full_score["exact"], "latency_ms": full_ms,
            "source_correct": bool(fr.get("provenance")) if fr.get("ids") else True,
            "error": full_error, "provenance_flag": fr.get("provenance"),
        })
        base_rows.append({
            "id": row["id"], "task": row["task"], **base_score,
            "score": base_score["exact"], "latency_ms": base_ms,
            "source_correct": bool(br.get("provenance")) if br.get("ids") else True,
            "error": base_error,
        })
        print(f"{row['id']:<7} [{row['task']:<10}] expected={row['expected_notice_ids']} "
              f"full={fr['ids'][:4]} ({full_ms:.1f}ms) baseline={br['ids'][:4]} ({base_ms:.1f}ms)")
    full_metrics = aggregate(full_rows)
    base_metrics = aggregate(base_rows)
    results = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": {
            "synthetic": True, "seeds": 20, "questions": len(eval_rows),
            "variants_per_seed": 3, "notice_snapshot": "v1 + v2",
            "note": "全部为自造合成数据，URL 均为 example.edu.cn。",
        },
        "setup": meta,
        "full": {"metrics": full_metrics, "per_question": full_rows},
        "baseline": {"metrics": base_metrics, "per_question": base_rows},
        "comparison": {
            "answer_accuracy_delta": round(full_metrics["answer_accuracy"]
                                           - base_metrics["answer_accuracy"], 4),
            "wrong_audience_reduction": base_metrics["wrong_audience_hits"]
                                        - full_metrics["wrong_audience_hits"],
            "expired_leak_reduction": base_metrics["expired_leak_hits"]
                                      - full_metrics["expired_leak_hits"],
        },
    }
    RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(render_report(results), encoding="utf-8")
    print("\n完整系统指标：", json.dumps(full_metrics, ensure_ascii=False))
    print("基线指标：", json.dumps(base_metrics, ensure_ascii=False))
    print(f"结果：{RESULTS_PATH}")
    print(f"报告：{REPORT_PATH}")
    return 0


def render_report(results: Dict[str, Any]) -> str:
    f = results["full"]["metrics"]
    b = results["baseline"]["metrics"]
    meta = results["setup"]
    lines = [
        "# 校园官方信息助手评测报告", "",
        "> 数据说明：本评测全部使用**合成示例数据**（虚构学校、通知、学生画像），"
        "URL 均为 `https://www.example.edu.cn/...`，不代表任何真实学校或真实通知。", "",
        "## 1. 评测设置", "",
        f"- 种子问题：{results['dataset']['seeds']} 条，每条确定性扩展 3 种问法，"
        f"共 **{results['dataset']['questions']} 题**。",
        "- 通知快照：先构建 v1（9 条），再同步 v2（11 条，包含截止日期变更、材料变更、"
        "新增通知与已过期通知）。",
        f"- v1 图规模：实体 {meta['v1']['entities']}、关系 {meta['v1']['relationships']}、"
        f"文本块 {meta['v1']['chunks']}。",
        f"- v2 图规模：实体 {meta['v2']['entities']}、关系 {meta['v2']['relationships']}、"
        f"文本块 {meta['v2']['chunks']}；变化事件 {meta['v2']['changes']} 处，"
        f"相关提醒 {meta['v2']['alerts']} 条，无关忽略 {meta['v2']['ignored']} 条。",
        "- 固定当前时间：2026-10-27 09:00:00（可通过 `CAMPUS_NOW` 覆盖）。", "",
        "## 2. 对比系统", "",
        "- **完整系统**：Semantica 图召回（NOTICE/FOR_AUDIENCE）+ 画像硬过滤 + 有效期判断 + "
        "字段抽取 + 原文溯源 + 变化事件过滤 + 待办排序。",
        "- **基线**：仅按问题中的关键词在标题、摘要、正文、材料中计分排序；"
        "不做受众、过期、发布时间、画像、溯源和变化类型判断。", "",
        "## 3. 总体指标", "",
        "| 指标 | 完整系统 | 仅关键词基线 |", "|---|---:|---:|",
        f"| 答案准确率（60 题） | {f['answer_accuracy']:.2%} | {b['answer_accuracy']:.2%} |",
        f"| Top-1 准确率 | {f['top1_accuracy']:.2%} | {b['top1_accuracy']:.2%} |",
        f"| Top-3 召回率（单答案题） | {f['top3_recall']:.2%} | {b['top3_recall']:.2%} |",
        f"| MRR | {f['mrr']:.4f} | {b['mrr']:.4f} |",
        f"| 状态判断准确率 | {f['status_accuracy']:.2%} | {b['status_accuracy']:.2%} |",
        f"| 溯源覆盖率 | {f['provenance_coverage']:.2%} | {b['provenance_coverage']:.2%} |",
        f"| 错受众结果数 | {f['wrong_audience_hits']} | {b['wrong_audience_hits']} |",
        f"| 过期通知泄漏数 | {f['expired_leak_hits']} | {b['expired_leak_hits']} |",
        f"| 平均单题延迟（ms） | {f['avg_latency_ms']:.2f} | {b['avg_latency_ms']:.2f} |",
        f"| P50 延迟（ms） | {f['p50_latency_ms']:.2f} | {b['p50_latency_ms']:.2f} |",
        f"| P95 延迟（ms） | {f['p95_latency_ms']:.2f} | {b['p95_latency_ms']:.2f} |",
        f"| 单题异常数 | {f['errors']} | {b['errors']} |", "",
        "## 4. 分类准确率", "",
        "| 任务类型 | 题数 | 完整系统 | 基线 |", "|---|---:|---:|---:|",
    ]
    for task in sorted(f["by_task"]):
        fv = f["by_task"][task]
        bv = b["by_task"].get(task, {})
        lines.append(f"| {task} | {fv['questions']} | {fv['answer_accuracy']:.2%} | "
                     f"{bv.get('answer_accuracy', 0):.2%} |")
    lines += [
        "", "## 5. 结果解读", "",
        f"- 完整系统准确率比基线高 **{results['comparison']['answer_accuracy_delta']:.2%}**。",
        f"- 基线多返回了 {b['wrong_audience_hits']} 条错受众结果（如汉语言文学讲座），"
        f"完整系统为 {f['wrong_audience_hits']} 条。",
        f"- 基线的过期通知泄漏为 {b['expired_leak_hits']} 条，完整系统为 "
        f"{f['expired_leak_hits']} 条（过期查询与变化查询除外）。",
        "- 基线没有可验证的原文片段与 URL 溯源，因此溯源覆盖率为 0；"
        "完整系统对检索命中的每条通知都保留字段证据与 Semantica provenance 链。",
        "- 变化监测题（截止日期变更、材料变更）中，基线无法识别“变的是哪个字段”，"
        "只能按关键词返回含“截止/材料”的通知；完整系统通过内容哈希 + 字段级 diff 精确返回。",
        f"- 60 题中完整系统单题异常 {f['errors']} 次、基线 {b['errors']} 次；"
        f"完整系统 P50/P95 延迟为 {f['p50_latency_ms']:.2f}/{f['p95_latency_ms']:.2f} ms，"
        f"基线为 {b['p50_latency_ms']:.2f}/{b['p95_latency_ms']:.2f} ms。", "",
        "## 6. 已知局限", "",
        "- 仅 9→11 条合成通知、20 条种子问题，规模远小于真实校园门户；指标用于验证流程与对比机制，"
        "不能直接外推到生产环境。",
        "- 关键词基线是刻意简化的对照，不代表其他检索系统的水平。",
        "- 抽取规则针对本项目的合成模板设计；真实网页若结构差异很大，需要扩展规则或接入模型。",
        "- 变化监测依赖内容哈希与字段规则；图片、附件内容变化不在当前哈希范围内。", "",
        "## 7. 复现", "",
        "```bash", "conda activate sem",
        "python eval/build_eval_set.py",
        "python eval/run_eval.py",
        "```", "",
        f"结果文件：`eval/results.json`；生成时间：{results['generated_at']}。", "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
