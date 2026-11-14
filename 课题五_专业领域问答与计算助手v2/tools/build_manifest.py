# -*- coding: utf-8 -*-
"""生成 data/manifest.json 与 logs/run_manifest.json。"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MANUAL_PATH  # noqa: E402
from src.jsonutil import write_json  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect(paths: List[Path]) -> List[Dict[str, Any]]:
    rows = []
    for p in paths:
        if p.is_file():
            rows.append({
                "path": str(p.relative_to(ROOT)).replace("\\", "/"),
                "bytes": p.stat().st_size,
                "sha256": sha256(p),
            })
    return sorted(rows, key=lambda x: x["path"])


def main() -> int:
    raw = [p for p in (ROOT / "data" / "raw").rglob("*") if p.is_file()]
    code = [p for p in (ROOT / "src").rglob("*.py") if "__pycache__" not in str(p)]
    eval_files = [p for p in (ROOT / "eval").glob("*") if p.is_file() and p.suffix in {".py", ".jsonl", ".json", ".md", ".csv"}]
    data_manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "manual": str(MANUAL_PATH.relative_to(ROOT)).replace("\\", "/"),
        "files": collect(raw + code + eval_files),
    }
    write_json(ROOT / "data" / "manifest.json", data_manifest)

    result_path = ROOT / "eval" / "results.json"
    summary = {}
    if result_path.exists():
        try:
            results = json.loads(result_path.read_text(encoding="utf-8"))
            summary = results.get("system", {}).get("summary", {})
        except Exception:
            pass
    run_manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "semantica": _semantica_version(),
        "commands": [
            "python tools/validate_data.py",
            "python main.py build",
            "python -m unittest discover -s tests -v",
            "python main.py demo",
            "python eval/build_eval_set.py",
            "python eval/run_eval.py",
            "python eval/build_challenge_set.py",
            "python eval/run_challenge.py",
            "python eval/run_retrieval_eval.py",
            "python eval/run_ablation.py",
            "python eval/run_robustness.py",
            "python eval/run_llm_baseline.py --mode both --sleep 0.1",
            "python tools/make_figures.py",
            "python tools/build_eval_record.py",
            "python tools/make_docx.py",
            "python tools/build_corpus_pdf.py",
        ],
        "main_eval": {
            "avg_score": summary.get("avg_score"),
            "strict_accuracy": summary.get("strict_accuracy"),
            "p50_ms": summary.get("p50_ms"),
            "p95_ms": summary.get("p95_ms"),
        },
        "note": "运行清单；结果数字以 eval/results.json 为准。",
    }
    write_json(ROOT / "logs" / "run_manifest.json", run_manifest)
    print(f"written data/manifest.json ({len(data_manifest['files'])} files)")
    print("written logs/run_manifest.json")
    return 0


def _semantica_version() -> str:
    try:
        import semantica
        return str(getattr(semantica, "__version__", "0.7.0"))
    except Exception:
        return "unknown"


if __name__ == "__main__":
    sys.exit(main())
