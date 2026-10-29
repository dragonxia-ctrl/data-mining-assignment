#!/usr/bin/env bash
# 一键复现（Git Bash / Linux）
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs

PY="${PY:-C:/Users/joshu/anaconda3/envs/sem/python.exe}"
if [ ! -x "$PY" ] && ! command -v "$PY" >/dev/null 2>&1; then
  PY="python"
fi

run_step() {
  local name="$1"; shift
  echo ""
  echo "===== $name ====="
  "$PY" "$@" 2>&1 | tee "logs/${name}.txt"
}

run_step validate tools/validate_data.py
run_step build main.py build
run_step unittest -m unittest discover -s tests -v
run_step demo main.py demo
run_step eval_build eval/build_eval_set.py
run_step eval eval/run_eval.py
run_step challenge_build eval/build_challenge_set.py
run_step challenge eval/run_challenge.py
run_step retrieval eval/run_retrieval_eval.py
run_step ablation eval/run_ablation.py
run_step robustness eval/run_robustness.py

if { [ -n "${LLM_BASE_URL:-}" ] && [ -n "${LLM_API_KEY:-}" ] && [ -n "${LLM_MODEL:-}" ]; } || \
   { [ -n "${ANTHROPIC_BASE_URL:-}" ] && [ -n "${ANTHROPIC_AUTH_TOKEN:-}" ] && [ -n "${ANTHROPIC_MODEL:-}" ]; }; then
  run_step llm eval/run_llm_baseline.py --mode both --sleep 0.1
else
  echo ""
  echo "[SKIP] LLM 基线：未配置 LLM_* / ANTHROPIC_*"
fi

run_step figures tools/make_figures.py
run_step eval_record tools/build_eval_record.py
run_step docx tools/make_docx.py
run_step corpus_pdf tools/build_corpus_pdf.py

echo ""
echo "全部完成。结果在 eval/、logs/、data/knowledge/、docs/。"
