# 一键复现（Windows PowerShell）
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root
New-Item -ItemType Directory -Force -Path logs | Out-Null

$Py = "C:/Users/joshu/anaconda3/envs/sem/python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }

function Run-Step($Name, $CmdArgs) {
    Write-Host "`n===== $Name =====" -ForegroundColor Cyan
    & $Py @CmdArgs 2>&1 | Tee-Object -FilePath "logs/$Name.txt"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] $Name (exit $LASTEXITCODE)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

Run-Step "validate" @("tools/validate_data.py")
Run-Step "build" @("main.py", "build")
Run-Step "unittest" @("-m", "unittest", "discover", "-s", "tests", "-v")
Run-Step "demo" @("main.py", "demo")
Run-Step "eval_build" @("eval/build_eval_set.py")
Run-Step "eval" @("eval/run_eval.py")
Run-Step "challenge_build" @("eval/build_challenge_set.py")
Run-Step "challenge" @("eval/run_challenge.py")
Run-Step "retrieval" @("eval/run_retrieval_eval.py")
Run-Step "ablation" @("eval/run_ablation.py")
Run-Step "robustness" @("eval/run_robustness.py")

if ($env:LLM_BASE_URL -and $env:LLM_API_KEY -and $env:LLM_MODEL) {
    Run-Step "llm" @("eval/run_llm_baseline.py", "--mode", "both", "--sleep", "0.1")
} elseif ($env:ANTHROPIC_BASE_URL -and $env:ANTHROPIC_AUTH_TOKEN -and $env:ANTHROPIC_MODEL) {
    Run-Step "llm" @("eval/run_llm_baseline.py", "--mode", "both", "--sleep", "0.1")
} else {
    Write-Host "`n[SKIP] LLM 基线：未配置 LLM_* / ANTHROPIC_*" -ForegroundColor Yellow
}

Run-Step "figures" @("tools/make_figures.py")
Run-Step "eval_record" @("tools/build_eval_record.py")
Run-Step "docx" @("tools/make_docx.py")
Run-Step "corpus_pdf" @("tools/build_corpus_pdf.py")

Write-Host "`n全部完成。结果在 eval/、logs/、data/knowledge/、docs/。" -ForegroundColor Green
