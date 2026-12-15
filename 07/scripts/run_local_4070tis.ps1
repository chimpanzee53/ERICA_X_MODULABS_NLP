<#
.SYNOPSIS
  Local Windows RTX 4070 Ti Super (16GB VRAM) execution script for the 12-pair Korean PII pilot.

.EXAMPLE
  # 1) Dev sanity run via HuggingFace 4-bit (Qwen2.5-7B-Instruct)
  .\scripts\run_local_4070tis.ps1

.EXAMPLE
  # 2) Korean-specialized EXAONE-3.5-7.8B-Instruct on dev + blind
  .\scripts\run_local_4070tis.ps1 -Model "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct" -Splits @("dev","blind")

.EXAMPLE
  # 3) Connect to local Ollama / LM Studio OpenAI-compatible server
  .\scripts\run_local_4070tis.ps1 -Backend "openai-compat" -BaseUrl "http://127.0.0.1:11434/v1" -Model "qwen2.5:7b-instruct"
#>

param(
    [ValidateSet("hf", "openai-compat", "mock")]
    [string]$Backend = "hf",
    [string]$Model = "Qwen/Qwen2.5-7B-Instruct",
    [string]$BaseUrl = "http://127.0.0.1:11434/v1",
    [string[]]$Splits = @("dev"),
    [string[]]$Tiers = @("core_only", "medium_32", "long_120"),
    [string[]]$Paths = @("A_direct", "A_reread", "B_clue_dualpass"),
    [int]$ChunkSize = 20,
    [int]$MaxTokens = 2048,
    [switch]$No4Bit,
    [switch]$InstallDeps,
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " Pilot Benchmark — Local RTX 4070 Ti Super (16GB) Runner" -ForegroundColor Cyan
Write-Host " Backend : $Backend"
Write-Host " Model   : $Model"
Write-Host " Splits  : $($Splits -join ', ')"
Write-Host " Tiers   : $($Tiers -join ', ')"
Write-Host " Paths   : $($Paths -join ', ')"
Write-Host "============================================================" -ForegroundColor Cyan

if ($InstallDeps -and $Backend -eq "hf") {
    Write-Host "[deps] Installing transformers, accelerate, bitsandbytes..." -ForegroundColor Yellow
    python -m pip install --upgrade transformers accelerate bitsandbytes
}

if ($Backend -eq "hf") {
    $CheckCode = if ($No4Bit) { "import transformers, accelerate" } else { "import transformers, accelerate, bitsandbytes" }
    python -c $CheckCode 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] Missing HF packages." -ForegroundColor Red
        Write-Host "Re-run with -InstallDeps or install manually:" -ForegroundColor Yellow
        Write-Host "  pip install transformers accelerate bitsandbytes"
        exit 1
    }
}

Write-Host "[test] Running pilot regression tests..." -ForegroundColor Cyan
python -m unittest discover -s pilot/tests -v
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $SafeModel = ($Model -replace '[^a-zA-Z0-9._-]+', '_')
    $Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $OutDir = "pilot\results\local4070tis_${SafeModel}_${Stamp}"
}

$RunnerArgs = @(
    "-m", "pilot.runner",
    "--backend", $Backend,
    "--model", $Model,
    "--chunk-size", "$ChunkSize",
    "--max-tokens", "$MaxTokens",
    "--out-dir", $OutDir,
    "--splits"
) + $Splits + @("--tiers") + $Tiers + @("--paths") + $Paths

if ($Backend -eq "openai-compat") {
    $RunnerArgs += @("--base-url", $BaseUrl)
}
if ($Backend -eq "hf" -and $No4Bit) {
    $RunnerArgs += @("--no-4bit")
}

Write-Host "[run] python $($RunnerArgs -join ' ')" -ForegroundColor Green
python @RunnerArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[eval] Building scores.json and diff_report.md..." -ForegroundColor Cyan
python -m pilot.evaluate --runs (Join-Path $OutDir "runs.json")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$DiffPath = Join-Path $OutDir "diff_report.md"
Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host " DONE! Report saved to: $DiffPath" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
Get-Content $DiffPath -Encoding UTF8 -TotalCount 30
