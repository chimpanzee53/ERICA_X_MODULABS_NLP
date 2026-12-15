#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# A5000 (24GB VRAM, 503GB RAM, 48 threads) Linux Execution Script
# Runs Path A (A_direct), Path A+ (A_reread), and Path B (B_clue_dualpass)
# via vLLM (default) or direct HuggingFace transformers (--mode hf).
#
# Usage examples:
#   # 1) Dev 4 pairs sanity check with Qwen2.5-7B-Instruct via vLLM (default)
#   bash scripts/run_a5000_vllm.sh
#
#   # 2) Full 12 pairs (dev + blind) across all 3 tiers (core_only, medium_32, long_120)
#   SPLITS="dev blind" TIERS="core_only medium_32 long_120" bash scripts/run_a5000_vllm.sh
#
#   # 3) Korean-specialized EXAONE-3.5-7.8B-Instruct
#   MODEL="LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct" SPLITS="dev blind" bash scripts/run_a5000_vllm.sh
#
#   # 4) Connect to an already running vLLM server on port 8000 (skip auto-launch)
#   START_VLLM=0 BASE_URL="http://127.0.0.1:8000/v1" bash scripts/run_a5000_vllm.sh
#
#   # 5) Direct HuggingFace bf16 (no vLLM required)
#   MODE="hf" NO_4BIT=1 bash scripts/run_a5000_vllm.sh
# ==============================================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Auto-activate isolated project virtualenv if present and no env is currently active
VENV_DIR="${VENV_DIR:-${ROOT_DIR}/.venv-pii-pilot}"
if [[ -z "${VIRTUAL_ENV:-}" && -z "${CONDA_PREFIX:-}" && -x "${VENV_DIR}/bin/python" ]]; then
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
fi
PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3)}"

MODE="${MODE:-vllm}"                               # vllm | hf
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"         # or LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct
PORT="${PORT:-8000}"
BASE_URL="${BASE_URL:-http://127.0.0.1:${PORT}/v1}"
START_VLLM="${START_VLLM:-1}"                      # 1 = auto-start & stop vLLM, 0 = use existing server
MAX_MODEL_LEN="${MAX_MODEL_LEN:-24576}"            # Fits long_120 + Stage 1 clues + 2048 output safely on 24GB
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"
SPLITS="${SPLITS:-dev}"                            # e.g. "dev" or "dev blind"
TIERS="${TIERS:-core_only medium_32 long_120}"     # e.g. "core_only medium_32 long_120"
PATHS="${PATHS:-A_direct A_reread B_clue_dualpass}"
CHUNK_SIZE="${CHUNK_SIZE:-20}"
MAX_TOKENS="${MAX_TOKENS:-2048}"
NO_4BIT="${NO_4BIT:-1}"                            # A5000 24GB fits 7B~8B in bf16 cleanly (1 = bf16, 0 = 4-bit)
DTYPE="${DTYPE:-bfloat16}"

SAFE_MODEL="$(echo "$MODEL" | tr '/:' '__')"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-pilot/results/a5000_${SAFE_MODEL}_${STAMP}}"
mkdir -p "$OUT_DIR"

echo "============================================================"
echo " Pilot Benchmark — Linux A5000 Runner"
echo " Python    : $PYTHON_BIN"
echo " Mode      : $MODE"
echo " Model     : $MODEL"
echo " Splits    : $SPLITS"
echo " Tiers     : $TIERS"
echo " Paths     : $PATHS"
echo " Output Dir: $OUT_DIR"
echo "============================================================"

# Verify dataset integrity & unit tests before spending GPU time
"$PYTHON_BIN" -m unittest discover -s pilot/tests -v

VLLM_PID=""
cleanup() {
  if [[ -n "$VLLM_PID" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "[cleanup] Stopping vLLM server (PID=$VLLM_PID)..."
    kill "$VLLM_PID" || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if [[ "$MODE" == "vllm" ]]; then
  if [[ "$START_VLLM" == "1" ]]; then
    echo "[vllm] Starting vLLM server on port $PORT (max_model_len=$MAX_MODEL_LEN)..."
    VLLM_LOG="${OUT_DIR}/vllm_server.log"
    "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server \
      --model "$MODEL" \
      --host 127.0.0.1 \
      --port "$PORT" \
      --dtype "$DTYPE" \
      --max-model-len "$MAX_MODEL_LEN" \
      --gpu-memory-utilization "$GPU_MEM_UTIL" \
      --trust-remote-code \
      > "$VLLM_LOG" 2>&1 &
    VLLM_PID=$!

    echo "[vllm] Waiting for server readiness (log: $VLLM_LOG)..."
    READY=0
    for i in $(seq 1 180); do
      if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "[ERROR] vLLM exited unexpectedly. Tail of $VLLM_LOG:"
        tail -n 40 "$VLLM_LOG"
        exit 1
      fi
      if curl -sf "${BASE_URL}/models" > /dev/null 2>&1; then
        READY=1
        echo "[vllm] Server ready after $((i * 2))s!"
        break
      fi
      sleep 2
    done
    if [[ "$READY" != "1" ]]; then
      echo "[ERROR] vLLM timed out after 360s. Tail of $VLLM_LOG:"
      tail -n 40 "$VLLM_LOG"
      exit 1
    fi
  fi

  # shellcheck disable=SC2086
  "$PYTHON_BIN" -m pilot.runner \
    --backend openai-compat \
    --base-url "$BASE_URL" \
    --model "$MODEL" \
    --splits $SPLITS \
    --tiers $TIERS \
    --paths $PATHS \
    --chunk-size "$CHUNK_SIZE" \
    --max-tokens "$MAX_TOKENS" \
    --out-dir "$OUT_DIR"

elif [[ "$MODE" == "hf" ]]; then
  HF_FLAGS=()
  if [[ "$NO_4BIT" == "1" ]]; then
    HF_FLAGS+=(--no-4bit)
  fi
  # shellcheck disable=SC2086
  "$PYTHON_BIN" -m pilot.runner \
    --backend hf \
    --model "$MODEL" \
    --dtype "$DTYPE" \
    "${HF_FLAGS[@]}" \
    --splits $SPLITS \
    --tiers $TIERS \
    --paths $PATHS \
    --chunk-size "$CHUNK_SIZE" \
    --max-tokens "$MAX_TOKENS" \
    --out-dir "$OUT_DIR"
else
  echo "[ERROR] Unsupported MODE=$MODE (expected vllm or hf)"
  exit 1
fi

echo "[eval] Generating scores.json and diff_report.md..."
"$PYTHON_BIN" -m pilot.evaluate --runs "${OUT_DIR}/runs.json"

echo ""
echo "============================================================"
echo " DONE! Summary table from ${OUT_DIR}/diff_report.md:"
echo "============================================================"
head -n 30 "${OUT_DIR}/diff_report.md"
