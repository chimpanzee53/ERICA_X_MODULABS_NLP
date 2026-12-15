#!/usr/bin/env bash
# Usage: bash phase1/run_a5000_stage2.sh RUN_DIR [arm ...]
# RUN_DIR contains the stage-1 JSONL files, transcription.json and decisions.json.
# Use its frozen dataset if supplied, otherwise the packaged public KDPII subset.
set -euo pipefail
umask 077
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
[[ "$ROOT" == /data/nlp_pilot ]] || { echo 'Expected /data/nlp_pilot' >&2; exit 1; }
cd "$ROOT"
PYTHON_BIN="$ROOT/.venv-pii-pilot/bin/python"
SERVER_BIN=/data/tools/llama.cpp/build/bin/llama-server
RUN_DIR="${1:?supply RUN_DIR}"
shift
arms=("$@")
if (( ${#arms[@]} == 0 )); then arms=(v2_baseline B0_clean_direct); fi
DATASET_PATH="$RUN_DIR/frozen_v1_1_ext_kdpii10.jsonl"
if [[ ! -e "$DATASET_PATH" ]]; then DATASET_PATH="$ROOT/phase1/frozen_v1_1_ext_kdpii10.jsonl"; fi
for arm in "${arms[@]}"; do
    case "$arm" in
        v2_baseline|B0_clean_direct|L1_adapted_open|F0_frontier_ref) ;;
        *) echo "Unknown arm: $arm" >&2; exit 1 ;;
    esac
    [[ -s "$RUN_DIR/$arm.jsonl" ]] || { echo "Missing $arm.jsonl" >&2; exit 1; }
done
[[ -s "$RUN_DIR/transcription.json" && -s "$RUN_DIR/decisions.json" ]] || {
    echo 'Missing transcription.json or decisions.json' >&2; exit 1;
}
[[ -x "$PYTHON_BIN" && -x "$SERVER_BIN" && -s "$DATASET_PATH" ]]
command -v nvidia-smi >/dev/null
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/data/hf_cache HF_HUB_CACHE=/data/hf_cache/hub
MODEL_31B=google/gemma-4-31B-it-qat-q4_0-gguf
REV=59dde24573e7e61570dba08b18a2e1fe246955ed
PORT="${PORT:-8080}"
BASE_URL="http://127.0.0.1:$PORT/v1"
OUT="$RUN_DIR/stage2_out"
mkdir "$OUT"
echo "$OUT"
PID='' MONITOR=''
stop_server() {
    if [[ -n "$PID" ]]; then
        kill -TERM "$PID" 2>/dev/null || true
        for ((i=0; i<30; i++)); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
        if kill -0 "$PID" 2>/dev/null; then kill -KILL "$PID" 2>/dev/null || true; fi
        wait "$PID" 2>/dev/null || true
        PID=''
    fi
}
stop_monitor() {
    if [[ -n "$MONITOR" ]]; then
        kill "$MONITOR" 2>/dev/null || true
        wait "$MONITOR" 2>/dev/null || true
        MONITOR=''
    fi
}
cleanup() {
    local status=$?
    trap - EXIT INT TERM
    set +e
    stop_server
    stop_monitor
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"$SERVER_BIN" --version > "$OUT/engine.txt" 2>&1
nvidia-smi > "$OUT/gpu_start.txt"
nvidia-smi -i 0 --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -l 1 > "$OUT/gpu.csv" &
MONITOR=$!

resolve_gguf() {
    "$PYTHON_BIN" -B - "$HF_HUB_CACHE" "$REV" <<'PY'
import pathlib, re, sys
root = pathlib.Path(sys.argv[1])/'models--google--gemma-4-31B-it-qat-q4_0-gguf'/'snapshots'/sys.argv[2]
files = sorted(p for p in root.rglob('*.gguf') if re.search(r'q4[_-]0',p.name,re.I)
               and not re.search(r'mmproj|mtp',p.name,re.I))
if not files or any(not p.is_file() or p.stat().st_size < 1 for p in files):
    raise SystemExit("Missing Q4_0 text model in pinned snapshot")
m = re.fullmatch(r'(.+)-(\d{5})-of-(\d{5})\.gguf', files[0].name)
if m:
    n = int(m[3])
    expected = [files[0].with_name(f'{m[1]}-{i:05}-of-{n:05}.gguf') for i in range(1,n+1)]
    if files != expected:
        raise SystemExit("Incomplete or mixed Q4_0 shards")
elif len(files) != 1:
    raise SystemExit("Ambiguous Q4_0 set")
print(files[0])
PY
}
start_server() {
    local help_text
    help_text="$("$SERVER_BIN" --help 2>&1)"
    [[ "$help_text" == *--reasoning-budget* ]] || { echo "Missing --reasoning-budget" >&2; exit 1; }
    local -a flags=()
    if [[ "$help_text" == *"--reasoning [on"* ]]; then flags+=(--reasoning on); fi
    if [[ "$help_text" == *"--flash-attn [on"* ]]; then flags+=(-fa on)
    elif [[ "$help_text" == *--flash-attn* ]]; then flags+=(-fa); fi
    if [[ "$help_text" == *--seed* ]]; then flags+=(--seed 42); fi
    if [[ "$help_text" == *--no-webui* ]]; then flags+=(--no-webui); fi
    "$SERVER_BIN" --model "$1" --alias "$MODEL_31B" --host 127.0.0.1 --port "$PORT" \
        --ctx-size 16384 -ngl 99 --parallel 1 --reasoning-budget 1024 "${flags[@]}" \
        > "$OUT/server.log" 2>&1 &
    PID=$!
    "$PYTHON_BIN" -B - "$BASE_URL" "$MODEL_31B" "$PID" "${STARTUP_TIMEOUT:-600}" <<'PY'
import json, os, sys, time, urllib.request
url, alias, pid, timeout = sys.argv[1:]
deadline = time.monotonic()+int(timeout)
while time.monotonic()<deadline:
    os.kill(int(pid),0)
    try:
        with urllib.request.urlopen(url[:-3]+'/health', timeout=2) as health:
            if health.status != 200:
                raise ValueError()
        with urllib.request.urlopen(url+'/models', timeout=2) as response:
            if alias in [m['id'] for m in json.load(response)['data']]:
                break
    except (OSError, ValueError, KeyError):
        pass
    time.sleep(1)
else:
    raise SystemExit("Server startup timed out")
PY
    kill -0 "$PID"
}
gguf="$(resolve_gguf)"
start_server "$gguf"
kill -0 "$PID" "$MONITOR"
# One process walks arms serially, preserving a single verdict file and shared G1 review.
"$PYTHON_BIN" -B -m phase1.stage2_filter --run-dir "$RUN_DIR" --input "$DATASET_PATH" \
    --arms "${arms[@]}" --backend openai_compat --base-url "$BASE_URL" --model "$MODEL_31B" \
    --reasoning-budget 1024 --out-dir "$OUT"
kill -0 "$PID" "$MONITOR"
