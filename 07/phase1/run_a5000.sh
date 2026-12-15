#!/usr/bin/env bash
# Linux A5000, one server, three serial passes, no frontier traffic.
set -euo pipefail
umask 077
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
[[ "$ROOT" == /data/nlp_pilot ]] || { echo 'Expected /data/nlp_pilot' >&2; exit 1; }
cd "$ROOT"
PYTHON_BIN="$ROOT/.venv-pii-pilot/bin/python"
SERVER_BIN=/data/tools/llama.cpp/build/bin/llama-server
DATASET_PATH="${1:?supply a frozen dataset}"
[[ -x "$PYTHON_BIN" && -x "$SERVER_BIN" && -s "$DATASET_PATH" ]]
command -v nvidia-smi >/dev/null
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/data/hf_cache HF_HUB_CACHE=/data/hf_cache/hub
MODEL_31B=google/gemma-4-31B-it-qat-q4_0-gguf
REV=59dde24573e7e61570dba08b18a2e1fe246955ed
PORT="${PORT:-8080}"
BASE_URL="http://127.0.0.1:$PORT/v1"
mkdir -p phase1/results
OUT="$(mktemp -d "phase1/results/a5000_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXXXX")"
echo "$OUT"
INPUT_SHA="$(sha256sum < "$DATASET_PATH" | cut -d' ' -f1)"
PID='' MONITOR='' ACTIVE=''
: > "$OUT/gpu.csv"
: > "$OUT/times"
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
write_meta() {
    "$PYTHON_BIN" -B - "$OUT" "$INPUT_SHA" "$1" "$REV" "$MODEL_31B" <<'PY'
import json, pathlib, sys
from datetime import datetime, timezone
out, sha, status, revision, model = sys.argv[1:]
root = pathlib.Path(out)
samples = []
for line in (root/'gpu.csv').read_text().splitlines():
    try:
        ts, mib = line.split(',')
        samples.append((datetime.strptime(ts.strip(), '%Y/%m/%d %H:%M:%S.%f').timestamp(), int(mib)))
    except ValueError:
        continue
arms, times = {}, {}
for line in (root/'times').read_text().splitlines():
    arm, ts = line.split()
    times.setdefault(arm, []).append(float(ts))
for arm, bounds in times.items():
    if len(bounds) == 2:
        start, end = bounds
        arms[arm] = dict(start_epoch=start, end_epoch=end, gpu_seconds=end-start,
                         gpu_peak_mib=max((m for t,m in samples if start <= t <= end), default=None))
meta = dict(input_sha256=sha, exit_status=int(status), model=model, revision=revision, arms=arms,
            updated_utc=datetime.now(timezone.utc).isoformat(),
            gpu_peak_mib=max((m for t,m in samples), default=None),
            engine=(root/'engine.txt').read_text(errors='replace') if (root/'engine.txt').exists() else None)
(root/'run_meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
PY
}
cleanup() {
    local status=$?
    trap - EXIT INT TERM
    set +e
    if [[ -n "$ACTIVE" ]]; then echo "$ACTIVE $(date +%s.%N)" >> "$OUT/times"; fi
    stop_server
    stop_monitor
    write_meta "$status"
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
        --ctx-size 16384 -ngl 99 --parallel 1 --reasoning-budget 2048 "${flags[@]}" \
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
runs=()
for arm in v2_baseline B0_clean_direct L1_adapted_open; do
    kill -0 "$PID" "$MONITOR"
    ACTIVE="$arm"
    echo "$arm $(date +%s.%N)" >> "$OUT/times"
    "$PYTHON_BIN" -B -m phase1.run --input "$DATASET_PATH" --arm "$arm" --backend openai-compat \
        --model "$MODEL_31B" --base-url "$BASE_URL" --out "$OUT/$arm.jsonl"
    echo "$arm $(date +%s.%N)" >> "$OUT/times"
    ACTIVE=''
    runs+=("$OUT/$arm.jsonl")
done
kill -0 "$PID" "$MONITOR"
stop_server
stop_monitor
[[ "$(sha256sum < "$DATASET_PATH" | cut -d' ' -f1)" == "$INPUT_SHA" ]]
write_meta 0
"$PYTHON_BIN" -B -m phase1.score --input "$DATASET_PATH" --runs "${runs[@]}" \
    --gpu-meta "$OUT/run_meta.json" --out-dir "$OUT/local"
