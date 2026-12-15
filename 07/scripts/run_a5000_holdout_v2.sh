#!/usr/bin/env bash
set -euo pipefail

# Official sealed holdout-v2 benchmark runner for A5000 (llama-server):
# Runs v0 (Gemma-4-26B-A4B, reasoning off), v1 (Gemma-4-31B, reasoning budget 2048),
# v2_validate_only (Gemma-4-31B, v2 prompt + validator), and v2_self_audit (Gemma-4-31B,
# v2 prompt + validator + bounded max-2-call Self-Audit) on the exact same frozen dataset,
# then generates eval/comparison.md + eval/comparison.json and a downloadable tar.gz.
#
# Usage:
#   bash scripts/run_a5000_holdout_v2.sh
#   VERSIONS="v2_validate_only v2_self_audit" bash scripts/run_a5000_holdout_v2.sh
#   SCENARIOS="H01_sp_contact_leak H07_zl_daily_food_weather H13_pos" bash scripts/run_a5000_holdout_v2.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
VENV_DIR=/data/nlp_pilot/.venv-pii-pilot
LLAMA_DIR=/data/tools/llama.cpp
SERVER_BIN="$LLAMA_DIR/build/bin/llama-server"
DATASET_PATH="${DATASET_PATH:-v2/data/holdout_v2.json}"

[[ "$ROOT_DIR" == /data/nlp_pilot ]] || { echo 'Extract the project to /data/nlp_pilot first.' >&2; exit 1; }
[[ -x "$VENV_DIR/bin/python" ]] || { echo 'Run scripts/setup_a5000_llama.sh first.' >&2; exit 1; }
[[ -x "$SERVER_BIN" ]] || { echo "Build missing: $SERVER_BIN" >&2; exit 1; }
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
PYTHON_BIN="$VENV_DIR/bin/python"
cd "$ROOT_DIR"
[[ -f "$DATASET_PATH" ]] || { echo "Dataset not found: $DATASET_PATH" >&2; exit 1; }

export HF_HOME=/data/hf_cache
export HF_HUB_CACHE="$HF_HOME/hub" HF_XET_CACHE="$HF_HOME/xet"
export XDG_CACHE_HOME=/data/tools/cache TMPDIR=/data/tools/tmp CUDA_CACHE_PATH=/data/tools/cache/cuda
export LLAMA_CACHE="$XDG_CACHE_HOME/llama.cpp"
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0
mkdir -p "$HF_HOME" "$TMPDIR" "$CUDA_CACHE_PATH"

die() { printf '[ERROR] %s\n' "$*" >&2; exit 1; }

HOST=127.0.0.1
PORT="${PORT:-8080}"
BASE_URL="http://$HOST:$PORT/v1"
API_KEY="${API_KEY:-EMPTY}"
NGL="${NGL:-99}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-600}"
VERSIONS="${VERSIONS:-v0 v1 v2_validate_only v2_self_audit}"
SCENARIOS="${SCENARIOS:-}"

read -r -a VERSION_ARGS <<< "$VERSIONS"
read -r -a SCENARIO_ARGS <<< "$SCENARIOS"
(( ${#VERSION_ARGS[@]} )) || die 'VERSIONS must contain at least one entry.'
for v in "${VERSION_ARGS[@]}"; do
  case "$v" in
    v0|v1|v2_validate_only|v2_self_audit) ;;
    *) die "Unsupported version: $v" ;;
  esac
done

if [[ -n "${OUT_DIR:-}" ]]; then
  OUT_DIR="$(realpath -m -- "$OUT_DIR")"
  [[ "$OUT_DIR" == /data/* && "$OUT_DIR" != /data/ ]] || die 'OUT_DIR must be under /data.'
  mkdir -p -- "$(dirname -- "$OUT_DIR")"
  mkdir -- "$OUT_DIR" || die 'OUT_DIR must be new.'
else
  results_root=/data/nlp_pilot/v2_results
  mkdir -p -- "$results_root"
  OUT_DIR="$(mktemp -d "$results_root/a5000_holdout_v2_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
fi

dataset_sha256="$(sha256sum "$DATASET_PATH")"
dataset_sha256="${dataset_sha256%% *}"
llama_version="$("$SERVER_BIN" --version 2>&1)"
build_commit="$(sed -nE 's/.*commit[[:space:]]+([[:xdigit:]]+).*/\1/p; s/.*version: [0-9]+ \(([[:xdigit:]]+)\).*/\1/p' <<< "$llama_version" | head -n 1)"
llama_commit="$(git -C "$LLAMA_DIR" rev-parse --verify "${build_commit:-HEAD}^{commit}" 2>/dev/null || printf '%s' "$build_commit")"
help_text="$("$SERVER_BIN" --help 2>&1)"
has_flag() { grep -Eq "(^|[[:space:],])$1([[:space:],=]|$)" <<< "$help_text"; }

printf '[holdout-v2] dataset=%s (sha256=%s) | versions=%s | out=%s\n' \
  "$DATASET_PATH" "${dataset_sha256:0:16}" "$VERSIONS" "$OUT_DIR"

server_pid=
monitor_pid=
gguf_26b=
gguf_31b=
gpu_fields=timestamp,index,name,driver_version,memory.total,memory.used,utilization.gpu

stop_server() {
  if [[ -n "$server_pid" ]]; then
    if kill -TERM "$server_pid" 2>/dev/null; then
      for ((poll = 0; poll < 24; poll++)); do
        kill -0 "$server_pid" 2>/dev/null || break
        sleep 0.25
      done
      kill -KILL "$server_pid" 2>/dev/null || true
    fi
    wait "$server_pid" 2>/dev/null || true
    server_pid=
  fi
}

stop_monitor() {
  if [[ -n "$monitor_pid" ]]; then
    kill "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
    monitor_pid=
    timeout 10s nvidia-smi --query-gpu="$gpu_fields" --format=csv,noheader,nounits \
      > "$OUT_DIR/gpu_end.csv" 2>> "$OUT_DIR/gpu_monitor.log" || true
  fi
}

write_meta() {
  local status="$1"
  "$PYTHON_BIN" - "$OUT_DIR" "$status" "$DATASET_PATH" "$dataset_sha256" "$llama_commit" "$llama_version" \
    "$VERSIONS" "$SCENARIOS" "$gguf_26b" "$gguf_31b" <<'PY' || true
import csv, json, sys
from pathlib import Path
out, status, ds_path, ds_sha, commit, lver, versions, scenarios, gguf26, gguf31 = sys.argv[1:]
out_p = Path(out)
fields = ("timestamp", "index", "name", "driver_version", "memory_total_mib", "memory_used_mib", "utilization_pct")
def gpu_rows(fn):
    p = out_p / fn
    if not p.is_file(): return []
    with p.open(encoding="utf-8") as fh:
        return [
            {**r, **{k: int(r[k]) if r[k].isdigit() else None for k in fields[4:]}}
            for r in (dict(zip(fields, row)) for row in csv.reader(fh, skipinitialspace=True) if len(row) == len(fields))
            if r["index"].isdigit()
        ]
init = gpu_rows("gpu_start.csv")
fin = gpu_rows("gpu_end.csv")
peak = {}
for r in init + gpu_rows("gpu_samples.csv") + fin:
    if r["memory_used_mib"] is not None:
        peak[r["index"]] = max(peak.get(r["index"], 0), r["memory_used_mib"])
meta = {
    "dataset_path": ds_path,
    "dataset_sha256": ds_sha,
    "versions": versions.split(),
    "scenarios_filter": scenarios.split() if scenarios.strip() else None,
    "llama_cpp_commit": commit or None,
    "llama_server_version": lver or None,
    "gguf_26b": gguf26 or None,
    "gguf_31b": gguf31 or None,
    "gpu_start": init,
    "gpu_peak_sampled_memory_mib": peak,
    "gpu_end": fin,
    "exit_status": int(status),
}
(out_p / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
}

cleanup() {
  local status=$?
  trap - EXIT
  trap '' INT TERM
  stop_server
  stop_monitor
  write_meta "$status"
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if command -v nvidia-smi >/dev/null; then
  timeout 10s nvidia-smi --query-gpu="$gpu_fields" --format=csv,noheader,nounits \
    > "$OUT_DIR/gpu_start.csv" 2> "$OUT_DIR/gpu_monitor.log" || true
  nvidia-smi --query-gpu="$gpu_fields" --format=csv,noheader,nounits --loop-ms=1000 \
    > "$OUT_DIR/gpu_samples.csv" 2>> "$OUT_DIR/gpu_monitor.log" &
  monitor_pid=$!
fi

resolve_gguf() {
  local repo="$1" quant="$2"
  "$PYTHON_BIN" - "$repo" "$quant" "${HF_REVISION:-main}" <<'PY'
import re, sys
from pathlib import Path, PurePosixPath
from huggingface_hub import HfApi, hf_hub_download

repo, quant, revision = sys.argv[1:]
shard_re = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf", re.IGNORECASE)
def shards(path):
    m = shard_re.fullmatch(path.name)
    if not m: return [path]
    return [path.with_name(f"{m[1]}-{i:05d}-of-{m[3]}{path.suffix}") for i in range(1, int(m[3]) + 1)]

info = HfApi().model_info(repo, revision=revision)
names = {PurePosixPath(f.rfilename) for f in info.siblings}
qre = re.compile(rf"(?<![a-z0-9]){re.escape(quant)}(?![a-z0-9])", re.IGNORECASE)
cands = {
    shards(p)[0] for p in names
    if p.suffix.lower() == ".gguf" and qre.search(p.name) and not re.search(r"mmproj|(?:^|[-_.])mtp(?:[-_.]|$)", p.name, re.IGNORECASE)
}
assert len(cands) == 1, f"Expected one {repo} {quant} text GGUF, found {sorted(map(str, cands))}."
sel = shards(cands.pop())
files = [Path(hf_hub_download(repo, str(n), revision=info.sha)) for n in sel]
print(files[0])
PY
}

start_server() {
  local tag="$1" model="$2" gguf="$3" ctx="$4" rmode="$5" rbudget="$6"
  stop_server
  "$PYTHON_BIN" - "$HOST" "$PORT" <<'PY'
import socket, sys
with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((sys.argv[1], int(sys.argv[2])))
PY
  local sargs=(--model "$gguf" --alias "$model" --host "$HOST" --port "$PORT"
    --ctx-size "$ctx" -ngl "$NGL" --parallel 1)
  if [[ "$help_text" == *"--flash-attn [on"* ]]; then
    sargs+=(-fa on)
  elif has_flag --flash-attn; then
    sargs+=(-fa)
  fi
  if [[ "$rmode" == off ]]; then
    if [[ "$help_text" == *"--reasoning [on"* ]]; then
      sargs+=(--reasoning off)
    elif has_flag --reasoning-budget; then
      sargs+=(--reasoning-budget 0)
    fi
  else
    if [[ "$help_text" == *"--reasoning [on"* ]]; then
      sargs+=(--reasoning on)
    fi
    if [[ -n "$rbudget" ]]; then
      has_flag --reasoning-budget || die 'llama-server lacks --reasoning-budget.'
      sargs+=(--reasoning-budget "$rbudget")
    fi
  fi
  has_flag --no-webui && sargs+=(--no-webui)
  has_flag --seed && sargs+=(--seed 42)

  local logf="$OUT_DIR/llama_server_${tag}.log"
  "$SERVER_BIN" "${sargs[@]}" > "$logf" 2>&1 &
  server_pid=$!
  printf '[server:%s] Waiting for %s (log: %s)\n' "$tag" "$model" "$logf"
  if ! "$PYTHON_BIN" - "$BASE_URL" "$model" "$server_pid" "$STARTUP_TIMEOUT" <<'PY'
import os, sys, time, httpx
base_url, model, pid, timeout = sys.argv[1:]
deadline = time.monotonic() + int(timeout)
with httpx.Client(timeout=2, trust_env=False) as c:
    base_url = base_url.rstrip("/")
    health_url = f"{base_url.rsplit('/', 1)[0]}/health"
    while time.monotonic() < deadline:
        os.kill(int(pid), 0)
        try:
            if c.get(health_url).is_success:
                r = c.get(f"{base_url}/models")
                if r.is_success and any(x.get("id") == model for x in r.json().get("data", [])):
                    os.kill(int(pid), 0)
                    break
        except (httpx.TransportError, ValueError):
            pass
        time.sleep(1)
    else:
        raise SystemExit(f"llama-server did not advertise {model!r} within {timeout}s.")
PY
  then
    tail -n 40 "$logf" >&2
    die "llama-server ($tag) startup failed."
  fi
}

run_v2_version() {
  local ver="$1" model="$2" max_tok="$3" allow_think="$4"
  local vdir="$OUT_DIR/$ver"
  local extra=()
  [[ "$allow_think" == 1 ]] && extra+=(--allow-thinking)
  if (( ${#SCENARIO_ARGS[@]} )); then
    extra+=(--scenarios "${SCENARIO_ARGS[@]}")
  fi
  printf '\n[run] version=%s | model=%s | max_tokens=%s | allow_thinking=%s\n' \
    "$ver" "$model" "$max_tok" "$allow_think"
  "$PYTHON_BIN" -u -m v2.pipeline \
    --dataset "$DATASET_PATH" \
    --version "$ver" \
    --backend openai-compat \
    --base-url "$BASE_URL" \
    --api-key "$API_KEY" \
    --model "$model" \
    --max-tokens "$max_tok" \
    --out-dir "$vdir" \
    "${extra[@]}" 2>&1 | tee "$OUT_DIR/runner_${ver}.log"
}

has_version() {
  local target="$1"
  for v in "${VERSION_ARGS[@]}"; do
    [[ "$v" == "$target" ]] && return 0
  done
  return 1
}

# Stage 1: v0 (Gemma-4-26B-A4B, reasoning off)
if has_version v0; then
  MODEL_26B="google/gemma-4-26B-A4B-it-qat-q4_0-gguf"
  gguf_26b="$(resolve_gguf "$MODEL_26B" Q4_0)"
  start_server "v0_26b" "$MODEL_26B" "$gguf_26b" 24576 off 0
  run_v2_version v0 "$MODEL_26B" 2048 0
  stop_server
fi

# Stage 2: v1 / v2_validate_only / v2_self_audit (single Gemma-4-31B server, reasoning budget 2048)
need_31b=0
for v in v1 v2_validate_only v2_self_audit; do
  has_version "$v" && need_31b=1
done
if (( need_31b )); then
  MODEL_31B="google/gemma-4-31B-it-qat-q4_0-gguf"
  gguf_31b="$(resolve_gguf "$MODEL_31B" Q4_0)"
  start_server "v1_v2_31b" "$MODEL_31B" "$gguf_31b" 16384 on 2048
  for v in v1 v2_validate_only v2_self_audit; do
    if has_version "$v"; then
      run_v2_version "$v" "$MODEL_31B" 4096 1
    fi
  done
  stop_server
fi

# Verify dataset integrity unchanged
after_sha="$(sha256sum "$DATASET_PATH")"
[[ "${after_sha%% *}" == "$dataset_sha256" ]] || die 'Dataset SHA-256 changed during the run!'

# Stage 3: Build unified comparison report
eval_args=()
for v in "${VERSION_ARGS[@]}"; do
  eval_args+=("${v}=${OUT_DIR}/${v}/runs.json")
done
"$PYTHON_BIN" -m v2.evaluate \
  --dataset "$DATASET_PATH" \
  --runs "${eval_args[@]}" \
  --out-dir "$OUT_DIR/eval"

printf '\n================ COMPARISON REPORT ================\n'
cat "$OUT_DIR/eval/comparison.md"
printf '===================================================\n'

# Finalize GPU stats & run_meta.json BEFORE archiving so tar.gz contains full metadata
stop_monitor
write_meta 0

# Package downloadable archive (excluding large llama_server logs)
ARCHIVE_PATH="/data/a5000_holdout_v2_results.tar.gz"
tar --exclude='llama_server*.log' -czf "$ARCHIVE_PATH" -C "$(dirname "$OUT_DIR")" "$(basename "$OUT_DIR")"
ls -lh "$ARCHIVE_PATH"
printf '[done] Results: %s | Download archive: %s\n' "$OUT_DIR" "$ARCHIVE_PATH"
