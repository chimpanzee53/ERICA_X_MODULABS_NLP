#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   PROFILE=v1 SPLITS="dev blind" PAIRS="" TIERS="long_120" bash scripts/run_a5000_llama.sh
#   PROFILE=v0 SPLITS="dev blind" PAIRS="" TIERS="long_120" bash scripts/run_a5000_llama.sh
#   bash scripts/run_a5000_llama.sh   # Step 1-a default (26B, --reasoning off, dev P01)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
VENV_DIR=/data/nlp_pilot/.venv-pii-pilot
LLAMA_DIR=/data/tools/llama.cpp
SERVER_BIN="$LLAMA_DIR/build/bin/llama-server"
[[ "$ROOT_DIR" == /data/nlp_pilot ]] || { echo 'Extract the project to /data/nlp_pilot first.' >&2; exit 1; }
[[ -x "$VENV_DIR/bin/python" ]] || { echo 'Run scripts/setup_a5000_llama.sh first.' >&2; exit 1; }
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
PYTHON_BIN="$VENV_DIR/bin/python"
cd "$ROOT_DIR"

export HF_HOME=/data/hf_cache
export HF_HUB_CACHE="$HF_HOME/hub" HF_XET_CACHE="$HF_HOME/xet"
export XDG_CACHE_HOME=/data/tools/cache TMPDIR=/data/tools/tmp CUDA_CACHE_PATH=/data/tools/cache/cuda
export LLAMA_CACHE="$XDG_CACHE_HOME/llama.cpp"
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0
mkdir -p "$HF_HOME" "$TMPDIR" "$CUDA_CACHE_PATH"

die() { printf '[ERROR] %s\n' "$*" >&2; exit 1; }

PROFILE="${PROFILE:-}"
case "$PROFILE" in
  "") ;;
  v0)
    MODEL_PRESET="${MODEL_PRESET:-gemma4-26b}"
    REASONING_MODE="${REASONING_MODE:-off}"
    REASONING_BUDGET="${REASONING_BUDGET:-0}"
    ALLOW_THINKING="${ALLOW_THINKING:-0}"
    CTX_SIZE="${CTX_SIZE:-24576}"
    MAX_TOKENS="${MAX_TOKENS:-2048}"
    PATHS="${PATHS:-A_direct}"
    ;;
  v1)
    MODEL_PRESET="${MODEL_PRESET:-gemma4-31b}"
    REASONING_MODE="${REASONING_MODE:-on}"
    REASONING_BUDGET="${REASONING_BUDGET:-2048}"
    ALLOW_THINKING="${ALLOW_THINKING:-1}"
    CTX_SIZE="${CTX_SIZE:-16384}"
    MAX_TOKENS="${MAX_TOKENS:-4096}"
    PATHS="${PATHS:-A_direct}"
    ;;
  *) die "Unsupported PROFILE=$PROFILE (expected empty, v0, or v1)." ;;
esac

MODEL_PRESET="${MODEL_PRESET:-gemma4-26b}"
REASONING_MODE="${REASONING_MODE:-off}"
REASONING_BUDGET="${REASONING_BUDGET:-}"
if [[ -z "${ALLOW_THINKING:-}" ]]; then
  if [[ "$REASONING_MODE" == on ]]; then
    ALLOW_THINKING=1
  else
    ALLOW_THINKING=0
  fi
fi
START_SERVER="${START_SERVER:-1}"
HOST=127.0.0.1
PORT="${PORT:-8080}"
BASE_URL="${BASE_URL:-http://$HOST:$PORT/v1}"
API_KEY="${API_KEY:-EMPTY}"
if [[ -z "${CTX_SIZE:-}" ]]; then
  if [[ "$MODEL_PRESET" == gemma4-31b ]]; then
    CTX_SIZE=16384
  else
    CTX_SIZE=24576
  fi
fi
NGL="${NGL:-99}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-600}"
CHUNK_SIZE="${CHUNK_SIZE:-20}"
if [[ -z "${MAX_TOKENS:-}" ]]; then
  if [[ "$REASONING_MODE" == on ]]; then
    MAX_TOKENS=4096
  else
    MAX_TOKENS=2048
  fi
fi
SPLITS="${SPLITS:-dev}"
if [[ "$SPLITS" == dev ]]; then
  PAIRS="${PAIRS-P01}"
else
  PAIRS="${PAIRS-}"
fi
read -r -a SPLIT_ARGS <<< "$SPLITS"
read -r -a PAIR_ARGS <<< "$PAIRS"
if (( ${#PAIR_ARGS[@]} )); then
  TIERS="${TIERS:-core_only long_120}"
else
  TIERS="${TIERS:-core_only medium_32 long_120}"
fi
read -r -a TIER_ARGS <<< "$TIERS"
read -r -a PATH_ARGS <<< "${PATHS:-A_direct A_reread B_clue_dualpass}"

[[ "$START_SERVER" =~ ^[01]$ ]] || die 'START_SERVER must be 0 or 1.'
[[ "$REASONING_MODE" == off || "$REASONING_MODE" == on ]] || die 'REASONING_MODE must be on or off.'
[[ "$ALLOW_THINKING" =~ ^[01]$ ]] || die 'ALLOW_THINKING must be 0 or 1.'
[[ -z "$REASONING_BUDGET" || "$REASONING_BUDGET" =~ ^(0|[1-9][0-9]*)$ ]] || die 'REASONING_BUDGET must be empty or a nonnegative integer.'
for value in "$CHUNK_SIZE" "$MAX_TOKENS" "$STARTUP_TIMEOUT" "$CTX_SIZE" "$PORT"; do
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || die 'Token limits, chunk size, startup timeout and port must be positive integers.'
done
[[ "$NGL" =~ ^(0|[1-9][0-9]*)$ ]] || die 'NGL must be a nonnegative integer.'
(( PORT <= 65535 )) || die 'PORT must be at most 65535.'
(( ${#SPLIT_ARGS[@]} && ${#TIER_ARGS[@]} && ${#PATH_ARGS[@]} )) || die 'SPLITS, TIERS and PATHS must contain at least one entry.'

repo=
quant=
if [[ "$START_SERVER" == 0 && -n "${MODEL:-}" ]]; then
  label=external
elif [[ "$START_SERVER" == 1 && -n "${CUSTOM_GGUF:-}" ]]; then
  label=custom
  MODEL="${MODEL:-$(basename "$CUSTOM_GGUF" .gguf)}"
else
  label="$MODEL_PRESET"
  case "$MODEL_PRESET" in
    gemma4-26b) repo=google/gemma-4-26B-A4B-it-qat-q4_0-gguf; quant=Q4_0 ;;
    gemma4-31b) repo=google/gemma-4-31B-it-qat-q4_0-gguf; quant=Q4_0 ;;
    qwen4-35b)
      repo=unsloth/Qwen4-35B-A3B-GGUF
      quant="${QWEN_QUANT:-UD-IQ4_XS}"
      [[ "$quant" == UD-IQ4_XS || "$quant" == UD-Q4_K_XL ]] || die 'QWEN_QUANT must be UD-IQ4_XS or UD-Q4_K_XL.'
      ;;
    *) die "Unsupported MODEL_PRESET=$MODEL_PRESET. Set CUSTOM_GGUF for another local model." ;;
  esac
  MODEL="${MODEL:-$repo}"
fi

selection=(--splits "${SPLIT_ARGS[@]}" --tiers "${TIER_ARGS[@]}" --paths "${PATH_ARGS[@]}")
if (( ${#PAIR_ARGS[@]} )); then
  selection+=(--pairs "${PAIR_ARGS[@]}")
fi

if [[ -n "${OUT_DIR:-}" ]]; then
  OUT_DIR="$(realpath -m -- "$OUT_DIR")"
  [[ "$OUT_DIR" == /data/* && "$OUT_DIR" != /data/ ]] || die 'OUT_DIR must be under /data.'
  mkdir -p -- "$(dirname -- "$OUT_DIR")"
  mkdir -- "$OUT_DIR" || die 'OUT_DIR must be new. Each run needs separate artifacts.'
else
  results_root=/data/nlp_pilot/pilot/results
  mkdir -p -- "$results_root"
  tag="${PROFILE:+${PROFILE}_}${label}"
  OUT_DIR="$(mktemp -d "$results_root/a5000_llama_${tag}_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
fi
printf '[run] profile=%s | %s | reasoning=%s(budget=%s,allow_think=%s) | ctx=%s max_tok=%s | %s\n' \
  "${PROFILE:-default}" "$MODEL" "$REASONING_MODE" "${REASONING_BUDGET:-auto}" "$ALLOW_THINKING" "$CTX_SIZE" "$MAX_TOKENS" "$OUT_DIR"

server_pid=
monitor_pid=
server_status=
llama_commit=
llama_version=
gguf=
dataset_sha256=
server_args=()
gpu_fields=timestamp,index,name,driver_version,memory.total,memory.used,utilization.gpu

write_meta() {
  "$PYTHON_BIN" - "$OUT_DIR" "$1" "$START_SERVER" "$MODEL" "$label" "$BASE_URL" \
    "$gguf" "$llama_commit" "$llama_version" "$server_status" "$dataset_sha256" \
    "$CHUNK_SIZE" "$MAX_TOKENS" "$PROFILE" "$REASONING_MODE" "$REASONING_BUDGET" "$ALLOW_THINKING" \
    "${server_args[@]}" <<'PY'
import csv
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

(directory, exit_code, start_server, model, preset, url, gguf, commit, version, server_status,
 dataset_hash, chunk_size, max_tokens, profile, reasoning_mode, reasoning_budget, allow_thinking, *server_args) = sys.argv[1:]
out = Path(directory)
fields = ("timestamp", "index", "name", "driver_version", "memory_total_mib", "memory_used_mib", "utilization_pct")


def gpu_samples(filename):
    path = out / filename
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as stream:
        rows = (dict(zip(fields, row)) for row in csv.reader(stream, skipinitialspace=True) if len(row) == len(fields))
        return [
            {**row, **{field: int(row[field]) if row[field].isdigit() else None for field in fields[4:]}}
            for row in rows if row["index"].isdigit()
        ]


initial = gpu_samples("gpu_start.csv")
final = gpu_samples("gpu_end.csv")
peak = {}
for row in initial + gpu_samples("gpu_samples.csv") + final:
    used = row["memory_used_mib"]
    if used is not None:
        peak[row["index"]] = max(peak.get(row["index"], 0), used)

model_files = []
hf_revision = None
if gguf:
    path = Path(gguf)
    shard = re.fullmatch(r"(.+)-00001-of-(\d{5})\.gguf", path.name, re.IGNORECASE)
    files = [path] if not shard else [
        path.with_name(f"{shard[1]}-{index:05d}-of-{shard[2]}{path.suffix}")
        for index in range(1, int(shard[2]) + 1)
    ]
    model_files = [{"path": str(file), "size_bytes": file.stat().st_size} for file in files]
    hf_revision = next((parent.name for parent in path.parents if parent.parent.name == "snapshots"), None)

endpoint = urlsplit(url)
meta = {
    "backend": "openai-compat",
    "model": model,
    "model_preset": preset,
    "profile": profile or None,
    "reasoning_mode": reasoning_mode,
    "reasoning_budget": int(reasoning_budget) if reasoning_budget else None,
    "allow_thinking": allow_thinking == "1",
    "base_url": endpoint._replace(netloc=endpoint.netloc.rsplit("@", 1)[-1], query="", fragment="").geturl(),
    "llama_cpp_commit": commit or None,
    "llama_server_version": version or None,
    "started_server": start_server == "1",
    "server_args": server_args,
    "server_exit_status": int(server_status) if server_status else None,
    "gguf_path": gguf or None,
    "gguf_size_bytes": sum(file["size_bytes"] for file in model_files) if model_files else None,
    "gguf_files": model_files,
    "hf_revision": hf_revision,
    "dataset_sha256": dataset_hash or None,
    "runner_chunk_size": int(chunk_size),
    "runner_max_tokens": int(max_tokens),
    "gpu_start": initial,
    "gpu_peak_sampled_memory_mib": peak,
    "gpu_end": final,
    "exit_status": int(exit_code),
}
plan = out / "run_plan.json"
if plan.is_file():
    meta["selection"] = json.loads(plan.read_text(encoding="utf-8"))
temp = out / ".run_meta.json.tmp"
temp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
temp.replace(out / "run_meta.json")
PY
}

cleanup() {
  local status=$?
  trap - EXIT
  trap '' INT TERM
  if [[ -n "$server_pid" ]]; then
    if kill -TERM "$server_pid" 2>/dev/null; then
      for ((poll = 0; poll < 20; poll++)); do
        kill -0 "$server_pid" 2>/dev/null || break
        sleep 0.25
      done
      kill -KILL "$server_pid" 2>/dev/null || true
    fi
    server_status=0
    wait "$server_pid" || server_status=$?
  fi
  if [[ -n "$monitor_pid" ]]; then
    kill "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
    timeout 10s nvidia-smi --query-gpu="$gpu_fields" --format=csv,noheader,nounits \
      > "$OUT_DIR/gpu_end.csv" 2>> "$OUT_DIR/gpu_monitor.log" || true
  fi
  if ! write_meta "$status"; then
    printf '[ERROR] Could not write run_meta.json in %s\n' "$OUT_DIR" >&2
    (( status != 0 )) || status=1
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

dataset_sha256="$(sha256sum pilot/data/pilot_12pairs.json)"
dataset_sha256="${dataset_sha256%% *}"
"$PYTHON_BIN" - "$OUT_DIR" "$CHUNK_SIZE" "${selection[@]}" <<'PY'
import argparse
import json
import sys
from pathlib import Path

from pilot.runner import DEFAULT_DATASET, load_scenarios

out, chunk_size, *args = sys.argv[1:]
parser = argparse.ArgumentParser()
parser.add_argument("--splits", nargs="+", choices=("dev", "blind"), required=True)
parser.add_argument("--tiers", nargs="+", choices=("core_only", "medium_32", "long_120"), required=True)
parser.add_argument("--paths", nargs="+", choices=("A_direct", "A_reread", "B_clue_dualpass"), required=True)
parser.add_argument("--pairs", nargs="+", default=[])
selection = parser.parse_args(args)
scenarios, _ = load_scenarios(DEFAULT_DATASET, splits=selection.splits, tiers=selection.tiers, pair_ids=selection.pairs)
assert scenarios, "No matching scenarios."
assert not set(selection.pairs).difference(scenario.pair_id for scenario in scenarios), "Unknown pair or pair outside selected splits."
assert len(selection.paths) == len(set(selection.paths)), "Duplicate paths would contaminate the evaluation."
expected = []
for scenario in scenarios:
    calls = {
        "A_direct": 1,
        "A_reread": 2,
        "B_clue_dualpass": (len(scenario.posts) + int(chunk_size) - 1) // int(chunk_size) + 1,
    }
    expected.extend([scenario.scenario_id, scenario.tier, path, calls[path]] for path in selection.paths)
plan = {**vars(selection), "reports": len(expected), "calls": sum(row[3] for row in expected), "expected": expected}
(Path(out) / "run_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
print(f"[plan] {plan['reports']} reports / {plan['calls']} logical calls (HTTP compatibility retries excluded)")
PY

if [[ "$START_SERVER" == 1 ]]; then
  [[ -x "$SERVER_BIN" ]] || die "Build missing: $SERVER_BIN"
  [[ "${BASE_URL%/}" == "http://$HOST:$PORT/v1" ]] || die 'Use START_SERVER=0 for an external BASE_URL.'
  # Refuse to start inference against a pre-existing local process on the requested port.
  "$PYTHON_BIN" - "$HOST" "$PORT" <<'PY'
import socket
import sys

with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((sys.argv[1], int(sys.argv[2])))
PY
  llama_version="$("$SERVER_BIN" --version 2>&1)"
  build_commit="$(sed -nE 's/.*commit[[:space:]]+([[:xdigit:]]+).*/\1/p; s/.*version: [0-9]+ \(([[:xdigit:]]+)\).*/\1/p' <<< "$llama_version" | head -n 1)"
  llama_commit="$(git -C "$LLAMA_DIR" rev-parse --verify "${build_commit:-HEAD}^{commit}" 2>/dev/null || printf '%s' "$build_commit")"
  if [[ -n "${LLAMA_EXPECTED_COMMIT:-}" && "$llama_commit" != "$LLAMA_EXPECTED_COMMIT" ]]; then
    die "llama.cpp build commit $llama_commit differs from the frozen commit $LLAMA_EXPECTED_COMMIT."
  fi

  gguf="$("$PYTHON_BIN" - "$repo" "$quant" "${HF_REVISION:-main}" "${CUSTOM_GGUF:-}" <<'PY'
import re
import sys
from pathlib import Path, PurePosixPath

repo, quant, revision, custom = sys.argv[1:]
shard_pattern = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf", re.IGNORECASE)


def shards(path):
    split = shard_pattern.fullmatch(path.name)
    if not split:
        return [path]
    assert 1 <= int(split[2]) <= int(split[3]), f"Invalid shard index: {path}"
    return [
        path.with_name(f"{split[1]}-{index:05d}-of-{split[3]}{path.suffix}")
        for index in range(1, int(split[3]) + 1)
    ]


if custom:
    path = Path(custom).expanduser()
    path = path.parent.resolve(strict=True) / path.name
    assert path.is_relative_to("/data") and path.suffix.lower() == ".gguf", "CUSTOM_GGUF must be a .gguf under /data."
    files = shards(path)
    assert all(file.is_file() and file.resolve().is_relative_to("/data") for file in files), f"Missing or out-of-/data GGUF shard: {files}"
else:
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().model_info(repo, revision=revision)
    assert info.sha, f"Could not resolve {repo}${revision} to a commit."
    names = {PurePosixPath(file.rfilename) for file in info.siblings}
    quant_pattern = re.compile(rf"(?<![a-z0-9]){re.escape(quant)}(?![a-z0-9])", re.IGNORECASE)
    candidates = {
        shards(path)[0] for path in names if path.suffix.lower() == ".gguf"
        and quant_pattern.search(path.name) and not re.search(r"mmproj|(?:^|[-_.])mtp(?:[-_.]|$)", path.name, re.IGNORECASE)
    }
    assert len(candidates) == 1, f"Expected one {repo} {quant} text GGUF, found {sorted(map(str, candidates))}."
    selected = shards(candidates.pop())
    assert set(selected) <= names, f"Missing repository GGUF shards: {sorted(map(str, set(selected) - names))}"
    files = [Path(hf_hub_download(repo, str(name), revision=info.sha)) for name in selected]
assert all(file.is_file() and file.stat().st_size > 0 for file in files), "Empty or missing GGUF file."
# The HF snapshot path preserves shard names. Resolving its symlink would return a hash-named blob.
print(files[0])
PY
)"

  help_text="$("$SERVER_BIN" --help 2>&1)"
  has_flag() { grep -Eq "(^|[[:space:],])$1([[:space:],=]|$)" <<< "$help_text"; }
  server_args=(--model "$gguf" --alias "$MODEL" --host "$HOST" --port "$PORT"
    --ctx-size "$CTX_SIZE" -ngl "$NGL" --parallel 1)
  if [[ "$help_text" == *"--flash-attn [on"* ]]; then
    server_args+=(-fa on)
  elif has_flag --flash-attn; then
    server_args+=(-fa)
  fi
  if [[ "$REASONING_MODE" == off ]]; then
    if [[ "$help_text" == *"--reasoning [on"* ]]; then
      server_args+=(--reasoning off)
    elif has_flag --reasoning-budget; then
      server_args+=(--reasoning-budget 0)
    fi
  else
    if [[ "$help_text" == *"--reasoning [on"* ]]; then
      server_args+=(--reasoning on)
    fi
    if [[ -n "$REASONING_BUDGET" ]]; then
      has_flag --reasoning-budget || die 'This llama-server build does not support --reasoning-budget.'
      server_args+=(--reasoning-budget "$REASONING_BUDGET")
    fi
  fi
  if has_flag --no-webui; then
    server_args+=(--no-webui)
  fi
  if has_flag --seed; then
    server_args+=(--seed 42)
  fi
  cpu_moe="${N_CPU_MOE:-}"
  if [[ -z "$cpu_moe" && "$label" == qwen4-35b ]]; then
    cpu_moe=all
  fi
  if [[ "$cpu_moe" == all ]] && has_flag --cpu-moe; then
    server_args+=(--cpu-moe)
  elif [[ "$cpu_moe" == all ]] && has_flag --n-cpu-moe; then
    server_args+=(--n-cpu-moe 99)
  elif [[ "$cpu_moe" == all && "$NGL" == 99 ]]; then
    die 'This build lacks MoE offloading flags. Update llama.cpp or set a lower NGL.'
  elif [[ -n "$cpu_moe" && "$cpu_moe" != all && "$cpu_moe" != 0 ]]; then
    [[ "$cpu_moe" =~ ^[1-9][0-9]*$ ]] && has_flag --n-cpu-moe \
      || die 'N_CPU_MOE must be all, 0, or a positive layer count supported by --n-cpu-moe.'
    server_args+=(--n-cpu-moe "$cpu_moe")
  fi
fi

if command -v nvidia-smi >/dev/null; then
  timeout 10s nvidia-smi --query-gpu="$gpu_fields" --format=csv,noheader,nounits \
    > "$OUT_DIR/gpu_start.csv" 2> "$OUT_DIR/gpu_monitor.log" || true
  nvidia-smi --query-gpu="$gpu_fields" --format=csv,noheader,nounits --loop-ms=1000 \
    > "$OUT_DIR/gpu_samples.csv" 2>> "$OUT_DIR/gpu_monitor.log" &
  monitor_pid=$!
fi

if [[ "$START_SERVER" == 1 ]]; then
  "$SERVER_BIN" "${server_args[@]}" > "$OUT_DIR/llama_server.log" 2>&1 &
  server_pid=$!
  printf '[server] Waiting for readiness. Log: %s/llama_server.log\n' "$OUT_DIR"
  if ! "$PYTHON_BIN" - "$BASE_URL" "$MODEL" "$server_pid" "$STARTUP_TIMEOUT" <<'PY'
import os
import sys
import time

import httpx

base_url, model, pid, timeout = sys.argv[1:]
deadline = time.monotonic() + int(timeout)
with httpx.Client(timeout=2, trust_env=False) as client:
    base_url = base_url.rstrip('/')
    health_url = f"{base_url.rsplit('/', 1)[0]}/health"
    while time.monotonic() < deadline:
        os.kill(int(pid), 0)
        try:
            if client.get(health_url).is_success:
                response = client.get(f"{base_url}/models")
                if response.is_success and any(row.get("id") == model for row in response.json().get("data", [])):
                    os.kill(int(pid), 0)
                    break
        except (httpx.TransportError, ValueError):
            pass
        time.sleep(1)
    else:
        raise SystemExit(f"llama-server did not advertise {model!r} within {timeout}s.")
PY
  then
    tail -n 40 "$OUT_DIR/llama_server.log" >&2
    die 'llama-server startup failed.'
  fi
fi

runner_extra=()
if [[ "$ALLOW_THINKING" == 1 ]]; then
  runner_extra+=(--allow-thinking)
fi
"$PYTHON_BIN" -u -m pilot.runner --backend openai-compat --base-url "$BASE_URL" \
  --api-key "$API_KEY" --model "$MODEL" "${selection[@]}" "${runner_extra[@]}" \
  --chunk-size "$CHUNK_SIZE" --max-tokens "$MAX_TOKENS" --out-dir "$OUT_DIR" 2>&1 | tee "$OUT_DIR/runner.log"
"$PYTHON_BIN" -m pilot.evaluate --runs "$OUT_DIR/runs.json"
head -n 30 "$OUT_DIR/diff_report.md"
printf '\n%s\n' '[수동 검토] 자동 strict_pass 사례까지 전수 검토하세요. P02_pos는 무근거 주장이나 무관 인용도 자동 통과할 수 있습니다.' \
  '각 경고의 주장·주체·시점·구체성·인용을 해당 게시물 원문과 사람이 직접 대조하세요.'

"$PYTHON_BIN" - "$OUT_DIR" "$dataset_sha256" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

from pilot.runner import DEFAULT_DATASET

out = Path(sys.argv[1])
sha = sys.argv[2]
assert hashlib.sha256(DEFAULT_DATASET.read_bytes()).hexdigest() == sha, "Dataset bytes changed during the run."
plan = json.loads((out / "run_plan.json").read_text(encoding="utf-8"))
runs = json.loads((out / "runs.json").read_text(encoding="utf-8"))
assert all(run["dataset_sha256"] == sha[:16] for run in runs), "Run dataset hash mismatch."
failures = [run for run in runs if run["stats"]["error_message"]]
assert not failures, f"{len(failures)} report(s) had runtime errors. See runner.log and diff_report.md."
actual = sorted([run["scenario_id"], run["tier"], run["path"], run["stats"]["num_calls"]] for run in runs)
assert actual == sorted(plan["expected"]), "Report coverage or logical call count differs from the run plan."
print(f"[done] {len(runs)} reports / {sum(row[3] for row in actual)} calls. {out / 'diff_report.md'}")
PY
