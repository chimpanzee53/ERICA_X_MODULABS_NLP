#!/usr/bin/env bash
set -euo pipefail

# Run from the project extracted to /data/nlp_pilot. REGISTER_KERNEL=0 skips Jupyter registration.
# UPDATE_LLAMA=1 fast-forwards the existing source checkout before rebuilding.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
VENV_DIR=/data/nlp_pilot/.venv-pii-pilot
LLAMA_DIR=/data/tools/llama.cpp
CUDA_DIR=/usr/local/cuda
REGISTER_KERNEL="${REGISTER_KERNEL:-1}"
UPDATE_LLAMA="${UPDATE_LLAMA:-0}"

export UV_INSTALL_DIR=/data/tools/bin
export UV_PYTHON_INSTALL_DIR=/data/tools/uv_python
export UV_CACHE_DIR=/data/tools/uv_cache
export UV_PYTHON_BIN_DIR="$UV_INSTALL_DIR" UV_PYTHON_INSTALL_BIN=0
export HF_HOME=/data/hf_cache
export HF_HUB_CACHE="$HF_HOME/hub" HF_XET_CACHE="$HF_HOME/xet"
export XDG_CACHE_HOME=/data/tools/cache XDG_DATA_HOME=/data/tools/share TMPDIR=/data/tools/tmp
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export UV_NO_MODIFY_PATH=1 UV_PYTHON_PREFERENCE=only-managed
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0
JUPYTER_PREFIX=/data/tools/jupyter
export IPYTHONDIR="$JUPYTER_PREFIX/ipython" JUPYTER_CONFIG_DIR="$JUPYTER_PREFIX/config"

die() { printf '[ERROR] %s\n' "$*" >&2; exit 1; }
[[ "$ROOT_DIR" == /data/nlp_pilot ]] || die 'Extract the project to /data/nlp_pilot first.'
[[ "$REGISTER_KERNEL" =~ ^[01]$ && "$UPDATE_LLAMA" =~ ^[01]$ ]] || die 'REGISTER_KERNEL and UPDATE_LLAMA must be 0 or 1.'
cd "$ROOT_DIR"

for tool in cmake gcc g++ git nproc curl flock nvidia-smi; do
  command -v "$tool" >/dev/null || die "Required host tool missing: $tool"
done
[[ -x "$CUDA_DIR/bin/nvcc" ]] || die "nvcc missing: $CUDA_DIR/bin/nvcc"
nvcc_version="$("$CUDA_DIR/bin/nvcc" --version)"
printf '%s\n' "$nvcc_version"
[[ "$nvcc_version" =~ release[[:space:]](11\.[78]|12\.[012]), ]] || die 'Expected a host CUDA 11.7–11.8 or 12.0–12.2 toolkit for the Driver 535 profile.'
cmake --version
g++ --version
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
df -h /data

mkdir -p "$UV_INSTALL_DIR" "$UV_PYTHON_INSTALL_DIR" "$UV_CACHE_DIR" "$HF_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
exec 9> /data/tools/.setup_a5000_llama.lock
flock 9
UV="$UV_INSTALL_DIR/uv"
if [[ ! -x "$UV" ]]; then
  curl -fsSL https://astral.sh/uv/install.sh | sh
fi
"$UV" python install 3.11
if [[ ! -e "$VENV_DIR" && ! -L "$VENV_DIR" ]]; then
  "$UV" venv --python 3.11 "$VENV_DIR"
fi
PYTHON_BIN="$VENV_DIR/bin/python"
[[ -x "$PYTHON_BIN" ]] || die "Invalid virtual environment: $VENV_DIR"
"$PYTHON_BIN" -I -B - <<'PY'
import importlib.util
import sys
from pathlib import Path

assert sys.version_info[:2] == (3, 11), "The existing environment must use managed Python 3.11."
assert Path(sys.prefix).resolve() == Path('/data/nlp_pilot/.venv-pii-pilot'), sys.prefix
assert Path(sys.base_prefix).resolve().is_relative_to('/data/tools/uv_python'), sys.base_prefix
assert importlib.util.find_spec('torch') is None, "The llama.cpp environment must be free of PyTorch."
PY
"$UV" pip install --python "$PYTHON_BIN" 'pydantic>=2.7' 'httpx>=0.27' huggingface_hub ipykernel

if [[ "$REGISTER_KERNEL" == 1 ]]; then
  "$PYTHON_BIN" -m ipykernel install --prefix "$JUPYTER_PREFIX" \
    --name pii-pilot-llama --display-name 'Python 3.11 (pii-pilot llama.cpp)' \
    --env IPYTHONDIR "$IPYTHONDIR" --env JUPYTER_CONFIG_DIR "$JUPYTER_CONFIG_DIR"
  printf '[jupyter] JupyterLab search path: JUPYTER_PATH=%s/share/jupyter\n' "$JUPYTER_PREFIX"
fi

if [[ ! -e "$LLAMA_DIR" && ! -L "$LLAMA_DIR" ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi
[[ -e "$LLAMA_DIR/.git" ]] || die "Expected a llama.cpp Git checkout at $LLAMA_DIR"
if [[ "$UPDATE_LLAMA" == 1 ]]; then
  git -C "$LLAMA_DIR" pull --ff-only
fi
commit="$(git -C "$LLAMA_DIR" rev-parse HEAD)"
printf '[build] llama.cpp commit %s\n' "$commit"

cmake_args=(
  -S "$LLAMA_DIR" -B "$LLAMA_DIR/build"
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
  -DGGML_CUDA_NCCL=OFF -DGGML_NCCL=OFF -DCMAKE_DISABLE_FIND_PACKAGE_NCCL=ON
  "-DCUDAToolkit_ROOT=$CUDA_DIR" "-DCMAKE_CUDA_COMPILER=$CUDA_DIR/bin/nvcc"
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
)
# Current llama.cpp no longer uses LLAMA_CURL. Detect it only on older source trees.
build_server() { cmake --build "$LLAMA_DIR/build" --target llama-server -j"$(nproc)"; }
if grep -Eqi '^[[:space:]]*option\([[:space:]]*LLAMA_CURL[[:space:]]' "$LLAMA_DIR/CMakeLists.txt"; then
  llama_curl=OFF
  if { command -v pkg-config >/dev/null && pkg-config --exists libcurl; } \
    || cmake --find-package -DNAME=CURL -DCOMPILER_ID=GNU -DLANGUAGE=CXX -DMODE=EXIST >/dev/null 2>&1; then
    llama_curl=ON
  fi
  printf '[build] LLAMA_CURL=%s\n' "$llama_curl"
  if [[ "$llama_curl" == ON ]] && cmake "${cmake_args[@]}" -DLLAMA_CURL=ON && build_server; then
    printf '[build] llama-server built with libcurl\n'
  else
    cmake "${cmake_args[@]}" -DLLAMA_CURL=OFF
    build_server
  fi
else
  cmake -U LLAMA_CURL "${cmake_args[@]}"
  build_server
fi
"$LLAMA_DIR/build/bin/llama-server" --version
"$PYTHON_BIN" -m unittest discover -s pilot/tests -v
printf '\n[ready] bash scripts/run_a5000_llama.sh\n'
