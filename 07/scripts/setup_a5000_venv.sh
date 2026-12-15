#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Isolated Virtual Environment Setup for Linux A5000 Server
# Keeps all dependencies 100% isolated from system Python and other projects.
#
# Usage:
#   bash scripts/setup_a5000_venv.sh            # default: vllm engine (.venv-pii-pilot)
#   ENGINE=hf bash scripts/setup_a5000_venv.sh  # lighter HuggingFace bf16/4-bit engine
#   REGISTER_KERNEL=1 bash scripts/setup_a5000_venv.sh  # also add JupyterLab kernel
# ==============================================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

VENV_DIR="${VENV_DIR:-${ROOT_DIR}/.venv-pii-pilot}"
ENGINE="${ENGINE:-vllm}"                     # vllm | hf
REGISTER_KERNEL="${REGISTER_KERNEL:-0}"      # 1 = register Jupyter kernel
PYTHON_SYS="${PYTHON_SYS:-python3}"

echo "============================================================"
echo " Creating isolated virtualenv: $VENV_DIR"
echo " Engine          : $ENGINE"
echo " Register Kernel : $REGISTER_KERNEL"
echo "============================================================"

if [[ ! -d "$VENV_DIR" ]]; then
  "$PYTHON_SYS" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip wheel

# Core lightweight dependencies
pip install "pydantic>=2.7" "httpx>=0.27"

if [[ "$ENGINE" == "vllm" ]]; then
  echo "[install] Installing vLLM (includes compatible PyTorch/CUDA)..."
  pip install vllm
elif [[ "$ENGINE" == "hf" ]]; then
  echo "[install] Installing HuggingFace transformers + accelerate + bitsandbytes..."
  pip install torch transformers accelerate bitsandbytes
else
  echo "[ERROR] Unsupported ENGINE=$ENGINE (expected vllm or hf)"
  exit 1
fi

if [[ "$REGISTER_KERNEL" == "1" ]]; then
  pip install ipykernel
  python -m ipykernel install --user --name pii-pilot --display-name "Python (pii-pilot)"
fi

echo "[verify] Checking CUDA & running unit tests inside virtualenv..."
python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
python -m unittest discover -s pilot/tests -v

echo ""
echo "============================================================"
echo " DONE! Activate anytime with:"
echo "   source ${VENV_DIR}/bin/activate"
echo " Then run:"
echo "   bash scripts/run_a5000_vllm.sh"
echo "============================================================"
