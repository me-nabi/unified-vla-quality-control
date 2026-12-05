#!/usr/bin/env bash
# SmolVLA joint training - Linux.   bash vla_training/run_joint_training.sh  [options]
# Needs an NVIDIA driver (560 or newer) and internet for the first run. Sets up everything in
# .venv inside this folder with EXACT versions, whatever is installed on the system:
#   uv 0.11.19 -> Python 3.12.0 -> torch 2.11.0 + torchvision 0.26.0 (CUDA 12.6 build)
#   -> lerobot 0.6.1 + transformers 5.5.4 + all their dependencies pinned in requirements_joint.txt
#
# Downloads: torch/torchvision come from download.pytorch.org, everything else (including the
# NVIDIA CUDA libraries) from pypi.org. The PyTorch index would send the CUDA libraries to
# pypi.nvidia.com, which times out on some networks; pypi.org has the very same wheels.
set -e
cd "$(dirname "$0")/.."
UV_VERSION=0.11.19
PY_VERSION=3.12.0
# CUDA build of torch: cu126 (the tested one) for every GPU up to Hopper (H100/H200, L40S, RTX 40xx,
# RTX 2000 Ada); Blackwell (RTX Pro 6000, RTX 50xx, B200: compute capability 10+) needs cu128.
# Override with TORCH_CUDA=cu126|cu128|cu130.
if [ -z "${TORCH_CUDA:-}" ]; then
    CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)
    if [ "${CC%%.*}" -ge 10 ] 2>/dev/null; then TORCH_CUDA=cu128; else TORCH_CUDA=cu126; fi
fi
TORCH_INDEX=https://download.pytorch.org/whl/$TORCH_CUDA
PYPI=https://pypi.org/simple
REQ=vla_training/requirements_joint.txt
export PATH="$PWD/.uv:$PATH"
export UV_PYTHON_INSTALL_DIR="$PWD/.uv/python" UV_CACHE_DIR="$PWD/.uv/cache"
# slow networks: long timeouts, many retries, fewer parallel downloads. Finished downloads stay in
# .uv/cache, so starting again after a network error only fetches what is still missing.
export UV_HTTP_TIMEOUT=600 UV_HTTP_RETRIES=10 UV_CONCURRENT_DOWNLOADS=3

# exactly what torch 2.11.0+cu126 needs (its own metadata), fetched from pypi.org
CUDA_PINS="cuda-bindings==12.9.7 cuda-pathfinder==1.6.0 cuda-toolkit==12.6.3
nvidia-cublas-cu12==12.6.4.1 nvidia-cuda-cupti-cu12==12.6.80 nvidia-cuda-nvrtc-cu12==12.6.85
nvidia-cuda-runtime-cu12==12.6.77 nvidia-cudnn-cu12==9.10.2.21 nvidia-cufft-cu12==11.3.0.4
nvidia-cufile-cu12==1.11.1.6 nvidia-curand-cu12==10.3.7.77 nvidia-cusolver-cu12==11.7.1.2
nvidia-cusparse-cu12==12.5.4.2 nvidia-cusparselt-cu12==0.7.1 nvidia-nccl-cu12==2.28.9
nvidia-nvjitlink-cu12==12.6.85 nvidia-nvshmem-cu12==3.4.5 nvidia-nvtx-cu12==12.6.77 triton==3.6.0"
TORCH_OTHER_DEPS="filelock fsspec jinja2 markupsafe mpmath networkx numpy pillow setuptools sympy typing-extensions"

# 1. uv, at a fixed version, inside this folder (no admin rights, nothing outside the folder)
if ! [ -x .uv/uv ] || [ "$(.uv/uv --version | cut -d' ' -f2)" != "$UV_VERSION" ]; then
    echo "Getting uv $UV_VERSION ..."
    mkdir -p .uv
    curl -LsSf --retry 5 "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR="$PWD/.uv" UV_NO_MODIFY_PATH=1 sh
fi

env_ok() {
    [ -x .venv/bin/python ] && .venv/bin/python - <<EOF 2>/dev/null
import sys, platform
assert platform.python_version() == "$PY_VERSION"
import torch, torchvision, lerobot, transformers
assert torch.__version__ == "2.11.0+$TORCH_CUDA" and torchvision.__version__.startswith("0.26.0")
assert lerobot.__version__ == "0.6.1" and transformers.__version__ == "5.5.4"
EOF
}

problem() {
    echo
    echo "PROBLEM: $1"
    echo "Network errors (timed out, connection reset): just run the same command again - what was"
    echo "already downloaded is kept in .uv/cache and not fetched again."
    exit 1
}

# 2. Python 3.12.0 + exact packages
if ! env_ok; then
    if [ -d .venv ]; then echo "Rebuilding .venv (wrong or incomplete versions) ..."; rm -rf .venv; fi
    echo "Installing Python $PY_VERSION, PyTorch 2.11.0 ($TORCH_CUDA) and LeRobot 0.6.1 - a few minutes the first time ..."
    uv venv --python "$PY_VERSION" --seed .venv || problem "could not create .venv with Python $PY_VERSION"
    if [ "$TORCH_CUDA" = cu126 ]; then
        echo "[1/3] CUDA 12.6 libraries (~3 GB, from pypi.org) ..."
        # shellcheck disable=SC2086
        uv pip install --python .venv/bin/python --index-url "$PYPI" $CUDA_PINS $TORCH_OTHER_DEPS -c "$REQ" \
            || problem "installing the CUDA libraries failed"
        echo "[2/3] torch 2.11.0 + torchvision 0.26.0 (CUDA 12.6 build, from download.pytorch.org) ..."
        uv pip install --python .venv/bin/python --index-url "$TORCH_INDEX" --no-deps \
            "torch==2.11.0+cu126" "torchvision==0.26.0+cu126" || problem "installing torch failed"
    else
        echo "[1-2/3] torch 2.11.0 + torchvision 0.26.0 ($TORCH_CUDA build) with its CUDA libraries ..."
        uv pip install --python .venv/bin/python --index-url "$PYPI" --extra-index-url "$TORCH_INDEX" \
            --index-strategy unsafe-best-match "torch==2.11.0+$TORCH_CUDA" "torchvision==0.26.0+$TORCH_CUDA" -c "$REQ" \
            || problem "installing torch failed"
    fi
    echo "[3/3] LeRobot 0.6.1, transformers 5.5.4 and the rest (from pypi.org) ..."
    uv pip install --python .venv/bin/python --index-url "$PYPI" \
        "lerobot[smolvla,dataset]==0.6.1" "transformers==5.5.4" -c "$REQ" || problem "installing LeRobot failed"
    uv pip check --python .venv/bin/python || problem "the installed packages don't fit together (see above)"
    env_ok || problem "the environment in .venv does not have the expected versions (see the messages above)."
fi

.venv/bin/python -m vla_training.run_joint_training "$@"
