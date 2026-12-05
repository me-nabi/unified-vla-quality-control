#!/usr/bin/env bash
# One Python environment for the whole conveyor-line pipeline on this computer:
#   recording (MuJoCo/robosuite), dataset conversion (LeRobot), training, and the live test
#   of the trained SmolVLA (eval_joint).
#
#     bash tools/setup_line_env.sh                 # builds ./.venv (or checks it and adds what is missing)
#     VENV=.venv_test bash tools/setup_line_env.sh
#
# Same versions as the training package (vla_training/run_joint_training.sh: uv 0.11.19,
# Python 3.12.0, torch 2.11.0+cu126, lerobot 0.6.1, transformers 5.5.4, everything else pinned
# in vla_training/requirements_joint.txt), plus the simulator. So run_joint_training.sh accepts
# this .venv as it is. Everything stays inside the repo folder (.uv, .venv, .hf_home).
set -euo pipefail
cd "$(dirname "$0")/.."

VENV=${VENV:-.venv}
UV_VERSION=0.11.19
PY_VERSION=3.12.0
# cu126 (tested) up to Hopper/Ada; Blackwell (compute capability 10+, e.g. RTX Pro 6000) needs cu128.
if [ -z "${TORCH_TAG:-}" ]; then
    CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)
    if [ "${CC%%.*}" -ge 10 ] 2>/dev/null; then TORCH_TAG=cu128; else TORCH_TAG=cu126; fi
fi
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/$TORCH_TAG}
PYPI=https://pypi.org/simple
REQ=vla_training/requirements_joint.txt
export PATH="$PWD/.uv:$PATH"
export UV_PYTHON_INSTALL_DIR="$PWD/.uv/python" UV_CACHE_DIR="$PWD/.uv/cache"
export UV_HTTP_TIMEOUT=600 UV_HTTP_RETRIES=10 UV_CONCURRENT_DOWNLOADS=3

CUDA_PINS="cuda-bindings==12.9.7 cuda-pathfinder==1.6.0 cuda-toolkit==12.6.3
nvidia-cublas-cu12==12.6.4.1 nvidia-cuda-cupti-cu12==12.6.80 nvidia-cuda-nvrtc-cu12==12.6.85
nvidia-cuda-runtime-cu12==12.6.77 nvidia-cudnn-cu12==9.10.2.21 nvidia-cufft-cu12==11.3.0.4
nvidia-cufile-cu12==1.11.1.6 nvidia-curand-cu12==10.3.7.77 nvidia-cusolver-cu12==11.7.1.2
nvidia-cusparse-cu12==12.5.4.2 nvidia-cusparselt-cu12==0.7.1 nvidia-nccl-cu12==2.28.9
nvidia-nvjitlink-cu12==12.6.85 nvidia-nvshmem-cu12==3.4.5 nvidia-nvtx-cu12==12.6.77 triton==3.6.0"
TORCH_OTHER_DEPS="filelock fsspec jinja2 markupsafe mpmath networkx numpy pillow setuptools sympy typing-extensions"
# The simulator. MuJoCo 3.8 as in the README (3.3+ is needed: the bottle meshes use inertia="shell").
SIM_PINS="mujoco==3.8.1 robosuite==1.4.0 bddl==1.0.1 gym==0.25.2 easydict numba scipy imageio imageio-ffmpeg
matplotlib hydra-core future"

if ! [ -x .uv/uv ] || [ "$(.uv/uv --version | cut -d' ' -f2)" != "$UV_VERSION" ]; then
    echo "Getting uv $UV_VERSION ..."
    mkdir -p .uv
    curl -LsSf --retry 5 "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR="$PWD/.uv" UV_NO_MODIFY_PATH=1 sh
fi

PY="$VENV/bin/python"
has() { [ -x "$PY" ] && "$PY" -c "$1" 2>/dev/null; }

if ! has "import platform; assert platform.python_version() == '$PY_VERSION'"; then
    rm -rf "$VENV"
    uv venv --python "$PY_VERSION" --seed "$VENV"
fi
if ! has "import torch, torchvision; assert torch.__version__ == '2.11.0+$TORCH_TAG' and torchvision.__version__.startswith('0.26.0')"; then
    if [ "$TORCH_TAG" != "cpu" ] && [ "$TORCH_TAG" != "cu126" ]; then
        echo "[1-2/4] torch 2.11.0 + torchvision 0.26.0 ($TORCH_TAG) with its CUDA libraries ..."
        uv pip install --python "$PY" --index-url "$PYPI" --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match \
            "torch==2.11.0+$TORCH_TAG" "torchvision==0.26.0+$TORCH_TAG" -c "$REQ"
    elif [ "$TORCH_TAG" != "cpu" ]; then
        echo "[1/4] CUDA 12.6 libraries (~3 GB) ..."
        # shellcheck disable=SC2086
        uv pip install --python "$PY" --index-url "$PYPI" $CUDA_PINS $TORCH_OTHER_DEPS -c "$REQ"
    else
        # shellcheck disable=SC2086
        uv pip install --python "$PY" --index-url "$PYPI" $TORCH_OTHER_DEPS -c "$REQ"
    fi
    if [ "$TORCH_TAG" = "cpu" ] || [ "$TORCH_TAG" = "cu126" ]; then
        echo "[2/4] torch 2.11.0 + torchvision 0.26.0 ($TORCH_TAG) ..."
        uv pip install --python "$PY" --index-url "$TORCH_INDEX" --no-deps "torch==2.11.0+$TORCH_TAG" "torchvision==0.26.0+$TORCH_TAG"
    fi
fi
if ! has "import lerobot, transformers; assert lerobot.__version__ == '0.6.1' and transformers.__version__ == '5.5.4'"; then
    echo "[3/4] LeRobot 0.6.1, transformers 5.5.4 ..."
    uv pip install --python "$PY" --index-url "$PYPI" "lerobot[smolvla,dataset]==0.6.1" "transformers==5.5.4" -c "$REQ"
fi
if ! has "import mujoco, robosuite, bddl, imageio"; then
    echo "[4/4] simulator (MuJoCo, robosuite) ..."
    # shellcheck disable=SC2086
    uv pip install --python "$PY" --index-url "$PYPI" $SIM_PINS -c "$REQ"
fi
uv pip check --python "$PY" || echo "NOTE: 'uv pip check' reports a mismatch above (robosuite/gym pins are old; harmless if the tests run)."
MUJOCO_GL=egl "$PY" - <<'EOF'
import platform, torch, lerobot, transformers, mujoco, robosuite
print(f"ready: Python {platform.python_version()}, torch {torch.__version__} (CUDA {'yes: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no'}), "
      f"lerobot {lerobot.__version__}, transformers {transformers.__version__}, mujoco {mujoco.__version__}, robosuite {robosuite.__version__}")
EOF
