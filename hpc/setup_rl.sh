#!/usr/bin/env bash
# Login-node setup of the pretraining and RL environment (LLaMA-Factory, verl, vLLM). It is
# separate from the evaluation environment because these packages require older versions.
#
#   VENV=/path/to/venv bash hpc/setup_rl.sh     # VENV defaults to .venv-rl
#
# Checkpoints are written to saves/ and data is read from data/composition; link both to scratch
# when the home quota is small. Large environments and the uv cache belong on a scratch filesystem: set VENV and
# UV_CACHE_DIR accordingly.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs temp  # Slurm cannot create the log directory itself.

VENV="${VENV:-.venv-rl}"
uv venv --python 3.12 --allow-existing "${VENV}"
PIP=(uv pip install --python "${VENV}/bin/python")
"${PIP[@]}" torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
"${PIP[@]}" --overrides hpc/overrides_rl.txt -r requirements_rl.txt
# verl imports flash-attn unconditionally; this is the prebuilt wheel for torch 2.7, CUDA 12, Python 3.12.
# Source: https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3
"${PIP[@]}" "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
# Mamba-2 kernels (causal-conv1d and the selective scan), prebuilt for the same torch, CUDA, and Python.
# Sources: https://github.com/Dao-AILab/causal-conv1d/releases/tag/v1.5.2 and
# https://github.com/state-spaces/mamba/releases/tag/v2.2.5
"${PIP[@]}" --no-deps \
    "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.5.2/causal_conv1d-1.5.2+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl" \
    "https://github.com/state-spaces/mamba/releases/download/v2.2.5/mamba_ssm-2.2.5+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
"${PIP[@]}" transformers==4.55.0  # Re-pinned last in case a dependency changed it.
"${VENV}/bin/python" -c "
import transformers, torch, vllm, verl, llamafactory, flash_attn, causal_conv1d, mamba_ssm
assert transformers.__version__ == '4.55.0', transformers.__version__
print('torch', torch.__version__, '| vllm', vllm.__version__)"
echo "[setup_rl] done"
