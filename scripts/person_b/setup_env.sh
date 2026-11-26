#!/usr/bin/env bash
# Build the RL environment (.venv-rl). Run ONCE on the LOGIN node: it needs internet.
# It is separate from the eval environment (.venv, built by hpc/setup.sh).
#
#   bash scripts/person_b/setup_env.sh
#
# Optional overrides:
#   CUDA_TAG=cu126            torch build to install (default cu128)
#   FLASH_ATTN_WHEEL=<url>    install flash-attn from this exact wheel URL instead of by version
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

VENV="${VENV:-.venv-rl}"
CUDA_TAG="${CUDA_TAG:-cu128}"
FLASH_ATTN_VERSION="${FLASH_ATTN_VERSION:-2.8.3}"

command -v uv >/dev/null || { echo "[setup_env] uv not found. Install it: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }

[ -d "${VENV}" ] || uv venv --python 3.12 "${VENV}"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

echo "[setup_env] 1/4 torch 2.7.1 (${CUDA_TAG})"
uv pip install "torch==2.7.1" --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"

echo "[setup_env] 2/4 vLLM, verl and pinned libraries"
uv pip install -r scripts/person_b/requirements_rl.txt

echo "[setup_env] 3/4 flash-attn (verl's training workers require it)"
uv pip install packaging ninja wheel setuptools psutil
if [ -n "${FLASH_ATTN_WHEEL:-}" ]; then
  uv pip install "${FLASH_ATTN_WHEEL}"
else
  # SKIP_CUDA_BUILD makes flash-attn download its prebuilt wheel instead of compiling (no GPU here).
  FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE uv pip install "flash-attn==${FLASH_ATTN_VERSION}" --no-build-isolation
fi

echo "[setup_env] 4/4 re-pin transformers in case anything upgraded it"
uv pip install "transformers==4.55.0"

python scripts/person_b/check_env.py --no-gpu
echo "[setup_env] done. Next: python scripts/person_b/prepare_data.py (still on the login node)"
