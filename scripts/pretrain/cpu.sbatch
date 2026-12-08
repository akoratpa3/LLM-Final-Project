#!/usr/bin/env bash
# CPU-only job (no GPU) for data preparation, in the RL environment (.venv-rl).
#
#   sbatch --job-name=pt-data scripts/pretrain/cpu.sbatch python pretrain/prepare_data.py build --budget 1B
#SBATCH --account=def-vganesh
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv-rl/bin/activate
unset ROCR_VISIBLE_DEVICES  # Slurm sets it, and verl rejects it alongside CUDA_VISIBLE_DEVICES.
export PYTHONPATH="${SLURM_SUBMIT_DIR}:${PYTHONPATH:-}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
echo "== Node: $(hostname) | Job: ${SLURM_JOB_ID} | $(date)"
"$@"
