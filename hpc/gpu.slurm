#!/usr/bin/env bash
# One GPU for any pipeline script. Run hpc/setup.sh on the login node first.
# Site settings (account, partition) can be overridden through SBATCH_* environment variables.
#
#   sbatch hpc/gpu.slurm eval/evaluate.py
#   sbatch --job-name=rl9-12 hpc/gpu.slurm eval/evaluate.py ar-100m_rl-op9-12
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/hpc/env.sh" .venv  # VENV selects another, e.g. the RL one for Mamba-2
python "$@"
