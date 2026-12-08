#!/usr/bin/env bash
# CPU job for any command that reads large files or parses many records.
#
#   sbatch hpc/cpu.slurm bash hpc/score_graphs.sh results/generations_hpc results/graph_hpc
# VENV selects the environment (default .venv-rl).
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/hpc/env.sh" .venv-rl
"$@"
