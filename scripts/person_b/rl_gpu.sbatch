#!/usr/bin/env bash
# One A100 for any RL-environment script (GRPO training, merging, pass@k eval).
# Same idea as hpc/gpu.slurm, but uses the RL environment (.venv-rl) and has more memory and time.
# Run scripts/person_b/setup_env.sh and prepare_data.py on the login node first.
#
#   sbatch --job-name=smoke --time=01:00:00 scripts/person_b/rl_gpu.sbatch scripts/person_b/smoke_test.sh
#   sbatch --job-name=rl-op11-14 scripts/person_b/rl_gpu.sbatch scripts/person_b/run_rl.sh op11-14
#   sbatch --job-name=passk --time=04:00:00 scripts/person_b/rl_gpu.sbatch python eval/passk.py
#
# Account/partition can be overridden with SBATCH_ACCOUNT / SBATCH_PARTITION environment variables.
#SBATCH --account=def-vganesh
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv-rl/bin/activate
unset ROCR_VISIBLE_DEVICES  # Slurm sets it, and verl rejects it alongside CUDA_VISIBLE_DEVICES.
export PYTHONPATH="${SLURM_SUBMIT_DIR}:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
echo "== Node: $(hostname) | Job: ${SLURM_JOB_ID} | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
case "$1" in
  *.sh) bash "$@" ;;
  *)    "$@" ;;
esac
