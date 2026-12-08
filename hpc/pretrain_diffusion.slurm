#!/usr/bin/env bash
# Masked-diffusion pretraining on one node with the data and hyperparameters of an AR pretraining
# config. The configs set a global batch of 512k tokens for four GPUs, so the GPU count should not
# change for a matched run.
#
#   sbatch hpc/pretrain_diffusion.slurm scripts/composition/op-difficulty-10B/pt-diff2_10-tok10B-lr1e-4-bs512k-schedcos-minlr3e-5/id2-10_0.2easy_0.3medium_0.5hard.yaml
#
# DIFFUSION_MODEL selects the model directory built by diffusion/make_config.py (default
# model_configs/llada_100M). Extra key=value arguments are passed to diffusion/pretrain.py, for
# example task_token_count=50M max_steps=20 for a short trial run.
#SBATCH --gpus-per-node=a100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/hpc/env.sh" .venv-rl

torchrun --standalone --nproc_per_node "$(nvidia-smi -L | wc -l)" diffusion/pretrain.py "$1" \
    model_name_or_path="${DIFFUSION_MODEL:-model_configs/llada_100M}" \
    preprocessing_num_workers=16 dataloader_num_workers=4 flash_attn=sdpa "${@:2}"
