#!/usr/bin/env bash
# Pretraining (or mid-training) with LLaMA-Factory on one node. The configs set a global batch
# of 512k tokens for four GPUs, so the GPU count below should not change.
#
#   sbatch hpc/pretrain.slurm scripts/composition/op-difficulty-10B/pt-diff2_10-tok10B-lr1e-4-bs512k-schedcos-minlr3e-5/id2-10_0.2easy_0.3medium_0.5hard.yaml
#
# VENV selects the environment built by hpc/setup_rl.sh (default .venv-rl). LLAMA_EXTRA_ARGS adds
# LLaMA-Factory overrides, for example task_token_count=50M for a short trial run.
#SBATCH --gpus-per-node=a100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=18:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/hpc/env.sh" .venv-rl

# Worker counts match this allocation; SDPA attention keeps runs comparable with the completed ones.
LLAMA_CONFIG="$1" \
LLAMA_EXTRA_ARGS="preprocessing_num_workers=16 dataloader_num_workers=4 flash_attn=sdpa ${LLAMA_EXTRA_ARGS:-}" \
    bash scripts/meta_run.sh --skip-rl --skip-eval
