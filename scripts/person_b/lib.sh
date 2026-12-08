#!/usr/bin/env bash
# Shared setup for the RL scripts. Sourced by run_rl.sh and smoke_test.sh; not run directly.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

VENV="${VENV:-.venv-rl}"
if [ -z "${VIRTUAL_ENV:-}" ]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/${VENV}/bin/activate"
fi

# verl, utils and the reward function are imported from the repo root (as in the original README).
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
# Compute nodes have no internet: everything must already be downloaded by prepare_data.py.
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
# Ray socket paths must stay under 107 bytes, so the temp dir sits directly under /tmp.
export RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID:-local}"
mkdir -p "${RAY_TMPDIR}" logs
# Raylet startup can exceed Ray's default wait on a busy shared filesystem.
export RAY_raylet_start_wait_time_s=300
NUM_CPUS="${SLURM_CPUS_PER_TASK:-8}"

# Run GRPO with a config from scripts/person_b/configs/. Extra arguments are Hydra overrides.
#   run_grpo <range> [key=value ...]
run_grpo() {
  local range="$1"; shift
  python -m verl.trainer.main_ppo \
    --config-path "${REPO_ROOT}/scripts/person_b/configs" \
    --config-name "${range}" \
    "ray_kwargs.ray_init.num_cpus=${NUM_CPUS}" \
    "data.filter_overlong_prompts_workers=${NUM_CPUS}" \
    trainer.max_actor_ckpt_to_keep=2 \
    "$@"
}

# Merge the newest verl checkpoint under <run_dir> into a Hugging Face model and point
# <run_dir>/final at it, so evaluation can load <run_dir>/final like any other checkpoint.
#   merge_latest <run_dir>
merge_latest() {
  local run_dir="$1"
  local step
  step="$(cat "${run_dir}/latest_checkpointed_iteration.txt")"
  local actor_dir="${run_dir}/global_step_${step}/actor"
  echo "[merge] ${actor_dir} -> ${actor_dir}/huggingface"
  python -m verl.model_merger merge --backend fsdp \
    --local_dir "${actor_dir}" --target_dir "${actor_dir}/huggingface"
  ln -sfn "global_step_${step}/actor/huggingface" "${run_dir}/final"
  echo "[merge] done: ${run_dir}/final (step ${step})"
}
