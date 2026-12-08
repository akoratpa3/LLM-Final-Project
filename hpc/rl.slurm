#!/usr/bin/env bash
# GRPO post-training with verl on one node, starting from a pretrained LLaMA-Factory model.
# The pretrained model is read from output_dir of the LLaMA-Factory config, and RL checkpoints
# are written next to it in an rl/ directory. Extra verl overrides can be passed through the
# VERL_EXTRA_ARGS environment variable, PRETRAIN_DIR replaces the model directory (for example
# with a released checkpoint), and RL_DIR replaces the checkpoint directory. sbatch exports all three.
#
#   sbatch hpc/rl.slurm <llama_config> <verl_config>
#   VERL_EXTRA_ARGS="trainer.total_training_steps=10" sbatch --time=01:00:00 hpc/rl.slurm <llama_config> <verl_config>
#SBATCH --gpus-per-node=a100:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/hpc/env.sh" .venv-rl
export RAY_raylet_start_wait_time_s=300  # Ray node registration can exceed the 30 s default on a busy node.

llama_config="$1"
verl_config="$2"
pretrain_dir="${PRETRAIN_DIR:-$(awk '$1 == "output_dir:" {print $2}' "${llama_config}")}"
run_name="$(basename "${verl_config}" .yaml)"
rl_dir="${RL_DIR:-${pretrain_dir%/*}/rl/${run_name}}"

# Ray occasionally fails to start on a node, and a node can die mid-run. A relaunch resumes from the
# latest checkpoint, so the launch is attempted up to three times.
for attempt in 1 2 3; do
    LLAMA_CONFIG="${llama_config}" \
    VERL_CONFIG="${verl_config}" \
    VERL_EXTRA_ARGS="actor_rollout_ref.model.path=${pretrain_dir} trainer.default_local_dir=${rl_dir} trainer.experiment_name=${run_name} ${VERL_EXTRA_ARGS:-}" \
        bash scripts/meta_run.sh --skip-pretrain --skip-eval && exit 0
    echo "[rl.slurm] attempt ${attempt} failed" >&2
    ray stop --force || true
done
exit 1
