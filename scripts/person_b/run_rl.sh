#!/usr/bin/env bash
# Full GRPO run on one op range (same hyperparameters as the paper, ~195 steps), then merge the
# final checkpoint into a Hugging Face model at saves/grpo/ar-100m_grpo-<range>/final.
#
#   bash scripts/person_b/run_rl.sh op11-14            # ranges: op7-10 op9-12 op11-14 op17-20
#   bash scripts/person_b/run_rl.sh op11-14 --dry-run  # print the command only
#
# Submit it as a job (see RUN_ALL.md):
#   sbatch --job-name=rl-op11-14 scripts/person_b/rl_gpu.sbatch scripts/person_b/run_rl.sh op11-14
#
# If the job hits its time limit, submit the same command again: verl resumes from the last
# checkpoint (saved every 20 steps) automatically.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

RANGE="${1:?usage: run_rl.sh <op7-10|op9-12|op11-14|op17-20> [--dry-run] [hydra overrides]}"; shift
[ -f "scripts/person_b/configs/${RANGE}.yaml" ] || { echo "Unknown range ${RANGE}"; exit 1; }
RUN_DIR="saves/grpo/ar-100m_grpo-${RANGE}"

if [ "${1:-}" = "--dry-run" ]; then
  shift
  echo python -m verl.trainer.main_ppo --config-path "${REPO_ROOT}/scripts/person_b/configs" \
    --config-name "${RANGE}" "ray_kwargs.ray_init.num_cpus=${NUM_CPUS}" "$@"
  exit 0
fi

python scripts/person_b/check_env.py
echo "== GRPO ${RANGE} -> ${RUN_DIR}  (node $(hostname), job ${SLURM_JOB_ID:-none})"
run_grpo "${RANGE}" "trainer.default_local_dir=${RUN_DIR}" "$@"
merge_latest "${RUN_DIR}"
echo "== Finished. Evaluate with:  see step 6 in RUN_ALL.md"
