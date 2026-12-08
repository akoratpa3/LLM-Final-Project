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
#
# Optional environment variables (defaults reproduce the paper's run on the released base model):
#   MODEL_PATH=saves/pretrain/ar-100m-pt1B/final   start from another AR checkpoint (e.g. our matched AR)
#   RUN_NAME=ar-100m-pt1B_grpo-op11-14             output folder name under saves/grpo/
#   SIZE=small                                     64 prompts x 6 samples per step, 200 steps, one update per
#                                                  step: the size MDLM RL can afford (pretrain/diffu_grpo.py
#                                                  uses the same), for a fair AR-vs-MDLM RL comparison.
#                                                  SIZE=paper (default): 1024 x 6 per step, one pass (~195 steps).
#   sbatch --job-name=rl-ptar-small --export=ALL,MODEL_PATH=saves/pretrain/ar-100m-pt1B/final,\
#     RUN_NAME=ar-100m-pt1B_grpo-small-op11-14,SIZE=small scripts/person_b/rl_gpu.sbatch scripts/person_b/run_rl.sh op11-14
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

RANGE="${1:?usage: run_rl.sh <op7-10|op9-12|op11-14|op17-20> [--dry-run] [hydra overrides]}"; shift
[ -f "scripts/person_b/configs/${RANGE}.yaml" ] || { echo "Unknown range ${RANGE}"; exit 1; }
RUN_DIR="saves/grpo/${RUN_NAME:-ar-100m_grpo-${RANGE}}"
# A resubmitted job whose run already finished and merged has nothing left to do.
[ -e "${RUN_DIR}/final" ] && { echo "== ${RUN_DIR}/final exists; nothing to do."; exit 0; }
EXTRA=()
if [ -n "${MODEL_PATH:-}" ]; then
  [ -f "${MODEL_PATH}/config.json" ] || { echo "MODEL_PATH ${MODEL_PATH} has no config.json"; exit 1; }
  EXTRA+=("actor_rollout_ref.model.path=${MODEL_PATH}")
fi
case "${SIZE:-paper}" in
  paper) ;;
  small) EXTRA+=(data.train_batch_size=64 actor_rollout_ref.actor.ppo_mini_batch_size=64
                 trainer.total_training_steps=200) ;;
  *) echo "SIZE must be paper or small"; exit 1 ;;
esac

if [ "${1:-}" = "--dry-run" ]; then
  shift
  echo python -m verl.trainer.main_ppo --config-path "${REPO_ROOT}/scripts/person_b/configs" \
    --config-name "${RANGE}" "ray_kwargs.ray_init.num_cpus=${NUM_CPUS}" "trainer.default_local_dir=${RUN_DIR}" \
    ${EXTRA[@]+"${EXTRA[@]}"} "$@"
  exit 0
fi

python scripts/person_b/check_env.py
echo "== GRPO ${RANGE} size=${SIZE:-paper} model=${MODEL_PATH:-released base} -> ${RUN_DIR}  (node $(hostname), job ${SLURM_JOB_ID:-none})"
run_grpo "${RANGE}" "trainer.default_local_dir=${RUN_DIR}" ${EXTRA[@]+"${EXTRA[@]}"} "$@"
merge_latest "${RUN_DIR}"
echo "== Finished. Evaluate with:  see step 6 in RUN_ALL.md"
