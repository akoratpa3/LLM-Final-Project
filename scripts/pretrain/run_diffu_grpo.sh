#!/usr/bin/env bash
# RL (diffu-GRPO) for a matched MDLM model, at the reduced size shared with the AR "SIZE=small" GRPO run.
#
#   bash scripts/pretrain/run_diffu_grpo.sh op11-14 1B   # -> saves/grpo/mdlm-100m-pt1B_grpo-small-op11-14/final
#
# As a job: sbatch --job-name=rl-mdlm scripts/person_b/rl_gpu.sbatch scripts/pretrain/run_diffu_grpo.sh op11-14 1B
# Needs data/composition/heldout (RUN_ALL.md step 2) and saves/pretrain/mdlm-100m-pt1B/final (step B4).
# Resubmit the same command to resume after a time-out. Extra arguments go to pretrain/diffu_grpo.py.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../person_b/lib.sh"

RANGE="${1:-op11-14}"
PT="${2:-1B}"
shift $(( $# >= 2 ? 2 : $# ))
INIT="saves/pretrain/mdlm-100m-pt${PT}/final"
[ -f "${INIT}/model.safetensors" ] || { echo "Missing ${INIT}; finish the MDLM pretraining run (RUN_ALL.md B4) first"; exit 1; }
echo "== diffu-GRPO ${RANGE} from ${INIT} (node $(hostname), job ${SLURM_JOB_ID:-none})"
python pretrain/diffu_grpo.py --init-from "${INIT}" --range "${RANGE}" \
  --out "saves/grpo/mdlm-100m-pt${PT}_grpo-small-${RANGE}" "$@"
