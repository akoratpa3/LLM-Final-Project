#!/usr/bin/env bash
# Mid-train a pretrained model on the op 11-14 mix (the paper's cpt0.2-uniform_0.8-11-14 recipe).
# Same script and settings for AR and MDLM; starts from saves/pretrain/<style>-100m-pt<PT>/final.
#
#   bash scripts/pretrain/run_midtrain.sh ar   1B 250M   # -> saves/pretrain/ar-100m-pt1B-mid11-14/final
#   bash scripts/pretrain/run_midtrain.sh mdlm 1B 250M   # -> saves/pretrain/mdlm-100m-pt1B-mid11-14/final
#   bash scripts/pretrain/run_midtrain.sh ar 1B 250M mid9-12   # optional sweep -> ...-mid9-12/final
#
# As a job: sbatch --job-name=mid-ar scripts/person_b/rl_gpu.sbatch scripts/pretrain/run_midtrain.sh ar 1B 250M
# Paper settings: lr 1e-4 -> 3e-5 cosine (as pretraining), warmup 15%, 256k tokens per step (128 blocks),
# 2.5B mid-training tokens after 10B pretraining, i.e. 25%: hence 250M after our 1B.
# Resubmit the same command to resume after a time-out. Extra arguments go to pretrain/train.py.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../person_b/lib.sh"

STYLE="${1:?usage: run_midtrain.sh <ar|mdlm> [pretrain budget, default 1B] [mid budget, default 250M] [mix, default mid11-14]}"
PT="${2:-1B}"
MID="${3:-250M}"
MIX="${4:-mid11-14}"
shift $(( $# >= 4 ? 4 : $# ))
INIT="saves/pretrain/${STYLE}-100m-pt${PT}/final"
DATA="data/pretrain/composition_${MIX}_${MID}"
[ -f "${INIT}/model.safetensors" ] || { echo "Missing ${INIT}; finish the pretraining run (RUN_ALL.md B4) first"; exit 1; }
[ -f "${DATA}/blocks.u16.npy" ] || { echo "Missing ${DATA}; build it first (RUN_ALL.md step C1, or E1 for mid9-12)"; exit 1; }

echo "== mid-train ${STYLE} from ${INIT} on ${DATA} (node $(hostname), job ${SLURM_JOB_ID:-none})"
python pretrain/train.py --style "${STYLE}" --init-from "${INIT}" --data "${DATA}" \
  --out "saves/pretrain/${STYLE}-100m-pt${PT}-${MIX}" --warmup-ratio 0.15 --batch-blocks 128 "$@"
