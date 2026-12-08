#!/usr/bin/env bash
# Pretrain one model from scratch on the shared data (AR or MDLM; identical except --style).
#
#   bash scripts/pretrain/run_pretrain.sh ar   1B      # -> saves/pretrain/ar-100m-pt1B/final
#   bash scripts/pretrain/run_pretrain.sh mdlm 1B      # -> saves/pretrain/mdlm-100m-pt1B/final
#
# As a job (see RUN_ALL.md, part B):
#   sbatch --job-name=pt-ar scripts/person_b/rl_gpu.sbatch scripts/pretrain/run_pretrain.sh ar 1B
# If the job hits its time limit, submit the same command again: it resumes from the last checkpoint.
# Extra arguments go to pretrain/train.py (e.g. --micro-batch 8 if out of memory).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../person_b/lib.sh"   # repo root, .venv-rl, offline settings

STYLE="${1:?usage: run_pretrain.sh <ar|mdlm> [budget, default 1B] [train.py args]}"
BUDGET="${2:-1B}"
shift $(( $# >= 2 ? 2 : 1 ))
DATA="data/pretrain/composition_${BUDGET}"
[ -f "${DATA}/blocks.u16.npy" ] || { echo "Missing ${DATA}; run RUN_ALL.md part B steps B1-B2 first"; exit 1; }

echo "== pretrain ${STYLE} on ${DATA} (node $(hostname), job ${SLURM_JOB_ID:-none})"
python pretrain/train.py --style "${STYLE}" --data "${DATA}" --out "saves/pretrain/${STYLE}-100m-pt${BUDGET}" "$@"
