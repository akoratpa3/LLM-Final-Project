#!/usr/bin/env bash
# Pretraining check (1 GPU, ~20-30 min): self-tests, then 20 real optimizer steps of each style on the
# full data. Confirms nothing runs out of memory and prints the projected time for a full run (ETA).
#
#   sbatch --job-name=pt-check --time=01:00:00 scripts/person_b/rl_gpu.sbatch scripts/pretrain/check.sh 1B
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../person_b/lib.sh"
BUDGET="${1:-1B}"
python pretrain/selftest.py
for STYLE in ar mdlm; do
  OUT="saves/pretrain/check_${STYLE}"
  rm -rf "${OUT}"
  echo "== ${STYLE}: 20 steps"
  python pretrain/train.py --style "${STYLE}" --data "data/pretrain/composition_${BUDGET}" --out "${OUT}" \
    --stop-after 20 --save-every 1000000 "${@:2}"
  rm -rf "${OUT}"
done
echo "== MDLM sampling speed (worst-case run times for the MDLM eval / RL jobs)"
python pretrain/bench_sampling.py ${BENCH_ARGS:-}   # BENCH_ARGS only used by scripts/rehearsal.py
echo "== Pretraining check passed. The ETA on the step-20 lines is the projected time for each full run."
