#!/usr/bin/env bash
# Smoke test: 10 small GRPO steps on op 11-14, merge the checkpoint, then sample 5 problems per op
# with the merged model. Takes roughly 15-30 minutes on one A100. Tests every piece of the pipeline.
#
#   sbatch --job-name=smoke --time=01:00:00 scripts/person_b/rl_gpu.sbatch scripts/person_b/smoke_test.sh
#
# Success looks like:
#   - "All checks passed." from check_env.py
#   - 10 training steps; critic/score/mean starts near 0.25 (the base model's op 11-14 accuracy)
#   - "[merge] done", then a pass@k table printed at the end
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

RUN_DIR="saves/grpo/smoke_test"
rm -rf "${RUN_DIR}"

python scripts/person_b/check_env.py

echo "== 10 GRPO steps (batch 128 prompts x 6 samples instead of 1024 x 6, to keep it quick)"
run_grpo op11-14 \
  "trainer.default_local_dir=${RUN_DIR}" \
  trainer.experiment_name=smoke_test \
  trainer.total_training_steps=10 \
  trainer.save_freq=10 \
  trainer.test_freq=-1 \
  trainer.val_before_train=False \
  trainer.resume_mode=disable \
  data.train_batch_size=128 \
  actor_rollout_ref.actor.ppo_mini_batch_size=64

merge_latest "${RUN_DIR}"

echo "== Sampling check on the merged model"
python eval/passk.py "smoke_test=${RUN_DIR}/final" --n 4 --limit-per-op 5 --out-dir results/smoke_test
echo "== Smoke test passed. Send logs/smoke_<jobid>.out to the team."
