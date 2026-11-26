# RUN_ALL: every job, in order

Everything runs from the repo root on the cluster. There are two environments:

| Environment | Built by | Used for |
|---|---|---|
| `.venv` | `hpc/setup.sh` (already done) | Greedy pass@1 eval (`eval/evaluate.py`), via `hpc/gpu.slurm` |
| `.venv-rl` | `scripts/person_b/setup_env.sh` (new) | GRPO training, checkpoint merging, pass@k eval, via `scripts/person_b/rl_gpu.sbatch` |

Compute nodes are offline, so steps 1–2 run on the **login node** and download everything first.
The repo plus downloads and checkpoints need about **60 GB**, so keep it on project or scratch storage, not in home.

---

## 0. Get this branch

```bash
git fetch --all
git switch GRPO_AND_HPC_MERGED_POOJA
mkdir -p logs
```

## 1. Build the RL environment (login node, once, ~15 min)

```bash
bash scripts/person_b/setup_env.sh
```
✅ It ends with `All checks passed.` (GPU checks are skipped on the login node).
❌ If flash-attn fails, see the troubleshooting table in [GRPO_README.md](GRPO_README.md).

## 2. Download RL data and the base checkpoint (login node, once, ~1.5 GB)

```bash
source .venv-rl/bin/activate
python scripts/person_b/prepare_data.py
python scripts/person_b/check_env.py --no-gpu     # every line OK
deactivate
```

## 3. Smoke test (1 GPU, ~15–30 min)

```bash
sbatch --job-name=smoke --time=01:00:00 scripts/person_b/rl_gpu.sbatch scripts/person_b/smoke_test.sh
tail -f logs/smoke_<jobid>.out
```
✅ Success:
- `All checks passed.` (now including the GPU)
- 10 training steps finish; `critic/score/mean` starts near **0.25** and drifts up
- `[merge] done`, then a short pass@k table, then `Smoke test passed.`

Note the time per step printed in the log (`timing_s/step`). A full run is ~195 steps of
roughly 8× that size, which tells you whether 24 h is enough per run.

**Don't start step 4 until the smoke test passes.** If it fails, send the `.out` and `.err` logs to the team.

## 4. Pass@k for the paper's released checkpoints (1 GPU, can run alongside step 5)

This adds pass@k (64 samples per problem) for the 5 checkpoints already scored with greedy decoding.

```bash
sbatch --job-name=passk-released --time=12:00:00 scripts/person_b/rl_gpu.sbatch \
  python eval/passk.py ar-100m_base ar-100m_rl-op7-10 ar-100m_rl-op9-12 ar-100m_rl-op11-14 ar-100m_rl-op17-20
```
Output: `results/passk/<name>_summary.json` and `results/passk/summary_passk.json`.

## 5. Our own GRPO runs, all four ranges (1 GPU each, can all be queued at once)

```bash
for r in op7-10 op9-12 op11-14 op17-20; do
  sbatch --job-name=rl-$r scripts/person_b/rl_gpu.sbatch scripts/person_b/run_rl.sh $r
done
squeue -u $USER
```
- Each job trains, then merges the model to `saves/grpo/ar-100m_grpo-<range>/final`.
- **If a job hits its 24 h limit**, submit the same `sbatch` line again. It resumes from the last checkpoint (saved every 20 steps).
- A finished job ends with `[merge] done` and `== Finished.`

## 6. Evaluate our GRPO models (after step 5 finishes)

Greedy pass@1, the same way as the released checkpoints (eval environment):
```bash
sbatch --job-name=eval-grpo hpc/gpu.slurm eval/evaluate.py \
  ar-100m_grpo-op7-10=saves/grpo/ar-100m_grpo-op7-10/final \
  ar-100m_grpo-op9-12=saves/grpo/ar-100m_grpo-op9-12/final \
  ar-100m_grpo-op11-14=saves/grpo/ar-100m_grpo-op11-14/final \
  ar-100m_grpo-op17-20=saves/grpo/ar-100m_grpo-op17-20/final
```

pass@k (RL environment). With no names, it picks up every finished `saves/grpo/*/final`:
```bash
sbatch --job-name=passk-grpo --time=12:00:00 scripts/person_b/rl_gpu.sbatch \
  python eval/passk.py ar-100m_grpo-op7-10=saves/grpo/ar-100m_grpo-op7-10/final \
  ar-100m_grpo-op9-12=saves/grpo/ar-100m_grpo-op9-12/final \
  ar-100m_grpo-op11-14=saves/grpo/ar-100m_grpo-op11-14/final \
  ar-100m_grpo-op17-20=saves/grpo/ar-100m_grpo-op17-20/final \
  --out-dir results/passk_grpo
```

✅ Sanity check: our op11-14 run should land near the released one on the edge band
(released: **75.5%** greedy on op 11–14, up from 25% for the base model).

## 6b. Same evals on the second test set (random sample)

`test_set_final.jsonl` (the original) is the **first** 100 problems per op. That slice is unrepresentative:
at op 15 and 17, 97–99% of answers are 1–4, and at most other hard ops almost none are, so the
"hard" band partly measures answer type. `test_set_random.jsonl` is a seeded **random** 100 per op
(built by `eval/build_random_test_set.py`, already committed). The original set is unchanged; we report both.

Prefixing a command with `TEST_SET=random` scores the random set and writes to `*_random/` folders
(`results/generations_random/`, `results/passk_random/`), so results never mix. Slurm passes the variable through.

```bash
# greedy, released checkpoints (re-uses step 4's downloads)
TEST_SET=random sbatch --job-name=eval-released-random hpc/gpu.slurm eval/evaluate.py

# greedy, our GRPO models (same arguments as step 6)
TEST_SET=random sbatch --job-name=eval-grpo-random hpc/gpu.slurm eval/evaluate.py \
  ar-100m_grpo-op7-10=saves/grpo/ar-100m_grpo-op7-10/final \
  ar-100m_grpo-op9-12=saves/grpo/ar-100m_grpo-op9-12/final \
  ar-100m_grpo-op11-14=saves/grpo/ar-100m_grpo-op11-14/final \
  ar-100m_grpo-op17-20=saves/grpo/ar-100m_grpo-op17-20/final

# pass@k, released checkpoints and our GRPO models
TEST_SET=random sbatch --job-name=passk-released-random --time=12:00:00 scripts/person_b/rl_gpu.sbatch \
  python eval/passk.py ar-100m_base ar-100m_rl-op7-10 ar-100m_rl-op9-12 ar-100m_rl-op11-14 ar-100m_rl-op17-20
TEST_SET=random sbatch --job-name=passk-grpo-random --time=12:00:00 scripts/person_b/rl_gpu.sbatch \
  python eval/passk.py ar-100m_grpo-op7-10=saves/grpo/ar-100m_grpo-op7-10/final \
  ar-100m_grpo-op9-12=saves/grpo/ar-100m_grpo-op9-12/final \
  ar-100m_grpo-op11-14=saves/grpo/ar-100m_grpo-op11-14/final \
  ar-100m_grpo-op17-20=saves/grpo/ar-100m_grpo-op17-20/final \
  --out-dir results/passk_grpo_random
```
The first greedy job only needs the eval environment and the released checkpoints, so it can run **right away**, before the smoke test.
GRPO training itself does not use either test set (it trains on `heldout/` and validates on `val/`), so nothing in step 5 changes.

## Part B: matched pretraining, AR vs. masked diffusion (MDLM)

Two 100M models trained from scratch by **one** script (`pretrain/train.py`) on the **same** data blocks in the
**same** order, with the paper's pretraining hyperparameters. They differ only in attention (causal vs.
bidirectional) and loss (next-token vs. masked-token denoising). Default budget: **1B tokens** each (the
released AR model saw 10B). Uses the RL environment (`.venv-rl`), so steps 1–2 must be done first.
Details: `pretrain/` (each file explains itself at the top).

**B1. Download the pretraining data (login node, ~3 GB, ~10 min).** Only the needed part of each file is fetched.
```bash
source .venv-rl/bin/activate
python pretrain/prepare_data.py download --budget 1B
deactivate
```

**B2. Tokenize and pack (CPU job, no GPU, ~15–30 min).**
```bash
sbatch --job-name=pt-data scripts/pretrain/cpu.sbatch python pretrain/prepare_data.py build --budget 1B
```
✅ The log ends with `[build] ... blocks of 2048, padding ~3%`.

**B3. Check (1 GPU, ~30 min).** Self-tests, then 20 real steps of each model.
```bash
sbatch --job-name=pt-check --time=01:00:00 scripts/person_b/rl_gpu.sbatch scripts/pretrain/check.sh 1B
```
✅ `All checks passed.`, both styles reach step 20 without running out of memory, and the `ETA` on the
step-20 lines is each full run's projected time. If a run would exceed 24 h, it just resumes when resubmitted.
❌ Out of memory: add `--micro-batch 8` to the B4 commands (results are unchanged; it only splits the batch).

**B4. Full runs (1 GPU each, can be queued together).**
```bash
sbatch --job-name=pt-ar   scripts/person_b/rl_gpu.sbatch scripts/pretrain/run_pretrain.sh ar   1B
sbatch --job-name=pt-mdlm scripts/person_b/rl_gpu.sbatch scripts/pretrain/run_pretrain.sh mdlm 1B
```
Each ends with `[train] done: saves/pretrain/<style>-100m-pt1B/final`. Hit the time limit? Submit the same line again.

**B5. Evaluate (both test sets).** AR is a normal Qwen2 checkpoint, so it uses the usual scripts; MDLM uses
`eval/evaluate_mdlm.py`, which writes the same files.
```bash
for TS in first100 random; do
  TEST_SET=$TS sbatch --job-name=eval-pt-ar-$TS hpc/gpu.slurm eval/evaluate.py \
    ar-100m-pt1B_base=saves/pretrain/ar-100m-pt1B/final
  TEST_SET=$TS sbatch --job-name=eval-pt-mdlm-$TS --time=06:00:00 scripts/person_b/rl_gpu.sbatch \
    python eval/evaluate_mdlm.py mdlm-100m-pt1B_base=saves/pretrain/mdlm-100m-pt1B/final
done
```
Optional, once greedy works: pass@k. MDLM sampling is slower than vLLM, so use 16 samples for both:
```bash
sbatch --job-name=passk-pt-ar --time=12:00:00 scripts/person_b/rl_gpu.sbatch \
  python eval/passk.py ar-100m-pt1B_base=saves/pretrain/ar-100m-pt1B/final --n 16
sbatch --job-name=passk-pt-mdlm --time=24:00:00 scripts/person_b/rl_gpu.sbatch \
  python eval/evaluate_mdlm.py mdlm-100m-pt1B_base=saves/pretrain/mdlm-100m-pt1B/final --n 16 --temperature 0.7
```

## 7. Share results

Commit only the small files:
```bash
git add results/generations*/summary_*.json results/generations*/*.jsonl \
        results/passk*/*_summary.json results/passk*/summary_passk.json
git commit -m "New results"
git push
```
Leave checkpoints (`saves/`, `ckpt/`), data (`data/`) and per-sample pass@k files (`results/passk*/*.jsonl`) on the cluster.
`.gitignore` already excludes them.

## 8. Rebuild the paper tables and figures (anyone, on a laptop)

After pulling new results:
```bash
python eval/make_results.py        # needs only Python + matplotlib; no GPU
```
This rewrites `results/paper/` (original test set) and `results/paper_random/` (random test set): `main_table.md/.tex`, `passk_table.md/.tex`, `results_long.csv`,
`fig_accuracy_by_op.pdf/png` and `fig_passk.pdf/png`. New models are picked up automatically.

---

## Job summary

| Step | Job | GPUs | Time limit | Depends on |
|---|---|---|---|---|
| 3 | smoke | 1 | 1 h | 1, 2 |
| 4 | passk-released | 1 | 12 h | 3 |
| 5 | rl-op7-10, rl-op9-12, rl-op11-14, rl-op17-20 | 1 each | 24 h (resubmit to resume) | 3 |
| 6 | eval-grpo, passk-grpo | 1 each | 3 h / 12 h | 5 |
| 6b | eval-released-random | 1 | 3 h | nothing (can run now) |
| 6b | passk-released-random | 1 | 12 h | 3 |
| 6b | eval-grpo-random, passk-grpo-random | 1 each | 3 h / 12 h | 5 |
| B2 | pt-data (CPU only) | 0 | 3 h | B1 (login node) |
| B3 | pt-check | 1 | 1 h | B2 |
| B4 | pt-ar, pt-mdlm | 1 each | 24 h (resubmit to resume) | B3 |
| B5 | eval-pt-* (4 jobs), passk-pt-* (optional) | 1 each | 3–24 h | B4 |
