# RUN_ALL: every job, in order

Everything runs from the repo root on the cluster. There are two environments:

| Environment | Built by | Used for |
|---|---|---|
| `.venv` | `hpc/setup.sh` (already done) | Greedy pass@1 eval (`eval/evaluate.py`), via `hpc/gpu.slurm` |
| `.venv-rl` | `scripts/person_b/setup_env.sh` (new) | GRPO training, checkpoint merging, pass@k eval, via `scripts/person_b/rl_gpu.sbatch` |

**Where are we?** Run `python scripts/status.py` from the repo root at any time. It checks every job below
and prints what is done, running, ready to submit (with the exact command) and still waiting.
`--ready` lists only the commands that can be submitted now.

**Changed any code?** Before pushing, run `python scripts/rehearsal.py` on a laptop (~10 min, CPU): it runs parts
B → C → D end to end with tiny models through these same scripts and checks every hand-off between steps.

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
Success: It ends with `All checks passed.` (GPU checks are skipped on the login node).
If flash-attn fails, see the troubleshooting table in [GRPO_README.md](GRPO_README.md).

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
Success:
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

Sanity check: our op11-14 run should land near the released one on the edge band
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
Success: The log ends with `[build] ... blocks of 2048, padding ~3%`.

**B3. Check (1 GPU, ~30 min).** Self-tests, then 20 real steps of each model.
```bash
sbatch --job-name=pt-check --time=01:00:00 scripts/person_b/rl_gpu.sbatch scripts/pretrain/check.sh 1B
```
Success: `All checks passed.`, both styles reach step 20 without running out of memory (`mem` on each line is the peak
GPU memory), and the `ETA` on the step-20 lines is each full run's projected time. The last part times MDLM sampling
and prints worst-case run times for the MDLM eval, RL and decoding-order jobs against their time limits. If a run would exceed 24 h, it just resumes when resubmitted.
If it runs out of memory: add `--micro-batch 8` to the B4 commands (results are unchanged; it only splits the batch).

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

## Part C: post-training the matched models (after Part B)

Answers the proposal's research question (how architecture affects results *after post-training*) and its
"mid-train vs. RL" variable. All runs start from Part B's models and target op 11–14 (the edge of competence).

| Run | AR | MDLM | Settings |
|---|---|---|---|
| Mid-training | yes | yes | Paper's recipe: 80% op 11–14 + 20% replay of op 2–10, 25% of the pretraining budget (250M), lr 1e-4→3e-5, warmup 15% |
| GRPO, paper size | yes | — | 1,024 problems × 6 samples per step, ~195 steps (too slow for diffusion sampling) |
| GRPO, small | yes | yes (diffu-GRPO) | 64 problems × 6 samples per step, 200 steps, all shared settings equal: the fair AR-vs-MDLM RL comparison |

**C1. Mid-training data (login node, then a CPU job).**
```bash
source .venv-rl/bin/activate
python pretrain/prepare_data.py download --mix mid11-14 --budget 250M
deactivate
sbatch --job-name=mid-data scripts/pretrain/cpu.sbatch python pretrain/prepare_data.py build --mix mid11-14 --budget 250M
```

**C2. Mid-training, both models (1 GPU each, ~1/4 of a pretraining run).**
```bash
sbatch --job-name=mid-ar   scripts/person_b/rl_gpu.sbatch scripts/pretrain/run_midtrain.sh ar   1B 250M
sbatch --job-name=mid-mdlm scripts/person_b/rl_gpu.sbatch scripts/pretrain/run_midtrain.sh mdlm 1B 250M
```

**C3. GRPO on the matched AR, both sizes** (same pipeline as step 5, started from our model).
First a 2-step check that verl and vLLM load **our** checkpoint (the released one is already proven by step 3):
```bash
sbatch --job-name=rl-ptar-check --time=01:00:00 --export=ALL,MODEL_PATH=saves/pretrain/ar-100m-pt1B/final,RUN_NAME=check_ptar,SIZE=small \
  scripts/person_b/rl_gpu.sbatch scripts/person_b/run_rl.sh op11-14 trainer.total_training_steps=2 trainer.val_before_train=False trainer.test_freq=-1
# Success: ends with "[merge] done". Then: rm -rf saves/grpo/check_ptar
```
Then the two real runs:
```bash
sbatch --job-name=rl-ptar --export=ALL,MODEL_PATH=saves/pretrain/ar-100m-pt1B/final,RUN_NAME=ar-100m-pt1B_grpo-op11-14 \
  scripts/person_b/rl_gpu.sbatch scripts/person_b/run_rl.sh op11-14
sbatch --job-name=rl-ptar-small --export=ALL,MODEL_PATH=saves/pretrain/ar-100m-pt1B/final,RUN_NAME=ar-100m-pt1B_grpo-small-op11-14,SIZE=small \
  scripts/person_b/rl_gpu.sbatch scripts/person_b/run_rl.sh op11-14
```

**C4. diffu-GRPO on the matched MDLM (small size).** Check first: 2 tiny steps print the time per step.
```bash
sbatch --job-name=rl-mdlm-check --time=01:00:00 scripts/person_b/rl_gpu.sbatch scripts/pretrain/run_diffu_grpo.sh op11-14 1B \
  --steps 2 --out saves/grpo/check_mdlm
# Success: two "[diffu-grpo] step k/2 reward ..." lines. The full 200-step run takes about 200 × the seconds shown per step.
rm -rf saves/grpo/check_mdlm
sbatch --job-name=rl-mdlm scripts/person_b/rl_gpu.sbatch scripts/pretrain/run_diffu_grpo.sh op11-14 1B
```
Watch `reward` in the log: it should start near the MDLM model's edge accuracy and trend upward. Resubmit to resume.

**C5. Evaluate all post-trained models (both test sets).**
```bash
for TS in first100 random; do
  TEST_SET=$TS sbatch --job-name=eval-post-ar-$TS hpc/gpu.slurm eval/evaluate.py \
    ar-100m-pt1B_mid-op11-14=saves/pretrain/ar-100m-pt1B-mid11-14/final \
    ar-100m-pt1B_grpo-op11-14=saves/grpo/ar-100m-pt1B_grpo-op11-14/final \
    ar-100m-pt1B_grpo-small-op11-14=saves/grpo/ar-100m-pt1B_grpo-small-op11-14/final
  TEST_SET=$TS sbatch --job-name=eval-post-mdlm-$TS --time=12:00:00 scripts/person_b/rl_gpu.sbatch \
    python eval/evaluate_mdlm.py mdlm-100m-pt1B_mid-op11-14=saves/pretrain/mdlm-100m-pt1B-mid11-14/final \
    mdlm-100m-pt1B_grpo-small-op11-14=saves/grpo/mdlm-100m-pt1B_grpo-small-op11-14/final
done
```
These names are what `eval/make_results.py` uses to group and label the models, so keep them exactly.

## Part D: reasoning style (after B5 / C5; no GPU except D1)

Answers the proposal's question "How can you quantify reasoning styles?" (`eval/reasoning_style.py`):
process correctness (every reasoning step checked with the paper's dependency-graph scorer, not just the answer),
where and how each model first goes wrong, and, for MDLM, the order in which it writes its solution.

**D1. Decoding-order study for MDLM (1 GPU each).** Decodes in ONE block so the model chooses its own order
(the normal evals use 32-token blocks, which force left to right between blocks). 20 problems per op.
```bash
for M in mdlm-100m-pt1B_base=saves/pretrain/mdlm-100m-pt1B/final \
         mdlm-100m-pt1B_mid-op11-14=saves/pretrain/mdlm-100m-pt1B-mid11-14/final \
         mdlm-100m-pt1B_grpo-small-op11-14=saves/grpo/mdlm-100m-pt1B_grpo-small-op11-14/final; do
  sbatch --job-name=order-${M%%=*} --time=12:00:00 scripts/person_b/rl_gpu.sbatch python eval/evaluate_mdlm.py "$M" \
    --block-length 1536 --steps-per-block 1536 --limit-per-op 20 --batch-size 32 --out-dir results/decoding_order
done
```

**D2. Analyse (anyone; laptop is fine for committed files).**
```bash
python eval/reasoning_style.py
```
Writes `results/paper*/reasoning_table.md/.tex`, `decoding_order_table.md`, `reasoning_long.csv`,
`fig_process_by_op` and `fig_decoding_order`. On the cluster it also scores the pass@k sample files
(which stay there) and adds process pass@k.

## Part E (optional): extrapolation sweep for the matched models

Only if time allows (each job is roughly a GPU-day). Extends the proposal's extrapolation variable
(op 7–10, 9–12, 11–14, 17–20) from AR to both matched models, at the small RL size used in C3/C4, plus the
paper's other mid-training mix (op 9–12). Hidden from `scripts/status.py` unless `--optional` is given;
`python scripts/status.py --part E` lists it with exact commands.

**E1. op 9–12 mid-training data.**
```bash
source .venv-rl/bin/activate && python pretrain/prepare_data.py download --mix mid9-12 --budget 250M && deactivate
sbatch --job-name=mid912-data scripts/pretrain/cpu.sbatch python pretrain/prepare_data.py build --mix mid9-12 --budget 250M
```
**E2. Mid-training on op 9–12, both models.**
```bash
for S in ar mdlm; do sbatch --job-name=mid912-$S scripts/person_b/rl_gpu.sbatch scripts/pretrain/run_midtrain.sh $S 1B 250M mid9-12; done
```
**E3. Small-size RL on the other three ranges, both models.**
```bash
for R in op7-10 op9-12 op17-20; do
  sbatch --job-name=rl-ptar-small-$R --export=ALL,MODEL_PATH=saves/pretrain/ar-100m-pt1B/final,RUN_NAME=ar-100m-pt1B_grpo-small-$R,SIZE=small \
    scripts/person_b/rl_gpu.sbatch scripts/person_b/run_rl.sh $R
  sbatch --job-name=rl-mdlm-$R scripts/person_b/rl_gpu.sbatch scripts/pretrain/run_diffu_grpo.sh $R 1B
done
```
**E4. Evaluate** (both test sets): `python scripts/status.py --part E` prints the four eval commands with every model name.

## 7. Share results

Commit only the small files:
```bash
git add results/generations*/summary_*.json results/generations*/*.jsonl results/decoding_order*/*.jsonl \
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
python eval/reasoning_style.py     # process correctness, first errors, MDLM decoding order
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
| C1 | mid-data (CPU only) | 0 | 3 h | login-node download |
| C2 | mid-ar, mid-mdlm | 1 each | 24 h (resubmit to resume) | B4, C1 |
| C3 | rl-ptar-check, then rl-ptar (paper size), rl-ptar-small | 1 each | 1 h / 24 h (resubmit to resume) | B4, step 2 |
| C4 | rl-mdlm-check, then rl-mdlm | 1 | 1 h / 24 h (resubmit to resume) | B4, step 2 |
| C5 | eval-post-* (4 jobs) | 1 each | 3–12 h | C2–C4 |
| D1 | order-* (3 jobs) | 1 each | 12 h | B4, C2, C4 |
| E1–E4 | optional sweep (14 jobs) | 1 each | 3–24 h | B4, C4 check |
