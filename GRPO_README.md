# Person B: RL (GRPO) setup scripts

**To run everything, follow [RUN_ALL.md](RUN_ALL.md).** This file explains the pieces.

All scripts live in `scripts/person_b/` and use their own environment, `.venv-rl`, kept separate
from the eval environment `.venv` because the RL stack needs older, pinned versions.

| File | Where it runs | What it does |
|---|---|---|
| `setup_env.sh` | login node | Builds `.venv-rl`: torch 2.7.1, vLLM 0.10.1.1, verl, flash-attn, transformers 4.55.0 |
| `check_env.py` | anywhere | Prints OK/FAIL for versions, imports, GPU, data and checkpoint |
| `prepare_data.py` | login node | Downloads RL data (`data/composition/heldout`, `val`) and the base checkpoint (`ckpt/`) |
| `smoke_test.sh` | GPU job | 10 small GRPO steps on op 11-14, merge, short sampling check |
| `run_rl.sh <range>` | GPU job | Full GRPO run (paper hyperparameters, ~195 steps), then merge to `saves/grpo/ar-100m_grpo-<range>/final` |
| `rl_gpu.sbatch` | `sbatch` | One A100 job that runs any of the above in `.venv-rl` |
| `configs/op*.yaml` | | The paper's four RL configs with the fixes below |
| `lib.sh` | | Shared environment variables, GRPO launcher and checkpoint merge |

## What success looks like (smoke test)

- `check_env.py` ends with `All checks passed.`
- Training runs all 10 steps without crashing.
- The reward (`critic/score/mean` in the log) starts near the base model's edge accuracy (about 0.25) and trends upward.
- Response length stays stable.

## Fixes compared with the original files

- `requirements_rl.txt` installed `verl[vllm]`, whose extra pins `vllm<=0.9.1` and conflicts with `vllm==0.10.1.1`. verl is now installed without that extra.
- verl's training workers hard-code `flash_attention_2`, so `setup_env.sh` installs flash-attn.
- The paper's `op17-20_uniform.yaml` has a full-width colon (`：`) that makes the YAML fail to load. Fixed in `configs/op17-20.yaml`.
- The paper's configs point at a different base model and log to wandb; ours use the released base checkpoint and console logging on 1 GPU.

## Requirements learned the hard way

- `transformers==4.55.0`. Version 5.x loads the checkpoints without error but drops accuracy from 94% to 33%.
- Prompt format: `<question> {problem} {question} </question> <solution>` (the repo's `compose_prompt`).

## If something fails

| Error mentions | Likely fix |
|---|---|
| `flash_attn` during setup | Install a prebuilt wheel: `FLASH_ATTN_WHEEL=<url> bash scripts/person_b/setup_env.sh` (pick the `cu12torch2.7...cp312` wheel from the flash-attention GitHub releases) |
| CUDA / driver mismatch | Rerun `setup_env.sh` with `CUDA_TAG=cu126` |
| Out of memory | Add `actor_rollout_ref.rollout.gpu_memory_utilization=0.4` or `actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8` after the range in `run_rl.sh` |
| Ray fails to start / socket path too long | `RAY_TMPDIR` is set in `lib.sh`; make sure `$SLURM_TMPDIR` exists on the node |
| `Unable to find ... offline` | Something was not downloaded on the login node; rerun `prepare_data.py` |
| Job hit the time limit | Submit the same `sbatch` command again; training resumes from the last checkpoint (every 20 steps) |
