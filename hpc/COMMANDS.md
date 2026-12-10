# HPC Commands

All commands are run from the repository root. Compute nodes have no internet access, so environment installation and downloads take place on the login node. Large artifacts (environments, the uv cache, and `data/composition`) belong on a scratch filesystem, because the home quota is small; `data/composition` may be a symbolic link to scratch, and `VENV` and `UV_CACHE_DIR` select the other locations.

## Evaluation of released checkpoints

```
bash hpc/setup.sh
sbatch hpc/gpu.slurm eval/evaluate.py
sbatch --job-name=rl9-12 hpc/gpu.slurm eval/evaluate.py ar-100m_rl-op9-12
```

The first command installs the evaluation environment and downloads the released checkpoints. The evaluation of all five checkpoints ran as job 9188309 (one A100 GPU, 27 minutes 53 seconds). Locally trained models are evaluated with `name=path` arguments, for example `eval/evaluate.py my_run=saves/.../pt`.

## End-to-end training

The pretraining and RL stack uses a separate environment because it requires older package versions (torch 2.7.1, vLLM 0.10.1.1, transformers 4.55.0).

```
# Login node: environment and data
UV_CACHE_DIR=<scratch>/uv_cache VENV=<scratch>/venv-rl bash hpc/setup_rl.sh
python hpc/download_data.py rl test        # about 2 GB
python hpc/download_data.py pretrain       # about 115 GB, operation counts 2 to 10

# Pretraining (four A100 GPUs)
PT=scripts/composition/op-difficulty-10B/pt-diff2_10-tok10B-lr1e-4-bs512k-schedcos-minlr3e-5/id2-10_0.2easy_0.3medium_0.5hard.yaml
sbatch hpc/pretrain.slurm $PT

# GRPO smoke test from the released base checkpoint, then the full runs
RL=scripts/composition/op-difficulty-10B/rl-200steps
PRETRAIN_DIR=ckpt/id2-10_0.2easy_0.3medium_0.5hard/base RL_DIR=saves/smoke/grpo VERL_EXTRA_ARGS="trainer.total_training_steps=10" sbatch --time=01:00:00 hpc/rl.slurm $PT $RL/op11-14_uniform.yaml
sbatch hpc/rl.slurm $PT $RL/op11-14_uniform.yaml
```

Every Slurm script sources `hpc/env.sh` and reads `VENV` to locate the environment (default `.venv-rl` for training and `.venv` for `hpc/gpu.slurm`); the smoke test writes to `RL_DIR` so that it leaves the released checkpoints untouched. `hpc/rl.slurm` takes the pretrained model from the `output_dir` of the LLaMA-Factory configuration and writes RL checkpoints to an `rl/` directory beside it. Because the configs request six GPUs, `scripts/meta_run.sh` lowers `trainer.n_gpus_per_node` to the number of visible GPUs.

Later stages can be queued behind the pretraining job with a dependency, and evaluation of the resulting models follows the same pattern.

```
sbatch --dependency=afterok:<pretrain_jobid> hpc/rl.slurm $PT $RL/op7-10_uniform.yaml
sbatch --dependency=afterok:<rl_jobid>[:<rl_jobid> ...] hpc/gpu.slurm eval/evaluate.py my_run=saves/composition-10B/op_level/<setting>/rl/op7-10_uniform
```

A smoke test of 10 GRPO steps from the released base checkpoint takes about 31 minutes on four A100 GPUs (roughly 42 seconds per step), and a 167-step pretraining trial takes about 6 minutes of training.

## Masked-diffusion pretraining

The diffusion model uses the LLaDA architecture with the shape, tokenizer, and vocabulary of the AR model, and the first unused reserved token serves as the mask token. The model directory is built once on the login node. The training job then reads the AR pretraining config, so the data mixture, sample order, and optimizer schedule match the AR run, and it runs in the training environment.

```
python diffusion/make_config.py model_configs/qwen2_100M model_configs/llada_100M
sbatch --time=48:00:00 hpc/pretrain_diffusion.slurm $PT per_device_train_batch_size=32 gradient_accumulation_steps=2  # 40 GB GPUs; same global batch
sbatch --gpus-per-node=a100:1 --time=01:00:00 hpc/pretrain_diffusion.slurm $PT task_token_count=50M max_steps=30 output_dir=saves/smoke/diffusion_pt
```

The second command is the full run, and the third is a short trial. Checkpoints are written to `saves/composition-10B/op_level/<setting>/diffusion_pt`, and the packed dataset is cached in `saves/tokenized/<setting>_<tokens>` for reuse by later runs.

## Mamba-2 pretraining

The Mamba-2 model takes the width, tokenizer, and vocabulary of the AR model, and its layer count (27) is chosen to match the AR parameter count (103.4M against 103.2M), and its input and output embeddings are tied as in the AR model. The transformers implementation declares no tied weights, so safetensors refuses to save the tied model; training therefore passes `save_safetensors=false`. It trains through the AR pipeline with only the model directory replaced, and evaluation runs in the training environment, which holds the Mamba-2 kernels.

```
python mamba/make_config.py model_configs/qwen2_100M model_configs/mamba2_100M
LLAMA_EXTRA_ARGS="model_name_or_path=model_configs/mamba2_100M flash_attn=disabled save_safetensors=false output_dir=saves/composition-10B/op_level/<setting>/mamba2_tied_pt" sbatch --time=24:00:00 hpc/pretrain.slurm $PT
VENV=<scratch>/venv-rl sbatch hpc/gpu.slurm eval/evaluate.py mamba2_pt=saves/composition-10B/op_level/<setting>/mamba2_tied_pt
```

Training proceeds at about 1.8 s per step on four A100 GPUs (about 9.7 hours for 10B tokens). Writing the packed dataset cache for the diffusion run proceeds at about 15 examples per second, so the first diffusion run spends roughly 22 hours before training; later runs reuse the cache.

## GRPO across architectures

`rl/grpo.py` post-trains the AR, Mamba-2, and LLaDA models with one recipe (prompts from operations 11 to 14, the same reward and hyperparameters), so that architecture is the only difference between runs; the diffusion model uses diffu-GRPO log-probabilities. It runs on one GPU in the training environment, resumes from `<output_dir>/latest` when resubmitted, and saves a model that `eval/evaluate.py` reads.

```
S=saves/composition-10B/op_level/<setting>
VENV=<scratch>/venv-rl sbatch --time=08:00:00 hpc/gpu.slurm rl/grpo.py $S/pt $S/grpo_op11-14/ar steps=100 rollout_batch_size=256
VENV=<scratch>/venv-rl sbatch --time=03:00:00 hpc/gpu.slurm rl/grpo.py $S/mamba2_tied_pt $S/grpo_op11-14/mamba2 steps=100
VENV=<scratch>/venv-rl sbatch --time=12:00:00 hpc/gpu.slurm rl/grpo.py $S/diffusion_pt $S/grpo_op11-14/llada steps=100 diffusion_tokens_per_step=4 microbatch_size=4
```

One RL step (32 prompts, 8 samples each) takes about 53 s for the AR model with all rollouts in one batch, about 50 s for Mamba-2, and about 350 s for LLaDA, whose sampler runs one forward pass per decoding step.

## Short jobs

Jobs of three hours or less start much sooner than longer ones, so long runs are split into chained three-hour jobs. Pretraining resumes from the latest checkpoint when `overwrite_output_dir=false`, saves often enough that a time limit costs little work, and loads the packed dataset cache instead of tokenizing again; `rl/grpo.py` resumes from `<output_dir>/latest` in the same way.

```
ARGS="overwrite_output_dir=false save_steps=500 save_total_limit=3 tokenized_path=saves/tokenized/<setting>_10B <model and output_dir overrides>"
dep="afterok:<previous_jobid>"
for c in 1 2 3 4 5; do
  id=$(LLAMA_EXTRA_ARGS="$ARGS" sbatch --parsable --dependency=$dep --time=03:00:00 hpc/pretrain.slurm $PT)
  dep="afterany:$id"
done
```

Each chunk starts after the previous one ends, whether it finished or reached its time limit; a chunk that starts after training has completed exits at once.

## Monitoring and accounting

```
squeue -u $USER
sacct -j <jobid> -o State,Elapsed,MaxRSS -X -n
scancel <jobid>
```

## Outputs

Logs are written to `logs/<script>_<jobid>.out` and `.err`. Evaluation generations and summaries are written to `results/generations/`, pretraining checkpoints to `saves/composition-10B/op_level/<setting>/pt`, and RL checkpoints to `saves/composition-10B/op_level/<setting>/rl/<run>`.

## Mid-training at 10B tokens

Mid-training continues each pretrained model on 2.5B tokens with the paper's mixture (80% operation counts 11 to 14 and 20% replay of 2 to 10). The data are tokenized once by a CPU job, and all three architectures train on that cache with the authors' mid-training config.

```
python hpc/download_data.py mid     # login node, about 10 GB
MID=scripts/composition/op-difficulty-10B/pt-diff2_10-tok10B-lr1e-4-bs512k-schedcos-minlr3e-5/id2-10_0.2easy_0.3medium_0.5hard_cpt11-14.yaml
COMMON="tokenized_path=saves/tokenized/mid11-14_2.5B resume_from_checkpoint=null dataset_dir=data"
sbatch --cpus-per-task=16 --mem=64G --time=10:00:00 hpc/cpu.slurm bash -c "HF_DATASETS_CACHE=\$SLURM_TMPDIR/hf python hpc/tokenize_data.py $MID model_name_or_path=<pt> output_dir=temp/tokenize $COMMON preprocessing_num_workers=16 bf16=false flash_attn=disabled gradient_checkpointing=false report_to=none"
LLAMA_EXTRA_ARGS="model_name_or_path=<pt> output_dir=<mid> $COMMON" sbatch --time=08:00:00 hpc/pretrain.slurm $MID
DIFFUSION_MODEL=<diffusion_pt> sbatch --time=20:00:00 hpc/pretrain_diffusion.slurm $MID output_dir=<mid_llada> $COMMON save_safetensors=false
```

LLaDA passes `save_safetensors=false` because its tied embeddings cannot be written as safetensors. Mamba-2 adds `flash_attn=disabled save_safetensors=false` to `LLAMA_EXTRA_ARGS`. GRPO and evaluation then take the mid-trained directory in place of the pretrained one. The runs on operations 15 to 18 pass `max_new_tokens=768` to `rl/grpo.py`.

## Figures

```
python viz/plot_figures.py <grpo_runs_dir> <results_dir> [<results_dir> ...]
```

