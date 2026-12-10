# Generation Architecture and Post-Training in Reasoning Language Models

CS 7652 Final Project by Logan Luna, Pooja Saji, and Aditi Koratpallikar.

## Project

[Zhang, Neubig, and Yue](https://arxiv.org/abs/2512.07783) studied how pretraining, mid-training, and reinforcement learning (RL) affect the reasoning of autoregressive (AR) transformers on synthetic arithmetic word problems. This project extends that study to the Mamba-2 state-space model and to masked diffusion (LLaDA and MDLM), and asks how the generation architecture affects accuracy in-distribution (ID, 2 to 10 operations), at the edge of competence (11 to 14), and on hard problems (15 to 20), before and after mid-training and RL.

All models have about 100M parameters. AR, Mamba-2, and LLaDA are pretrained on the same 10B tokens, and a second AR model and MDLM are pretrained on the same 1B tokens. Post-training consists of mid-training on 11 to 14 operations, GRPO (diffu-GRPO for the diffusion models), or both.

The original code and its documentation are described in [README.md](README.md). Checkpoints and generations are on [Hugging Face](https://huggingface.co/LLM-Final-Project/final-results).

## Repository structure

| Path | Contents |
|---|---|
| `pretrain/` | Pretraining, mid-training, and diffu-GRPO for the 1B-token AR and MDLM models |
| `diffusion/`, `mamba/` | Configurations and pretraining code for the 10B-token LLaDA and Mamba-2 models |
| `rl/` | GRPO loop shared by the three 10B-token architectures |
| `eval/` | Decoding, answer scoring, `pass@k`, and generation traces |
| `scripts/` | Data preparation and process-verified (strict) scoring |
| `hpc/` | Setup and Slurm job scripts |
| `model_configs/`, `data/` | Tokenizers, model definitions, and dataset settings |
| `results/` | Evaluation outputs and tables |
| `viz/` | Figure scripts, figures, and the [generation viewer](viz/generation_viewer.html) |
| `utils/`, `verl/`, `LLaMA-Factory/` | Training and parsing code from the original repository |

## Results

Greedy accuracy (%) on 100 test problems per operation count. Answer-only accuracy compares final answers, whereas strict accuracy also requires every step of the reference dependency graph. A constant guess of the most frequent answer scores 25 / 6 / 13.

| Model (pretraining tokens) | Post-training | Answer-only ID / edge / hard | Strict ID / edge / hard |
|---|---|---|---|
| AR (10B) | none | 95 / 14 / 10 | 86 / 10 / 0 |
| | RL 11-14 | 95 / 59 / 12 | 85 / 50 / 0 |
| | mid-training | 97 / 90 / 23 | 90 / 84 / 1 |
| | mid-training, RL 11-14 | 97 / 88 / 20 | 89 / 83 / 1 |
| | mid-training, RL 15-18 | 95 / 89 / 55 | 88 / 82 / 14 |
| Mamba-2 (10B) | none | 90 / 11 / 10 | 80 / 7 / 0 |
| | RL 11-14 | 88 / 43 / 12 | 78 / 36 / 0 |
| | mid-training | 94 / 87 / 21 | 87 / 77 / 0 |
| | mid-training, RL 11-14 | 95 / 89 / 17 | 87 / 80 / 0 |
| | mid-training, RL 15-18 | 93 / 85 / 48 | 86 / 74 / 8 |
| LLaDA (10B) | none | 27 / 2 / 11 | 3 / 0 / 0 |
| | RL 11-14 | 26 / 1 / 10 | 4 / 0 / 0 |
| | mid-training | 25 / 5 / 12 | 8 / 2 / 0 |
| | mid-training, RL 11-14 | 21 / 10 / 13 | 6 / 4 / 0 |
| AR (1B) | none | 38 / 2 / 6 | 12 / 0 / 0 |
| | mid-training | 36 / 10 / 13 | 12 / 3 / 0 |
| | RL 11-14 | 26 / 4 / 10 | 5 / 0 / 0 |
| | mid-training, RL 11-14 | 35 / 11 / 12 | 11 / 4 / 0 |
| MDLM (1B) | none | 13 / 2 / 4 | 0 / 0 / 0 |
| | mid-training | 16 / 2 / 6 | 0 / 0 / 0 |
| | RL 11-14 | 18 / 0 / 7 | 0 / 0 / 0 |

The 1B-token RL runs use 64 prompts with 6 samples for 200 steps, and the 10B-token runs use 32 prompts with 8 samples for 100 steps. RL on 15 to 18 operations allows 768 response tokens, whereas the other RL runs allow 512. The runs on other training ranges (7 to 10, 9 to 12, and 17 to 20) are listed in [summary_table.pdf](summary_table.pdf).
