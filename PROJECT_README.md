# Generation Styles and Reasoning: Autoregression vs. Masked Diffusion across Pre-Training, Mid-Training, and RL

**CS 7652 Final Project** · Logan Luna, Pooja Saji, Aditi Koratpallikar
Branch: `GRPO_AND_HPC_MERGED_POOJA`

The manner in which a model produces tokens depends heavily on its architecture and training style. In this
work, we extend Zhang et al. in "On the Interplay of Pre-Training, Mid-Training, and RL on Reasoning Language
Models," which studied autoregressive (AR) models only, to a second generation style: masked diffusion (MDLM).
We train both models from scratch on the same synthetically generated dataset, with the same model size, data,
token budget, and training settings, and then post-train them with mid-training and reinforcement learning. We
assess their capabilities in-domain (op 2–10), at the OOD edge of competence (op 11–14), and on OOD-hard problems
(op 15–20), looking not only at the final answer but at whether each step of the reasoning is correct.

| | |
|---|---|
| **How to run everything** | [`RUN_ALL.md`](RUN_ALL.md), together with `python scripts/status.py`, which tells us what to run next |
| **The original paper's code and README** | [`README.md`](README.md) (unchanged) |
| **Environment notes from our first evaluation** | [`Our_README.md`](Our_README.md) |
| **Where we are** | All of our code is written and tested on CPU, including a full rehearsal of the pipeline. On the GPU, we have so far evaluated only the released checkpoints. |

---

## Contents
1. [Project proposal](#1-project-proposal)
2. [From proposal to implementation](#2-from-proposal-to-implementation)
3. [Background: the task, the data, and the bands](#3-background-the-task-the-data-and-the-bands)
4. [System overview](#4-system-overview)
5. [The two generation styles](#5-the-two-generation-styles)
6. [Training recipes](#6-training-recipes)
7. [Evaluation](#7-evaluation)
8. [Running the pipeline](#8-running-the-pipeline)
9. [Results so far](#9-results-so-far)
10. [Repository map](#10-repository-map)
11. [How we verified the code](#11-how-we-verified-the-code)
12. [Design decisions, caveats, and redundancies](#12-design-decisions-caveats-and-redundancies)
13. [Glossary](#13-glossary)

---

## 1. Project proposal

*As submitted for the CS 7652 proposal checkpoint.*

**Team members:** Logan Luna, Pooja Saji, Aditi Koratpallikar

**Project Direction:** The manner in which a model produces tokens depends heavily on its architecture and
training style. Further, this generation style also greatly affects the model's capabilities and performance
across tasks. In this work, we aim to establish differences in capabilities, reasoning styles, and performance
across model generation styles. Some of these styles include Autoregression (AR), diffusion, masked models, and
various combinations of these methods. We will assess their capabilities by extending the work of Zhang et. al.
in "On the Interplay of Pre-Training, Mid-Training, and RL on Reasoning Language Models" to include multiple
generation types rather than solely using AR as they did, and quantify the models' interaction with different
training types, data complexity, and generalization.

**Research Question:** How does the architecture of the post-training model affect its performance of
in-domain (op 2–10), at the OOD edge of competence (op 11–14), and on OOD-hard problems (op 15–20)?

**Initial plan:** Much of our systems, datasets, and evaluation methods can be found at the repository used for
the original paper: https://github.com/Interplay-LM-Reasoning/Interplay-LM-Reasoning. Essentially, we are using
the same evaluation pipeline and synthetically generated dataset as the initial paper, but we are now evaluating
performance differences across various models, specifically autoregression and diffusion. We want to continue
exploring other candidate architectures, particularly ones that have been discussed in other papers introduced
in class.

**Candidate Models:** Green (Goal), Yellow (Stretch)

| Family | Model | Priority |
|---|---|---|
| AR Transformer (baseline) | Qwen2.5-style | Goal |
| Masked diffusion | MDLM, LLaDA | Goal |
| Diffusion model from class | Unlocking the Potential of Diffusion Language Models through Template Infilling | Stretch |
| State-space / linear RNN | Mamba-2 | Stretch |

**Other variables as outlined by source paper:**

| Variable | Settings |
|---|---|
| Extrapolation (Depth) | op 7–10, 9–12, 11–14, 17–20 |
| Scale ablation | 30M / 100M / 300M |

**Risks, Questions, Feedbacks:**
1. Which evaluation metrics should we focus on? Specifically, should we look at more generalizations we can
   extract or more specific parameters, such as edge of competence?
2. How many different model types are appropriate for this study?
3. How can you quantify certain attributes such as reasoning styles?

---

## 2. From proposal to implementation

The table below maps each part of our proposal to what we implemented. We mark each item as **Complete**,
**Optional** (implemented, but run only if cluster time allows), or **Not implemented** (a stretch goal we chose
not to pursue).

| Proposal item | Status | Where | Notes |
|---|---|---|---|
| Research question: architecture × post-training × in-domain / edge / OOD-hard | Complete | Parts B, C, D | We train AR and MDLM identically, then mid-train and RL-train both, and split every result into the three bands |
| AR Transformer, Qwen2.5-style (Goal) | Complete | `pretrain/model.py` (`style="ar"`) | Exactly the paper's Qwen2 100M architecture; we also evaluate the 5 released checkpoints |
| Masked diffusion, MDLM / LLaDA (Goal) | Complete | `pretrain/model.py` (`style="mdlm"`) | The MDLM / LLaDA training objective, with a LLaDA-style block sampler |
| Template-infilling diffusion (Stretch) | Not implemented | — | See our answer to question 2 below |
| Mamba-2 (Stretch) | Not implemented | — | See our answer to question 2 below |
| Same evaluation pipeline and dataset as the initial paper | Complete | `eval/`, `utils/` | Same prompt format and answer scoring, and the paper's own step-level parser |
| Extrapolation (Depth): op 7–10, 9–12, 11–14, 17–20 | Complete for released AR; Optional for our matched models | Parts A and E | The released AR model is RL-trained on all four ranges; our matched models default to op 11–14, with the other ranges optional |
| Mid-training (the paper's other training axis) | Complete | Parts C and E | The paper's op 11–14 recipe, with op 9–12 optional |
| Scale ablation 30M / 300M | Not implemented | — | The code would be small, but each size repeats the whole pipeline, so we deferred it |
| **Q1: Which evaluation metrics should we focus on?** | Complete | `eval/` | We focus on the edge of competence, and report pass@1 and pass@k per band with 95% intervals on two test sets, alongside a guessing floor and an answer-type split |
| **Q2: How many model types are appropriate?** | Complete | — | Two: AR and MDLM, each with full pre-, mid-, and post-training. We found that two complete comparisons answer our research question better than four partial ones |
| **Q3: How can we quantify reasoning styles?** | Complete | `eval/reasoning_style.py` | We check whether each reasoning step is correct, where a model makes its first error and of what kind, and, for MDLM, the order in which it writes its solution |

---

## 3. Background: the task, the data, and the bands

As in the initial paper, the problems are synthetically generated math word problems (from GSM-Infinite)
whose solutions are chains of operations. The value `op` is the number of operations, which controls how deep
the reasoning is. Every model in our study sees exactly the same format:

```
<question> {problem} {question} </question> <solution> {step-by-step solution} </solution> <answer> {number} </answer>
```

We group problems into the same three bands as our research question:

| Band | Ops | Role |
|---|---|---|
| **In-domain** | 2–10 | What pretraining covers |
| **OOD edge of competence** | 11–14 | Just beyond pretraining, where RL and mid-training should help most |
| **OOD-hard** | 15–20 | Far beyond pretraining |

**Dataset.** We use the paper's dataset,
[`Interplay-LM-Reasoning/composition`](https://huggingface.co/datasets/Interplay-LM-Reasoning/composition):

| Split | Contents | What we use it for |
|---|---|---|
| `train/<op>/` | 8 shards of roughly 1B tokens per op | Pretraining (ops 2–10) and mid-training (ops 2–14) |
| `heldout/op*-50k.jsonl` | 50k problems per op | RL training prompts |
| `val/op*-200.jsonl` | 200 per op | Validation during verl GRPO |
| `test/op*-1k.jsonl` | 1,000 per op | Our two test sets (100 per op each) |

**Checkpoints.** We also use the paper's released 100M AR base model and its four RL models
([`extrapolation_rl`](https://huggingface.co/Interplay-LM-Reasoning/extrapolation_rl)). Our tokenizer
(`model_configs/qwen2_100M`) is byte-identical to theirs.

---

## 4. System overview

Our work is organized into four parts, plus an optional fifth. The diagram below shows how the data and
models flow between them.

```mermaid
flowchart TD
    HF[("Hugging Face data<br/>train · heldout · val · test")]
    REL[("Released AR checkpoints<br/>base + 4 RL")]

    subgraph A["Part A: RL on the released AR model"]
        A1["GRPO with verl<br/>op 7-10 · 9-12 · 11-14 · 17-20"]
    end

    subgraph B["Part B: matched pretraining"]
        B0["One data file, one order<br/>1B tokens, ops 2-10"]
        B1["AR 100M<br/>causal attention"]
        B2["MDLM 100M<br/>bidirectional attention"]
        B0 --> B1
        B0 --> B2
    end

    subgraph C["Part C: post-training on op 11-14"]
        C1["Mid-training<br/>AR + MDLM"]
        C2["GRPO paper size<br/>AR"]
        C3["GRPO small<br/>AR"]
        C4["diffu-GRPO small<br/>MDLM"]
    end

    subgraph D["Part D: evaluation and reasoning style"]
        D1["Greedy pass@1 and pass@k<br/>two test sets"]
        D2["Step-level correctness<br/>first error · decoding order"]
    end

    OUT[["results/paper/ and results/paper_random/<br/>tables + figures"]]

    REL --> A1
    HF --> A1
    HF --> B0
    B1 --> C1
    B2 --> C1
    B1 --> C2
    B1 --> C3
    B2 --> C4
    REL --> D1
    A1 --> D1
    B1 --> D1
    B2 --> D1
    C1 --> D1
    C2 --> D1
    C3 --> D1
    C4 --> D1
    D1 --> D2
    D1 --> OUT
    D2 --> OUT
```

Part E (optional) repeats Part C for the remaining extrapolation ranges (op 7–10, 9–12, 17–20) and adds the
paper's op 9–12 mid-training mix.

| Part | The question it answers | Main code | Jobs in `status.py` |
|---|---|---|---|
| **A** | Does GRPO extend the released AR model? (We reproduce the paper here.) | `scripts/person_b/` + `verl/` | 15 |
| **B** | How do AR and MDLM compare after identical pretraining? | `pretrain/prepare_data.py`, `model.py`, `train.py` | 9 |
| **C** | How does each generation style respond to mid-training and RL? | `train.py --init-from`, `run_rl.sh`, `diffu_grpo.py` | 13 |
| **D** | How do the models reason, beyond the final answer? | `eval/evaluate_mdlm.py`, `eval/reasoning_style.py` | 4 |
| **E** | (Optional) The same as Part C across all extrapolation ranges | Same as Part C | 14 |

---

## 5. The two generation styles

Both of our models are the paper's Qwen2 100M architecture, built from one file, `pretrain/model.py`: 12 layers,
hidden size 768, 12 query and 2 key-value heads, RoPE, RMSNorm, SwiGLU, and tied embeddings, for **103.2M
parameters**, with the paper's 2,200-token tokenizer and a 2,048-token context. The only differences between
them are the attention pattern and the training objective.

| | AR (autoregression) | MDLM (masked diffusion) |
|---|---|---|
| Attention | Causal: token *i* sees tokens ≤ *i* | Bidirectional: every token sees all tokens |
| Training input | The text | The text, with a random share *t* ~ U(0,1) of tokens replaced by `[MASK]` |
| Training loss | Next-token cross-entropy | Cross-entropy on the masked tokens, weighted by 1/*t* (the MDLM / LLaDA bound) |
| Generation | One token at a time, left to right | 32-token blocks from left to right; inside a block, the model starts from all `[MASK]` and commits its most confident predictions step by step |
| `[MASK]` token | — | `<special_token_0>`, an unused slot in the paper's tokenizer (id 2196) |
| Checkpoint format | Hugging Face Qwen2, so it loads in `transformers` and vLLM | The same files, marked `MDLMBidirectionalQwen2` so it is never loaded as a causal model by mistake |
| Evaluated by | `eval/evaluate.py` (greedy) and `eval/passk.py` (vLLM) | `eval/evaluate_mdlm.py` (greedy and pass@k), which writes the same output files |

```
Attention pattern for a 5-token sequence (■ = can attend)

        AR (causal)                MDLM (bidirectional)
        k1 k2 k3 k4 k5             k1 k2 k3 k4 k5
   q1   ■  ·  ·  ·  ·         q1   ■  ■  ■  ■  ■
   q2   ■  ■  ·  ·  ·         q2   ■  ■  ■  ■  ■
   q3   ■  ■  ■  ·  ·         q3   ■  ■  ■  ■  ■
   q4   ■  ■  ■  ■  ·         q4   ■  ■  ■  ■  ■
   q5   ■  ■  ■  ■  ■         q5   ■  ■  ■  ■  ■
```

**How MDLM writes an answer** (`pretrain/mdlm_sample.py`)

```mermaid
flowchart LR
    P["Prompt<br/>question + solution tag"] --> NB["Append 32 MASK tokens<br/>a new block"]
    NB --> F["Predict every masked<br/>position in the block"]
    F --> K["Commit the k most<br/>confident predictions"]
    K --> Q{"Block fully<br/>filled?"}
    Q -- no --> F
    Q -- yes --> S{"answer end tag<br/>or length limit?"}
    S -- no --> NB
    S -- yes --> OUT["Answer text<br/>+ commit step of every token"]
```

We save the step at which every token is committed, which is what our decoding-order analysis in Part D reads.

---

## 6. Training recipes

Unless marked **(ours)**, every setting below is the paper's value. Within each recipe, the AR and MDLM settings
are identical except where the algorithm itself differs.

### Pretraining and mid-training (`pretrain/train.py`, one script for both models)

| Setting | Pretraining (Part B) | Mid-training (Part C) |
|---|---|---|
| Start from | Random initialization | Our pretrained model (`--init-from`) |
| Data mix | Ops 2–10: easy 2–4 = 20%, medium 5–7 = 30%, hard 8–10 = 50% | 80% ops 11–14 (20% each) + 20% replay of ops 2–10 |
| Token budget | **1B (ours;** the paper uses 10B) | **250M**, i.e. 25% of pretraining, the paper's ratio |
| Tokens per step | 512k (256 blocks × 2,048) | 256k (128 blocks) |
| Optimizer | AdamW, β = (0.9, 0.999), weight decay 0.1 (not on biases or norms) | Same |
| Learning rate | 1e-4 → 3e-5 cosine, 5% warmup | 1e-4 → 3e-5 cosine, 15% warmup |
| Precision, clipping | bf16 autocast, gradient clip 1.0 | Same |
| Packing | Whole examples plus `[EOS]`, packed into 2,048-token blocks (~3% padding) | Same |
| Checkpoints | Every 100 steps with exact resume; final model in Hugging Face format | Same |

### Reinforcement learning

| Setting | GRPO, paper size (AR) | GRPO, small (AR) | diffu-GRPO, small (MDLM) |
|---|---|---|---|
| Code | verl (`run_rl.sh`) | verl (`run_rl.sh`, `SIZE=small`) | `pretrain/diffu_grpo.py` **(ours, following the d1 recipe)** |
| Prompts × samples per step | 1,024 × 6 | 64 × 6 | 64 × 6 |
| Steps | ~195 (one pass over 200k prompts) | 200 | 200 |
| Updates per step | 4 (mini-batches of 256) | 1 | 1 |
| Learning rate, weight decay | 1e-6, 0.01 | 1e-6, 0.01 | 1e-6, 0.01 |
| KL to the starting model | 0.001, k3 ("low_var_kl") | Same | Same (without verl's ±10 clamp) |
| Clip ratio, temperature | 0.2, 1.0 | Same | Same |
| Maximum answer length | 1,024 tokens | Same | Same |
| Reward | 1 if the answer inside `<answer>` equals the gold answer (verl's `compute_score`) | Same | **The same function** (verified against verl's source) |
| Advantage | Reward normalized within each group of 6 | Same | Same |
| Log-probability | Exact (AR) | Exact (AR) | One-pass estimate: answer fully masked, prompt 15% masked |
| Rollouts | vLLM | vLLM | MDLM sampler, 2 tokens per step |

We include the **small** setting because diffusion sampling is too slow for the paper's batch size on a single
A100. Running AR at both sizes lets us measure how much the smaller RL budget costs, while AR-small vs.
MDLM-small is our fair comparison between generation styles.

---

## 7. Evaluation

### Test sets

| File | How it was built | Why we use it |
|---|---|---|
| `test_set_final.jsonl` | The **first** 100 problems of each `test/opN-1k.jsonl` (built by our team for the first evaluation) | The original test set; all of our earlier results use it |
| `test_set_random.jsonl` | A **random** 100 problems per op, seed 0 (`eval/build_random_test_set.py`) | The files are ordered in blocks, so the first 100 are not representative: at op 15 and 17, 97–99% of answers are 1–4, while at most other OOD-hard ops almost none are. Across each full file, roughly 50% are |

Prefixing any evaluation command with `TEST_SET=random` uses the second test set and writes to `*_random/`
folders, so the two sets of results never mix. We produce every table for both.

### Metrics

To answer our first question, we focus on the edge of competence, and report the following:

| Metric | Script | What it tells us |
|---|---|---|
| Greedy pass@1 per band, with a 95% Wilson interval | `evaluate.py` / `evaluate_mdlm.py` → `make_results.py` | Headline accuracy |
| Δ edge vs. base | `make_results.py` | The change at the edge of competence relative to **the same generation style's** base model |
| pass@k (k = 1 … 64) | `passk.py` (AR, vLLM) / `evaluate_mdlm.py --n` (MDLM) | Whether the right answer is reachable at all, which is the initial paper's main lens on RL |
| Best constant guess | `make_results.py` | The accuracy of always answering each op's most common answer: a floor that a model should beat |
| Answer-type split | `make_results.py` | Accuracy on small answers (1–4) vs. all other answers |
| Process-perfect | `reasoning_style.py` | Whether every reasoning step is correct (the paper's dependency-graph definition), not just the answer |
| Right answer, flawed steps | `reasoning_style.py` | Answers that are correct by luck or by shortcut |
| Steps correct before the first error, and its type | `reasoning_style.py` | How far a model gets, and whether it invents steps, miscalculates, or links them wrongly |
| Decoding order ρ and answer timing | `reasoning_style.py` (MDLM) | Whether MDLM writes from left to right like AR, or settles on the answer first |

**Scoring rule.** Every model is scored by the same rule (`eval/common.py`): we take the number after
`<answer>`, or otherwise the last number in the text, and compare it with the gold answer.

---

## 8. Running the pipeline

### Where each step runs

| Where | Environment | What runs there |
|---|---|---|
| Cluster login node (has internet) | — | Environment setup and all downloads |
| Cluster GPU node (1 × A100, offline) | `.venv-rl`, via `scripts/person_b/rl_gpu.sbatch` | Training, RL, MDLM evaluation, pass@k |
| Cluster GPU node | `.venv`, via `hpc/gpu.slurm` | Greedy AR evaluation (`evaluate.py`) |
| Cluster CPU node | `.venv-rl`, via `scripts/pretrain/cpu.sbatch` | Tokenizing and packing data |
| Laptop | Any Python with matplotlib | Tables, figures, reasoning analysis, and the rehearsal |

### Job order (main path)

```mermaid
flowchart TD
    S1["1 RL environment"] --> S2["2 RL data + base ckpt"]
    S2 --> S3["3 GRPO smoke test"]
    S3 --> S5["5 GRPO on released base<br/>4 ranges"]
    S3 --> S4["4 pass@k released"]
    S5 --> S6["6 eval our GRPO runs"]
    EV["eval environment<br/>hpc/setup.sh"] --> S6B["6b eval released<br/>random test set"]

    S1 --> B1["B1 pretrain data download"]
    B1 --> B2["B2 tokenize + pack<br/>CPU"]
    B2 --> B3["B3 check: tests, 20 steps,<br/>speed benchmark"]
    B3 --> B4["B4 pretrain AR + MDLM"]
    B4 --> B5["B5 eval base models"]

    B4 --> C2["C2 mid-train AR + MDLM"]
    C1["C1 mid-train data"] --> C2
    B4 --> C3K["C3 check: verl loads our AR"]
    C3K --> C3["C3 GRPO AR<br/>paper + small"]
    B4 --> C4K["C4 check: 2 diffu-GRPO steps"]
    C4K --> C4["C4 diffu-GRPO MDLM"]
    C2 --> C5["C5 eval post-trained"]
    C3 --> C5
    C4 --> C5

    B4 --> D1["D1 MDLM decoding-order study"]
    C2 --> D1
    C4 --> D1
    C5 --> D2["D2 tables + reasoning analysis<br/>laptop"]
    D1 --> D2
```

### Commands

The full commands are in [`RUN_ALL.md`](RUN_ALL.md). Essentially, the day-to-day loop is:

```bash
git pull
python scripts/status.py            # [done] · [running] · [ready] (with command) · [waiting] (and on what)
python scripts/status.py --ready    # only the commands that can be submitted now; paste them
python scripts/status.py --optional # include the optional Part E sweep
```

Once results come back, we rebuild the tables and figures (a laptop is fine):

```bash
python eval/make_results.py         # tables + figures, both test sets
python eval/reasoning_style.py      # step-level correctness, first errors, decoding order
```
