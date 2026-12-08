"""GRPO post-training with one recipe for AR (Qwen2, Mamba-2) and masked-diffusion (LLaDA) models.

    python rl/grpo.py <model_dir> <output_dir> [key=value ...]

The prompts, reward, and hyperparameters are shared across architectures, so the only
differences between runs are the model, its sampler, and its sequence log-probability. The
reward is a stricter form of verl's rule-based score (verl/dataset.py compute_score): a sample
earns 1 only when the text inside a closed <answer>...</answer> equals the gold answer. For the diffusion model, per-token log-probabilities follow diffu-GRPO (d1): the
completion is fully masked, the prompt is masked at random with probability 0.15, and a single
forward pass scores every completion token (https://arxiv.org/abs/2504.12216). The objective is
the clipped GRPO surrogate with a k3 KL penalty to the initial model (verl's "low_var_kl"),
averaged over tokens.
AR models run in float32, the precision of the evaluation; the diffusion model, whose sampler
needs one forward pass per decoding step, runs under bfloat16 autocast for speed (the
Mamba-2 generation cache also rejects autocast). Models are saved without safetensors, which
refuses LLaDA's tied embeddings.

Checkpoints in <output_dir>/latest let a resubmitted job resume; the final model is saved to
<output_dir> in the Hugging Face format that eval/evaluate.py reads.
"""
import json
import random
import shutil
import sys
import time
from pathlib import Path

from functools import partial

import torch
from omegaconf import OmegaConf
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from common import decode_diffusion, gold_answer, load_model, make_prompt  # noqa: E402

DEFAULTS = {
    "train_ops": [11, 12, 13, 14],
    "steps": 150,
    "prompts_per_step": 32,
    "group_size": 8,
    "minibatch_size": 64,  # Samples per optimizer step; each RL step makes several.
    "microbatch_size": 16,
    "rollout_batch_size": 64,
    "lr": 1e-6,
    "weight_decay": 0.01,
    "kl_coef": 1e-3,
    "clip": 0.2,
    "temperature": 1.0,
    "max_new_tokens": 512,  # The longest gold response for operations 11 to 14 is 511 tokens.
    "diffusion_tokens_per_step": 2,
    "prompt_mask_ratio": 0.15,
    "save_every": 25,
    "seed": 0,
}


def answer_reward(text, gold):
    start, end = text.find("<answer>"), text.find("</answer>")
    if start == -1 or end < start:
        return 0.0
    return float(text[start + len("<answer>"):end].strip().rstrip(".") == gold)


def load_pool(ops):
    """Raw JSONL lines of the training problems; only the sampled ones are parsed."""
    pool = []
    for op in ops:
        with open(ROOT / "data" / "composition" / "heldout" / f"op{op}-50k.jsonl") as f:
            pool.extend(f)
    return pool


def trim(completion, stop_ids, end_ids):
    """Cut a completion after the closing answer tag, or at the first end or pad token."""
    tokens = completion.tolist()
    for i, token in enumerate(tokens):
        if token in end_ids:
            return tokens[:i]
        if tokens[i : i + len(stop_ids)] == stop_ids:
            return tokens[: i + len(stop_ids)]
    return tokens


@torch.no_grad()
def rollout(model, decode, is_diffusion, tok, prompts, cfg):
    """Sample cfg.group_size completions per prompt; return prompt and completion token lists."""
    stop_ids = tok("</answer>", add_special_tokens=False)["input_ids"]
    end_ids = {tok.eos_token_id, tok.pad_token_id}
    texts = [p for p in prompts for _ in range(cfg.group_size)]
    samples = []
    for i in range(0, len(texts), cfg.rollout_batch_size):
        enc = tok(texts[i : i + cfg.rollout_batch_size], return_tensors="pt", padding=True,
                  return_token_type_ids=False).to(model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_diffusion):
            out = decode(model, tok, enc, max_new_tokens=cfg.max_new_tokens,
                         temperature=cfg.temperature)
        for ids, mask, completion in zip(enc["input_ids"], enc["attention_mask"], out):
            samples.append((ids[mask.bool()].tolist(), trim(completion, stop_ids, end_ids)))
    return samples


def token_logprobs(model, is_diffusion, tok, batch, prompt_masks):
    """Log-probability of every completion token, as a zero-padded [batch, length] tensor."""
    mask_id = getattr(model.config, "mask_token_id", None)
    rows, positions, targets = [], [], []
    for (prompt, completion), prompt_mask in zip(batch, prompt_masks):
        if is_diffusion:
            # The diffusion model predicts each completion token in place from a masked input.
            rows.append([mask_id if m else t for t, m in zip(prompt, prompt_mask)]
                        + [mask_id] * len(completion))
            start = len(prompt)
        else:
            rows.append(prompt + completion)
            start = len(prompt) - 1  # AR predicts token t from position t - 1.
        positions.append(torch.arange(start, start + len(completion)))
        targets.append(torch.tensor(completion, dtype=torch.long))
    input_ids, attention_mask = pad([torch.tensor(r) for r in rows], model.device,
                                    tok.pad_token_id)
    positions, valid = pad(positions, model.device)
    targets, _ = pad(targets, model.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_diffusion):
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    logits = logits.gather(1, positions[..., None].expand(-1, -1, logits.shape[-1])).float()
    logp = logits.log_softmax(-1).gather(-1, targets[..., None]).squeeze(-1)
    return logp * valid


def pad(rows, device, padding_value=0):
    """Stack 1-D tensors into a padded [batch, length] tensor and its 0/1 validity mask."""
    values = pad_sequence(rows, batch_first=True, padding_value=padding_value).to(device)
    mask = pad_sequence([torch.ones(len(r), dtype=torch.long) for r in rows],
                        batch_first=True).to(device)
    return values, mask


@torch.no_grad()
def score_samples(model, is_diffusion, tok, samples, prompt_masks, cfg):
    """Per-sample completion log-probabilities under a fixed model, as a list of 1-D tensors."""
    scores = []
    for u in range(0, len(samples), cfg.microbatch_size):
        batch = samples[u : u + cfg.microbatch_size]
        logp = token_logprobs(model, is_diffusion, tok, batch, prompt_masks[u : u + cfg.microbatch_size])
        scores.extend(row[: len(c)] for row, (_, c) in zip(logp, batch))
    return scores


def main():
    model_dir, output_dir = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = OmegaConf.merge(DEFAULTS, OmegaConf.from_cli(sys.argv[3:]))
    latest = output_dir / "latest"
    resume = (latest / "state.pt").exists()
    model, decode = load_model(latest if resume else model_dir)
    reference, _ = load_model(model_dir)
    reference.requires_grad_(False)
    is_diffusion = decode is decode_diffusion
    if is_diffusion:
        decode = partial(decode, tokens_per_step=cfg.diffusion_tokens_per_step)
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    start_step = 0
    if resume:
        state = torch.load(latest / "state.pt", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"]
    pool = load_pool(cfg.train_ops)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[grpo] {model_dir} -> {output_dir}, diffusion={is_diffusion}, start step {start_step}",
          flush=True)

    for step in range(start_step, cfg.steps):
        started = time.time()
        rng = random.Random(cfg.seed * 1_000_003 + step)
        examples = [json.loads(line) for line in rng.sample(pool, cfg.prompts_per_step)]
        prompts = [make_prompt(e) for e in examples]
        golds = [gold_answer(e["solution"]) for e in examples]
        model.eval()
        samples = rollout(model, decode, is_diffusion, tok, prompts, cfg)
        texts = tok.batch_decode([c for _, c in samples])
        rewards = torch.tensor([answer_reward(t, golds[i // cfg.group_size])
                                for i, t in enumerate(texts)], device=model.device)
        grouped = rewards.view(-1, cfg.group_size)
        advantages = ((grouped - grouped.mean(1, keepdim=True))
                      / (grouped.std(1, keepdim=True) + 1e-6)).view(-1)
        # Diffusion log-probabilities depend on a random prompt mask, fixed here per sample so that
        # the current, old, and reference policies are scored on the same input.
        prompt_masks = [[rng.random() < cfg.prompt_mask_ratio for _ in p] if is_diffusion else []
                        for p, _ in samples]

        # As in PPO, the old and reference policies are scored once, before any update.
        samples_kept = [i for i, (_, c) in enumerate(samples) if c]
        old = score_samples(model, is_diffusion, tok, samples, prompt_masks, cfg)
        reference_scores = score_samples(reference, is_diffusion, tok, samples, prompt_masks, cfg)

        model.train()
        order = rng.sample(samples_kept, len(samples_kept))
        stats = {"kl": 0.0, "clipped": 0.0}
        for m in range(0, len(order), cfg.minibatch_size):
            minibatch = order[m : m + cfg.minibatch_size]
            tokens_in_minibatch = sum(len(samples[i][1]) for i in minibatch)
            optimizer.zero_grad()
            for u in range(0, len(minibatch), cfg.microbatch_size):
                index = minibatch[u : u + cfg.microbatch_size]
                batch = [samples[i] for i in index]
                logp = token_logprobs(model, is_diffusion, tok, batch,
                                      [prompt_masks[i] for i in index])
                old_logp, mask = pad([old[i] for i in index], model.device)
                reference_logp, _ = pad([reference_scores[i] for i in index], model.device)
                logp = logp[:, : mask.shape[1]]
                ratio = (logp - old_logp).exp()
                advantage = advantages[index][:, None]
                surrogate = torch.min(ratio * advantage,
                                      ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * advantage)
                log_ratio = (reference_logp - logp).clamp(-20, 20)
                kl = log_ratio.exp() - log_ratio - 1
                loss = ((-surrogate + cfg.kl_coef * kl) * mask).sum() / tokens_in_minibatch
                loss.backward()
                stats["kl"] += (kl.detach() * mask).sum().item()
                stats["clipped"] += (((ratio.detach() - 1).abs() > cfg.clip) * mask).sum().item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        response_tokens = sum(len(c) for _, c in samples)

        record = {"step": step + 1, "reward": rewards.mean().item(),
                  "response_tokens": response_tokens / len(samples),
                  "kl": stats["kl"] / max(response_tokens, 1),
                  "clipped_fraction": stats["clipped"] / max(response_tokens, 1),
                  "seconds": round(time.time() - started, 1)}
        print(json.dumps(record), flush=True)
        with open(output_dir / "log.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        if (step + 1) % cfg.save_every == 0:
            # Saved aside and renamed, so a job killed mid-save keeps the previous checkpoint.
            staging = output_dir / "saving"
            model.save_pretrained(staging, safe_serialization=False)
            torch.save({"optimizer": optimizer.state_dict(), "step": step + 1},
                       staging / "state.pt")
            shutil.rmtree(latest, ignore_errors=True)
            staging.rename(latest)
    model.save_pretrained(output_dir, safe_serialization=False)
    tok.save_pretrained(output_dir)


if __name__ == "__main__":
    main()
