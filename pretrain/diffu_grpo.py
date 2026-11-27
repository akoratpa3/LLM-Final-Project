"""GRPO for the masked diffusion model (diffu-GRPO, Zhao et al. 2025, "d1"). 1 GPU, RL environment.

Matches the AR GRPO run (scripts/person_b/configs/op*.yaml with SIZE=small) wherever the two algorithms
share a setting: same training prompts (data/composition/heldout/op*-50k.jsonl), 6 samples per prompt,
64 prompts per step, 200 steps, one update per step, lr 1e-6 (AdamW, weight decay 0.01), KL to the
starting model with coefficient 0.001 (k3 / "low_var_kl" estimator), clip 0.2, sampling temperature 1.0,
max 1024 generated tokens, prompts over 1024 tokens skipped, advantages normalized within each group of 6
(GRPO), token-mean loss, and the SAME reward: verl's compute_score (verl/dataset.py), i.e. 1 only if the
answer inside <answer>...</answer> (or after "Answer:") equals the gold answer, judged on the completion
decoded with special tokens kept. (Evaluation scoring, eval/common.py, is a separate and shared rule.)

What is specific to diffusion (d1's recipe):
  - Rollouts use the MDLM sampler (pretrain/mdlm_sample.py), --steps-per-block 16 (2 tokens per step).
  - A diffusion model has no exact per-token log-probability, so it is estimated in ONE forward pass:
    the completion is fully masked and each prompt token is masked with probability 0.15 (a fresh random
    mask per update), and log p(token) is read off at every completion position. The same mask is used
    for the policy, the frozen starting model (KL) and the pre-update policy (ratio), so they are comparable.

    python pretrain/diffu_grpo.py --init-from saves/pretrain/mdlm-100m-pt1B/final \\
        --out saves/grpo/mdlm-100m-pt1B_grpo-small-op11-14 --range op11-14

Resubmitting the same command resumes from the last checkpoint (every --save-every steps).
Output: <out>/final (evaluate with eval/evaluate_mdlm.py), <out>/train_log.jsonl.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import re  # noqa: E402

from common import make_prompt  # noqa: E402
from pretrain.mdlm_sample import PAD_ID, generate  # noqa: E402
from pretrain.model import MASK_TOKEN, load_pretrained, save_pretrained  # noqa: E402


def verl_extract_answer(text):
    """Verbatim copy of extract_answer_flexible in verl/dataset.py (the AR GRPO reward). Copied rather than
    imported because importing verl pulls in its training stack; pretrain/selftest.py checks the copy
    against verl's original whenever verl is importable (e.g. in the cluster check job)."""
    m = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    pos = text.lower().rfind("<answer>")
    if pos != -1:
        tail = text[pos + len("<answer>"):]
        m2 = re.search(r"(.*?)(<|\n|$)", tail, flags=re.DOTALL)
        if m2:
            return m2.group(1).strip()
    m3 = re.search(r"Answer:\s*(.*)", text, flags=re.IGNORECASE)
    if m3:
        answer_segment = m3.group(1).strip()
        answer_segment = re.split(r"(?:\n|<)", answer_segment, maxsplit=1)[0].strip()
        return answer_segment
    return ""


def verl_gold(example):
    """Gold answer exactly as verl's compose_prompt derives it from the solution text."""
    answer = verl_extract_answer((example.get("solution") or "").strip()).rstrip(".")
    return answer or (example.get("answer") or "").strip().rstrip(".")


def load_prompts(files, tok, max_prompt_len, seed):
    rows = []
    for f in files:
        with open(f) as fh:
            rows += [json.loads(line) for line in fh]
    random.Random(seed).shuffle(rows)
    out = []
    for e in rows:
        ids = tok(make_prompt(e), add_special_tokens=False)["input_ids"]
        if len(ids) <= max_prompt_len:
            out.append((ids, verl_gold(e), e["op"]))
    return out


def answer_reward(completion_text, gold):
    """verl's compute_score: the completion's extracted answer must equal the gold answer (ignoring a trailing dot)."""
    return float(verl_extract_answer(completion_text).strip().rstrip(".") == gold.strip().rstrip("."))


def completion_logprobs(model, prompts, comps, mask_id, prompt_mask_prob, gen):
    """One-step log-prob estimate (d1): completion fully masked, prompt tokens masked with prob p.
    Returns a [batch, max_comp_len] tensor of log p(completion token) and a validity mask."""
    device = next(model.parameters()).device
    plen, clen = max(map(len, prompts)), max(map(len, comps))
    b = len(prompts)
    x = torch.full((b, plen + clen), PAD_ID, dtype=torch.long, device=device)
    key = torch.zeros(b, plen + clen, dtype=torch.bool, device=device)
    target = torch.full((b, clen), PAD_ID, dtype=torch.long, device=device)
    valid = torch.zeros(b, clen, dtype=torch.bool, device=device)
    pads = torch.zeros(b, dtype=torch.long, device=device)
    for i, (p, c) in enumerate(zip(prompts, comps)):
        pads[i] = plen - len(p)
        x[i, plen - len(p): plen] = torch.tensor(p, device=device)
        key[i, plen - len(p): plen + len(c)] = True
        target[i, : len(c)] = torch.tensor(c, device=device)
        valid[i, : len(c)] = True
    prompt_part = x[:, :plen]
    noise = torch.rand(prompt_part.shape, device=device, generator=gen) < prompt_mask_prob
    x[:, :plen] = torch.where(noise & key[:, :plen], torch.full_like(prompt_part, mask_id), prompt_part)
    x[:, plen:] = torch.where(valid, torch.full_like(target, mask_id), torch.full_like(target, PAD_ID))
    pos = (torch.arange(plen + clen, device=device)[None] - pads[:, None]).clamp(min=0)
    logits = model(x, key_mask=key, position_ids=pos)[:, plen:].float()
    logp = torch.log_softmax(logits, -1).gather(-1, target[..., None]).squeeze(-1)
    return logp, valid


def main(argv=None, reward_fn=answer_reward):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--init-from", required=True, help="MDLM checkpoint (a final/ folder)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--range", default="op11-14", help="RL problems: op7-10, op9-12, op11-14 or op17-20")
    ap.add_argument("--train-files", nargs="*", help="override: jsonl files with problems")
    ap.add_argument("--prompts-per-step", type=int, default=64)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--kl-coef", type=float, default=0.001)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--inner-iters", type=int, default=1, help="updates per batch of rollouts (d1 uses 12; AR GRPO uses 1)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--gen-length", type=int, default=1024)
    ap.add_argument("--block-length", type=int, default=32)
    ap.add_argument("--steps-per-block", type=int, default=16)
    ap.add_argument("--prompt-mask-prob", type=float, default=0.15)
    ap.add_argument("--max-prompt-len", type=int, default=1024)
    ap.add_argument("--gen-batch", type=int, default=128, help="rollouts generated together")
    ap.add_argument("--micro-batch", type=int, default=16, help="sequences per backward pass")
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = dict(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda")
    out = Path(args.out) if os.path.isabs(args.out) else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    init = Path(args.init_from) if os.path.isabs(args.init_from) else ROOT / args.init_from

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(init)
    mask_id = tok.convert_tokens_to_ids(MASK_TOKEN)
    policy = load_pretrained(init, device=device)
    if policy.style != "mdlm":
        sys.exit(f"{init} is an {policy.style} checkpoint; diffu-GRPO is for MDLM (use run_rl.sh for AR)")
    ref = load_pretrained(init, device=device).eval().requires_grad_(False)
    decay = [p for n, p in policy.named_parameters() if p.ndim >= 2 and "norm" not in n]
    no_decay = [p for n, p in policy.named_parameters() if not (p.ndim >= 2 and "norm" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)

    lo, hi = (int(v) for v in args.range.removeprefix("op").split("-"))
    files = args.train_files or [ROOT / "data" / "composition" / "heldout" / f"op{op}-50k.jsonl" for op in range(lo, hi + 1)]
    need = args.prompts_per_step * args.steps
    prompts = load_prompts(files, tok, args.max_prompt_len, args.seed)
    if len(prompts) < need:
        sys.exit(f"only {len(prompts)} prompts for {need} needed")

    step, ckpt = 0, out / "ckpt.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        policy.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        step = state["step"]
        print(f"[diffu-grpo] resumed from step {step}")
    (out / "run_config.json").write_text(json.dumps({**vars(args), "init": str(init)}, indent=2, default=str))
    print(f"[diffu-grpo] {args.range}: {args.prompts_per_step} prompts x {args.group_size} samples, "
          f"{args.steps} steps, device {device}", flush=True)
    log = open(out / "train_log.jsonl", "a")

    while step < args.steps:
        t0 = time.time()
        batch = prompts[step * args.prompts_per_step: (step + 1) * args.prompts_per_step]
        p_ids = [p for p, _, _ in batch for _ in range(args.group_size)]
        golds = [g for _, g, _ in batch for _ in range(args.group_size)]

        # 1. rollouts
        policy.eval()
        comps = []
        with torch.autocast(**amp):
            for i in range(0, len(p_ids), args.gen_batch):
                comps += generate(policy, p_ids[i: i + args.gen_batch], mask_id, gen_length=args.gen_length,
                                  block_length=args.block_length, steps_per_block=args.steps_per_block,
                                  temperature=args.temperature, seed=args.seed * 100003 + step * 1009 + i)
        rewards = torch.tensor([reward_fn(tok.decode(c, skip_special_tokens=False), g) for c, g in zip(comps, golds)])
        grouped = rewards.view(-1, args.group_size)
        adv = ((grouped - grouped.mean(1, keepdim=True)) / (grouped.std(1, keepdim=True) + 1e-6)).flatten()
        t_gen = time.time() - t0

        # 2. policy update(s)
        total_tokens = sum(len(c) for c in comps)
        stats = {"pg": 0.0, "kl": 0.0, "clipped": 0.0}
        for it in range(args.inner_iters):
            mask_seed = args.seed * 7919 + step * 131 + it
            chunks = range(0, len(comps), args.micro_batch)
            old, refs = [], []
            with torch.no_grad(), torch.autocast(**amp):  # pre-update policy and reference, same masks
                for j, c0 in enumerate(chunks):
                    sl = slice(c0, c0 + args.micro_batch)
                    g = torch.Generator(device=device).manual_seed(mask_seed * 1000 + j)
                    old.append(completion_logprobs(policy, p_ids[sl], comps[sl], mask_id, args.prompt_mask_prob, g)[0])
                    g = torch.Generator(device=device).manual_seed(mask_seed * 1000 + j)
                    refs.append(completion_logprobs(ref, p_ids[sl], comps[sl], mask_id, args.prompt_mask_prob, g)[0])
            policy.train()
            for j, c0 in enumerate(chunks):
                sl = slice(c0, c0 + args.micro_batch)
                g = torch.Generator(device=device).manual_seed(mask_seed * 1000 + j)
                with torch.autocast(**amp):
                    new, valid = completion_logprobs(policy, p_ids[sl], comps[sl], mask_id, args.prompt_mask_prob, g)
                a = adv[sl].to(device)[:, None]
                ratio = torch.exp(new - old[j])
                pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a)
                d = refs[j] - new
                kl = torch.exp(d) - d - 1  # k3 estimator, as verl's low_var_kl
                loss = ((pg + args.kl_coef * kl) * valid).sum() / max(total_tokens, 1)
                loss.backward()
                stats["pg"] += (pg * valid).sum().item() / total_tokens / args.inner_iters
                stats["kl"] += (kl * valid).sum().item() / total_tokens / args.inner_iters
                stats["clipped"] += (((ratio - 1).abs() > args.clip) & valid).sum().item() / total_tokens / args.inner_iters
            gnorm = torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip).item()
            if not (gnorm == gnorm and abs(gnorm) != float("inf")):  # NaN/inf: stop before it spreads
                sys.exit(f"[diffu-grpo] non-finite grad norm at step {step + 1}; stopping (last checkpoint untouched)")
            opt.step()
            opt.zero_grad(set_to_none=True)
        step += 1

        ops = [o for _, _, o in batch for _ in range(args.group_size)]
        rec = {"step": step, "reward": rewards.mean().item(), "solved_any_frac": (grouped.max(1).values > 0).float().mean().item(),
               "completion_len": total_tokens / len(comps), "grad_norm": gnorm, **stats,
               "reward_by_op": {str(o): sum(r for r, oo in zip(rewards.tolist(), ops) if oo == o) / ops.count(o) for o in sorted(set(ops))},
               "time_gen_s": t_gen, "time_step_s": time.time() - t0,
               "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0}
        print(f"[diffu-grpo] step {step}/{args.steps} reward {rec['reward']:.3f} len {rec['completion_len']:.0f} "
              f"kl {rec['kl']:.4f} gnorm {gnorm:.2f} mem {rec['peak_mem_gb']:.1f}GB "
              f"(rollouts {t_gen:.0f}s of {rec['time_step_s']:.0f}s, ETA {(args.steps - step) * rec['time_step_s'] / 3600:.1f}h)",
              flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % args.save_every == 0 or step == args.steps:
            torch.save({"model": policy.state_dict(), "opt": opt.state_dict(), "step": step}, out / "ckpt.pt.tmp")
            os.replace(out / "ckpt.pt.tmp", ckpt)

    save_pretrained(policy, out / "final", extra={"rl": "diffu-grpo", "range": args.range, "steps": step,
                                                  "init_from": str(init)})
    print(f"[diffu-grpo] done: {out / 'final'}")


if __name__ == "__main__":
    main()
