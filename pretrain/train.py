"""Pretrain the AR or MDLM model from scratch on the shared blocks. One script, so the two runs differ
ONLY in --style (attention pattern + loss); data, order, budget, model size and hyperparameters match.

    python pretrain/train.py --style ar   --data data/pretrain/composition_1B --out saves/pretrain/ar-100m-pt1B
    python pretrain/train.py --style mdlm --data data/pretrain/composition_1B --out saves/pretrain/mdlm-100m-pt1B

Mid-training = the same script started from a pretrained checkpoint on the mid-training mix
(scripts/pretrain/run_midtrain.sh sets the paper's mid-training settings: warmup 15%, 256k tokens per step):
    python pretrain/train.py --style ar --init-from saves/pretrain/ar-100m-pt1B/final \
        --data data/pretrain/composition_mid11-14_250M --out saves/pretrain/ar-100m-pt1B-mid11-14 \
        --warmup-ratio 0.15 --batch-blocks 128

Defaults are the paper's pretraining hyperparameters (scripts/composition/op-difficulty-10B/
pt-diff2_10-tok10B-lr1e-4-bs512k-schedcos-minlr3e-5/*.yaml): AdamW, lr 1e-4, cosine to 3e-5, 5% warmup,
weight decay 0.1, grad clip 1.0, bf16, 512k tokens per step (256 blocks of 2048), one pass over the data.

Losses
  ar    next-token cross-entropy on every non-padding token.
  mdlm  masked diffusion (MDLM / LLaDA): per sequence draw t ~ U(0,1), mask each non-padding token with
        probability p = (1 - 1e-3) t + 1e-3 (replace with [MASK]), predict the originals; the loss is
        sum over masked tokens of CE / p, divided by the number of non-padding tokens (a bound on the
        negative log-likelihood per token, so it is comparable in scale to the AR loss, but not equal).

Saves
  <out>/ckpt.pt      full training state, every --save-every steps (resume: just rerun the same command)
  <out>/final/       Hugging Face layout. AR loads as a normal Qwen2 model (eval/evaluate.py, eval/passk.py);
                     MDLM is evaluated with eval/evaluate_mdlm.py.
  <out>/train_log.jsonl
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pretrain.model import (MASK_TOKEN, Transformer, cosine_with_min_lr, load_config, load_pretrained,  # noqa: E402
                            num_params, save_pretrained)

PAD_ID = 1


def mask_token_id():
    tok = json.loads((ROOT / "model_configs" / "qwen2_100M" / "tokenizer.json").read_text())
    return next(t["id"] for t in tok["added_tokens"] if t["content"] == MASK_TOKEN)


def ar_loss(model, x):
    logits = model(x)
    labels = x[:, 1:].masked_fill(x[:, 1:] == PAD_ID, -100)
    loss = F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), labels.flatten(), ignore_index=-100,
                           reduction="sum")
    return loss, int((labels != -100).sum())


def mdlm_loss(model, x, mask_id, gen):
    real = x != PAD_ID
    t = torch.rand(x.shape[0], 1, device=x.device, generator=gen)
    p = (1 - 1e-3) * t + 1e-3
    masked = (torch.rand(x.shape, device=x.device, generator=gen) < p) & real
    noisy = torch.where(masked, torch.full_like(x, mask_id), x)
    logits = model(noisy, key_mask=real)
    ce = F.cross_entropy(logits[masked].float(), x[masked], reduction="none")
    weight = (1.0 / p).expand_as(x)[masked]
    return (ce * weight).sum(), int(real.sum())


def build_optimizer(model, args):
    decay, no_decay = [], []
    for name, p in model.named_parameters():  # like transformers' Trainer: no decay on biases and norms
        (no_decay if p.ndim < 2 or "norm" in name else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=args.lr, betas=(0.9, 0.999), eps=1e-8,
                             fused=torch.cuda.is_available())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--style", choices=["ar", "mdlm"], required=True)
    ap.add_argument("--data", required=True, help="folder written by pretrain/prepare_data.py build")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-from", help="start from this checkpoint (a final/ folder) instead of random weights")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--batch-blocks", type=int, default=256, help="blocks per optimizer step (256 x 2048 = 512k tokens)")
    ap.add_argument("--micro-batch", type=int, default=16, help="blocks per forward pass; lower if out of memory")
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (less memory, ~30%% slower)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (faster on A100)")
    ap.add_argument("--save-every", type=int, default=100, help="optimizer steps between resumable checkpoints")
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (testing); 0 = full pass over the data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiny", action="store_true", help=argparse.SUPPRESS)  # 2-layer model for CPU tests
    ap.add_argument("--stop-after", type=int, default=0, help=argparse.SUPPRESS)  # simulate a time-out (tests)
    args = ap.parse_args()
    assert args.batch_blocks % args.micro_batch == 0, "--batch-blocks must be a multiple of --micro-batch"

    out = ROOT / args.out if not os.path.isabs(args.out) else Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data_dir = ROOT / args.data if not os.path.isabs(args.data) else Path(args.data)
    blocks = np.load(data_dir / "blocks.u16.npy", mmap_mode="r")
    meta = json.loads((data_dir / "meta.json").read_text())
    total_steps = len(blocks) // args.batch_blocks
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = math.ceil(args.warmup_ratio * total_steps)
    accum = args.batch_blocks // args.micro_batch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    cfg = load_config()
    if args.tiny:
        cfg.update(num_hidden_layers=2, hidden_size=64, intermediate_size=128, num_attention_heads=4,
                   num_key_value_heads=2)
    if args.init_from:
        init = ROOT / args.init_from if not os.path.isabs(args.init_from) else Path(args.init_from)
        model = load_pretrained(init, device=device)
        if model.style != args.style:
            sys.exit(f"--init-from {init} is a {model.style} checkpoint but --style is {args.style}")
        cfg = model.cfg
        print(f"[train] initialized from {init}")
    else:
        model = Transformer(cfg, args.style).to(device)
    model.gradient_checkpointing = args.grad_ckpt
    opt = build_optimizer(model, args)
    mask_id = mask_token_id()
    gen = torch.Generator(device=device).manual_seed(args.seed + 1)  # MDLM masking noise

    step, ckpt = 0, out / "ckpt.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        gen.set_state(state["gen"].cpu())
        step = state["step"]
        print(f"[train] resumed from step {step}")
    fwd = torch.compile(model) if args.compile else model

    print(f"[train] style={args.style} params={num_params(model) / 1e6:.1f}M device={device} "
          f"data={data_dir.name} ({meta['real_tokens']:,} real tokens, {len(blocks):,} blocks) "
          f"steps={total_steps} warmup={warmup} micro_batch={args.micro_batch} accum={accum}", flush=True)
    (out / "run_config.json").write_text(json.dumps({**vars(args), "total_steps": total_steps, "warmup": warmup,
                                                     "model_config": cfg, "data_meta": meta}, indent=2))
    log = open(out / "train_log.jsonl", "a")
    model.train()
    t_last, tok_since, steps_since = time.time(), 0, 0
    while step < total_steps:
        lr = cosine_with_min_lr(step, total_steps, warmup, args.lr, args.min_lr)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_sum, tokens = 0.0, 0
        batch = blocks[step * args.batch_blocks: (step + 1) * args.batch_blocks]
        n_real = int((batch != PAD_ID).sum())
        for i in range(accum):
            x = torch.from_numpy(batch[i * args.micro_batch: (i + 1) * args.micro_batch].astype(np.int64)).to(device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                loss, n = ar_loss(fwd, x) if args.style == "ar" else mdlm_loss(fwd, x, mask_id, gen)
            (loss / n_real).backward()  # normalize by real tokens in the whole step
            loss_sum += loss.item()
            tokens += n
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
        if not math.isfinite(loss_sum) or not math.isfinite(gnorm):  # fail fast instead of training on NaNs
            sys.exit(f"[train] non-finite loss ({loss_sum}) or grad norm ({gnorm}) at step {step + 1}; stopping. "
                     f"The last checkpoint ({ckpt}) is untouched; try a lower --lr or --micro-batch.")
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        tok_since += n_real
        steps_since += 1
        if step % 10 == 0 or step == total_steps or step == 1:
            dt = time.time() - t_last
            rec = {"step": step, "loss": loss_sum / max(tokens, 1), "lr": lr, "grad_norm": gnorm,
                   "tokens_per_s": tok_since / dt, "eta_h": (total_steps - step) * dt / steps_since / 3600,
                   "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0}
            mem = f" mem {rec['peak_mem_gb']:.1f}GB" if device == "cuda" else ""
            print(f"[train] step {step}/{total_steps} loss {rec['loss']:.4f} lr {lr:.2e} gnorm {gnorm:.2f} "
                  f"{rec['tokens_per_s']:,.0f} tok/s{mem} ETA {rec['eta_h']:.1f}h", flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            t_last, tok_since, steps_since = time.time(), 0, 0
        if step % args.save_every == 0 or step == total_steps:
            tmp = out / "ckpt.pt.tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(),
                        "step": step}, tmp)
            os.replace(tmp, ckpt)
        if args.stop_after and step >= args.stop_after and step < total_steps:
            print(f"[train] stopping at step {step} (--stop-after); rerun to resume")
            return
    trained = int((blocks[: step * args.batch_blocks] != PAD_ID).sum())
    save_pretrained(model, out / "final", extra={"trained_tokens": trained, "steps": step, "data": data_dir.name,
                                                 "init_from": str(args.init_from or "")})
    print(f"[train] done: {out / 'final'}")


if __name__ == "__main__":
    main()
