"""How long will the MDLM jobs take? Times diffusion sampling on this GPU and projects each MDLM job's
run time against its Slurm time limit. Runs inside the pretraining check (scripts/pretrain/check.sh).

Uses a randomly initialized 100M MDLM with stopping disabled, so every answer runs to full length: the
projections are WORST CASES (real solutions stop at </answer>, typically after ~300-700 tokens).

    python pretrain/bench_sampling.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from common import make_prompt  # noqa: E402
from pretrain.mdlm_sample import generate  # noqa: E402
from pretrain.model import Transformer, load_config  # noqa: E402


def timed(model, prompts, **kw):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    generate(model, prompts, mask_id=2196, stop_ids=(), **kw)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tiny", action="store_true", help=argparse.SUPPRESS)  # CPU test: small model and lengths
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config()
    scale = 1
    if args.tiny:
        cfg.update(num_hidden_layers=2, hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2)
        scale = 32  # lengths divided by this on CPU
    model = Transformer(cfg, "mdlm").to(device).eval()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ROOT / "model_configs" / "qwen2_100M")
    rows = [json.loads(line) for line in open(ROOT / "test_set_final.jsonl")]
    rows = [e for e in rows if 11 <= e["op"] <= 14]  # typical prompt lengths
    prompts = [tok(make_prompt(e), add_special_tokens=False)["input_ids"] for e in rows[:64]]
    if args.tiny:
        prompts = [p[:64] for p in prompts]
    L = 1536 // scale

    # 1. greedy eval: batches of 64, 32-token blocks, 1 token per step, up to 1536 tokens
    t_eval = timed(model, prompts[:64], gen_length=L, block_length=32 // min(scale, 4), steps_per_block=32 // min(scale, 4))
    eval_h = t_eval * (1900 / 64) / 3600  # (--tiny on CPU only tests the plumbing; its numbers mean nothing)
    # 2. diffu-GRPO rollouts: 384 per step (64 prompts x 6), up to 1024 tokens, 2 tokens per step
    t_roll = timed(model, prompts[:64], gen_length=L * 2 // 3, block_length=32 // min(scale, 4), steps_per_block=16 // min(scale, 4))
    rl_h = t_roll * (384 / 64) * 200 / 3600
    # 3. decoding-order study: one 1536-token block, 1 token per step, 20 problems per op, batch 32
    t_one = timed(model, prompts[:32], gen_length=L, block_length=L, steps_per_block=L)
    order_h = t_one * (380 / 32) / 3600

    rows = [("B5/C5 greedy MDLM eval, per model per test set", eval_h, 6, "--time on eval-pt-mdlm / eval-post-mdlm (6 h / 12 h for 2 models)"),
            ("C4 diffu-GRPO, 200 steps (rollouts only)", rl_h, 24, "resubmit to resume; each submission adds 24 h"),
            ("D1 decoding-order study, per model", order_h, 12, "--time on order-* jobs")]
    print(f"\n[bench] device {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'})")
    print("[bench] WORST-CASE projections (every answer runs to the length limit; real runs stop earlier):")
    warn = False
    for what, hours, limit, note in rows:
        flag = "OK " if hours <= limit else "RAISE"
        warn |= hours > limit
        print(f"  {flag} {what}: {hours:.1f} h worst case (limit {limit} h; {note})")
    if warn:
        print("[bench] Some worst cases exceed their limit. Real runs are usually 2-4x faster (answers stop at </answer>);"
              " if a job does time out, resubmit with a larger --time or split its models across jobs.")
    print("[bench] done")


if __name__ == "__main__":
    main()
