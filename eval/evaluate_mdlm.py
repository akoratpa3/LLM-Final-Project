"""Evaluate masked diffusion (MDLM) checkpoints from pretrain/train.py. GPU node, RL environment (.venv-rl).

Same test set, prompt, answer scoring and output files as eval/evaluate.py (greedy) and eval/passk.py
(--n > 1), so eval/make_results.py treats MDLM results exactly like AR results. Respects TEST_SET.

    python eval/evaluate_mdlm.py mdlm-100m-pt1B_base=saves/pretrain/mdlm-100m-pt1B/final
    python eval/evaluate_mdlm.py NAME=PATH --n 16 --temperature 0.7      # pass@k -> results/passk*/
    python eval/evaluate_mdlm.py NAME=PATH --limit-per-op 5              # quick check

Decoding (see pretrain/mdlm_sample.py): blocks of --block-length tokens, --steps-per-block denoising
steps each (default 1 token per step). Greedy = temperature 0.

Every generation line also stores "commit_step": the denoising step at which each generated token was
committed (the decoding order), analysed by eval/reasoning_style.py.

Decoding-order study (the model picks the order freely inside ONE block; slower, so a subset):
    python eval/evaluate_mdlm.py NAME=PATH --block-length 1536 --steps-per-block 1536 \
        --limit-per-op 20 --out-dir results/decoding_order
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

from common import (GEN_DIR, ROOT, TEST_SET_NAME, TEST_SET_PATH, gold_answer, load_test_set, make_prompt,
                    pred_answer, score)

sys.path.insert(0, str(ROOT))
from pretrain.mdlm_sample import generate  # noqa: E402
from pretrain.model import MASK_TOKEN, load_pretrained  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("models", nargs="+", help="NAME=PATH")
    ap.add_argument("--gen-length", type=int, default=1536, help="max generated tokens (evaluate.py uses 1536)")
    ap.add_argument("--block-length", type=int, default=32)
    ap.add_argument("--steps-per-block", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--n", type=int, default=1, help="samples per problem; >1 writes pass@k like passk.py")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"],
                    help="float32 matches evaluate.py (bf16 lowered AR accuracy in our tests)")
    ap.add_argument("--limit-per-op", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", help="write here instead of the usual results folder (e.g. results/decoding_order)")
    args = ap.parse_args()
    if args.n > 1 and args.temperature == 0:
        sys.exit("--n > 1 needs --temperature > 0 (greedy samples would all be identical)")

    test_set = load_test_set()
    test_index = list(range(len(test_set)))  # position in the full test set, saved with every generation
    if args.limit_per_op:
        seen, keep = {}, []
        for i, e in enumerate(test_set):
            seen[e["op"]] = seen.get(e["op"], 0) + 1
            if seen[e["op"]] <= args.limit_per_op:
                keep.append(i)
        test_set, test_index = [test_set[i] for i in keep], keep
    out_dir = GEN_DIR if args.n == 1 else ROOT / "results" / ("passk" if TEST_SET_NAME == "first100" else f"passk_{TEST_SET_NAME}")
    if args.out_dir:
        out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else ROOT / args.out_dir
    elif args.limit_per_op:  # partial runs never land next to real results
        out_dir = ROOT / "results" / "smoke_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    for spec in args.models:
        name, _, path = spec.partition("=")
        path = Path(path) if Path(path).is_absolute() else ROOT / path
        model = load_pretrained(path, device=args.device).eval()
        if model.style != "mdlm":
            sys.exit(f"{path} is an AR checkpoint; use eval/evaluate.py or eval/passk.py for it")
        model.to(getattr(torch, args.dtype))
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(path)
        mask_id = tok.convert_tokens_to_ids(MASK_TOKEN)
        prompts = [tok(make_prompt(e), add_special_tokens=False)["input_ids"] for e in test_set]
        order = sorted(range(len(test_set)), key=lambda i: len(prompts[i]))  # similar lengths batch together
        jobs = [(i, s) for i in order for s in range(args.n)]
        texts, commits = {}, {}
        print(f"\n===== {name} ({path}) : {len(test_set)} problems x {args.n} on {TEST_SET_PATH.name}", flush=True)
        t0 = time.time()
        for b in range(0, len(jobs), args.batch_size):
            chunk = jobs[b: b + args.batch_size]
            outs, orders = generate(model, [prompts[i] for i, _ in chunk], mask_id, gen_length=args.gen_length,
                                    block_length=args.block_length, steps_per_block=args.steps_per_block,
                                    temperature=args.temperature, seed=args.seed + b, return_order=True)
            for (i, s), ids, order in zip(chunk, outs, orders):
                texts[(i, s)] = "<solution>" + tok.decode(ids, skip_special_tokens=False)
                commits[(i, s)] = {"gen_token_ids": ids, "commit_step": [c - min(order) for c in order]}
            print(f"{min(b + args.batch_size, len(jobs))}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)

        if args.n == 1:
            gen_path = out_dir / f"{name}.jsonl"
            with open(gen_path, "w") as f:  # test-set order, one line per problem (like evaluate.py)
                for i, e in enumerate(test_set):
                    f.write(json.dumps({"id": e["id"], "op": e["op"], "model": name, "sample_idx": 0,
                                        "test_index": test_index[i], "test_set": TEST_SET_PATH.name,
                                        "gen_solution_answer": texts[(i, 0)], **commits[(i, 0)],
                                        "decoding": {"block_length": args.block_length,
                                                     "steps_per_block": args.steps_per_block}}) + "\n")
            summary = {name: score(test_set, gen_path)}
            for band, s in summary[name].items():
                print(f"{band}: {s['correct']}/{s['total']} = {s['accuracy']:.0%}")
            (out_dir / f"summary_{name}.json").write_text(json.dumps(summary, indent=2))
        else:
            from passk import summarize
            counts = []
            with open(out_dir / f"{name}.jsonl", "w") as f:
                for i, e in enumerate(test_set):
                    c = 0
                    for s in range(args.n):
                        ok = pred_answer(texts[(i, s)]) == gold_answer(e["solution"])
                        c += ok
                        f.write(json.dumps({"id": e["id"], "op": e["op"], "model": name, "sample_idx": s,
                                            "test_index": test_index[i], "test_set": TEST_SET_PATH.name,
                                            "gen_solution_answer": texts[(i, s)], "correct": ok,
                                            **commits[(i, s)]}) + "\n")
                    counts.append(c)
            summary = summarize(test_set, counts, args.n)
            summary.update({"model": name, "path": str(path), "test_set": TEST_SET_PATH.name,
                            "temperature": args.temperature, "top_p": 1.0, "max_tokens": args.gen_length,
                            "dtype": args.dtype, "decoding": f"mdlm blocks={args.block_length} steps/block={args.steps_per_block}"})
            (out_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
            for band, vals in summary["bands"].items():
                print(f"  {band:14s} pass@1 {vals['pass@1']:.1%}  pass@{args.n} {vals[f'pass@{args.n}']:.1%}")
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None


if __name__ == "__main__":
    main()
