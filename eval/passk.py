"""pass@k evaluation with vLLM sampling. Run in the RL environment (.venv-rl), on a GPU node.

Uses the same test set, prompt format and answer scoring as eval/evaluate.py (greedy pass@1),
but draws n samples per problem and reports the unbiased pass@k estimate for k = 1, 2, 4, ..., n
per band (ID 2-10, edge 11-14, hard 15-20) and per op. This is the metric the paper's claims rest on.

    python eval/passk.py                                   # every released + every finished GRPO model
    python eval/passk.py ar-100m_base ar-100m_rl-op11-14   # released checkpoints by run name
    python eval/passk.py mine=saves/grpo/ar-100m_grpo-op11-14/final   # any checkpoint: name=path
    python eval/passk.py --n 64 --temperature 0.7          # defaults shown

With TEST_SET=random it scores test_set_random.jsonl instead (see eval/common.py).

Outputs, per model, in --out-dir (default results/passk/, or results/passk_random/):
    <name>.jsonl         every sample (id, op, model, sample_idx, gen_solution_answer, correct)
    <name>_summary.json  pass@k per band and per op
and a combined summary_passk.json for all models in the run.
"""
import argparse
import json
import subprocess
import sys
from math import comb
from pathlib import Path

from common import (BANDS, CHECKPOINTS, CKPT_DIR, ROOT, TEST_SET_NAME, TEST_SET_PATH, gold_answer,
                    load_test_set, make_prompt, pred_answer)


def pass_at_k(n, c, k):
    """Unbiased estimator: probability that at least one of k samples (from n, c correct) is right."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def k_values(n):
    ks, k = [], 1
    while k < n:
        ks.append(k)
        k *= 2
    return ks + [n]


def resolve_models(args_models):
    """name, name=path, or (no args) every released checkpoint plus every finished GRPO run."""
    models = {}
    if not args_models:
        models.update({name: CKPT_DIR / sub for name, sub in CHECKPOINTS.items()})
        for final in sorted((ROOT / "saves" / "grpo").glob("ar-100m_grpo-*/final")):
            models[final.parent.name] = final
    for spec in args_models:
        if "=" in spec:
            name, path = spec.split("=", 1)
            models[name] = Path(path) if Path(path).is_absolute() else ROOT / path
        elif spec in CHECKPOINTS:
            models[spec] = CKPT_DIR / CHECKPOINTS[spec]
        else:
            sys.exit(f"Unknown model '{spec}'. Use a run name from eval/common.py or name=path.")
    missing = [f"{n}: {p}" for n, p in models.items() if not (p / "config.json").exists()]
    if missing:
        sys.exit("Missing checkpoints (download or merge them first):\n  " + "\n  ".join(missing))
    return models


def summarize(test_set, correct_counts, n):
    ks = k_values(n)
    by_op = {}
    for e, c in zip(test_set, correct_counts):
        by_op.setdefault(e["op"], []).append(c)
    summary = {"n_samples": n, "bands": {}, "ops": {}}
    for band, ops in BANDS.items():
        cs = [c for op in ops for c in by_op.get(op, [])]
        if cs:
            summary["bands"][band] = {f"pass@{k}": sum(pass_at_k(n, c, k) for c in cs) / len(cs)
                                      for k in ks}
            summary["bands"][band]["problems"] = len(cs)
    for op, cs in sorted(by_op.items()):
        summary["ops"][str(op)] = {f"pass@{k}": sum(pass_at_k(n, c, k) for c in cs) / len(cs)
                                   for k in ks}
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("models", nargs="*")
    ap.add_argument("--n", type=int, default=64, help="samples per problem (largest k)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--dtype", default="float16",
                    help="float16 is the authors' setting (bfloat16 hurt accuracy in our tests)")
    ap.add_argument("--limit-per-op", type=int, default=0, help="only the first N problems per op (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="results/passk" if TEST_SET_NAME == "first100" else f"results/passk_{TEST_SET_NAME}",
                    help="default: results/passk, or results/passk_random with TEST_SET=random")
    ap.add_argument("--_single", action="store_true", help=argparse.SUPPRESS)
    args, _ = ap.parse_known_args()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    models = resolve_models(args.models)

    if not args._single:
        # vLLM does not reliably free GPU memory between models, so each model gets its own process.
        options = [a for a in sys.argv[1:] if a not in args.models]
        combined = {}
        for name, path in models.items():
            subprocess.run([sys.executable, __file__, f"{name}={path}", "--_single", *options], check=True)
            combined[name] = json.loads((out_dir / f"{name}_summary.json").read_text())
        (out_dir / "summary_passk.json").write_text(json.dumps(combined, indent=2))
        print(f"\nWrote {out_dir}/summary_passk.json")
        return

    from vllm import LLM, SamplingParams  # imported here so --help works without a GPU

    test_set = load_test_set()
    if args.limit_per_op:
        kept, per_op = [], {}
        for e in test_set:
            per_op[e["op"]] = per_op.get(e["op"], 0) + 1
            if per_op[e["op"]] <= args.limit_per_op:
                kept.append(e)
        test_set = kept
    prompts = [make_prompt(e) for e in test_set]
    golds = [gold_answer(e["solution"]) for e in test_set]
    sampling = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p,
                              max_tokens=args.max_tokens, stop=["</answer>"],
                              include_stop_str_in_output=True, skip_special_tokens=False,
                              seed=args.seed)

    for name, path in models.items():
        print(f"\n===== {name}  ({path}) : {len(test_set)} problems x {args.n} samples", flush=True)
        llm = LLM(model=str(path), dtype=args.dtype, seed=args.seed, gpu_memory_utilization=0.85)
        outputs = llm.generate(prompts, sampling)
        counts = []
        with open(out_dir / f"{name}.jsonl", "w") as f:
            for e, gold, out in zip(test_set, golds, outputs):
                c = 0
                for i, cand in enumerate(out.outputs):
                    text = "<solution>" + cand.text
                    ok = pred_answer(text) == gold
                    c += ok
                    f.write(json.dumps({"id": e["id"], "op": e["op"], "model": name, "sample_idx": i,
                                        "gen_solution_answer": text, "correct": ok}) + "\n")
                counts.append(c)
        summary = summarize(test_set, counts, args.n)
        summary.update({"model": name, "path": str(path), "test_set": TEST_SET_PATH.name, "temperature": args.temperature,
                        "top_p": args.top_p, "max_tokens": args.max_tokens, "dtype": args.dtype})
        (out_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
        for band, vals in summary["bands"].items():
            shown = {k: f"{v:.1%}" for k, v in vals.items() if k in ("pass@1", "pass@8", f"pass@{args.n}")}
            print(f"  {band:14s} {shown}")


if __name__ == "__main__":
    main()
