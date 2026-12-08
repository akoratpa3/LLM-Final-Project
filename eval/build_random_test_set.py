"""Build the second test set, test_set_random.jsonl: a seeded random sample per op.

The original test set (test_set_final.jsonl) is the FIRST 100 problems of each test/opN-1k.jsonl
file. Those files are ordered in blocks, so the first 100 are not representative: at op 15 and 17,
97-99% of answers are 1-4 ("How many ..." questions), while at op 10-14, 16 and 18-20 almost none
are. Across all 1,000 problems of every op from 7 up, about 50% are. This script samples uniformly
at random instead. The original file is left untouched; results on both are kept side by side.

    python eval/build_random_test_set.py                  # downloads the 19 test files (~33 MB)
    python eval/build_random_test_set.py --per-op 200     # larger sample
    python eval/build_random_test_set.py --source-dir DIR # use already-downloaded opN-1k.jsonl files

Output: test_set_random.jsonl in the repo root, same fields and op order as test_set_final.jsonl.
The same --seed always gives the same file.
"""
import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OPS = range(2, 21)
FIELDS = ["id", "op", "problem", "question", "solution"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--per-op", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source-dir", type=Path, help="folder with op2-1k.jsonl ... op20-1k.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "test_set_random.jsonl")
    args = ap.parse_args()

    if args.source_dir is None:
        from huggingface_hub import snapshot_download
        args.source_dir = Path(snapshot_download("Interplay-LM-Reasoning/composition", repo_type="dataset",
                                                 allow_patterns=["test/op*-1k.jsonl"])) / "test"

    rng = random.Random(args.seed)
    rows = []
    for op in OPS:
        pool = [json.loads(line) for line in open(args.source_dir / f"op{op}-1k.jsonl")]
        assert all(e["op"] == op for e in pool), f"op mismatch in op{op}-1k.jsonl"
        idx = sorted(rng.sample(range(len(pool)), args.per_op))  # keep file order within an op
        rows += [{**{k: pool[i][k] for k in FIELDS}, "source_line": i} for i in idx]

    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {args.out}: {len(rows)} problems ({args.per_op} per op, seed {args.seed})")


if __name__ == "__main__":
    main()
