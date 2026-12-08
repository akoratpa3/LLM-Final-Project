"""Build the pretraining and mid-training data shared by the AR and MDLM runs (same blocks, same order).

Mixtures (--mix):
  pretrain   (default) the paper's "id2-10_0.2easy_0.3medium_0.5hard" (ops 2-10; easy 2-4 = 20%, medium 5-7 = 30%,
hard 8-10 = 50% of tokens). Note: data/PRESET.json lists op 3 as 0.86, which is almost certainly a typo
for 0.06: with 0.06 the weights sum to 1.0 and give exactly 20/30/50; with 0.86 they sum to 1.8.
We use 0.06.
  mid11-14   the paper's mid-training mix "cpt0.2-uniform_0.8-11-14" (data/PRESET.json, op_level_cpt):
             80% ops 11-14 (20% each) + 20% replay spread evenly over ops 2-10. The paper mid-trains for
             2.5B tokens after a 10B pretraining (25%), so with a 1B pretraining use --budget 250M.
             Like the paper's loader, ops 2-10 are read from the start of the same files as pretraining,
             so the 20% replay repeats pretraining examples; ops 11-14 are new.
  mid9-12    the paper's "cpt0.2-uniform_0.8-9-12": ops 9-10 at 22.2% each, ops 11-12 at 20% each, the rest
             spread over ops 2-8 (optional extrapolation sweep, RUN_ALL.md part E).

Format: exactly the paper's pretraining format (LLaMA-Factory "pt" stage with the physics_rl converter):
each example -> compose_text(example) + "[EOS]", tokenized without special tokens; whole examples are
packed into 2048-token blocks and the rest of a block is filled with [PAD] (examples are never split).

Two steps:
  1. download (LOGIN node, needs internet): fetches only the bytes needed from each op's first shard(s)
       python pretrain/prepare_data.py download --budget 1B
       python pretrain/prepare_data.py download --mix mid11-14 --budget 250M
  2. build (CPU job, ~10-20 min for 1B tokens): tokenize, shuffle, pack
       python pretrain/prepare_data.py build --budget 1B
       python pretrain/prepare_data.py build --mix mid11-14 --budget 250M

Output: data/pretrain/composition_<budget>/              (pretrain mix)
        data/pretrain/composition_mid11-14_<budget>/     (mid-training mix)
          blocks.u16.npy  uint16 array [num_blocks, 2048]
          meta.json       tokens per op, padding share, seed, ...
"""
import argparse
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.text_preprocess import compose_text  # noqa: E402

MIXES = {
    "pretrain": {2: 0.06, 3: 0.06, 4: 0.08, 5: 0.10, 6: 0.10, 7: 0.10, 8: 0.16, 9: 0.16, 10: 0.18},
    "mid11-14": {**{op: 0.0221 for op in range(2, 10)}, 10: 0.0232, 11: 0.2, 12: 0.2, 13: 0.2, 14: 0.2},
    # the paper's other mid-training mix, "cpt0.2-uniform_0.8-9-12" (weights exactly as in data/PRESET.json)
    "mid9-12": {**{op: 0.022222 for op in range(2, 9)}, 9: 0.222222, 10: 0.222222, 11: 0.2, 12: 0.2},
}
SEQ_LEN = 2048
URL = "https://huggingface.co/datasets/Interplay-LM-Reasoning/composition/resolve/main/train/{op}/op{op}_shard{s}_1B.jsonl"
SHARD_BYTES = 2_700_000_000  # each "1B" shard is ~2.7 GB; measured 2.68-2.83 bytes per token
BYTES_PER_TOKEN = 2.9        # upper end of the measured range
MARGIN = 1.10
OPEN_BLOCKS = 64             # bins kept open while packing (first-fit), keeps padding small

_tok = None


def parse_budget(s):
    s = s.strip().upper()
    mult = {"K": 1e3, "M": 1e6, "B": 1e9}.get(s[-1], 1)
    return int(float(s[:-1] if s[-1] in "KMB" else s) * mult)


def dirs(args):
    raw = ROOT / "data" / "pretrain_raw"
    tag = "" if args.mix == "pretrain" else f"{args.mix}_"
    out = ROOT / "data" / "pretrain" / f"composition_{tag}{args.budget.upper()}"
    return raw, out


def download(args):
    import requests

    budget = parse_budget(args.budget)
    raw, _ = dirs(args)
    raw.mkdir(parents=True, exist_ok=True)
    for op, share in MIXES[args.mix].items():
        want = int(budget * share * BYTES_PER_TOKEN * MARGIN)
        path = raw / f"op{op}.jsonl"
        if path.exists() and path.stat().st_size >= want * 0.99:
            print(f"[download] op{op}: have {path.stat().st_size / 1e9:.2f} GB, enough")
            continue
        print(f"[download] op{op}: {want / 1e9:.2f} GB ...", flush=True)
        with open(path, "wb") as f:
            remaining, shard = want, 0
            while remaining > 0:  # take the first n bytes of shard 0, then shard 1, ... until enough
                n = min(remaining, SHARD_BYTES)
                r = requests.get(URL.format(op=op, s=shard), headers={"Range": f"bytes=0-{n - 1}"},
                                 stream=True, timeout=60)
                r.raise_for_status()
                buf = b""
                for chunk in r.iter_content(1 << 22):
                    buf += chunk
                    cut = buf.rfind(b"\n")
                    if cut >= 0:
                        f.write(buf[: cut + 1])
                        buf = buf[cut + 1:]
                remaining -= n  # the trailing partial line (buf) is dropped; MARGIN covers it
                shard += 1
        print(f"[download] op{op}: done ({path.stat().st_size / 1e9:.2f} GB)")


def _init_tok():
    global _tok
    from transformers import AutoTokenizer

    _tok = AutoTokenizer.from_pretrained(ROOT / "model_configs" / "qwen2_100M")


def _encode(lines):
    texts = [compose_text(json.loads(line)) + _tok.eos_token for line in lines]
    return [np.asarray(ids, dtype=np.uint16) for ids in _tok(texts, add_special_tokens=False)["input_ids"]]


def build(args):
    budget = parse_budget(args.budget)
    raw, out = dirs(args)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    docs, per_op = [], {}
    with Pool(args.workers, initializer=_init_tok) as pool:
        for op, share in MIXES[args.mix].items():
            target, have, n_docs, too_long = int(budget * share), 0, 0, 0
            with open(raw / f"op{op}.jsonl") as f:
                def chunks(f=f):  # bind this op's file; an abandoned feeder must not read the next op's
                    while True:
                        lines = [line for _, line in zip(range(2000), f)]
                        if not lines:
                            return
                        yield lines
                for encoded in pool.imap(_encode, chunks()):
                    for ids in encoded:
                        if have >= target:
                            break
                        if len(ids) > SEQ_LEN:
                            too_long += 1
                            continue
                        docs.append(ids)
                        have += len(ids)
                        n_docs += 1
                    if have >= target:
                        break
            if have < target:
                sys.exit(f"op{op}: only {have:,} of {target:,} tokens downloaded; rerun download with a larger budget")
            per_op[op] = {"tokens": have, "docs": n_docs, "skipped_longer_than_block": too_long}
            print(f"[build] op{op}: {have:,} tokens, {n_docs:,} docs ({time.time() - t0:.0f}s)", flush=True)

    rng = random.Random(args.seed)
    rng.shuffle(docs)  # mix ops; the same shuffled blocks are used by every run
    blocks, open_bins = [], []  # open_bins: list of (used, [doc arrays])
    for ids in docs:
        for i, (used, parts) in enumerate(open_bins):
            if used + len(ids) <= SEQ_LEN:
                parts.append(ids)
                open_bins[i] = (used + len(ids), parts)
                break
        else:
            open_bins.append((len(ids), [ids]))
            if len(open_bins) > OPEN_BLOCKS:  # close the fullest bin
                j = max(range(len(open_bins)), key=lambda k: open_bins[k][0])
                blocks.append(open_bins.pop(j)[1])
    blocks += [parts for _, parts in open_bins]
    rng.shuffle(blocks)

    arr = np.lib.format.open_memmap(out / "blocks.u16.npy", mode="w+", dtype=np.uint16, shape=(len(blocks), SEQ_LEN))
    pad_id = 1
    arr[:] = pad_id
    for i, parts in enumerate(blocks):
        seq = np.concatenate(parts)
        arr[i, : len(seq)] = seq
    arr.flush()
    real = sum(v["tokens"] for v in per_op.values())
    meta = {"budget_tokens": budget, "real_tokens": real, "blocks": len(blocks), "seq_len": SEQ_LEN,
            "pad_share": 1 - real / (len(blocks) * SEQ_LEN), "mix_name": args.mix, "mix": MIXES[args.mix], "per_op": per_op, "seed": args.seed,
            "pad_id": pad_id, "eos_id": 3, "format": "compose_text(example) + [EOS], whole examples packed"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[build] {len(blocks):,} blocks of {SEQ_LEN}, padding {meta['pad_share']:.1%}, "
          f"wrote {out.relative_to(ROOT)}/ in {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step", choices=["download", "build"])
    ap.add_argument("--mix", choices=sorted(MIXES), default="pretrain")
    ap.add_argument("--budget", default="1B", help="real (non-padding) training tokens, e.g. 500M, 1B, 2B")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    download(args) if args.step == "download" else build(args)


if __name__ == "__main__":
    main()
