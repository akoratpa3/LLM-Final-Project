"""GPU step: greedy-decode the test set with each checkpoint (AR or LLaDA masked diffusion) and
report accuracy per band.

    python eval/evaluate.py [run_name | run_name=checkpoint_dir ...]

A run name without a path refers to a released checkpoint; a name=path pair evaluates a
locally trained model. A verl run directory is resolved to the merged model of its latest step.
"""
import gc
import json
import os
import sys
from functools import partial
from pathlib import Path

import torch
from transformers import AutoTokenizer

from common import (CHECKPOINTS, CKPT_DIR, GEN_DIR, generate, load_model, load_test_set,
                    resolve_checkpoint, score)

if __name__ == "__main__":
    test_set = load_test_set()
    print(f"Test set: {len(test_set)} problems")
    summary = {}
    for arg in sys.argv[1:] or CHECKPOINTS:
        name, _, local = arg.partition("=")
        path = resolve_checkpoint(local) if local else CKPT_DIR / CHECKPOINTS[name]
        print(f"\n===== {name} =====", flush=True)
        tok = AutoTokenizer.from_pretrained(path)
        model, decode = load_model(path)
        if os.environ.get("MAX_NEW_TOKENS"):  # Shortens local rehearsals.
            decode = partial(decode, max_new_tokens=int(os.environ["MAX_NEW_TOKENS"]))
        summary[name] = score(test_set, generate(model, decode, tok, test_set, name))
        for band, s in summary[name].items():
            print(f"{band}: {s['correct']}/{s['total']} = {s['accuracy']:.0%}")
        del model
        gc.collect()
        torch.cuda.empty_cache()
    with open(GEN_DIR / f"summary_{'_'.join(summary) if sys.argv[1:] else 'all'}.json", "w") as f:
        json.dump(summary, f, indent=2)
