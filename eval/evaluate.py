"""GPU step: greedy-decode the test set with each checkpoint and report accuracy per band.

    python eval/evaluate.py [run_name ...]
    python eval/evaluate.py my_run=saves/grpo/ar-100m_grpo-op11-14/final   # any checkpoint: name=path
"""
import gc
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (CHECKPOINTS, CKPT_DIR, GEN_DIR, generate_ar, load_test_set, score)

if __name__ == "__main__":
    test_set = load_test_set()
    print(f"Test set: {len(test_set)} problems")
    summary = {}
    for spec in sys.argv[1:] or CHECKPOINTS:
        name, _, custom = spec.partition("=")
        path = Path(custom) if custom else CKPT_DIR / CHECKPOINTS[name]
        print(f"\n===== {name} =====", flush=True)
        tok = AutoTokenizer.from_pretrained(path)
        # float32: bfloat16 lowered accuracy in early tests.
        device = "cuda" if torch.cuda.is_available() else "cpu"  # CPU only for local rehearsals
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(device).eval()
        # MAX_NEW_TOKENS only shortens local rehearsals; the default matches the evaluations so far
        summary[name] = score(test_set, generate_ar(model, tok, test_set, name,
                                                    max_new_tokens=int(os.environ.get("MAX_NEW_TOKENS", 1536))))
        for band, s in summary[name].items():
            print(f"{band}: {s['correct']}/{s['total']} = {s['accuracy']:.0%}")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    tag = "_".join(s.partition("=")[0] for s in sys.argv[1:]) or "all"
    with open(GEN_DIR / f"summary_{tag}.json", "w") as f:
        json.dump(summary, f, indent=2)
