"""Download the GRPO training/validation data and the base checkpoint. LOGIN node only (needs internet).
Files that are already downloaded are skipped.

    python scripts/person_b/prepare_data.py

Downloads (about 1.5 GB in total):
  data/composition/heldout/op7-50k.jsonl ... op20-50k.jsonl   RL training prompts for all four ranges
  data/composition/val/op2-200.jsonl ... op20-200.jsonl       validation prompts used during RL
  ckpt/id2-10_0.2easy_0.3medium_0.5hard/base/                 the paper's pretrained 100M AR model

These are the same folders the paper's RL configs read from. The heldout and val files are separate
from the test split that test_set_final.jsonl was built from, so RL never trains on test problems.
"""
import os
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[2]
DATA_REPO = "Interplay-LM-Reasoning/composition"
MODEL_REPO = "Interplay-LM-Reasoning/extrapolation_rl"
PRETRAIN = "id2-10_0.2easy_0.3medium_0.5hard"
TRAIN_OPS = range(7, 21)  # covers op7-10, 9-12, 11-14 and 17-20


def main():
    token = os.environ.get("HF_TOKEN")
    patterns = [f"heldout/op{op}-50k.jsonl" for op in TRAIN_OPS] + ["val/op*-200.jsonl"]
    print("[prepare_data] dataset files ...", flush=True)
    snapshot_download(DATA_REPO, repo_type="dataset", allow_patterns=patterns,
                      local_dir=ROOT / "data" / "composition", token=token)
    print("[prepare_data] base checkpoint ...", flush=True)
    snapshot_download(MODEL_REPO, allow_patterns=[f"{PRETRAIN}/base/*"],
                      local_dir=ROOT / "ckpt", token=token)
    if not (ROOT / "test_set_final.jsonl").exists():
        print("[prepare_data] WARNING: test_set_final.jsonl is missing; run `uv run python eval/download.py`")
    print("[prepare_data] done")


if __name__ == "__main__":
    main()
