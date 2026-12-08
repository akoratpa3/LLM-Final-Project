"""Login-node step: download dataset subsets from the Hugging Face Hub (compute nodes are offline).

    python hpc/download_data.py [group ...]    # groups: pretrain, mid, rl, test (default: all)

Files are written to data/composition, the location the training configs expect. The pretrain
group covers the operation counts of the in-distribution mixture (2 to 10) and is roughly
115 GB. The mid group adds the first shard of operation counts 11 to 14 for mid-training.
"""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

DATASET = "Interplay-LM-Reasoning/composition"
DESTINATION = Path(__file__).resolve().parent.parent / "data" / "composition"
GROUPS = {
    "pretrain": [f"train/{op}/*" for op in range(2, 11)],
    "mid": [f"train/{op}/*_shard0_*" for op in range(11, 15)],
    "rl": ["heldout/*", "val/*"],
    "test": ["test/*"],
}

if __name__ == "__main__":
    for group in sys.argv[1:] or GROUPS:
        snapshot_download(DATASET, repo_type="dataset", allow_patterns=GROUPS[group],
                          local_dir=DESTINATION)
        print(f"[download_data] {group}")
