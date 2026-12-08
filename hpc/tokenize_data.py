"""CPU step: tokenize the data of a pretraining config once, so that every architecture trains on it.

    python hpc/tokenize_data.py <pt.yaml> tokenized_path=<dir> [key=value ...]

Training runs that receive the same tokenized_path load this cache instead of tokenizing again.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "diffusion"))
from pretrain import load_data, parse_args  # noqa: E402

if __name__ == "__main__":
    model_args, data_args, training_args, _, _ = parse_args(sys.argv)
    load_data(model_args, data_args, training_args)
