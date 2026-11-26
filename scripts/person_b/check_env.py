"""Check that the RL environment, data and checkpoint are ready. Every line should say OK.

    python scripts/person_b/check_env.py            # on a GPU node (inside a Slurm job)
    python scripts/person_b/check_env.py --no-gpu   # on the login node, right after setup_env.sh
    python scripts/person_b/check_env.py --no-data  # skip the data/checkpoint checks
"""
import argparse
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BASE_CKPT = ROOT / "ckpt" / "id2-10_0.2easy_0.3medium_0.5hard" / "base"
DATA = ROOT / "data" / "composition"
EXPECTED = {"transformers": "4.55.0", "vllm": "0.10.1.1"}

failures = 0


def report(ok, label, detail=""):
    global failures
    failures += 0 if ok else 1
    print(f"{'OK  ' if ok else 'FAIL'}  {label}{(' : ' + detail) if detail else ''}")


def version_of(module):
    try:
        return importlib.import_module(module).__version__
    except Exception as exc:  # noqa: BLE001
        return f"not importable ({type(exc).__name__}: {exc})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gpu", action="store_true", help="skip GPU checks (login node)")
    ap.add_argument("--no-data", action="store_true", help="skip data and checkpoint checks")
    args = ap.parse_args()

    report(sys.version_info[:2] == (3, 12), "python 3.12", sys.version.split()[0])

    torch_v = version_of("torch")
    report(torch_v.startswith("2.7.1"), "torch 2.7.1", torch_v)
    for module, want in EXPECTED.items():
        got = version_of(module)
        report(got == want, f"{module} {want}", got)
    for module in ["flash_attn", "ray", "hydra", "tensordict", "datasets"]:
        got = version_of(module)
        report("not importable" not in got, f"import {module}", got)
    try:
        import verl  # noqa: F401  (resolved from the repo root, like the original README says)
        from verl.dataset import compute_score

        report(compute_score("<answer> 7 </answer>", "7"), "import verl + reward function")
    except Exception as exc:  # noqa: BLE001
        report(False, "import verl + reward function", f"{type(exc).__name__}: {exc}")

    if not args.no_gpu:
        import torch

        ok = torch.cuda.is_available()
        report(ok, "CUDA GPU visible", torch.cuda.get_device_name(0) if ok else "no GPU")
        if ok:
            mem = torch.cuda.get_device_properties(0).total_memory / 2**30
            report(mem >= 35, "GPU memory >= 35 GB", f"{mem:.0f} GB")

    if not args.no_data:
        report((BASE_CKPT / "model.safetensors").exists(), "base checkpoint", str(BASE_CKPT))
        heldout = sorted((DATA / "heldout").glob("op*-50k.jsonl"))
        report(len(heldout) >= 14, "RL training data (heldout op7-20)", f"{len(heldout)} files")
        val = sorted((DATA / "val").glob("op*-200.jsonl"))
        report(len(val) == 19, "validation data (val op2-20)", f"{len(val)} files")
        report((ROOT / "test_set_final.jsonl").exists(), "test set (test_set_final.jsonl)")

    print("\nAll checks passed." if failures == 0 else f"\n{failures} check(s) failed.")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
