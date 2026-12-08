"""Full-pipeline rehearsal on CPU: runs RUN_ALL.md parts B -> C -> D end to end with tiny models and data,
through the REAL wrapper scripts and file names, then checks that scripts/status.py, eval/make_results.py and
eval/reasoning_style.py see every output. Catches hand-off bugs between steps (names, folders, arguments)
before they cost GPU time. Takes ~10-20 minutes on a laptop. Needs internet for the small data downloads.

    python scripts/rehearsal.py                 # in a Python env with torch, transformers 4.55, requests, matplotlib
    python scripts/rehearsal.py --keep          # keep the temporary copy afterwards (its path is printed)

It works on a COPY of the repo in a temporary folder, so nothing in your checkout changes.
What is NOT rehearsed (needs a GPU + verl): the GRPO runs in step C3. The rehearsal puts a clearly labelled
stand-in checkpoint where C3's output would be, so everything downstream of C3 is still exercised.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PT, MID = "2M", "2M"
TINY = ["--tiny", "--batch-blocks", "8", "--micro-batch", "4", "--max-steps", "4"]
RL = ["--prompts-per-step", "4", "--group-size", "2", "--gen-length", "16", "--block-length", "16",
      "--steps-per-block", "8", "--gen-batch", "8", "--micro-batch", "4", "--steps", "2"]
MDLM_EVAL = ["--gen-length", "32", "--block-length", "32", "--steps-per-block", "8", "--batch-size", "128"]


class Rehearsal:
    def __init__(self, root):
        self.root, self.log, self.failures = root, [], []
        self.env = dict(os.environ, PT_BUDGET=PT, MID_BUDGET=MID, VIRTUAL_ENV=sys.prefix, BENCH_ARGS="--tiny",
                        MAX_NEW_TOKENS="8", PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}")

    def run(self, step, job, cmd, env=None):
        """Run one step like Slurm would (log to logs/<job>_0.out), stop the rehearsal if it fails."""
        t0 = time.time()
        (self.root / "logs").mkdir(exist_ok=True)
        log = self.root / "logs" / f"{job}_0.out"
        with open(log, "w") as fh:
            p = subprocess.run(cmd, cwd=self.root, env={**self.env, **(env or {})}, stdout=fh, stderr=subprocess.STDOUT,
                               shell=isinstance(cmd, str))
        ok = p.returncode == 0
        print(f"  {'OK  ' if ok else 'FAIL'} {step:<12} {job:<26} {time.time() - t0:5.0f}s", flush=True)
        if not ok:
            print("       last lines of the log:\n       " + "\n       ".join(log.read_text().splitlines()[-15:]))
            raise SystemExit(f"\nRehearsal stopped at {step} ({job}). Full log: {log}")

    def check(self, ok, what):
        print(f"  {'OK  ' if ok else 'FAIL'} {what}")
        if not ok:
            self.failures.append(what)


def fake_heldout(root):
    """diffu-GRPO reads data/composition/heldout/op{11..14}-50k.jsonl; the real files are ~400 MB, so the rehearsal
    writes small ones from the test set (training on them would be wrong, but this only checks the plumbing)."""
    rows = [json.loads(line) for line in open(root / "test_set_final.jsonl")]
    d = root / "data" / "composition" / "heldout"
    d.mkdir(parents=True, exist_ok=True)
    for op in range(11, 15):
        (d / f"op{op}-50k.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows if r["op"] == op))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="rehearsal_"))
    root = tmp / "repo"
    ignore = shutil.ignore_patterns(".git", ".venv*", "saves", "ckpt", "logs", "pretrain_raw", "pretrain_data",
                                    "generations", "generations_random", "passk*", "decoding_order*", "__pycache__")
    shutil.copytree(REPO, root, ignore=ignore)
    for d in ("data/pretrain", "results/paper", "results/paper_random"):
        shutil.rmtree(root / d, ignore_errors=True)
    print(f"Rehearsal in {root}\n")
    R = Rehearsal(root)
    py = sys.executable
    sb = "scripts/pretrain"
    t0 = time.time()

    print("Part B: matched pretraining")
    R.run("B1", "pt-download", [py, "pretrain/prepare_data.py", "download", "--budget", PT])
    R.run("B2", "pt-data", [py, "pretrain/prepare_data.py", "build", "--budget", PT, "--workers", "2"])
    R.run("B3", "pt-check", ["bash", f"{sb}/check.sh", PT, "--tiny", "--batch-blocks", "8", "--micro-batch", "4"])
    for s in ("ar", "mdlm"):
        R.run(f"B4:{s}", f"pt-{s}", ["bash", f"{sb}/run_pretrain.sh", s, PT, *TINY])
    for ts in ("first100", "random"):
        R.run(f"B5:ar-{ts}", f"eval-pt-ar-{ts}", [py, "eval/evaluate.py", f"ar-100m-pt{PT}_base=saves/pretrain/ar-100m-pt{PT}/final"],
              env={"TEST_SET": ts})
        R.run(f"B5:mdlm-{ts}", f"eval-pt-mdlm-{ts}", [py, "eval/evaluate_mdlm.py",
              f"mdlm-100m-pt{PT}_base=saves/pretrain/mdlm-100m-pt{PT}/final", *MDLM_EVAL], env={"TEST_SET": ts})

    print("\nPart C: post-training")
    R.run("C1:download", "mid-download", [py, "pretrain/prepare_data.py", "download", "--mix", "mid11-14", "--budget", MID])
    R.run("C1:build", "mid-data", [py, "pretrain/prepare_data.py", "build", "--mix", "mid11-14", "--budget", MID, "--workers", "2"])
    for s in ("ar", "mdlm"):
        R.run(f"C2:{s}", f"mid-{s}", ["bash", f"{sb}/run_midtrain.sh", s, PT, MID, "mid11-14", *TINY])
    for name in (f"ar-100m-pt{PT}_grpo-op11-14", f"ar-100m-pt{PT}_grpo-small-op11-14"):  # C3 needs a GPU + verl
        shutil.copytree(root / f"saves/pretrain/ar-100m-pt{PT}/final", root / f"saves/grpo/{name}/final")
        (root / f"saves/grpo/{name}/STAND-IN_NOT_TRAINED.txt").write_text("rehearsal stand-in for step C3")
    print(f"  ---- C3           (verl GRPO needs a GPU: stand-in checkpoints placed, not trained)")
    fake_heldout(root)
    R.run("C4:check", "rl-mdlm-check", ["bash", f"{sb}/run_diffu_grpo.sh", "op11-14", PT, *RL, "--out", "saves/grpo/check_mdlm"])
    R.run("C4", "rl-mdlm", ["bash", f"{sb}/run_diffu_grpo.sh", "op11-14", PT, *RL])
    for ts in ("first100", "random"):
        R.run(f"C5:ar-{ts}", f"eval-post-ar-{ts}", [py, "eval/evaluate.py",
              f"ar-100m-pt{PT}_mid-op11-14=saves/pretrain/ar-100m-pt{PT}-mid11-14/final",
              f"ar-100m-pt{PT}_grpo-op11-14=saves/grpo/ar-100m-pt{PT}_grpo-op11-14/final",
              f"ar-100m-pt{PT}_grpo-small-op11-14=saves/grpo/ar-100m-pt{PT}_grpo-small-op11-14/final"], env={"TEST_SET": ts})
        R.run(f"C5:mdlm-{ts}", f"eval-post-mdlm-{ts}", [py, "eval/evaluate_mdlm.py",
              f"mdlm-100m-pt{PT}_mid-op11-14=saves/pretrain/mdlm-100m-pt{PT}-mid11-14/final",
              f"mdlm-100m-pt{PT}_grpo-small-op11-14=saves/grpo/mdlm-100m-pt{PT}_grpo-small-op11-14/final", *MDLM_EVAL],
              env={"TEST_SET": ts})

    print("\nPart D: reasoning style")
    for name, path in [(f"mdlm-100m-pt{PT}_base", f"saves/pretrain/mdlm-100m-pt{PT}/final"),
                       (f"mdlm-100m-pt{PT}_mid-op11-14", f"saves/pretrain/mdlm-100m-pt{PT}-mid11-14/final"),
                       (f"mdlm-100m-pt{PT}_grpo-small-op11-14", f"saves/grpo/mdlm-100m-pt{PT}_grpo-small-op11-14/final")]:
        R.run(f"D1", f"order-{name}", [py, "eval/evaluate_mdlm.py", f"{name}={path}", "--gen-length", "32",
              "--block-length", "32", "--steps-per-block", "32", "--limit-per-op", "2", "--batch-size", "64",
              "--out-dir", "results/decoding_order"])
    R.run("D2", "reasoning-style", [py, "eval/reasoning_style.py"])
    R.run("tables", "make-results", [py, "eval/make_results.py"])
    R.run("status", "status", [py, "scripts/status.py"])

    print("\nChecks")
    status_out = (root / "logs" / "status_0.out").read_text()
    sys.path.insert(0, str(root / "scripts"))
    os.environ.update(PT_BUDGET=PT, MID_BUDGET=MID)
    import status as st
    st.ROOT, st.queued_jobs = root, lambda: {}
    done = {}
    for j in st.JOBS:
        done[j["id"]] = st.status(j, done, {}) == "done"
    expected = [j["id"] for j in st.JOBS if j["part"] in "BCD" and not j["optional"] and j["id"] != "C3:check"]
    missing = [i for i in expected if not done[i]]
    R.check(not missing, f"status.py marks every part B/C/D job done ({len(expected)} jobs)" + (f"; not done: {missing}" if missing else ""))
    R.check("rl-ptar-check" not in status_out or not done["C3:check"], "C3:check (GPU-only) is correctly not marked done")
    main_md = (root / "results/paper/main_table.md").read_text()
    for label in ["AR · Base", "MDLM · Base", "AR · Mid-train op 11–14", "MDLM · Mid-train op 11–14",
                  "AR · GRPO op 11–14", "AR · GRPO (small) op 11–14", "MDLM · GRPO (small) op 11–14", "Best constant guess"]:
        R.check(label in main_md, f"main_table.md has '{label}'")
    rand_md = root / "results/paper_random/main_table.md"
    R.check(rand_md.exists() and "MDLM · Base" in rand_md.read_text(), "random test set gets its own tables (paper_random/)")
    reason = (root / "results/paper/reasoning_table.md").read_text()
    R.check("MDLM · GRPO (small) op 11–14" in reason and "AR · Mid-train op 11–14" in reason, "reasoning_table.md covers the matched models")
    order_md = root / "results/paper/decoding_order_table.md"
    R.check(order_md.exists() and order_md.read_text().count("one block") >= 3, "decoding_order_table.md has the 3 one-block MDLM runs")
    for fig in ["fig_accuracy_by_op.png", "fig_process_by_op.png", "fig_decoding_order.png"]:
        R.check((root / "results/paper" / fig).exists(), f"figure {fig} written")
    R.check((root / "results/paper/answer_type_table.md").exists(), "answer_type_table.md written")

    print(f"\n{'Rehearsal passed' if not R.failures else f'{len(R.failures)} check(s) failed'} in {(time.time() - t0) / 60:.1f} min.")
    if args.keep or R.failures:
        print(f"Copy kept at {root}")
    else:
        shutil.rmtree(tmp)
    sys.exit(1 if R.failures else 0)


if __name__ == "__main__":
    main()
