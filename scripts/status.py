"""Where is the pipeline? Checks every job in RUN_ALL.md and prints what is done, running, ready to submit
(with the exact command) and waiting on something else. Plain Python, no environment needed.

    python scripts/status.py                 # everything except optional jobs
    python scripts/status.py --optional      # also the optional extrapolation sweep (RUN_ALL.md part E)
    python scripts/status.py --part B        # one part only
    python scripts/status.py --ready         # only the commands that can be submitted now

A job counts as done when all its outputs exist (or, for checks that leave no files behind, when its log
under logs/ contains its success line). Running/queued jobs are read from `squeue -u $USER` by job name.
"""
import argparse
import glob
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SB = "scripts/person_b/rl_gpu.sbatch"
PT = os.environ.get("PT_BUDGET", "1B")     # pretraining budget used throughout RUN_ALL.md
MID = os.environ.get("MID_BUDGET", "250M")  # mid-training budget (scripts/rehearsal.py uses tiny ones)
RANGES = ["op7-10", "op9-12", "op11-14", "op17-20"]
RELEASED = ["ar-100m_base", "ar-100m_rl-op7-10", "ar-100m_rl-op9-12", "ar-100m_rl-op11-14", "ar-100m_rl-op17-20"]


def J(id, part, where, what, outputs=(), deps=(), cmd="", job=None, log_ok=None, optional=False):
    return dict(id=id, part=part, where=where, what=what, outputs=list(outputs), deps=list(deps), cmd=cmd,
                job=job, log_ok=log_ok, optional=optional)


def grpo_final(name):
    return f"saves/grpo/{name}/final/config.json"


def gen(name, ts):
    return f"results/generations{'' if ts == 'first100' else '_' + ts}/{name}.jsonl"


JOBS = [
    # ---------------------------------------------------------------- part A: GRPO on the released AR model
    J("1", "A", "login", "Build RL environment (.venv-rl)", [".venv-rl/bin/python"],
      cmd="bash scripts/person_b/setup_env.sh"),
    J("2", "A", "login", "Download RL data + base checkpoint",
      ["data/composition/heldout/op20-50k.jsonl", "data/composition/val/op20-200.jsonl",
       "ckpt/id2-10_0.2easy_0.3medium_0.5hard/base/model.safetensors"], ["1"],
      cmd="source .venv-rl/bin/activate && python scripts/person_b/prepare_data.py && deactivate"),
    J("eval-env", "A", "login", "Eval environment + released checkpoints (hpc/setup.sh)",
      [".venv/bin/python"] + [f"ckpt/id2-10_0.2easy_0.3medium_0.5hard/{s}/model.safetensors"
                               for s in ["base"] + [f"rl/{r}_uniform" for r in RANGES]],
      cmd="bash hpc/setup.sh"),
    J("3", "A", "gpu", "GRPO smoke test", [grpo_final("smoke_test")], ["2"], job="smoke", log_ok="Smoke test passed",
      cmd=f"sbatch --job-name=smoke --time=01:00:00 {SB} scripts/person_b/smoke_test.sh"),
    J("4", "A", "gpu", "pass@k, released checkpoints", [f"results/passk/{m}_summary.json" for m in RELEASED],
      ["3", "eval-env"], job="passk-released",
      cmd=f"sbatch --job-name=passk-released --time=12:00:00 {SB} python eval/passk.py " + " ".join(RELEASED)),
    *[J(f"5:{r}", "A", "gpu", f"GRPO on released base, {r}", [grpo_final(f"ar-100m_grpo-{r}")], ["3"], job=f"rl-{r}",
        cmd=f"sbatch --job-name=rl-{r} {SB} scripts/person_b/run_rl.sh {r}") for r in RANGES],
    J("6:eval", "A", "gpu", "Greedy eval of our GRPO runs", [gen(f"ar-100m_grpo-{r}", "first100") for r in RANGES],
      [f"5:{r}" for r in RANGES] + ["eval-env"], job="eval-grpo",
      cmd="sbatch --job-name=eval-grpo hpc/gpu.slurm eval/evaluate.py " + " ".join(
          f"ar-100m_grpo-{r}=saves/grpo/ar-100m_grpo-{r}/final" for r in RANGES)),
    J("6:passk", "A", "gpu", "pass@k of our GRPO runs", [f"results/passk_grpo/ar-100m_grpo-{r}_summary.json" for r in RANGES],
      [f"5:{r}" for r in RANGES], job="passk-grpo",
      cmd=f"sbatch --job-name=passk-grpo --time=12:00:00 {SB} python eval/passk.py " + " ".join(
          f"ar-100m_grpo-{r}=saves/grpo/ar-100m_grpo-{r}/final" for r in RANGES) + " --out-dir results/passk_grpo"),
    J("6b:released", "A", "gpu", "Greedy eval, released checkpoints, random test set",
      [gen(m, "random") for m in RELEASED], ["eval-env"], job="eval-released-random",
      cmd="TEST_SET=random sbatch --job-name=eval-released-random hpc/gpu.slurm eval/evaluate.py"),
    J("6b:passk-released", "A", "gpu", "pass@k, released checkpoints, random test set",
      [f"results/passk_random/{m}_summary.json" for m in RELEASED], ["3", "eval-env"], job="passk-released-random",
      cmd=f"TEST_SET=random sbatch --job-name=passk-released-random --time=12:00:00 {SB} python eval/passk.py "
          + " ".join(RELEASED)),
    J("6b:grpo", "A", "gpu", "Greedy eval of our GRPO runs, random test set",
      [gen(f"ar-100m_grpo-{r}", "random") for r in RANGES], [f"5:{r}" for r in RANGES] + ["eval-env"],
      job="eval-grpo-random",
      cmd="TEST_SET=random sbatch --job-name=eval-grpo-random hpc/gpu.slurm eval/evaluate.py " + " ".join(
          f"ar-100m_grpo-{r}=saves/grpo/ar-100m_grpo-{r}/final" for r in RANGES)),
    J("6b:passk-grpo", "A", "gpu", "pass@k of our GRPO runs, random test set",
      [f"results/passk_grpo_random/ar-100m_grpo-{r}_summary.json" for r in RANGES], [f"5:{r}" for r in RANGES],
      job="passk-grpo-random",
      cmd=f"TEST_SET=random sbatch --job-name=passk-grpo-random --time=12:00:00 {SB} python eval/passk.py " + " ".join(
          f"ar-100m_grpo-{r}=saves/grpo/ar-100m_grpo-{r}/final" for r in RANGES) + " --out-dir results/passk_grpo_random"),
    # ---------------------------------------------------------------- part B: matched pretraining
    J("B1", "B", "login", "Download pretraining data", ["data/pretrain_raw/op10.jsonl"], ["1"],
      cmd=f"source .venv-rl/bin/activate && python pretrain/prepare_data.py download --budget {PT} && deactivate"),
    J("B2", "B", "cpu", "Tokenize + pack pretraining data", [f"data/pretrain/composition_{PT}/meta.json"], ["B1"],
      job="pt-data", cmd=f"sbatch --job-name=pt-data scripts/pretrain/cpu.sbatch python pretrain/prepare_data.py build --budget {PT}"),
    J("B3", "B", "gpu", "Pretraining check (self-tests + 20 steps each)", deps=["B2"], job="pt-check",
      log_ok="Pretraining check passed",
      cmd=f"sbatch --job-name=pt-check --time=01:00:00 {SB} scripts/pretrain/check.sh {PT}"),
    *[J(f"B4:{s}", "B", "gpu", f"Pretrain {s.upper()}", [f"saves/pretrain/{s}-100m-pt{PT}/final/config.json"], ["B3"],
        job=f"pt-{s}", cmd=f"sbatch --job-name=pt-{s} {SB} scripts/pretrain/run_pretrain.sh {s} {PT}")
      for s in ("ar", "mdlm")],
    *[J(f"B5:ar-{ts}", "B", "gpu", f"Eval matched AR ({ts})", [gen(f"ar-100m-pt{PT}_base", ts)], ["B4:ar", "eval-env"],
        job=f"eval-pt-ar-{ts}", cmd=f"TEST_SET={ts} sbatch --job-name=eval-pt-ar-{ts} hpc/gpu.slurm eval/evaluate.py "
                                    f"ar-100m-pt{PT}_base=saves/pretrain/ar-100m-pt{PT}/final")
      for ts in ("first100", "random")],
    *[J(f"B5:mdlm-{ts}", "B", "gpu", f"Eval matched MDLM ({ts})", [gen(f"mdlm-100m-pt{PT}_base", ts)], ["B4:mdlm"],
        job=f"eval-pt-mdlm-{ts}", cmd=f"TEST_SET={ts} sbatch --job-name=eval-pt-mdlm-{ts} --time=06:00:00 {SB} "
                                      f"python eval/evaluate_mdlm.py mdlm-100m-pt{PT}_base=saves/pretrain/mdlm-100m-pt{PT}/final")
      for ts in ("first100", "random")],
    # ---------------------------------------------------------------- part C: post-training
    J("C1:download", "C", "login", "Download mid-training data", ["data/pretrain_raw/op14.jsonl"], ["1"],
      cmd=f"source .venv-rl/bin/activate && python pretrain/prepare_data.py download --mix mid11-14 --budget {MID} && deactivate"),
    J("C1:build", "C", "cpu", "Build mid-training data", [f"data/pretrain/composition_mid11-14_{MID}/meta.json"], ["C1:download"],
      job="mid-data", cmd=f"sbatch --job-name=mid-data scripts/pretrain/cpu.sbatch python pretrain/prepare_data.py build --mix mid11-14 --budget {MID}"),
    *[J(f"C2:{s}", "C", "gpu", f"Mid-train {s.upper()} on op 11-14", [f"saves/pretrain/{s}-100m-pt{PT}-mid11-14/final/config.json"],
        [f"B4:{s}", "C1:build"], job=f"mid-{s}", cmd=f"sbatch --job-name=mid-{s} {SB} scripts/pretrain/run_midtrain.sh {s} {PT} {MID}")
      for s in ("ar", "mdlm")],
    J("C3:check", "C", "gpu", "verl check on our own AR checkpoint (2 GRPO steps)", deps=["B4:ar", "2"], job="rl-ptar-check",
      log_ok="[merge] done", cmd=f"sbatch --job-name=rl-ptar-check --time=01:00:00 --export=ALL,MODEL_PATH=saves/pretrain/ar-100m-pt{PT}/final,"
                                 f"RUN_NAME=check_ptar,SIZE=small {SB} scripts/person_b/run_rl.sh op11-14 trainer.total_training_steps=2 "
                                 f"trainer.val_before_train=False trainer.test_freq=-1"),
    J("C3:paper", "C", "gpu", "GRPO on matched AR, paper size", [grpo_final(f"ar-100m-pt{PT}_grpo-op11-14")], ["C3:check"],
      job="rl-ptar", cmd=f"sbatch --job-name=rl-ptar --export=ALL,MODEL_PATH=saves/pretrain/ar-100m-pt{PT}/final,"
                         f"RUN_NAME=ar-100m-pt{PT}_grpo-op11-14 {SB} scripts/person_b/run_rl.sh op11-14"),
    J("C3:small", "C", "gpu", "GRPO on matched AR, small size", [grpo_final(f"ar-100m-pt{PT}_grpo-small-op11-14")], ["C3:check"],
      job="rl-ptar-small", cmd=f"sbatch --job-name=rl-ptar-small --export=ALL,MODEL_PATH=saves/pretrain/ar-100m-pt{PT}/final,"
                               f"RUN_NAME=ar-100m-pt{PT}_grpo-small-op11-14,SIZE=small {SB} scripts/person_b/run_rl.sh op11-14"),
    J("C4:check", "C", "gpu", "diffu-GRPO check (2 steps)", deps=["B4:mdlm", "2"], job="rl-mdlm-check",
      log_ok="step 2/2", cmd=f"sbatch --job-name=rl-mdlm-check --time=01:00:00 {SB} scripts/pretrain/run_diffu_grpo.sh "
                             f"op11-14 {PT} --steps 2 --out saves/grpo/check_mdlm"),
    J("C4", "C", "gpu", "diffu-GRPO on matched MDLM (small size)", [grpo_final(f"mdlm-100m-pt{PT}_grpo-small-op11-14")],
      ["C4:check"], job="rl-mdlm", cmd=f"sbatch --job-name=rl-mdlm {SB} scripts/pretrain/run_diffu_grpo.sh op11-14 {PT}"),
    *[J(f"C5:ar-{ts}", "C", "gpu", f"Eval post-trained AR ({ts})",
        [gen(f"ar-100m-pt{PT}_{s}", ts) for s in ("mid-op11-14", "grpo-op11-14", "grpo-small-op11-14")],
        ["C2:ar", "C3:paper", "C3:small", "eval-env"], job=f"eval-post-ar-{ts}",
        cmd=f"TEST_SET={ts} sbatch --job-name=eval-post-ar-{ts} hpc/gpu.slurm eval/evaluate.py "
            f"ar-100m-pt{PT}_mid-op11-14=saves/pretrain/ar-100m-pt{PT}-mid11-14/final "
            f"ar-100m-pt{PT}_grpo-op11-14=saves/grpo/ar-100m-pt{PT}_grpo-op11-14/final "
            f"ar-100m-pt{PT}_grpo-small-op11-14=saves/grpo/ar-100m-pt{PT}_grpo-small-op11-14/final")
      for ts in ("first100", "random")],
    *[J(f"C5:mdlm-{ts}", "C", "gpu", f"Eval post-trained MDLM ({ts})",
        [gen(f"mdlm-100m-pt{PT}_{s}", ts) for s in ("mid-op11-14", "grpo-small-op11-14")],
        ["C2:mdlm", "C4"], job=f"eval-post-mdlm-{ts}",
        cmd=f"TEST_SET={ts} sbatch --job-name=eval-post-mdlm-{ts} --time=12:00:00 {SB} python eval/evaluate_mdlm.py "
            f"mdlm-100m-pt{PT}_mid-op11-14=saves/pretrain/mdlm-100m-pt{PT}-mid11-14/final "
            f"mdlm-100m-pt{PT}_grpo-small-op11-14=saves/grpo/mdlm-100m-pt{PT}_grpo-small-op11-14/final")
      for ts in ("first100", "random")],
    # ---------------------------------------------------------------- part D: reasoning style
    *[J(f"D1:{name}", "D", "gpu", f"Decoding-order study, {name}", [f"results/decoding_order/{name}.jsonl"], [dep],
        job=f"order-{name}", cmd=f"sbatch --job-name=order-{name} --time=12:00:00 {SB} python eval/evaluate_mdlm.py "
                                 f"{name}={path} --block-length 1536 --steps-per-block 1536 --limit-per-op 20 "
                                 f"--batch-size 32 --out-dir results/decoding_order")
      for name, path, dep in [(f"mdlm-100m-pt{PT}_base", f"saves/pretrain/mdlm-100m-pt{PT}/final", "B4:mdlm"),
                              (f"mdlm-100m-pt{PT}_mid-op11-14", f"saves/pretrain/mdlm-100m-pt{PT}-mid11-14/final", "C2:mdlm"),
                              (f"mdlm-100m-pt{PT}_grpo-small-op11-14", f"saves/grpo/mdlm-100m-pt{PT}_grpo-small-op11-14/final", "C4")]],
    J("D2", "D", "laptop", "Reasoning-style analysis (rerun whenever results change)", ["results/paper/reasoning_table.md"],
      cmd="python eval/reasoning_style.py"),
]

# ---------------------------------------------------------------- part E (optional): extrapolation sweep
_E = [J("E1:download", "E", "login", "Download op 9-12 mid-training data", ["data/pretrain_raw/op12.jsonl"], ["1"],
        cmd=f"source .venv-rl/bin/activate && python pretrain/prepare_data.py download --mix mid9-12 --budget {MID} && deactivate"),
      J("E1:build", "E", "cpu", "Build op 9-12 mid-training data", [f"data/pretrain/composition_mid9-12_{MID}/meta.json"],
        ["E1:download"], job="mid912-data",
        cmd=f"sbatch --job-name=mid912-data scripts/pretrain/cpu.sbatch python pretrain/prepare_data.py build --mix mid9-12 --budget {MID}")]
for s in ("ar", "mdlm"):
    _E.append(J(f"E2:{s}", "E", "gpu", f"Mid-train {s.upper()} on op 9-12", [f"saves/pretrain/{s}-100m-pt{PT}-mid9-12/final/config.json"],
                [f"B4:{s}", "E1:build"], job=f"mid912-{s}",
                cmd=f"sbatch --job-name=mid912-{s} {SB} scripts/pretrain/run_midtrain.sh {s} {PT} {MID} mid9-12"))
for r in [x for x in RANGES if x != "op11-14"]:
    _E.append(J(f"E3:ar-{r}", "E", "gpu", f"GRPO (small) on matched AR, {r}", [grpo_final(f"ar-100m-pt{PT}_grpo-small-{r}")],
                ["C3:check"], job=f"rl-ptar-small-{r}",
                cmd=f"sbatch --job-name=rl-ptar-small-{r} --export=ALL,MODEL_PATH=saves/pretrain/ar-100m-pt{PT}/final,"
                    f"RUN_NAME=ar-100m-pt{PT}_grpo-small-{r},SIZE=small {SB} scripts/person_b/run_rl.sh {r}"))
    _E.append(J(f"E3:mdlm-{r}", "E", "gpu", f"diffu-GRPO (small) on matched MDLM, {r}", [grpo_final(f"mdlm-100m-pt{PT}_grpo-small-{r}")],
                ["C4:check"], job=f"rl-mdlm-{r}",
                cmd=f"sbatch --job-name=rl-mdlm-{r} {SB} scripts/pretrain/run_diffu_grpo.sh {r} {PT}"))
_E_AR = [f"ar-100m-pt{PT}_mid-op9-12=saves/pretrain/ar-100m-pt{PT}-mid9-12/final"] + [
    f"ar-100m-pt{PT}_grpo-small-{r}=saves/grpo/ar-100m-pt{PT}_grpo-small-{r}/final" for r in RANGES if r != "op11-14"]
_E_MDLM = [f"mdlm-100m-pt{PT}_mid-op9-12=saves/pretrain/mdlm-100m-pt{PT}-mid9-12/final"] + [
    f"mdlm-100m-pt{PT}_grpo-small-{r}=saves/grpo/mdlm-100m-pt{PT}_grpo-small-{r}/final" for r in RANGES if r != "op11-14"]
for ts in ("first100", "random"):
    _E.append(J(f"E4:ar-{ts}", "E", "gpu", f"Eval sweep, AR ({ts})", [gen(a.split("=")[0], ts) for a in _E_AR],
                ["E2:ar"] + [f"E3:ar-{r}" for r in RANGES if r != "op11-14"] + ["eval-env"], job=f"eval-sweep-ar-{ts}",
                cmd=f"TEST_SET={ts} sbatch --job-name=eval-sweep-ar-{ts} hpc/gpu.slurm eval/evaluate.py " + " ".join(_E_AR)))
    _E.append(J(f"E4:mdlm-{ts}", "E", "gpu", f"Eval sweep, MDLM ({ts})", [gen(a.split("=")[0], ts) for a in _E_MDLM],
                ["E2:mdlm"] + [f"E3:mdlm-{r}" for r in RANGES if r != "op11-14"], job=f"eval-sweep-mdlm-{ts}",
                cmd=f"TEST_SET={ts} sbatch --job-name=eval-sweep-mdlm-{ts} --time=24:00:00 {SB} python eval/evaluate_mdlm.py "
                    + " ".join(_E_MDLM)))
JOBS += [dict(j, optional=True) for j in _E]


def queued_jobs():
    try:
        out = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%j|%T"],
                             capture_output=True, text=True, timeout=20)
        return {line.split("|")[0]: line.split("|")[1] for line in out.stdout.splitlines() if "|" in line}
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None  # not on the cluster


def log_says(job, text):
    for path in sorted(glob.glob(str(ROOT / "logs" / f"{job}_*.out")), reverse=True):
        try:
            if text in Path(path).read_text(errors="ignore"):
                return True
        except OSError:
            pass
    return False


def status(j, done, queue):
    if j["outputs"] and all((ROOT / o).exists() for o in j["outputs"]):
        return "done"
    if j["log_ok"] and j["job"] and log_says(j["job"], j["log_ok"]):
        return "done"
    if queue and j["job"] in queue:
        return queue[j["job"]].lower()  # running / pending
    if all(done.get(d) for d in j["deps"]):
        return "ready"
    return "waiting"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--optional", action="store_true", help="include the optional part E sweep")
    ap.add_argument("--part", help="only this part (A, B, C, D, E)")
    ap.add_argument("--ready", action="store_true", help="only print commands that can be submitted now")
    args = ap.parse_args()
    queue = queued_jobs()
    done, states = {}, {}
    for j in JOBS:  # deps always come earlier in JOBS, so one pass is enough
        states[j["id"]] = status(j, done, queue)
        done[j["id"]] = states[j["id"]] == "done"
    icon = {"done": "[done]   ", "running": "[running]", "pending": "[queued] ", "ready": "[ready]  ", "waiting": "[waiting]"}
    shown = [j for j in JOBS if (args.optional or not j["optional"] or args.part == "E")
             and (not args.part or j["part"] == args.part.upper())]
    if queue is None:
        print("(squeue not available: running/queued jobs are not detected)\n")
    part = None
    for j in shown:
        s = states[j["id"]]
        if args.ready and s != "ready":
            continue
        if j["part"] != part and not args.ready:
            part = j["part"]
            print(f"\n=== Part {part}{' (optional)' if part == 'E' else ''}")
        print(f"{icon.get(s, '         ')} {j['id']:<18} {j['what']}  [{j['where']}]" + ("" if s != "waiting" else
              "  needs: " + ", ".join(d for d in j["deps"] if not done.get(d))))
        if s == "ready":
            print(f"     $ {j['cmd']}")
    counts = {k: sum(states[j['id']] == k for j in shown) for k in icon}
    print("\n" + "  ".join(f"{k}: {v}" for k, v in counts.items() if v))
    if not args.optional and args.part != "E":
        print("Optional extrapolation sweep (part E) hidden; add --optional to include it.")


if __name__ == "__main__":
    main()
