"""Report figures in the style of Zhang, Neubig, and Yue (https://arxiv.org/abs/2512.07783).

    python viz/plot_figures.py <runs_dir> <results_dir> [<results_dir> ...]

<runs_dir> holds the 10B-token GRPO run directories (for their training logs), and each
<results_dir> holds generations*/, graph_*/, and passk*/ folders. Figures are written to
viz/figures/ as PDF and PNG; runs without results are left out.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from common import gold_answer, load_test_set, pred_answer

OUT = ROOT / "viz/figures"
RUNS, RESULTS = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
TEST_SET = load_test_set()

# Band titles as the paper writes them, with the keys used in the result files.
BANDS = [("ID (op=2-10)", "ID (2-10)", range(2, 11)),
         ("OOD-edge (op=11-14)", "edge (11-14)", range(11, 15)),
         ("OOD-hard (op=15-20)", "hard (15-20)", range(15, 21))]

# The Okabe-Ito colors of the paper's figures.
BLACK, BLUE, ORANGE, GREEN, RED = "#000000", "#0072B2", "#E69F00", "#009E73", "#D55E00"
RANGES = ["7-10", "9-12", "11-14", "17-20"]
# label: (color, marker, line style)
SWEEP = {"Base": (BLACK, "o", "-"), "RL op=7-10": (BLUE, "s", "-"),
         "RL op=9-12": (ORANGE, "^", "-"), "RL op=11-14": (GREEN, "D", "-"),
         "RL op=17-20": (RED, "v", "-")}
STAGES = {"Base": (BLACK, "o", "-"), "RL op=11-14": (GREEN, "D", "-"),
          "Mid": (ORANGE, "^", "--"), "Mid + RL op=11-14": (BLUE, "s", "-"),
          "Mid + RL op=15-18": (RED, "v", "-")}

# architecture: (pretrained run, GRPO runs by data range, mid-training run suffix)
ARCHITECTURES = {
    "AR": ("own_pt_fixed", {r: f"grpo_op{r}_ar" for r in RANGES} | {"11-14": "grpo_ar"}, "ar"),
    "Mamba-2": ("mamba2_tied_pt", {r: f"grpo_op{r}_mamba2_tied" for r in RANGES}, "mamba2"),
    "LLaDA": ("llada_pt", {r: f"grpo_op{r}_llada" for r in RANGES} | {"11-14": "grpo_llada"},
              "llada")}
SWEEP_RUNS = {arch: {"Base": base} | {f"RL op={r}": grpo[r] for r in RANGES}
              for arch, (base, grpo, _) in ARCHITECTURES.items()}
STAGE_RUNS = {arch: {"Base": base, "RL op=11-14": grpo["11-14"], "Mid": f"mid_{key}",
                     "Mid + RL op=11-14": f"mid_grpo_{key}",
                     "Mid + RL op=15-18": f"mid_grpo15-18_{key}"}
              for arch, (base, grpo, key) in ARCHITECTURES.items()}

# The matched pair at 1B tokens trains on one RL range, with the small GRPO batch.
SMALL_STAGES = {"Base": "base", "Mid": "mid-op11-14", "RL op=11-14": "grpo-small-op11-14",
                "Mid + RL op=11-14": "mid-grpo-small-op11-14"}
SMALL_RUNS = {f"{arch.upper()} (1B)": {label: f"{arch}-100m-pt1B_{stage}"
                                       for label, stage in SMALL_STAGES.items()}
              for arch in ("ar", "mdlm")}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelweight": "bold",
    "figure.titleweight": "bold", "figure.titlesize": 11, "legend.frameon": False,
    "axes.grid": True, "grid.linestyle": "--", "grid.linewidth": 0.5, "grid.alpha": 0.5,
    "axes.axisbelow": True, "lines.linewidth": 1.4, "lines.markersize": 4,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 200})


def find(pattern):
    """Files matching pattern in the result directories, for the original test set only."""
    return [path for root in RESULTS for path in sorted(root.glob(pattern))
            if path.exists()
            and not any(skip in str(path) for skip in ("_random", "ablation"))]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def mean_by_op(ops_and_scores):
    scores = {}
    for op, score in ops_and_scores:
        scores.setdefault(int(op), []).append(score)
    return {op: 100 * sum(s) / len(s) for op, s in scores.items()}


def answer_accuracy(run):
    """{op: greedy answer accuracy in percent}, or None when the run has no generations."""
    for path in find(f"generations*/{run}.jsonl"):
        rows = read_jsonl(path)
        # Problem ids repeat, so generations are matched to the test set by position.
        if [r["op"] for r in rows] == [e["op"] for e in TEST_SET]:
            return mean_by_op((e["op"], pred_answer(r["gen_solution_answer"])
                               == gold_answer(e["solution"])) for r, e in zip(rows, TEST_SET))
    return None


def strict_accuracy(run):
    for path in find(f"graph_*/graph_results/{run}_generations.jsonl.graph_results.jsonl"):
        return mean_by_op((r["op"], r["perfect"]) for r in read_jsonl(path))
    # Runs scored on the other branch are listed per operation count in a long-format table.
    for path in find("paper/reasoning_long.csv"):
        with open(path) as f:
            scores = {int(r["band_or_op"]): 100 * float(r["value"]) for r in csv.DictReader(f)
                      if r["model"] == run and r["scope"] == "op"
                      and r["metric"] == "process_perfect"}
        if scores:
            return scores
    return None


def band_mean(by_op, ops):
    return sum(by_op[op] for op in ops) / len(ops)


def constant_guess():
    """{op: accuracy of always giving the most common answer of that op}."""
    answers = {}
    for e in TEST_SET:
        answers.setdefault(e["op"], []).append(gold_answer(e["solution"]))
    return {op: 100 * Counter(a).most_common(1)[0][1] / len(a) for op, a in answers.items()}


def finish(fig, axes, name, columns):
    """Shared legend below the panels, then write both file formats."""
    handles = {}
    for ax in axes.flat:
        handles.update({label: handle for handle, label in zip(*ax.get_legend_handles_labels())})
    fig.tight_layout()
    # A grid with an unused cell holds the legend there; otherwise it goes below the panels.
    spare = [ax for ax in axes.flat if not ax.get_visible()]
    if spare:
        box = spare[0].get_position()
        fig.legend(handles.values(), handles.keys(), loc="center",
                   bbox_to_anchor=(box.x0 + box.width / 2, box.y0 + box.height / 2))
    else:
        fig.legend(handles.values(), handles.keys(), loc="upper center",
                   bbox_to_anchor=(0.5, 0.01), ncol=columns)
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{suffix}")
    plt.close(fig)
    print(f"[figures] {name}")


def plot_by_op(name, title, runs_by_panel, styles, size=None):
    rows = -(-len(runs_by_panel) // 3)
    fig, axes = plt.subplots(rows, 3, figsize=size or (10, 2.7 * rows), sharey=True, squeeze=False)
    guess = constant_guess()
    for ax, (panel, runs) in zip(axes.flat, runs_by_panel.items()):
        for label, run in runs.items():
            by_op = answer_accuracy(run)
            if by_op:
                color, marker, line = styles[label]
                ax.plot(list(by_op), list(by_op.values()), line, color=color, marker=marker,
                        label=label)
        ax.plot(list(guess), list(guess.values()), ":", color="gray", label="Constant guess")
        for boundary in (10.5, 14.5):
            ax.axvline(boundary, color="gray", linewidth=0.8)
        ax.set(title=panel, xticks=range(2, 21, 2), ylim=(-3, 103))
    for ax in list(axes.flat)[len(runs_by_panel):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("pass@1, greedy (%)")
    fig.supxlabel("Task Difficulty (op)", fontsize=9, fontweight="bold")
    if title:
        fig.suptitle(title)
    finish(fig, axes, name, columns=6)


def plot_passk(name, rows):
    """The paper's Figure 3: pass@k per band, one row per set of RL runs."""
    fig, axes = plt.subplots(len(rows), 3, figsize=(8, 2.3 * len(rows)), squeeze=False)
    for row, (row_label, runs) in zip(axes, rows.items()):
        for label, run in runs.items():
            paths = find(f"passk*/{run}_summary.json")
            if not paths:
                continue
            bands = json.loads(paths[0].read_text())["bands"]
            color, marker, line = SWEEP[label]
            for ax, (_, key, _) in zip(row, BANDS):
                ks = [int(k.split("@")[1]) for k in bands[key] if k.startswith("pass@")]
                ax.plot(range(len(ks)), [100 * bands[key][f"pass@{k}"] for k in ks], line,
                        color=color, marker=marker, label=label)
                ax.set_xticks(range(len(ks)), ks)
        row[0].set_ylabel(f"{row_label}\nperformance (%)")
    for ax, (title, _, _) in zip(axes[0], BANDS):
        ax.set_title(title)
    fig.supxlabel("pass@k", fontsize=9, fontweight="bold")
    finish(fig, axes, name, columns=5)


def plot_bars(name, metrics, groups, styles, guess_line=False):
    """The paper's Figure 7 style: one group of bars per architecture, in a row per band.

    metrics maps a column title to its accuracy function, and groups maps an x tick to {label: run}.
    """
    fig, axes = plt.subplots(3, len(metrics), figsize=(6 * len(metrics), 7), sharey="row",
                             squeeze=False)
    width = 0.8 / len(styles)
    guess = constant_guess()
    for column, (metric, accuracy) in zip(axes.T, metrics.items()):
        for x, runs in enumerate(groups.values()):
            for i, (label, run) in enumerate(runs.items()):
                by_op = accuracy(run)
                if not by_op:
                    continue
                for ax, (_, _, ops) in zip(column, BANDS):
                    bar = ax.bar(x + (i - (len(styles) - 1) / 2) * width,
                                 band_mean(by_op, ops), width, color=styles[label][0],
                                 label=label)
                    ax.bar_label(bar, fmt="%.0f", fontsize=6, padding=1)
        for ax, (_, _, ops) in zip(column, BANDS):
            ax.set_xticks(range(len(groups)), groups)
            ax.grid(axis="x", visible=False)
            ax.margins(y=0.15)
            # The constant guess has no process to verify, so its line marks answer accuracy only.
            if guess_line and accuracy is answer_accuracy:
                ax.axhline(band_mean(guess, ops), color="gray", linestyle=":",
                           label="Constant guess")
        column[0].set_title(f"{metric} pass@1 (greedy, k=1)")
    for ax, (title, _, _) in zip(axes[:, 0], BANDS):
        ax.set_ylabel(f"{title}\n(%)")
    for ax in axes.flat:
        ax.set_ylim(bottom=0)
    finish(fig, axes, name, columns=6)


def plot_rewards(name):
    """The paper's reward dynamics: training reward per GRPO step."""
    # panel: {RL range: training log}
    logs = {arch: {r: RUNS / f"grpo_op{r}" / directory / "log.jsonl" for r in RANGES}
            for arch, directory in [("AR (10B)", "ar"), ("Mamba-2 (10B)", "mamba2_tied"),
                                    ("LLaDA (10B)", "llada")]}
    logs["MDLM (1B)"] = {"11-14": path for root in RESULTS for path in root.parent.glob(
        "saves/grpo/mdlm-100m-pt1B_grpo-small-op11-14/train_log.jsonl")}
    fig, axes = plt.subplots(1, len(logs), figsize=(12, 2.7), sharey=True, squeeze=False)
    for ax, (panel, runs) in zip(axes.flat, logs.items()):
        for r, path in runs.items():
            if path.exists():
                log = read_jsonl(path)
                ax.plot([s["step"] for s in log], [100 * s["reward"] for s in log],
                        color=SWEEP[f"RL op={r}"][0], linewidth=1, label=f"RL op={r}")
        ax.set_title(panel)
    axes[0, 0].set_ylabel("reward (%)")
    fig.supxlabel("GRPO step", fontsize=9, fontweight="bold")
    finish(fig, axes, name, columns=4)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stage_panels = {f"{arch} (10B)": runs for arch, runs in STAGE_RUNS.items()} | SMALL_RUNS
    plot_by_op("fig_stages_by_op", "Greedy Accuracy across Training Stages", stage_panels, STAGES)
    # The main body of the report shows only the three 10B-token models, without a title.
    plot_by_op("fig_stages_10b", None,
               {panel: runs for panel, runs in stage_panels.items() if "(10B)" in panel},
               STAGES, size=(7.5, 2.3))
    sweep_panels = ({f"{arch} (10B)": runs for arch, runs in SWEEP_RUNS.items()}
                    | {panel: {label: runs[label] for label in ("Base", "RL op=11-14")}
                       for panel, runs in SMALL_RUNS.items()})
    plot_by_op("fig_rl_sweep_by_op", "Greedy Accuracy under Different RL Data Ranges",
               sweep_panels, SWEEP)
    released = {"Base": "ar-100m_base"} | {f"RL op={r}": f"ar-100m_rl-op{r}" for r in RANGES}
    reproduced = ({"Base": "ar-100m_base"}
                  | {f"RL op={r}": f"ar-100m_grpo-op{r}" for r in RANGES})
    plot_passk("fig_passk", {"Released": released, "Our GRPO": reproduced})
    metrics = {"Answer-only": answer_accuracy, "Strict": strict_accuracy}
    plot_bars("fig_answer_vs_strict", metrics, stage_panels, STAGES, guess_line=True)
    plot_bars("fig_ar_vs_mdlm_1b", metrics,
              {panel.split()[0]: runs for panel, runs in SMALL_RUNS.items()},
              {label: STAGES[label] for label in SMALL_STAGES}, guess_line=True)
    plot_rewards("fig_grpo_reward")


if __name__ == "__main__":
    main()
