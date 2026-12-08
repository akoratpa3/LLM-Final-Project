"""Build the paper's results tables and figures from every result file in results/.

Runs anywhere (a laptop is fine): it only reads committed result files, no GPU or torch needed.
Re-run it whenever new results are pulled; new models show up automatically.

    python eval/make_results.py                 # tables + figures for every test set that has results
    python eval/make_results.py --no-figures    # tables only (no matplotlib needed)
    python eval/make_results.py --test-set random

There are two test sets (see eval/common.py): results from folders whose name ends in "_random"
(results/generations_random/, results/passk_random/, ...) were scored on test_set_random.jsonl and go
to results/paper_random/; everything else was scored on test_set_final.jsonl and goes to results/paper/.

Reads
  results/generations*/summary_*.json     greedy pass@1 per band   (eval/evaluate.py)
  results/generations*/<model>.jsonl      greedy generations, re-scored per op for the by-op figure
  results/passk*/<model>_summary.json     pass@k per band and op   (eval/passk.py)

Writes to results/paper/
  main_table.md / .tex        greedy pass@1 per band, 95% Wilson CI, change vs that family's base model,
                              and a "best constant guess" reference row (see constant_guess)
  answer_type_table.md        greedy accuracy split by answer type: small answers (1-4) vs. all others
  passk_table.md / .tex       pass@1 / pass@8 / pass@n per band     (when pass@k results exist)
  results_long.csv            every number above in one tidy table (model, metric, band/op, value, ...)
  fig_accuracy_by_op.pdf/png  greedy accuracy vs number of operations, one panel per model group
  fig_passk.pdf/png           pass@k vs k for the three bands       (when pass@k results exist)
"""
import argparse
import csv
import json
import math
import re
import textwrap
from pathlib import Path

from common import BANDS, CHECKPOINTS, ROOT, TEST_SETS, gold_answer, pred_answer

RESULTS = ROOT / "results"
OUT = RESULTS / "paper"  # set per test set in main()
BAND_NAMES = list(BANDS)  # "ID (2-10)", "edge (11-14)", "hard (15-20)"
BAND_SHORT = {"ID (2-10)": "ID (op 2–10)", "edge (11-14)": "Edge (op 11–14)", "hard (15-20)": "Hard (op 15–20)"}

# Color follows the RL range (ordered, so an ordinal one-hue ramp: darker = RL on harder problems).
# Validated with the dataviz skill's validator (--ordinal: all checks pass). Base models: gray, dashed.
RANGE_ORDER = ["7-10", "9-12", "11-14", "17-20"]
RANGE_COLORS = {"7-10": "#86b6ef", "9-12": "#3987e5", "11-14": "#1c5cab", "17-20": "#0d366b"}
BASE_COLOR = "#7a7974"
FLOOR_COLOR = "#a8a7a1"  # reference floor: lighter than every series, dotted, no markers
# Our matched-pretraining runs, one categorical color per architecture (first three slots of the
# dataviz reference palette; validated all-pairs, so they stay distinct even when lines cross).
ARCH_COLORS = {"ar": "#2a78d6", "mdlm": "#eb6834", "mamba2": "#1baf7a"}
ARCH_NAMES = {"ar": "AR", "mdlm": "MDLM", "mamba2": "Mamba-2"}
PRETRAIN_GROUP = "Matched models: pretraining & mid-training (ours)"
RL_GROUP = "Matched models: RL (ours)"
# Training stage of a matched model (name suffix after "_"): line style + marker, so stage is never color-only.
STAGES = {"base": ("Base", ":", "o"), "mid": ("Mid-train", "-", "s"),
          "grpo": ("GRPO", "-", "^"), "grpo-small": ("GRPO (small)", "--", "v"),
          "mid-grpo-small": ("Mid-train + GRPO (small)", "-.", "D")}
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# Legends sit on a translucent surface so labels stay legible over lines and band shading.
LEGEND = dict(frameon=True, framealpha=0.9, facecolor="#fcfcfb", edgecolor="none", borderpad=0.4)
BAND_TINTS = {"ID (2-10)": "#ffffff", "edge (11-14)": "#f3f2ee", "hard (15-20)": "#e9e8e3"}


# ----------------------------------------------------------------------------- model metadata
def describe(name):
    """Group, label and RL range for a run name. Unknown names still work (shown under their prefix)."""
    m = re.search(r"op(\d+-\d+)", name)
    rl_range = m.group(1) if m else None
    family = name.split("_")[0]  # e.g. "ar-100m", "mdlm-100m-pt1B"
    pt = re.fullmatch(r"([a-z0-9]+)-(\d+m)-pt(\w+)", family)  # our matched runs: <arch>-<size>-pt<budget>_<stage>
    stage = re.match(r"(base|mid-grpo-small|mid|grpo-small|grpo)\b", name.split("_", 1)[1] if "_" in name else "")
    if pt and stage:
        arch, size, budget = pt.groups()
        stage = stage.group(1)
        label = f"{ARCH_NAMES.get(arch, arch.upper())} · {STAGES[stage][0]}"
        label += f" op {rl_range.replace('-', '–')}" if rl_range else f" ({budget} tokens)"
        return {"group": PRETRAIN_GROUP if stage in ("base", "mid") else RL_GROUP, "family": family,
                "arch": arch, "stage": stage, "range": rl_range, "is_base": stage == "base", "label": label}
    if name in CHECKPOINTS:
        group = f"{family.upper()} · released checkpoints"
    elif "_grpo-" in name:
        group = f"{family.upper()} · our GRPO runs"
    else:
        group = f"{family.upper()} · other"
    if rl_range:
        label = f"RL op {rl_range.replace('-', '–')}"
    elif name.endswith("_base"):
        label = "Base (no RL)"
    else:
        label = name
    return {"group": group, "family": family, "label": label, "range": rl_range, "arch": None, "stage": None,
            "is_base": name.endswith("_base")}


def sort_key(name):
    d = describe(name)
    group_rank = (0 if "released" in d["group"] else 1 if "our GRPO" in d["group"]
                  else 2 if d["group"] == PRETRAIN_GROUP else 3 if d["group"] == RL_GROUP else 4)
    if d["stage"]:  # matched models: architectures side by side, stages in order
        arch_rank = list(ARCH_COLORS).index(d["arch"]) if d["arch"] in ARCH_COLORS else 99
        return (group_rank, "", arch_rank, list(STAGES).index(d["stage"]), name)
    range_rank = -1 if d["is_base"] else RANGE_ORDER.index(d["range"]) if d["range"] in RANGE_ORDER else 99
    return (group_rank, d["family"], 0, range_rank, name)


# ----------------------------------------------------------------------------- loading
def wilson(correct, total, z=1.96):
    """95% Wilson score interval for a binomial proportion."""
    if total == 0:
        return (0.0, 0.0)
    p = correct / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def test_set_of(results_dir):
    """Which test set a results folder was scored on, from its name (see module docstring)."""
    for name in TEST_SETS:
        if name != "first100" and results_dir.name.endswith(f"_{name}"):
            return name
    return "first100"


def result_files(pattern, test_set):
    return [p for p in sorted(RESULTS.glob(pattern)) if test_set_of(p.parent) == test_set]


def load_test_set(test_set):
    with open(ROOT / TEST_SETS[test_set]) as f:
        return [json.loads(line) for line in f]


def load_greedy(test_set):
    """{model: {band: {correct, total, accuracy}}} from every evaluate.py summary file."""
    greedy, sources = {}, {}
    for path in result_files("generations*/summary_*.json", test_set):
        for model, bands in json.loads(path.read_text()).items():
            if not isinstance(bands, dict) or not all(b in bands for b in BAND_NAMES):
                continue
            if model in greedy and greedy[model] != bands:
                print(f"  note: {model} appears in {sources[model]} and {path}; using {path}")
            greedy[model], sources[model] = bands, path.relative_to(ROOT)
    return greedy, sources


SMALL_ANSWERS = {"1", "2", "3", "4"}
ANSWER_TYPES = ["small (1–4)", "other"]


def answer_type(example):
    return ANSWER_TYPES[0] if gold_answer(example["solution"]) in SMALL_ANSWERS else ANSWER_TYPES[1]


def constant_guess(test_rows):
    """Reference floor: accuracy of always answering the single most common answer of each op.
    A model must beat this to show it computes anything; it is high where answers are mostly 1-4."""
    by_op = {}
    for e in test_rows:
        by_op.setdefault(e["op"], []).append(gold_answer(e["solution"]))
    ops = {op: (max(answers.count(a) for a in set(answers)), len(answers)) for op, answers in by_op.items()}
    bands = {b: (sum(ops[o][0] for o in r if o in ops), sum(ops[o][1] for o in r if o in ops)) for b, r in BANDS.items()}
    return {"op": ops, "band": bands}


def load_greedy_by_op(test_set, rows_expected, by_type=None):
    """{model: {op: (correct, total)}} by re-scoring the greedy generation files (one line per problem).
    If by_type (a dict) is given, it is filled with {model: {(band, answer type): (correct, total)}}."""
    by_op = {}
    for path in result_files("generations*/*.jsonl", test_set):
        rows = [json.loads(line) for line in path.open()]
        test_set_rows = rows_expected
        if len(rows) != len(test_set_rows):
            print(f"  skip {path.relative_to(ROOT)}: {len(rows)} lines, test set has {len(test_set_rows)}")
            continue
        # Problem ids are not unique, so generations are matched to the test set by position.
        if any(r["op"] != e["op"] for r, e in zip(rows, test_set_rows)):
            print(f"  skip {path.relative_to(ROOT)}: line order does not match {TEST_SETS[test_set]}")
            continue
        counts, types = {}, {}
        for r, e in zip(rows, test_set_rows):
            ok = pred_answer(r["gen_solution_answer"]) == gold_answer(e["solution"])
            c, t = counts.get(e["op"], (0, 0))
            counts[e["op"]] = (c + ok, t + 1)
            key = (next(b for b, ops in BANDS.items() if e["op"] in ops), answer_type(e))
            c, t = types.get(key, (0, 0))
            types[key] = (c + ok, t + 1)
        model = rows[0].get("model", path.stem)
        by_op[model] = counts
        if by_type is not None:
            by_type[model] = types
    return by_op


def load_passk(test_set):
    """{model: summary} from every passk.py per-model summary."""
    passk = {}
    for path in result_files("passk*/*_summary.json", test_set):
        s = json.loads(path.read_text())
        if "bands" in s and "model" in s and "smoke" not in s["model"]:
            passk[s["model"]] = s
    return passk


# ----------------------------------------------------------------------------- tables
def pct(x):
    return f"{100 * x:.1f}"


def base_of(model, models):
    """The base model of the same family (the reference for the 'change' column)."""
    fam = describe(model)["family"]
    for m in models:
        if describe(m)["family"] == fam and describe(m)["is_base"]:
            return m
    return None


def greedy_table(greedy, floor=None):
    models = sorted(greedy, key=sort_key)
    md = ["| Group | Model | " + " | ".join(BAND_SHORT[b] for b in BAND_NAMES) + " | Δ edge vs base |",
          "|---|---|" + "---|" * len(BAND_NAMES) + "---|"]
    best = {b: max(greedy[m][b]["accuracy"] for m in models) for b in BAND_NAMES}
    tex_rows, last_group = [], None
    for m in models:
        d, cells, tex_cells = describe(m), [], []
        for b in BAND_NAMES:
            s = greedy[m][b]
            lo, hi = wilson(s["correct"], s["total"])
            txt = f"{pct(s['accuracy'])} [{pct(lo)}, {pct(hi)}]"
            cells.append(f"**{txt}**" if s["accuracy"] == best[b] else txt)
            num = pct(s["accuracy"])
            tex_cells.append((f"\\textbf{{{num}}}" if s["accuracy"] == best[b] else num)
                             + f"\\,{{\\scriptsize$\\pm${100 * (hi - lo) / 2:.1f}}}")
        base = base_of(m, models)
        delta = ("—" if base is None or base == m else
                 f"{100 * (greedy[m]['edge (11-14)']['accuracy'] - greedy[base]['edge (11-14)']['accuracy']):+.1f}")
        md.append(f"| {d['group']} | {d['label']} | " + " | ".join(cells) + f" | {delta} |")
        if d["group"] != last_group:
            if last_group is not None:
                tex_rows.append("\\midrule")
            tex_rows.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{tex_escape(d['group'])}}}}} \\\\")
            last_group = d["group"]
        tex_rows.append(f"\\quad {tex_escape(d['label'])} & " + " & ".join(tex_cells)
                        + f" & {delta.replace('—', '--')} \\\\")
    if floor:
        cells = [pct(floor["band"][b][0] / floor["band"][b][1]) for b in BAND_NAMES]
        md.append("| Reference | Best constant guess (most common answer per op) | " + " | ".join(cells) + " | — |")
        tex_rows += ["\\midrule", "\\textit{Best constant guess} & " + " & ".join(cells) + " & -- \\\\"]
    n = {b: greedy[models[0]][b]["total"] for b in BAND_NAMES}
    note = (f"Greedy pass@1 (%) on {TEST_SETS[CURRENT_TEST_SET]} ({n[BAND_NAMES[0]] // 9} problems per op; "
            + ", ".join(f"{BAND_SHORT[b]}: {n[b]}" for b in BAND_NAMES)
            + "). Brackets: 95% Wilson interval. Bold: best in column. "
              "Δ edge: change in edge accuracy vs. the same family's base model, in points. "
              "Best constant guess: always answering each op's most common answer (a floor to beat).")
    tex = "\n".join([
        "% Generated by eval/make_results.py. Requires \\usepackage{booktabs}.",
        "\\begin{table}[t]", "\\centering", "\\small",
        "\\begin{tabular}{l" + "r" * len(BAND_NAMES) + "r}", "\\toprule",
        "Model & " + " & ".join(tex_escape(BAND_SHORT[b]) for b in BAND_NAMES) + " & $\\Delta$ edge \\\\",
        "\\midrule", *tex_rows, "\\bottomrule", "\\end{tabular}",
        f"\\caption{{{tex_escape(note).replace('Brackets: 95\\% Wilson interval', '$\\pm$: half-width of the 95\\% Wilson interval')}}}",
        f"\\label{{tab:main{label_suffix()}}}", "\\end{table}", ""])
    return "\n".join(md) + "\n\n" + note + "\n", tex


def answer_type_table(by_type, test_rows):
    models = sorted(by_type, key=sort_key)
    share = {}
    for e in test_rows:
        b = next(b for b, ops in BANDS.items() if e["op"] in ops)
        s, t = share.get(b, (0, 0))
        share[b] = (s + (answer_type(e) == ANSWER_TYPES[0]), t + 1)
    cols = [(b, ty) for b in BAND_NAMES for ty in ANSWER_TYPES]
    md = ["| Group | Model | " + " | ".join(f"{BAND_SHORT[b]}: {ty}" for b, ty in cols) + " |",
          "|---|---|" + "---|" * len(cols)]
    for m in models:
        d = describe(m)
        cells = []
        for key in cols:
            c, t = by_type[m].get(key, (0, 0))
            cells.append(f"{pct(c / t)} (n={t})" if t else "—")
        md.append(f"| {d['group']} | {d['label']} | " + " | ".join(cells) + " |")
    note = ("Greedy accuracy (%) split by the type of the correct answer. Small answers (1-4) are easy to hit by "
            "chance. Share of problems with small answers: "
            + ", ".join(f"{BAND_SHORT[b]} {pct(share[b][0] / share[b][1])}%" for b in BAND_NAMES if b in share) + ".")
    return "\n".join(md) + "\n\n" + note + "\n"


def passk_table(passk):
    models = sorted(passk, key=sort_key)
    n = max(passk[m]["n_samples"] for m in models)
    ks = [k for k in (1, 8, n) if all(f"pass@{k}" in passk[m]["bands"].get(BAND_NAMES[0], {}) for m in models)]
    ks = sorted(set(ks))
    head = " | ".join(f"{BAND_SHORT[b]} pass@{k}" for b in BAND_NAMES for k in ks)
    md = [f"| Group | Model | {head} |", "|---|---|" + "---|" * (len(BAND_NAMES) * len(ks))]
    tex_rows, last_group = [], None
    for m in models:
        d = describe(m)
        vals = [pct(passk[m]["bands"][b][f"pass@{k}"]) if b in passk[m]["bands"] else "—"
                for b in BAND_NAMES for k in ks]
        md.append(f"| {d['group']} | {d['label']} | " + " | ".join(vals) + " |")
        if d["group"] != last_group:
            if last_group is not None:
                tex_rows.append("\\midrule")
            tex_rows.append(f"\\multicolumn{{{1 + len(vals)}}}{{l}}{{\\textit{{{tex_escape(d['group'])}}}}} \\\\")
            last_group = d["group"]
        tex_rows.append(f"\\quad {tex_escape(d['label'])} & " + " & ".join(v.replace('—', '--') for v in vals) + " \\\\")
    s0 = passk[models[0]]
    note = (f"pass@k (%) on {TEST_SETS[CURRENT_TEST_SET]}, from n={n} samples per problem (temperature {s0['temperature']}, "
            f"top-p {s0['top_p']}), unbiased estimator.")
    group_head = " & ".join(f"\\multicolumn{{{len(ks)}}}{{c}}{{{tex_escape(BAND_SHORT[b])}}}" for b in BAND_NAMES)
    k_head = " & ".join(f"$k{{=}}{k}$" for _ in BAND_NAMES for k in ks)
    rules = " ".join(f"\\cmidrule(lr){{{2 + i * len(ks)}-{1 + (i + 1) * len(ks)}}}" for i in range(len(BAND_NAMES)))
    tex = "\n".join([
        "% Generated by eval/make_results.py. Requires \\usepackage{booktabs}.",
        "\\begin{table*}[t]", "\\centering", "\\small",
        "\\begin{tabular}{l" + "r" * (len(BAND_NAMES) * len(ks)) + "}", "\\toprule",
        f" & {group_head} \\\\", rules, f"Model & {k_head} \\\\", "\\midrule", *tex_rows,
        "\\bottomrule", "\\end{tabular}", f"\\caption{{{tex_escape(note)}}}", f"\\label{{tab:passk{label_suffix()}}}",
        "\\end{table*}", ""])
    return "\n".join(md) + "\n\n" + note + "\n", tex


def label_suffix():
    return "" if CURRENT_TEST_SET == "first100" else f"_{CURRENT_TEST_SET}"


def tex_escape(s):
    return (s.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%")
             .replace("_", "\\_").replace("#", "\\#").replace("–", "--").replace("·", "--")
             .replace("Δ", "$\\Delta$"))


def write_long_csv(greedy, by_op, passk, sources):
    rows = []
    for m, bands in greedy.items():
        for b in BAND_NAMES:
            s = bands[b]
            lo, hi = wilson(s["correct"], s["total"])
            rows.append([m, describe(m)["group"], "greedy_pass@1", "band", b, 1, s["accuracy"], s["correct"],
                         s["total"], lo, hi, sources[m]])
    for m, counts in by_op.items():
        for op, (c, t) in sorted(counts.items()):
            lo, hi = wilson(c, t)
            rows.append([m, describe(m)["group"], "greedy_pass@1", "op", op, 1, c / t, c, t, lo, hi, ""])
    for m, s in passk.items():
        for scope, table in (("band", s["bands"]), ("op", s["ops"])):
            for where, vals in table.items():
                for key, v in vals.items():
                    if key.startswith("pass@"):
                        rows.append([m, describe(m)["group"], "sampled_pass@k", scope, where, int(key[5:]), v,
                                     "", s["bands"].get(where, {}).get("problems", ""), "", "", ""])
    with open(OUT / "results_long.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "group", "metric", "scope", "band_or_op", "k", "value", "correct", "total",
                    "ci95_low", "ci95_high", "source"])
        w.writerows(rows)
    return len(rows)


# ----------------------------------------------------------------------------- figures
def style(plt):
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": INK_MUTED,
        "axes.labelcolor": INK, "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "savefig.dpi": 300, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def line_style(name):
    d = describe(name)
    if d["stage"]:
        _, ls, mk = STAGES[d["stage"]]
        return dict(color=ARCH_COLORS.get(d["arch"], BASE_COLOR), linestyle=ls, marker=mk, zorder=3)
    if d["range"] in RANGE_COLORS:
        return dict(color=RANGE_COLORS[d["range"]], linestyle="-", marker="o", zorder=3)
    return dict(color=BASE_COLOR, linestyle="--", marker="s", zorder=2)


def shade_bands(ax, ops):
    for b, span in BANDS.items():
        lo, hi = span.start - 0.5, span.stop - 0.5
        ax.axvspan(max(lo, min(ops) - 0.5), min(hi, max(ops) + 0.5), color=BAND_TINTS[b], zorder=0, lw=0)
        ax.text((lo + hi) / 2, 1.0, BAND_SHORT[b].split(" (")[0], transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7, color=INK_MUTED)


def fig_accuracy_by_op(plt, by_op, floor=None):
    groups = {}
    for m in sorted(by_op, key=sort_key):
        groups.setdefault(describe(m)["group"], []).append(m)
    fig, axes = plt.subplots(1, len(groups), figsize=(3.4 * len(groups), 3.9), sharey=True, squeeze=False,
                             layout="constrained")
    for ax, (group, models) in zip(axes[0], groups.items()):
        ops = sorted({op for m in models for op in by_op[m]})
        shade_bands(ax, ops)
        for m in models:
            ys = [by_op[m][op][0] / by_op[m][op][1] for op in ops]
            ax.plot(ops, ys, label=describe(m)["label"], linewidth=1.5, markersize=3.2,
                    markeredgecolor="white", markeredgewidth=0.6, **line_style(m))
        if floor:
            ax.plot(ops, [floor["op"][op][0] / floor["op"][op][1] for op in ops], color=FLOOR_COLOR,
                    linestyle=(0, (1, 1.5)), linewidth=1.1, zorder=1, label="Best constant guess")
        ax.set_title(textwrap.fill(group, 34, break_on_hyphens=False), loc="left", pad=12, fontweight="bold")  # long names wrap
        ax.set_xlabel("Number of operations (op)")
        ax.set_xticks(ops[::2] if len(ops) > 10 else ops)
        ax.set_xlim(min(ops) - 0.5, max(ops) + 0.5)
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22), frameon=False, handlelength=2.4)  # below: never covers data
    axes[0][0].set_ylabel("Greedy accuracy (pass@1)")
    return fig


def fig_passk(plt, passk):
    models = sorted(passk, key=sort_key)
    groups = list(dict.fromkeys(describe(m)["group"] for m in models))
    fig, axes = plt.subplots(len(groups), len(BAND_NAMES), figsize=(7.0, 2.3 * len(groups)),
                             sharex=True, sharey="col", squeeze=False)
    for row, group in zip(axes, groups):
        for ax, b in zip(row, BAND_NAMES):
            for m in (m for m in models if describe(m)["group"] == group):
                vals = passk[m]["bands"].get(b, {})
                ks = sorted(int(k[5:]) for k in vals if k.startswith("pass@"))
                ax.plot(ks, [vals[f"pass@{k}"] for k in ks], label=describe(m)["label"], linewidth=1.5,
                        markersize=3.2, markeredgecolor="white", markeredgewidth=0.6, **line_style(m))
                ax.set_xscale("log", base=2)
                ax.set_xticks(ks)
                ax.set_xticklabels([str(k) for k in ks])
            ax.set_ylim(0, 1.02)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        row[0].set_ylabel(f"{group}\npass@k" if len(groups) > 1 else "pass@k")
        # ID curves sit near 100%, so the lower right of the ID panel is free for the legend.
        row[0].legend(loc="lower right", **LEGEND)
    for ax, b in zip(axes[0], BAND_NAMES):
        ax.set_title(BAND_SHORT[b], loc="left", fontweight="bold")
    for ax in axes[-1]:
        ax.set_xlabel("k (samples)")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- main
CURRENT_TEST_SET = "first100"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--test-set", choices=sorted(TEST_SETS), help="default: every test set with results")
    args = ap.parse_args()
    global OUT, CURRENT_TEST_SET
    for test_set in [args.test_set] if args.test_set else list(TEST_SETS):
        CURRENT_TEST_SET = test_set
        OUT = RESULTS / ("paper" if test_set == "first100" else f"paper_{test_set}")
        print(f"\n######## test set: {test_set} ({TEST_SETS[test_set]}) -> {OUT.relative_to(ROOT)}/")
        build(args, test_set)


def build(args, test_set):
    test_set_rows = load_test_set(test_set)
    greedy, sources = load_greedy(test_set)
    by_type = {}
    by_op = load_greedy_by_op(test_set, test_set_rows, by_type)
    floor = constant_guess(test_set_rows)
    passk = load_passk(test_set)
    print(f"greedy summaries: {len(greedy)} models | greedy generations: {len(by_op)} | pass@k: {len(passk)}")
    if not greedy and not passk:
        print("  no results for this test set yet; skipped")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    # Clear this script's own outputs so a table or figure never outlives the results it came from.
    stems = ["main_table", "passk_table", "results_long", "answer_type_table"]
    stems += [] if args.no_figures else ["fig_accuracy_by_op", "fig_passk"]
    for stem in stems:
        for old in OUT.glob(f"{stem}.*"):
            old.unlink()


    # Consistency check: re-scored generations must reproduce the band totals in the summary files.
    for m in sorted(set(greedy) & set(by_op)):
        for b, ops in BANDS.items():
            c = sum(by_op[m][op][0] for op in ops if op in by_op[m])
            if c != greedy[m][b]["correct"]:
                print(f"  WARNING {m} {b}: summary says {greedy[m][b]['correct']} correct, re-scoring gives {c}")

    if greedy:
        md, tex = greedy_table(greedy, floor)
        (OUT / "main_table.md").write_text(md)
        (OUT / "main_table.tex").write_text(tex)
        print("\n" + md)
    if passk:
        md, tex = passk_table(passk)
        (OUT / "passk_table.md").write_text(md)
        (OUT / "passk_table.tex").write_text(tex)
        print(md)
    if by_type:
        (OUT / "answer_type_table.md").write_text(answer_type_table(by_type, test_set_rows))
        print(answer_type_table(by_type, test_set_rows))
    print(f"results_long.csv: {write_long_csv(greedy, by_op, passk, sources)} rows")

    if args.no_figures:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipped figures (pip install matplotlib)")
        return
    style(plt)
    figures = {}
    if by_op:
        figures["fig_accuracy_by_op"] = fig_accuracy_by_op(plt, by_op, floor)
    if passk:
        figures["fig_passk"] = fig_passk(plt, passk)
    for name, fig in figures.items():
        for ext in ("pdf", "png"):  # no timestamps, so files only change when the results do
            fig.savefig(OUT / f"{name}.{ext}", metadata={"CreationDate": None} if ext == "pdf" else {"Software": None})
        plt.close(fig)
        print(f"wrote {OUT.relative_to(ROOT)}/{name}.pdf/.png")


if __name__ == "__main__":
    main()
