"""Reasoning-style analysis: HOW models solve problems, not just whether the final answer is right.
Answers the proposal's question "How can you quantify reasoning styles?". No GPU needed.

    python eval/reasoning_style.py                    # every generation file, both test sets
    python eval/reasoning_style.py --test-set random

1. Process correctness. Each generated solution is parsed into its dependency graph (which quantities it
   defines, their values, what each depends on) and compared with the gold solution's graph using the
   paper's own parser and comparison (utils/solution_dependency_graph.py, as in
   scripts/score_dependency_graphs.py). "Process-perfect" = the paper's definition: every gold step present
   with the right value and dependencies and the right final answer (extra steps allowed).
   "Right answer, flawed steps" = the final answer is right but the solution is not process-perfect.
2. First error. The model's steps are walked in order; the first step that is invented (not in the gold
   solution), has a wrong value, or wrong dependencies is the first error ("stopped early" if every step
   is right but some are missing). Reported as the share of gold steps completed before it, and its type.
3. Decoding order (MDLM only, from the "commit_step" saved by eval/evaluate_mdlm.py). Order ρ: rank
   correlation between a token's position and the step it was committed, inside each decoding block
   (1 = strictly left to right like AR, 0 = no order, -1 = right to left). Answer timing: when the answer
   number was committed, as a share of all decoding steps (AR's would be ~1.0: the answer comes last).
   Most informative for one-block runs (results/decoding_order*/), where the model picks the order freely.

Generations are matched to test problems by their "test_index" field, or by position (as eval/score does).
Files with several samples per problem (eval/passk.py, evaluate_mdlm.py --n) also get process pass@k.

Writes to results/paper/ (or results/paper_random/):
  reasoning_table.md/.tex, decoding_order_table.md, reasoning_long.csv,
  fig_process_by_op.pdf/png, fig_decoding_order.pdf/png
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

from common import BANDS, ROOT, TEST_SETS, gold_answer, pred_answer

sys.path.insert(0, str(ROOT))
from utils.solution_dependency_graph import SolutionParser  # noqa: E402

import make_results as mr  # noqa: E402  (shared grouping, labels, colors and figure style)

ANSWER_OPEN_ID, ANSWER_CLOSE_ID = 8, 9
ERROR_TYPES = ["invented step", "wrong value", "wrong dependencies", "stopped early", "no steps"]


def band_of(op):
    return next(b for b, ops in BANDS.items() if op in ops)


def is_process_perfect(report):
    """The paper's 'perfect' (scripts/score_dependency_graphs.py): extra steps allowed."""
    return not (report["value_mismatches"] or report["dependency_mismatches"] or report["missing_in_pred"]
                or report["answer_mismatch"] is not None)


def first_error(parsed, gold):
    """(correct steps before the first error, error type or None) walking the model's steps in order."""
    if not parsed.steps:
        return 0, "no steps"
    for i, s in enumerate(parsed.steps):
        g = gold.nodes.get(s.parameter_name)
        if g is None:
            return i, "invented step"
        if s.value is None or g.value is None or abs(float(s.value) - float(g.value)) > 1e-6:
            return i, "wrong value"
        if set(s.dependencies) != set(g.dependencies):
            return i, "wrong dependencies"
    if len({s.parameter_name for s in parsed.steps} & set(gold.nodes)) < len(gold.nodes):
        return len(parsed.steps), "stopped early"
    return len(parsed.steps), None


def spearman(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    rank = lambda v: {i: r for r, i in enumerate(sorted(range(n), key=lambda i: v[i]))}  # noqa: E731
    rx, ry = rank(xs), rank(ys)
    d2 = sum((rx[i] - ry[i]) ** 2 for i in range(n))
    return 1 - 6 * d2 / (n * (n * n - 1))


def order_metrics(rec):
    """Decoding-order measures for one MDLM generation (None if it has no commit_step)."""
    steps, ids = rec.get("commit_step"), rec.get("gen_token_ids")
    if not steps or not ids or len(steps) != len(ids):
        return None
    block = (rec.get("decoding") or {}).get("block_length") or len(steps)
    rhos = []
    for b in range(0, len(steps), block):
        r = spearman(list(range(len(steps[b: b + block]))), steps[b: b + block])
        if r is not None:
            rhos.append(r)
    total = max(steps) + 1
    answer_commit = None
    if ANSWER_OPEN_ID in ids:
        j = ids.index(ANSWER_OPEN_ID) + 1
        end = ids.index(ANSWER_CLOSE_ID, j) if ANSWER_CLOSE_ID in ids[j:] else min(j + 4, len(ids))
        nums = [steps[k] for k in range(j, end)]  # the answer's own tokens, between <answer> and </answer>
        if nums:
            answer_commit = max(nums) / max(total - 1, 1)  # decided once its last token is committed
    return {"rho": sum(rhos) / len(rhos) if rhos else None, "answer_commit_frac": answer_commit,
            "answer_position_frac": ids.index(ANSWER_OPEN_ID) / len(ids) if ANSWER_OPEN_ID in ids else None,
            "single_block": block >= len(steps), "commit_curve": _curve(steps)}


def _curve(steps, bins=10):
    """Mean commit time (share of decoding) for each tenth of the generated text."""
    n, total = len(steps), max(steps) + 1
    out = []
    for b in range(bins):
        seg = steps[b * n // bins: (b + 1) * n // bins]
        out.append(sum(seg) / len(seg) / max(total - 1, 1) if seg else None)
    return out


def analyse_file(path, test_rows, gold_graphs, parser):
    """Per-record analysis for one generation file. Returns (model name, list of record dicts)."""
    recs, model, problem = [], None, -1
    with open(path) as fh:
        for line_no, line in enumerate(fh):
            r = json.loads(line)
            model = model or r.get("model", path.stem)
            if "test_index" in r:
                problem = r["test_index"]
            elif r.get("sample_idx", 0) == 0:
                problem += 1  # positional: one problem per line, or n consecutive samples per problem
            if problem >= len(test_rows) or test_rows[problem]["op"] != r["op"]:
                print(f"  skip {path.relative_to(ROOT)}: line {line_no} does not match the test set")
                return model, None
            e, g = test_rows[problem], gold_graphs[problem]
            text = r["gen_solution_answer"].replace("[PAD]", "")
            parsed = parser.parse(text)
            report = g.compare(parser.build_graph(parsed))
            k, err = first_error(parsed, g)
            ans_ok = pred_answer(text) == gold_answer(e["solution"])
            perfect = is_process_perfect(report)
            recs.append({"problem": problem, "op": e["op"], "band": band_of(e["op"]), "answer_ok": ans_ok,
                         "perfect": perfect, "lucky": ans_ok and not perfect,
                         "progress": min(k, len(g.nodes)) / len(g.nodes), "error": err,
                         "order": order_metrics(r)})
    return model, recs


def summarize(recs):
    by = defaultdict(list)
    for r in recs:
        by[("band", r["band"])].append(r)
        by[("op", r["op"])].append(r)
    out = {}
    for key, rs in by.items():
        n = len(rs)
        errs = Counter(r["error"] for r in rs if r["error"])
        s = {"n": n, "answer": sum(r["answer_ok"] for r in rs) / n, "process_perfect": sum(r["perfect"] for r in rs) / n,
             "right_answer_flawed": sum(r["lucky"] for r in rs) / n, "progress": sum(r["progress"] for r in rs) / n,
             **{f"first_error:{t}": errs.get(t, 0) / n for t in ERROR_TYPES}}
        per_problem = defaultdict(list)
        for r in rs:
            per_problem[r["problem"]].append(r["perfect"])
        samples = min(len(v) for v in per_problem.values())
        if samples > 1:  # process pass@k, unbiased estimator, as eval/passk.py
            k_list = [k for k in (1, 2, 4, 8, 16, 32, 64) if k <= samples]
            for k in k_list:
                s[f"process_pass@{k}"] = sum(1 - (comb(len(v) - sum(v), k) / comb(len(v), k) if len(v) - sum(v) >= k else 0)
                                              for v in per_problem.values()) / len(per_problem)
        orders = [r["order"] for r in rs if r["order"]]
        if orders:
            rho = [o["rho"] for o in orders if o["rho"] is not None]
            ac = [o["answer_commit_frac"] for o in orders if o["answer_commit_frac"] is not None]
            s.update({"order_rho": sum(rho) / len(rho) if rho else None,
                      "answer_commit_frac_median": sorted(ac)[len(ac) // 2] if ac else None,
                      "answer_before_half": sum(a < 0.5 for a in ac) / len(ac) if ac else None,
                      "single_block": orders[0]["single_block"]})
        out[key] = s
    return out


def pct(v):
    return "—" if v is None else f"{100 * v:.1f}"


def write_tables(results, out):
    models = sorted(results, key=mr.sort_key)
    md = ["| Group | Model | Band | Answer | Process-perfect | Right answer, flawed steps | Steps right before 1st error | Most common 1st error |",
          "|---|---|---|---|---|---|---|---|"]
    tex = ["% Generated by eval/reasoning_style.py. Requires \\usepackage{booktabs}.", "\\begin{table*}[t]",
           "\\centering", "\\small", "\\begin{tabular}{llrrrrl}", "\\toprule",
           "Model & Band & Answer & Process-perfect & Right ans., flawed & Steps before 1st error & Most common 1st error \\\\",
           "\\midrule"]
    for m in models:
        d = mr.describe(m)
        label = d["label"] + (f" {m[m.index('['):]}" if "[" in m else "")
        for b in mr.BAND_NAMES:
            s = results[m].get(("band", b))
            if not s:
                continue
            errs = {t: s[f"first_error:{t}"] for t in ERROR_TYPES}
            top = max(errs, key=errs.get)
            top_txt = f"{top} ({pct(errs[top])}%)" if errs[top] > 0 else "—"
            cells = [pct(s["answer"]), pct(s["process_perfect"]), pct(s["right_answer_flawed"]), pct(s["progress"])]
            md.append(f"| {d['group']} | {label} | {mr.BAND_SHORT[b]} | " + " | ".join(cells) + f" | {top_txt} |")
            tex.append(f"{mr.tex_escape(label)} & {mr.tex_escape(mr.BAND_SHORT[b])} & " + " & ".join(cells)
                       + f" & {mr.tex_escape(top_txt)} \\\\")
        tex.append("\\midrule" if m != models[-1] else "\\bottomrule")
    note = ("All values in %. Process-perfect: every gold reasoning step present with the right value and dependencies "
            "and the right answer (the paper's graph-based definition). Steps right before 1st error: share of the gold "
            "solution's steps the model completed correctly before its first mistake.")
    tex += ["\\end{tabular}", f"\\caption{{{mr.tex_escape(note)}}}", "\\label{tab:reasoning}", "\\end{table*}", ""]
    (out / "reasoning_table.md").write_text("\n".join(md) + "\n\n" + note + "\n")
    (out / "reasoning_table.tex").write_text("\n".join(tex))

    ordered = [m for m in models if any("order_rho" in s for s in results[m].values())]
    if ordered:
        md = ["| Group | Model | Decoding | Band | Order ρ (1 = left to right) | Answer committed at (median share of decoding) | Answer committed in first half |",
              "|---|---|---|---|---|---|---|"]
        for m in ordered:
            d = mr.describe(m)
            label = d["label"] + (f" {m[m.index('['):]}" if "[" in m else "")
            for b in mr.BAND_NAMES:
                s = results[m].get(("band", b))
                if s and "order_rho" in s:
                    mode = "one block (free order)" if s["single_block"] else "blocks"
                    rho = "—" if s["order_rho"] is None else f"{s['order_rho']:.2f}"
                    pc = lambda v: "—" if v is None else f"{pct(v)}%"  # noqa: E731
                    md.append(f"| {d['group']} | {label} | {mode} | {mr.BAND_SHORT[b]} | {rho} | "
                              f"{pc(s['answer_commit_frac_median'])} | {pc(s['answer_before_half'])} |")
        (out / "decoding_order_table.md").write_text(
            "\n".join(md) + "\n\nAn AR model has order ρ = 1 and commits the answer last (~100% of decoding).\n")


def write_csv(results, out):
    with open(out / "reasoning_long.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "group", "scope", "band_or_op", "metric", "value", "n"])
        for m, scopes in results.items():
            for (scope, where), s in scopes.items():
                for metric, v in s.items():
                    if metric != "n" and isinstance(v, (int, float)) and not isinstance(v, bool):
                        w.writerow([m, mr.describe(m)["group"], scope, where, metric, v, s["n"]])


def figures(results, curves, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mr.style(plt)
    groups = defaultdict(list)
    for m in sorted(results, key=mr.sort_key):
        if "[" not in m:  # full greedy runs only; subsets and multi-sample files are in the tables
            groups[mr.describe(m)["group"]].append(m)
    fig, axes = plt.subplots(1, len(groups), figsize=(3.4 * len(groups), 3.9), sharey=True, squeeze=False,
                             layout="constrained")
    for ax, (group, models) in zip(axes[0], groups.items()):
        ops = sorted({k[1] for m in models for k in results[m] if k[0] == "op"})
        mr.shade_bands(ax, ops)
        for m in models:
            ys = [results[m][("op", op)]["process_perfect"] for op in ops]
            ax.plot(ops, ys, label=mr.describe(m)["label"], linewidth=1.5, markersize=3.2, markeredgecolor="white",
                    markeredgewidth=0.6, **mr.line_style(m))
        ax.set_title(mr.textwrap.fill(group, 34, break_on_hyphens=False), loc="left", pad=12, fontweight="bold")
        ax.set_xlabel("Number of operations (op)")
        ax.set_xticks(ops[::2] if len(ops) > 10 else ops)
        ax.set_xlim(min(ops) - 0.5, max(ops) + 0.5)
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22), frameon=False, handlelength=2.4)
    axes[0][0].set_ylabel("Process-perfect solutions")
    save(fig, out / "fig_process_by_op", plt)

    if curves:
        fig, ax = plt.subplots(figsize=(3.6, 3.4), layout="constrained")
        xs = [(i + 0.5) / 10 for i in range(10)]
        ax.plot([0, 1], [0, 1], color=mr.BASE_COLOR, linestyle="--", linewidth=1.2, label="Left to right (AR)")
        for m, curve in sorted(curves.items(), key=lambda kv: mr.sort_key(kv[0])):
            ax.plot(xs, curve, label=mr.describe(m)["label"], linewidth=1.5, markersize=3.2,
                    markeredgecolor="white", markeredgewidth=0.6, **mr.line_style(m))
        ax.set_xlabel("Position in the generated solution")
        ax.set_ylabel("When it was decoded (share of steps)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        fmt = plt.FuncFormatter(lambda v, _: f"{v:.0%}")
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)
        ax.set_title("MDLM decoding order (one block)", loc="left", fontweight="bold")
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), frameon=False, handlelength=2.4)
        save(fig, out / "fig_decoding_order", plt)


def save(fig, stem, plt):
    fig.savefig(f"{stem}.pdf", metadata={"CreationDate": None})
    fig.savefig(f"{stem}.png", metadata={"Software": None})
    plt.close(fig)
    print(f"wrote {Path(stem).relative_to(ROOT)}.pdf/.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--test-set", choices=sorted(TEST_SETS), help="default: every test set with generations")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    parser = SolutionParser()
    for test_set in [args.test_set] if args.test_set else list(TEST_SETS):
        out = mr.RESULTS / ("paper" if test_set == "first100" else f"paper_{test_set}")
        rows = [json.loads(line) for line in open(ROOT / TEST_SETS[test_set])]
        gold = [parser.build_graph(parser.parse(e["solution"])) for e in rows]
        files = [p for pattern in ("generations*/*.jsonl", "passk*/*.jsonl", "decoding_order*/*.jsonl")
                 for p in mr.result_files(pattern, test_set)]
        print(f"\n######## test set: {test_set} -> {out.relative_to(ROOT)}/  ({len(files)} generation files)")
        results, curves = {}, {}
        for path in files:
            model, recs = analyse_file(path, rows, gold, parser)
            if not recs:
                continue
            kind = path.parent.name
            name = model if kind.startswith("generations") else f"{model} [{kind}]"
            results[name] = summarize(recs)
            single = [r["order"]["commit_curve"] for r in recs if r["order"] and r["order"]["single_block"]]
            if single:
                curves[name] = [sum(c[i] for c in single if c[i] is not None) / max(1, sum(c[i] is not None for c in single))
                                for i in range(10)]
            print(f"  {name}: {len(recs)} generations")
        if not results:
            print("  no generations for this test set yet; skipped")
            continue
        out.mkdir(parents=True, exist_ok=True)
        for stem in ("reasoning_table", "decoding_order_table", "reasoning_long") + (() if args.no_figures else ("fig_process_by_op", "fig_decoding_order")):
            for old in out.glob(f"{stem}.*"):
                old.unlink()
        mr.CURRENT_TEST_SET = test_set
        write_tables(results, out)
        write_csv(results, out)
        print((out / "reasoning_table.md").read_text())
        if (out / "decoding_order_table.md").exists():
            print((out / "decoding_order_table.md").read_text())
        if not args.no_figures:
            figures(results, curves, out)


if __name__ == "__main__":
    main()
