"""CPU step: summarize how each model reasons, from the per-problem graph-scoring results.

    python eval/generation_styles.py <graph_dir> [run_name ...]

<graph_dir> is the output directory of hpc/score_graphs.sh; without run names, every scored run is
summarized. For each run and operation band it reports the accuracy of final answers and of whole
reasoning graphs, the share of correct answers reached through an incorrect graph, the frequency of
each error type, and the number of derivation steps relative to the gold solution. The table is
printed as Markdown and saved beside the graph results.
"""
import json
import sys
from pathlib import Path

from common import BANDS

COLUMNS = {
    "answer correct": (".0%", lambda rows: share(rows, lambda r: not r["answer_mismatch"])),
    "graph correct": (".0%", lambda rows: share(rows, lambda r: r["perfect"])),
    "correct answer, wrong graph": (".0%", lambda rows: share(
        [r for r in rows if not r["answer_mismatch"]], lambda r: not r["perfect"])),
    "extra steps": (".0%", lambda rows: share(rows, lambda r: r["extra_nodes"] > 0)),
    "missing steps": (".0%", lambda rows: share(rows, lambda r: r["missing_nodes"] > 0)),
    "value errors": (".0%", lambda rows: share(rows, lambda r: r["value_mismatch_count"] > 0)),
    "dependency errors": (".0%", lambda rows: share(rows, lambda r: r["dependency_mismatch_count"] > 0)),
    "steps / gold steps": (".2f", lambda rows: sum(r["steps"] / r["gold_steps"] for r in rows) / len(rows)),
}


def share(rows, predicate):
    return sum(map(predicate, rows)) / len(rows) if rows else float("nan")


def load_run(path, gold):
    rows = [json.loads(line) for line in open(path)]
    assert [r["id"] for r in rows] == [g["id"] for g in gold], f"{path} is not aligned with gold"
    for r, g in zip(rows, gold):
        r["gold_steps"] = len(g["graph"]["nodes"])
        r["steps"] = r["gold_steps"] - r["missing_nodes"] + r["extra_nodes"]
    return rows


def main():
    graph_dir = Path(sys.argv[1])
    gold = [json.loads(line) for path in sorted((graph_dir / "gold").glob("*.jsonl"))
            for line in open(path)]
    suffix = "_generations.jsonl.graph_results.jsonl"
    names = sys.argv[2:] or sorted(p.name[: -len(suffix)]
                                   for p in (graph_dir / "graph_results").glob(f"*{suffix}"))
    runs = {name: load_run(graph_dir / "graph_results" / f"{name}{suffix}", gold)
            for name in names}
    lines = []
    for band, ops in BANDS.items():
        lines += [f"\n{band}\n", "| run | " + " | ".join(COLUMNS) + " |",
                  "|---" * (len(COLUMNS) + 1) + "|"]
        for name, run in runs.items():
            rows = [r for r in run if int(r["op"]) in ops]
            if not rows:  # A restricted test set leaves some bands empty.
                continue
            cells = [format(f(rows), spec) for spec, f in COLUMNS.values()]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    (graph_dir / "generation_styles.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
