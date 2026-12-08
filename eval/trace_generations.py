"""GPU step: record how each model writes its solution, token by token, for a few test problems.

    python eval/trace_generations.py <graph_dir> <reference.jsonl> <output.json> name=checkpoint_dir ...

<graph_dir> is the output directory of hpc/score_graphs.sh, which holds the gold graphs, and
<reference.jsonl> holds one evaluated run's generations. One problem is taken per operation count
in OPS, preferring one that the reference run answers correctly so that the traces contrast success
with failure. Each model
decodes with its evaluation settings. AR and Mamba-2 models write left to right, so a token's
order is its position; the diffusion model records the step at which it unmasked each position.
Every generated step is labelled with the repository's graph comparison (the one behind strict
scoring) as correct, wrong value, wrong inputs, or extra (a quantity the gold solution does not
use), and gold quantities that a model never derives are listed as missing.
"""
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

from common import (decode_diffusion, gold_answer, load_model, load_test_set, make_prompt,
                    pred_answer, resolve_checkpoint)
from utils.solution_dependency_graph import DependencyGraphData, SolutionParser  # noqa: E402

OPS = [3, 6, 9, 11, 12, 13, 16, 19]
STEP = re.compile(r"Define (.+?) as \w+;")
PARSER = SolutionParser()


def pick_problems(test_set, reference_path):
    reference = [json.loads(line) for line in open(reference_path)]
    chosen = []
    for op in OPS:
        candidates = [i for i, e in enumerate(test_set) if e["op"] == op]
        correct = [i for i in candidates if pred_answer(reference[i]["gen_solution_answer"])
                   == gold_answer(test_set[i]["solution"])]
        chosen.append((correct or candidates)[0])
    return chosen


def label_steps(pieces, gold_graph):
    """Split a generation into steps at each period and label each step via the graph comparison."""
    steps, step_of_token, text = [], [], ""
    for piece in pieces:
        step_of_token.append(len(steps))
        text += piece
        if piece.strip() == "." or "</answer>" in piece:
            steps.append(text)
            text = ""
    if text:
        steps.append(text)
    gold = DependencyGraphData.from_json(gold_graph)
    try:
        report = gold.compare(PARSER.build_graph(PARSER.parse("<solution>" + "".join(pieces))))
    except Exception:  # An unparsable generation has no step-level comparison.
        return step_of_token, ["unparsed"] * len(steps), sorted(gold.nodes)
    status = {name: "extra" for name in report["extra_in_pred"]}
    status.update({m["name"]: "wrong inputs" for m in report["dependency_mismatches"]})
    status.update({name: "wrong value" for name, *_ in report["value_mismatches"]})
    labels = []
    for step in steps:
        name = STEP.search(step)
        if name is None:
            labels.append("answer" if "<answer>" in step else "other")
        else:
            labels.append(status.get(PARSER._normalize_parameter_name(name.group(1)), "correct"))
    return step_of_token, labels, report["missing_in_pred"]


@torch.no_grad()
def trace(model, decode, tok, prompt):
    enc = tok([prompt], return_tensors="pt", return_token_type_ids=False).to(model.device)
    if decode is decode_diffusion:
        ids, order = decode(model, tok, enc, return_order=True)
        ids, order = ids[0].tolist(), order[0].tolist()
    else:
        ids = decode(model, tok, enc)[0].tolist()
        order = list(range(len(ids)))
    stop = tok.convert_tokens_to_ids("</answer>")
    length = ids.index(stop) + 1 if stop in ids else len(ids)
    kept = [(t, o) for t, o in zip(ids[:length], order[:length]) if t != tok.pad_token_id]
    return [tok.decode([t]) for t, _ in kept], [o for _, o in kept]


def main():
    graph_dir, reference_path, out_path = map(Path, sys.argv[1:4])
    runs = [arg.partition("=")[::2] for arg in sys.argv[4:]]
    test_set = load_test_set()
    gold_graphs = [json.loads(line)["graph"]
                   for path in sorted((graph_dir / "gold").glob("*.jsonl")) for line in open(path)]
    chosen = pick_problems(test_set, reference_path)
    problems = [{"op": test_set[i]["op"], "prompt": make_prompt(test_set[i]),
                 "gold_solution": test_set[i]["solution"],
                 "gold_answer": gold_answer(test_set[i]["solution"]), "models": {}}
                for i in chosen]
    for name, path in runs:
        print(f"===== {name} =====", flush=True)
        path = resolve_checkpoint(path)
        tok = AutoTokenizer.from_pretrained(path)
        model, decode = load_model(path)
        for problem, i in zip(problems, chosen):
            pieces, order = trace(model, decode, tok, problem["prompt"])
            step_of_token, labels, missing = label_steps(pieces, gold_graphs[i])
            problem["models"][name] = {
                "tokens": pieces, "order": order, "step_of_token": step_of_token,
                "step_labels": labels, "missing": missing,
                "answer_correct": pred_answer("".join(pieces)) == problem["gold_answer"]}
        del model
        torch.cuda.empty_cache()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"runs": [n for n, _ in runs], "problems": problems}))
    print(f"[trace] {out_path}")


if __name__ == "__main__":
    main()
