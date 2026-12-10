"""Static views of how each model writes one solution, from the traces of the generation viewer.

    python viz/plot_generation.py [traces.json] [op]

fig_generation_op<op> colors the first tokens by when they were written, fig_write_order_op<op>
shows when every position was written, and fig_solutions_op<op> shows the full solutions, with
steps that disagree with the gold dependency graph underlined. Both go to viz/figures/.
"""
import json
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "viz/figures"
TRACES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/traces/models.json"
OP = int(sys.argv[2]) if len(sys.argv) > 2 else 6

# panel title: run name in the traces
MODELS = {"AR (10B)": "AR base", "Mamba-2 (10B)": "Mamba-2 base", "LLaDA (10B)": "LLaDA base",
          "MDLM (1B)": "MDLM base"}
DIFFUSION = ("LLaDA (10B)", "MDLM (1B)")
SHOWN, BLOCK = 32, 32            # Tokens in the main figure, and the diffusion block length.
ERRORS = {"wrong value": ("#D55E00", "-"), "wrong inputs": ("#CC79A7", "-"),
          "extra": ("#E69F00", (0, (1, 1)))}
DOT = "#0072B2"
# Pale blue to pale orange, so that black text stays readable on every shade.
ORDER = LinearSegmentedColormap.from_list("order", ["#7fb8ea", "#f4f4f4", "#f5ad55"])
WIDTH = 6.75                     # Inches, a two-column figure.
ADVANCE = 0.62                   # Width of a DejaVu Sans Mono character in font sizes.
MONO = "DejaVu Sans Mono"


def layout(tokens, columns):
    """Wrap tokens like monospaced text, giving (line, column, text) for each one."""
    line, column, places = 0, 0, []
    for token in tokens:
        if column + len(token) > columns:
            line, column, token = line + 1, 0, token.lstrip()
        places.append((line, column, token))
        column += len(token)
    return places


def font_size(inches, columns):
    return 72 * inches / columns / ADVANCE


def box(ax, column, line, length, color):
    ax.add_patch(Rectangle((column, line - 0.4), length, 0.8, color=color, linewidth=0))


def save(fig, name):
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=300)
    plt.close(fig)
    print(f"[figures] {name}")


def plot_blocks(problem):
    """Per model, the opening tokens, each on a block colored by when it was written within its
    diffusion block, so that left-to-right writing shows as a smooth ramp."""
    traces = {title: problem["models"][run] for title, run in MODELS.items()}
    columns = 100
    size = font_size(WIDTH, columns)
    places = {title: layout(trace["tokens"][:SHOWN], columns) for title, trace in traces.items()}
    lines = sum(p[-1][0] + 2.5 for p in places.values()) + 2.2
    line_height = 0.15
    fig = plt.figure(figsize=(WIDTH, lines * line_height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, columns), ylim=(lines, 0))
    ax.axis("off")

    # A two-color scale from the first to the last position written.
    for x in range(30):
        box(ax, 36 + x, 0.7, 1.05, ORDER(x / 29))
    ax.text(35, 0.7, "written first", fontsize=8, ha="right", va="center")
    ax.text(67, 0.7, "written last", fontsize=8, va="center")

    y = 2.2
    for title, trace in traces.items():
        answer = "".join(trace["tokens"]).split("<answer>")[-1].split("</answer>")[0].strip()
        verdict = "correct" if trace["answer_correct"] else "wrong"
        ax.text(0, y, title, fontsize=9, fontweight="bold", va="center")
        ax.text(columns, y, f"final answer {answer} ({verdict})", fontsize=8, ha="right",
                va="center", color="#007A5A" if trace["answer_correct"] else "#B34E00")
        for (line, column, token), step in zip(places[title], trace["order"]):
            box(ax, column, y + 1 + line, len(token), ORDER(step / (SHOWN - 1)))
            ax.text(column, y + 1 + line, token, family=MONO, fontsize=size, va="center")
        y += places[title][-1][0] + 2.5
    save(fig, f"fig_generation_op{OP}")


def plot_write_order(problem):
    """The departure of each whole solution from left-to-right order."""
    traces = {title: problem["models"][run] for title, run in MODELS.items()}
    height = 1.9
    fig = plt.figure(figsize=(WIDTH, height))
    # AR and Mamba-2 write strictly left to right, so they share the first panel.
    panels = {"AR and Mamba-2": traces["AR (10B)"], "LLaDA (10B)": traces["LLaDA (10B)"],
              "MDLM (1B)": traces["MDLM (1B)"]}
    grid = fig.add_gridspec(1, len(panels), width_ratios=[1, 1.5, 1.1], left=0.085,
                            right=0.99, wspace=0.08, bottom=0.45 / height,
                            top=1 - 0.25 / height)
    axes = [fig.add_subplot(grid[0, 0])]
    axes += [fig.add_subplot(grid[0, i], sharey=axes[0]) for i in (1, 2)]
    for i, (ax, (title, trace)) in enumerate(zip(axes, panels.items())):
        length = len(trace["order"])
        for edge in range(0, length, 2 * BLOCK):
            ax.axvspan(edge, min(edge + BLOCK, length), color="#eeeeee", linewidth=0, zorder=0)
        ax.axhline(0, color="#999999", linewidth=0.6, zorder=1)
        ax.scatter(range(length), [step - at for at, step in enumerate(trace["order"])], s=5,
                   color=DOT, linewidths=0, zorder=2)
        ax.set(xlim=(0, length), ylim=(-BLOCK, BLOCK), xticks=range(0, length, BLOCK),
               yticks=[-BLOCK // 2, 0, BLOCK // 2])
        ax.set_title(title, fontsize=8.5)
        ax.tick_params(labelsize=7, length=2, labelleft=i == 0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("steps later than\nleft-to-right order", fontsize=7.5)
    fig.text(0.54, 0.05 / height,
             "token position in the whole solution (bands mark 32-token blocks)",
             ha="center", fontsize=7.5)
    save(fig, f"fig_write_order_op{OP}")


def plot_solutions(problem):
    """The question and each model's full solution, with faulty steps underlined."""
    columns, line_height = 100, 0.17
    size = font_size(WIDTH, columns)
    question = textwrap.wrap(problem["prompt"].split("<question>")[1].split("</question>")[0]
                             .strip(), columns)
    panels = {title: (problem["models"][run], layout(problem["models"][run]["tokens"], columns))
              for title, run in MODELS.items()}
    lines = (len(question) + 1.5
             + sum(places[-1][0] + 2.7 for _, places in panels.values()) + 2)
    fig = plt.figure(figsize=(WIDTH, lines * line_height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, columns), ylim=(lines, 0))
    ax.axis("off")

    def write(x, y, text, **kwargs):
        kwargs = {"fontsize": size, "family": MONO, "va": "center"} | kwargs
        ax.text(x, y, text, **kwargs)

    write(0, 0.5, f"Question (op={OP}, correct answer {problem['gold_answer']})",
          fontweight="bold")
    for i, text in enumerate(question):
        write(0, 1.5 + i, text, color="#444444")
    y = len(question) + 2.5
    for title, (trace, places) in panels.items():
        right = "correct" if trace["answer_correct"] else "wrong"
        write(0, y, title, fontweight="bold")
        write(columns, y, f"answer {right}", ha="right", fontweight="bold",
              color="#007A5A" if trace["answer_correct"] else "#B34E00")
        y += 1
        for (line, column, token), step in zip(places, trace["step_of_token"]):
            write(column, y + line, token)
            label = trace["step_labels"][step]
            if label in ERRORS:
                color, style = ERRORS[label]
                ax.plot([column, column + len(token)], [y + line + 0.48] * 2, color=color,
                        linestyle=style, linewidth=1.4, solid_capstyle="butt")
        y += places[-1][0] + 1.7
    handles = [Line2D([], [], color=c, linestyle=s, linewidth=1.4, label=f"step: {name}")
               for name, (c, s) in ERRORS.items()
               if any(name in trace["step_labels"] for trace, _ in panels.values())]
    ax.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=size)
    save(fig, f"fig_solutions_op{OP}")


def main():
    problem = next(p for p in json.loads(TRACES.read_text())["problems"] if p["op"] == OP)
    OUT.mkdir(parents=True, exist_ok=True)
    plot_blocks(problem)
    plot_write_order(problem)
    plot_solutions(problem)


if __name__ == "__main__":
    main()
