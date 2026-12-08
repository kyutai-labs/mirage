"""Figure 1 of the paper: the average of proactive, understanding and grounding of each model.

    python -m eval.figures.teaser --out teaser.pdf [--runs <dir>]

Needs the ``eval`` group (``uv sync --group eval``), as does reading runs.

Without ``--runs`` the scores are the paper cells (``paper_cells.csv``). A model with a missing
cell in one of the three averages is left out of the figure.
"""

from pathlib import Path

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from eval import table  # noqa: E402

AVERAGES = ["Avg proactive", "Avg understanding", "Avg grounding"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]


def main(out: str = "teaser.pdf", runs: str | None = None) -> None:
    """:param out: The figure to write, the format follows its extension.
    :param runs: A dir of runs (see :func:`eval.table.read_runs`); the paper cells if unset.
    """
    scores = table.read_runs(Path(runs)) if runs else table.paper_cells()
    rows = {model: table.columns(cells) for model, cells in scores.items()}
    models = [m for m in rows if all(rows[m][a] is not None for a in AVERAGES)]
    width = 0.8 / len(AVERAGES)
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(models)), 4))
    for i, (average, color) in enumerate(zip(AVERAGES, COLORS)):
        xs = [j + (i - 1) * width for j in range(len(models))]
        ax.bar(xs, [float(rows[m][average]) for m in models], width, color=color, label=average)
    ax.set_xticks(range(len(models)), [table.NAMES.get(m, m) for m in models])
    ax.tick_params(axis="x", labelrotation=30)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncols=len(AVERAGES), loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(out)


if __name__ == "__main__":
    fire.Fire(main)
