"""Figure 5 (``fig:river_memory``): RIVER accuracy by minutes streamed, and memory growth.

Reads the predictions of the ``river_live`` and ``river_retro`` cells of every run under
``<runs_dir>/mirage_eval_cell=river_{live,retro}_model=<model>/``, and the JSON files of
:mod:`eval.memory` given as ``--memory``. Nothing is hard-coded: the plotted values are computed
from these files.

    python -m eval.figures.river_memory --runs_dir <runs> --data_dir <annotations> \\
        --out river_memory.pdf --memory "<memory dir>/*.json"
"""

import glob
import json
from pathlib import Path

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from eval.score.predictions import load_predictions  # noqa: E402
from eval.score.river_memory import length_buckets  # noqa: E402

CELLS = {"river_live": "Live-Perception", "river_retro": "Retro-Memory"}


def main(runs_dir: str, data_dir: str, out: str, memory: str = "") -> None:
    """:param runs_dir: Directory holding one run directory per cell and model.
    :param data_dir: Benchmark annotations, as laid out in :mod:`eval.score`.
    :param out: The figure to write (format from the extension).
    :param memory: A glob of :mod:`eval.memory` outputs, one per model, plotted as a second panel.
    """
    panels = len(CELLS) + bool(memory)
    fig, axes = plt.subplots(1, panels, figsize=(5 * panels, 4), squeeze=False)
    axes = axes[0]
    for ax, (cell, subset) in zip(axes, CELLS.items()):
        for run in sorted(glob.glob(f"{runs_dir}/mirage_eval_cell={cell}_model=*")):
            model = run.rsplit("_model=", 1)[1]
            rows = load_predictions(f"{run}/{cell}.shard*.jsonl")
            buckets = length_buckets(subset, rows, Path(data_dir))
            ax.plot(list(buckets), [100 * acc for acc in buckets.values()], marker="o", label=model)
        ax.set_title(subset)
        ax.set_xlabel("minutes streamed before the question")
        ax.set_ylabel("accuracy (%)")
        ax.legend(fontsize="small")
    if memory:
        ax = axes[-1]
        for path in sorted(glob.glob(memory)):
            result = json.loads(Path(path).read_text())
            minutes, mib = zip(*result["samples"])
            ax.plot(minutes, mib, label=Path(result["checkpoint"]).name)
        ax.set_title("allocated GPU memory")
        ax.set_xlabel("minutes streamed")
        ax.set_ylabel("MiB")
        ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(out)


if __name__ == "__main__":
    fire.Fire(main)
