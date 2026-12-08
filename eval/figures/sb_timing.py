"""Windows and timing of the StreamingBench proactive replies, for the appendix figures.

    python -m eval.figures.sb_timing <run_dir> <out_dir> [--data_dir data] [--max_k 5]

Reads the ``sb_proactive.shard*.jsonl`` predictions of a run directory. Writes ``sb_windows.csv``
(centered@k and late@k for k = 0 to ``max_k``, in seconds) and ``sb_timing.png`` (histogram of the
answer time minus the event time, of the answered queries) to ``out_dir``.
"""

import csv
import math
from pathlib import Path

import fire

from eval.score.predictions import load_predictions
from eval.score.streamingbench import LATE_WINDOW, proactive_deltas, score_windows


def main(run_dir: str, out_dir: str, data_dir: str = "data", max_k: int = 5) -> None:
    """:param run_dir: A run directory, holding the ``sb_proactive`` prediction shards.
    :param out_dir: Where to write the table and the figure.
    :param data_dir: Root of the benchmark annotations, as laid out in :mod:`eval.score`.
    :param max_k: Largest window, in seconds, of the table.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    predictions = load_predictions(str(Path(run_dir) / "sb_proactive.shard*.jsonl"))
    ks = [float(k) for k in range(max_k + 1)]
    windows = score_windows(predictions, Path(data_dir), ks)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sb_windows.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["k", "centered", "late"])
        for k, centered, late in zip(ks, windows["centered"], windows["late"]):
            writer.writerow([k, centered, late])

    deltas = proactive_deltas(predictions, Path(data_dir))
    answered = [d for d in deltas if d is not None]
    lo, hi = math.floor(min(answered, default=0)), math.ceil(max(answered, default=0))
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(answered, bins=range(lo, hi + 2), color="#4c72b0")
    ax.axvspan(0, LATE_WINDOW, color="#dd8452", alpha=0.3, label=f"late@{LATE_WINDOW:g}")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("answer time minus event time (s)")
    ax.set_ylabel("queries")
    ax.set_title(f"{Path(run_dir).name}: {len(deltas) - len(answered)} queries without a reply")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "sb_timing.png", dpi=150)


if __name__ == "__main__":
    fire.Fire(main)
