"""Score a cell from its predictions.

    python -m eval.score <cell> <predictions.jsonl or shard glob> [--data_dir <dir>]
        [--judge_model Qwen/Qwen3-32B]

Prints the metric of the cell and writes it, with the number of prediction rows, to
``<cell>.metrics.json`` next to the predictions. The judge of the ProactiveVideoQA cells keeps its
verdicts in ``<cell>.judge_cache.jsonl``, also next to the predictions, so that the cells and runs
of a sweep do not share one cache. The verdicts of the paper in ``eval/judge_cache/`` are read
first, and only the requests they do not hold go to the judge.
"""

import json
from pathlib import Path

import fire

from eval.score import METRICS, TIMED_CELLS, score_cell
from eval.score.judge import MODEL
from eval.score.predictions import load_predictions, on_grid
from eval.score.river import score_river_instant_official, silent_river_instant_official
from eval.score.river_memory import retro_buckets


def main(cell: str, predictions: str, data_dir: str = "data", judge_model: str = MODEL) -> None:
    """:param cell: A cell of :mod:`eval.cells`.
    :param predictions: A prediction file, or a glob matching its shards.
    :param data_dir: Root of the benchmark annotations, as laid out in :mod:`eval.score`.
    :param judge_model: Model id of the ProactiveVideoQA judge, sent to OpenRouter as its own id.
    """
    rows = load_predictions(predictions)
    out_dir = Path(predictions).parent
    judge_cache = out_dir / f"{cell}.judge_cache.jsonl"
    timed = cell in TIMED_CELLS
    # A timed cell is scored on whole seconds; its decoded-time score is kept as <metric>_decoded
    score = score_cell(cell, on_grid(rows) if timed else rows, data_dir, judge_cache, judge_model)
    print(f"{cell} {METRICS[cell]}: {100 * score:.2f} ({len(rows)} rows)")
    metrics = {"cell": cell, METRICS[cell]: score, "rows": len(rows)}
    if timed:
        metrics[f"{METRICS[cell]}_decoded"] = score_cell(
            cell, rows, data_dir, judge_cache, judge_model
        )
    if cell == "river_retro":
        metrics["buckets"] = retro_buckets(rows, Path(data_dir))
        print(" ".join(f"{b} {100 * a:.2f}" for b, a in metrics["buckets"].items()))
    if cell.startswith("river_instant_"):
        bucket = cell.removeprefix("river_instant_")
        metrics["official window"] = score_river_instant_official(
            bucket, on_grid(rows), Path(data_dir)
        )
        metrics["official window, silent model"] = silent_river_instant_official(
            bucket, Path(data_dir)
        )
        metrics["official window_decoded"] = score_river_instant_official(
            bucket, rows, Path(data_dir)
        )
        print(f"official window: {100 * metrics['official window']:.2f}")
    (out_dir / f"{cell}.metrics.json").write_text(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    fire.Fire(main)
