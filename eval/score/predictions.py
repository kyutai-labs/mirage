"""Prediction files: what :mod:`eval.generate` writes and every scorer reads.

A row is ``{"sample_id", "emissions": [{"t", "text"}]}``, one per query. A prompted query (video
question answering, grounding) has at most one emission, its reply, stamped with the time of the
question. A proactive query has one emission per reply, stamped with the time of the video it
answers.
"""

import glob
import json
from typing import Any, Collection

from eval.grid import grid_second

Predictions = dict[str, list[dict[str, Any]]]


def load_predictions(pattern: str) -> Predictions:
    """The emissions of every query in the files matching ``pattern`` (one file or all shards).

    :raises ValueError: if a query appears twice
    """
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no prediction file matches {pattern}")
    predictions: Predictions = {}
    for path in paths:
        for line in open(path):
            row = json.loads(line)
            sample_id = str(row["sample_id"])
            if sample_id in predictions:
                raise ValueError(f"{sample_id} is predicted twice")
            predictions[sample_id] = row["emissions"]
    return predictions


def on_grid(predictions: Predictions) -> Predictions:
    """The predictions with every emission stamped on the nominal second of its frame (111.98
    becomes 112), as the paper's baseline drivers stamp their replies. The streams are at 1 FPS
    (:data:`eval.streams.FPS`), and a decoded frame is a few ms before its second, so rounding to
    the nearest second recovers it.
    """
    return {
        sample_id: [{**e, "t": grid_second(e["t"])} for e in emissions]
        for sample_id, emissions in predictions.items()
    }


def refuse_mismatch(
    predictions: Predictions, expected: Collection[str], complete: bool = True
) -> None:
    """Refuse predictions of queries that are not in the cell, and unless ``complete`` is false,
    queries without a prediction. A missing row is a shard that died, not a model that stayed
    silent: its query would otherwise score as a wrong answer.
    """
    unknown = sorted(predictions.keys() - set(expected))
    if unknown:
        raise ValueError(f"{len(unknown)} predictions are not queries of this cell: {unknown[:3]}")
    missing = sorted(set(expected) - predictions.keys())
    if complete and missing:
        raise ValueError(f"{len(missing)} queries have no prediction: {missing[:3]}")


def reply(sample_id: str, emissions: list[dict[str, Any]]) -> str:
    """The reply of a prompted query, ``""`` if the model stayed silent."""
    if len(emissions) > 1:
        raise ValueError(f"{sample_id}: a prompted query has one reply, not {len(emissions)}")
    return emissions[0]["text"] if emissions else ""
