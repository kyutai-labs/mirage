"""RIVER proactive response, instant: the model is asked to speak when an event happens.

The instruction arrives at ``question_time`` and the event (the cue) happens 15 to 60 seconds
later. The reply is the first emission at least 2 seconds after the instruction, since the
frames come every second and an answer in that window would be an acknowledgement. Its delay to
the cue gives a score of 1 within 2 seconds either way, falling linearly to 0 at 4 seconds late,
and 0 when it is earlier than 2 seconds before the cue or never comes. The cell score is the mean
over its questions.

RIVER's own score (:func:`score_river_instant_official`, the ``instant_loc_official_noack`` of
the authors' scoring code, the one of the paper) credits the same replies, the first one at least
2 seconds after the instruction, within half a
window of the cue, with a window of 15 s on Short and 30 s on Medium (300 s and 1800 s on Long and
Very long), so an alert up to 7.5 s (15 s) before the event is full credit, and a model that never
replies is scored as if it replied at the end of the video. It is reported next to ours.

Only the first 10 emissions from the instruction on are read, which is where the protocol stops
the stream. Its time stop never changes the score, since a reply more than 4 seconds after the
cue is worth nothing, whether it is there or not.

The cells are the ``short`` and ``medium`` buckets of the questions whose video is available, so
the questions scored are those with a prediction. The annotations are the RIVER repository's
``annotations/Pro-Response-Instant.json``, in ``<data_dir>/RIVER/annotations/``.
"""

import json
from pathlib import Path
from typing import Any

from eval.score.predictions import Predictions, refuse_mismatch

ACK_WINDOW = 2.0
EMISSION_CAP = 10
#: The window of each bucket in the official score, in seconds (RIVER's ``instant_score.py``)
WINDOWS = {"short": 15.0, "medium": 30.0, "long": 300.0, "very_long": 1800.0}


def loc_score(delay: float, window: float = 4.0) -> float:
    """1 within ``window / 2`` of the cue, 0 more than ``window / 2`` early or ``window`` late,
    linear in between. The default window is ours (2 s either side, 0 at 4 s late)."""
    half = window / 2
    if delay < -half:
        return 0.0
    return max(0.0, min(1.0, 1 - (abs(delay) - half) / half))


def _gold(bucket: str, data_dir: Path) -> dict[str, tuple[float, float, float]]:
    """``(question time, cue, duration of the video)`` of every question of a bucket."""
    path = data_dir / "RIVER" / "annotations" / "Pro-Response-Instant.json"
    gold = {}
    for item in json.loads(path.read_text()):
        if item["question_type"].endswith(f"@{bucket}"):
            cue = item["time_reference"]
            cue = cue[0] if isinstance(cue, list) else cue
            sample_id = f"{item['question_type']}/{item['question_id']}"
            gold[sample_id] = (item["question_time"], cue, item["duration_sec"])
    return gold


def _first_reply(emissions: list[dict[str, Any]], asked: float) -> float | None:
    """The time of the first reply at least 2 s after the instruction, among the first 10
    emissions from the instruction on."""
    after = sorted((e for e in emissions if e["t"] >= asked), key=lambda e: e["t"])
    replies = [
        e for e in after[:EMISSION_CAP] if e["text"].strip() and e["t"] >= asked + ACK_WINDOW
    ]
    return replies[0]["t"] if replies else None


def score_river_instant(bucket: str, predictions: Predictions, data_dir: Path) -> float:
    """The mean score of the ``short`` or ``medium`` questions that have a prediction."""
    gold = _gold(bucket, data_dir)
    refuse_mismatch(predictions, gold, complete=False)
    scores = []
    for sample_id, emissions in predictions.items():
        asked, cue, _ = gold[sample_id]
        t = _first_reply(emissions, asked)
        scores.append(loc_score(t - cue) if t is not None else 0.0)
    return sum(scores) / len(scores)


def score_river_instant_official(bucket: str, predictions: Predictions, data_dir: Path) -> float:
    """RIVER's own score of the same replies: full credit within half the window of the bucket
    (:data:`WINDOWS`) around the cue, early alerts included, and a model that never replies is
    scored as if it replied at the end of the video."""
    gold = _gold(bucket, data_dir)
    refuse_mismatch(predictions, gold, complete=False)
    scores = []
    for sample_id, emissions in predictions.items():
        asked, cue, duration = gold[sample_id]
        t = _first_reply(emissions, asked)
        scores.append(loc_score((duration if t is None else t) - cue, WINDOWS[bucket]))
    return sum(scores) / len(scores)


def silent_river_instant_official(bucket: str, data_dir: Path) -> float:
    """The official score of a model that never replies, over every question of the bucket."""
    gold = _gold(bucket, data_dir)
    return sum(
        loc_score(duration - cue, WINDOWS[bucket]) for _, cue, duration in gold.values()
    ) / len(gold)
