"""RIVER memory questions: Live-Perception and Retro-Memory, multiple choice.

The 372 questions of RIVER are asked once the cue is over (Live-Perception) or 15 s to an hour
after it (Retro-Memory, the same questions in the ``short``, ``medium``, ``long`` and
``very_long`` buckets). The last frame of the stream comes with the question, and the model must
reply with one option. The reply counts when it opens with the letter of the gold option (``(A)``,
``A)``, ``A.``, ``A:`` or a bare ``A``); anything else, silence included, is wrong. The score is
the share of questions answered correctly, and Retro-Memory is also reported per bucket.

The cells are the questions whose video is available, so the questions scored are those with a
prediction. The annotations are the RIVER repository's ``annotations/Live-Perception.json`` and
``annotations/Retro-Memory.json``, in ``<data_dir>/RIVER/annotations/``.
"""

import json
import re
from pathlib import Path

from eval.score.predictions import Predictions, refuse_mismatch, reply

LETTER = re.compile(r"^\(?([A-E])(?:[).:]|\b)")
BUCKETS = ("short", "medium", "long", "very_long")
#: Stream length bins of Figure 5, in minutes of video before the question: ``[low, high)``.
#: The figure's first bin, ``0-10``, is the unweighted mean of the accuracies of ``0-5`` and
#: ``5-10`` (``fig_river_bars.py`` of the paper, which has no per-bin question counts).
LENGTH_BINS = {
    "0-10": ((0, 5), (5, 10)),
    "10-20": ((10, 20),),
    "20-40": ((20, 40),),
    "40-60": ((40, 60),),
    "60-80": ((60, 80),),
    "80-130": ((80, 130),),
}


def retro_buckets(predictions: Predictions, data_dir: Path) -> dict[str, float]:
    """The accuracy on each bucket of Retro-Memory that has predictions."""
    gold = _gold("Retro-Memory", data_dir)
    refuse_mismatch(predictions, gold, complete=False)
    hits: dict[str, list[float]] = {}
    for sample_id, emissions in predictions.items():
        bucket = sample_id.split("/")[0].split("@")[1]
        hits.setdefault(bucket, []).append(_hit(reply(sample_id, emissions), gold[sample_id]))
    return {bucket: sum(hits[bucket]) / len(hits[bucket]) for bucket in BUCKETS if bucket in hits}


def length_buckets(subset: str, predictions: Predictions, data_dir: Path) -> dict[str, float]:
    """The accuracy of the questions of ``subset`` in each bin of :data:`LENGTH_BINS` that has
    predictions. The minutes streamed are the question time of the annotation, so a silent reply
    still has its bin."""
    gold = _gold(subset, data_dir)
    minutes = _question_minutes(subset, data_dir)
    refuse_mismatch(predictions, gold, complete=False)
    hits: dict[tuple[int, int], list[float]] = {}
    for sample_id, emissions in predictions.items():
        span = _length_span(minutes[sample_id])
        hits.setdefault(span, []).append(_hit(reply(sample_id, emissions), gold[sample_id]))
    buckets = {}
    for name, spans in LENGTH_BINS.items():
        accuracies = [sum(hits[span]) / len(hits[span]) for span in spans if span in hits]
        if accuracies:
            buckets[name] = sum(accuracies) / len(accuracies)
    return buckets


def score_river_memory(subset: str, predictions: Predictions, data_dir: Path) -> float:
    """The accuracy of the questions of ``Live-Perception`` or ``Retro-Memory`` that have a
    prediction."""
    gold = _gold(subset, data_dir)
    refuse_mismatch(predictions, gold, complete=False)
    hits = [_hit(reply(sample_id, e), gold[sample_id]) for sample_id, e in predictions.items()]
    return sum(hits) / len(hits)


def _gold(subset: str, data_dir: Path) -> dict[str, str]:
    path = data_dir / "RIVER" / "annotations" / f"{subset}.json"
    return {
        f"{item['question_type']}/{item['question_id']}": item["correct_answer"].strip().upper()
        for item in json.loads(path.read_text())
    }


def _question_minutes(subset: str, data_dir: Path) -> dict[str, float]:
    path = data_dir / "RIVER" / "annotations" / f"{subset}.json"
    return {
        f"{item['question_type']}/{item['question_id']}": item["question_time"] / 60
        for item in json.loads(path.read_text())
    }


def _length_span(minutes: float) -> tuple[int, int]:
    """The span of :data:`LENGTH_BINS` that holds ``minutes``, the low edge included."""
    for spans in LENGTH_BINS.values():
        for low, high in spans:
            if low <= minutes < high:
                return low, high
    raise ValueError(f"{minutes:.2f} minutes is outside every length bin")


def _hit(text: str, letter: str) -> float:
    match = LETTER.match(text.strip())
    return float(match is not None and match.group(1) == letter)
