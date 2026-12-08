"""Temporal grounding: Charades-STA, ActivityNet and QVHighlights, as in TimeLens-Bench.

The sentence comes with the last frame of the clip and the model replies with a time span, in the
wording of the TimeLens grounder: "The event happens in <start time> - <end time> seconds". The
first span found in the reply (:func:`eval.score.timelens_parser.extract_time`) is compared with
the annotated span. The score is R@0.5: the share of annotations where the intersection over union
is at least 0.5. A silent reply, or one without a span, counts as a miss.

The annotations are the ``bench/`` files of TimeLens-Bench, under the licence of TimeLens, so they
are not shipped here: download them to ``<data_dir>/timelens/``. A file whose SHA-256 digest is not
the expected one (``SHA256``) is refused.
"""

import hashlib
import json
from pathlib import Path

from eval.score.predictions import Predictions, refuse_mismatch, reply
from eval.score.timelens_parser import extract_time, iou

SHA256 = {
    "charades": "03fce0f6ae7471d7bbaa0e9b86aaee3688d54884aac81a959fd37c4fc7d1cefd",
    "activitynet": "75ef9a1c5c62532b6436aa9004cf051fccac9f712b16a9a2dc6c90e7e70f3061",
    "qvhighlights": "a7f70291a531eaee6efde598c0a1674f0fef05c0a57a01aa3a1f5fb30390189d",
}


def score_grounding(dataset: str, predictions: Predictions, data_dir: Path) -> float:
    """R@0.5 on ``charades``, ``activitynet`` or ``qvhighlights``."""
    path = data_dir / "timelens" / f"{dataset}-timelens.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[dataset]:
        raise ValueError(f"{path} does not have the SHA-256 digest of the TimeLens-Bench file")
    gold = {
        f"tl_{video}_{i}": span
        for video, item in json.loads(path.read_text()).items()
        for i, span in enumerate(item["spans"])
    }
    refuse_mismatch(predictions, gold)
    hits = 0
    for sample_id, span in gold.items():
        spans = extract_time(reply(sample_id, predictions[sample_id]))
        hits += bool(spans) and iou(spans[0], span) >= 0.5
    return hits / len(gold)
