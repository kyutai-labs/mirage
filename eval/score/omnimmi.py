"""OmniMMI proactive alerting: the model is asked to alert when an event happens.

The score is the share of the 200 videos where the first alert falls inside the annotated window.
Alerts in the first second of the video are ignored, as in the official evaluation.
"""

import json
from pathlib import Path

from eval.score.predictions import Predictions, refuse_mismatch


def score_omnimmi_pa(predictions: Predictions, data_dir: Path) -> float:
    annotations = json.loads((data_dir / "OmniMMI" / "proactive_alerting.json").read_text())
    gold = {f"pa/{i}": item["answer"] for i, item in enumerate(annotations)}
    refuse_mismatch(predictions, gold)
    hits = 0
    for sample_id, (start, end) in gold.items():
        alerts = [e["t"] for e in predictions[sample_id] if e["text"].strip() and int(e["t"]) != 0]
        hits += bool(alerts) and start <= alerts[0] <= end
    return hits / len(gold)
