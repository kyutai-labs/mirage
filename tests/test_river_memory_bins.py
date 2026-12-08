import json

import pytest

from eval.score.predictions import Predictions
from eval.score.river_memory import length_buckets, score_river_memory


def _data(tmp_path):
    annotations = tmp_path / "RIVER" / "annotations"
    annotations.mkdir(parents=True)
    items = [  # (question_type, question_id, question_time in seconds, correct answer)
        ("Live-Perception", "a", 0.0, "A"),
        ("Live-Perception", "b", 299.0, "B"),  # 4.98 min: 0-5
        ("Live-Perception", "c", 300.0, "C"),  # 5 min: 5-10
        ("Live-Perception", "d", 1200.0, "D"),  # 20 min: 20-40
        ("Live-Perception", "e", 1260.0, "A"),  # 21 min: 20-40
    ]
    records = [
        {"question_type": qt, "question_id": qid, "question_time": t, "correct_answer": ans}
        for qt, qid, t, ans in items
    ]
    (annotations / "Live-Perception.json").write_text(json.dumps(records))
    return tmp_path


def test_bins_and_overall_score(tmp_path):
    data = _data(tmp_path)
    predictions: Predictions = {
        "Live-Perception/a": [{"t": 0.0, "text": "(A) yes"}],  # right, 0-5
        "Live-Perception/b": [{"t": 299.0, "text": "A"}],  # wrong, 0-5
        "Live-Perception/c": [{"t": 300.0, "text": "C"}],  # right, 5-10
        "Live-Perception/d": [],  # silent, 20-40: wrong
        "Live-Perception/e": [{"t": 1260.0, "text": "A."}],  # right, 20-40
    }
    buckets = length_buckets("Live-Perception", predictions, data)
    # 0-10 is the unweighted mean of 0-5 (1 of 2 right) and 5-10 (1 of 1 right)
    assert buckets == {"0-10": 0.75, "20-40": 0.5}
    assert score_river_memory("Live-Perception", predictions, data) == pytest.approx(3 / 5)


def test_silent_reply_keeps_its_bin(tmp_path):
    data = _data(tmp_path)
    predictions: Predictions = {"Live-Perception/d": []}
    assert length_buckets("Live-Perception", predictions, data) == {"20-40": 0.0}


def test_first_bin_is_one_key(tmp_path):
    data = _data(tmp_path)
    predictions: Predictions = {"Live-Perception/c": [{"t": 300.0, "text": "C"}]}
    assert list(length_buckets("Live-Perception", predictions, data)) == ["0-10"]


def test_unknown_prediction_is_refused(tmp_path):
    data = _data(tmp_path)
    with pytest.raises(ValueError):
        length_buckets("Live-Perception", {"Live-Perception/zz": []}, data)
