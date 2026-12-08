import json

from eval.score import river


def _data(tmp_path):
    annotations = tmp_path / "RIVER" / "annotations"
    annotations.mkdir(parents=True)
    items = [
        {"question_type": "Pro-Response-Instant@medium", "question_id": f"v@{i}",
         "question_time": 0.0, "time_reference": cue, "duration_sec": 100.0}
        for i, cue in enumerate([40.0, 40.0, 40.0, [85.0, 90.0]])
    ]  # fmt: skip
    (annotations / "Pro-Response-Instant.json").write_text(json.dumps(items))
    return tmp_path


def test_official_window_credits_early_and_silent_replies(tmp_path):
    data = _data(tmp_path)
    reply = lambda t: [{"t": t, "text": "now"}]  # noqa: E731
    predictions = {
        "Pro-Response-Instant@medium/v@0": reply(26.0),  # 14 s early: inside +-15 s
        "Pro-Response-Instant@medium/v@1": reply(41.0),  # 1 s late
        "Pro-Response-Instant@medium/v@2": [],  # silent: scored as a reply at 100 s, 60 s late
        "Pro-Response-Instant@medium/v@3": reply(86.0),  # the first time of a list is the cue
    }
    assert river.score_river_instant_official("medium", predictions, data) == 3 / 4
    assert river.score_river_instant("medium", predictions, data) == 2 / 4
    assert river.silent_river_instant_official("medium", data) == 1 / 4


def test_an_early_acknowledgement_is_not_the_reply(tmp_path):
    """Both scores skip what the model says within 2 s of the instruction (the authors' code's
    ``_noack`` keys, which the paper uses): the acknowledgement does not count as an early alert."""
    data = _data(tmp_path)
    predictions = {
        "Pro-Response-Instant@medium/v@0": [
            {"t": 1.0, "text": "OK, I will tell you"},
            {"t": 41.0, "text": "now"},
        ]
    }
    assert river.score_river_instant_official("medium", predictions, data) == 1.0
    assert river.score_river_instant("medium", predictions, data) == 1.0
