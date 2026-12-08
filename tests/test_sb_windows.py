"""centered@k and late@k of the StreamingBench proactive replies, on hand-made predictions."""

import json

import pytest

from eval.score.streamingbench import late_at, score_proactive, score_windows


@pytest.fixture
def data_dir(tmp_path):
    """Four proactive queries of one video, with the event at 20, 40, 60 and 80 seconds."""
    questions = [
        {"time_stamp": "0:00:10", "ground_truth_time_stamp": ts, "ground_truth_output": "yes"}
        for ts in ("0:00:20", "0:00:40", "0:01:00", "0:01:20")
    ]
    path = tmp_path / "streaming_bench/StreamingBench/src/data/questions_proactive.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps([{"video_path": "v1.mp4", "questions": questions}]))
    return tmp_path


PREDICTIONS = {
    # One second after the event; the earlier sentence containing "yes" does not count
    "v1/0:00:10/0:00:20": [{"t": 15.0, "text": "I see yes"}, {"t": 21.0, "text": "Yes."}],
    # Two seconds before the event: a timer, centered but not late
    "v1/0:00:10/0:00:40": [{"t": 38.0, "text": "yes"}],
    # Five seconds after the event: late only from a window of 5 seconds
    "v1/0:00:10/0:01:00": [{"t": 65.0, "text": "yes"}],
    # No reply
    "v1/0:00:10/0:01:20": [],
}


def test_windows_over_k(data_dir):
    # Deltas are +1, -2, +5 and a miss
    windows = score_windows(PREDICTIONS, data_dir, [0, 1, 2, 5])
    assert windows["centered"] == [0.0, 0.25, 0.5, 0.75]
    assert windows["late"] == [0.0, 0.25, 0.25, 0.5]


def test_late_at_2_is_the_scorer(data_dir):
    assert score_proactive(PREDICTIONS, data_dir) == 0.25


def test_late_window_excludes_timers():
    assert late_at([-0.5, 0.0, 2.0, 2.5, None], 2.0) == 2 / 5
