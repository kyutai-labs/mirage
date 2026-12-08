from types import SimpleNamespace

import numpy as np
import pytest

from eval.baselines.aura import ACK, SILENT_TEXT, SILENT_TOKEN_ID, Aura, clean, fit_pixels


class History:
    """What the session of AURA records: the messages it is given, in order."""

    def __init__(self, **kwargs):
        self.messages: list[tuple] = []

    def _reset(self):
        pass

    def add_user_message(self, text, video_tuple=None):
        self.messages.append(("user", text, video_tuple is not None))

    def add_assistant_message(self, text):
        self.messages.append(("assistant", text))


def session(cell: str, token_ids=(5,), text=": yes"):
    model = SimpleNamespace(
        history_class=History,
        generate=lambda history, max_new_tokens, forbid: SimpleNamespace(
            token_ids=token_ids, text=text
        ),
    )
    return Aura.new_session(model, cell)  # type: ignore[arg-type]


def test_a_question_is_acknowledged_on_every_cell_but_streamingbench_proactive():
    for cell, acknowledged in (("river_instant_short", True), ("sb_proactive", False)):
        s = session(cell)
        s.push_preprocessed_frame(np.zeros((4, 4, 3), np.uint8), 0.0)
        s.push_user("Tell me")
        assert s.generate(20) == "yes"
        sent = s.history.messages[:-1]
        if acknowledged:
            assert sent == [("user", "Tell me", False), ("assistant", ACK), ("user", "", True)]
        else:
            assert sent == [("user", "Tell me", True)]


def test_a_forced_answer_carries_the_question_on_the_frame_without_acknowledgement():
    s = session("nextqa_mc")
    s.push_preprocessed_frame(np.zeros((4, 4, 3), np.uint8), 0.0)
    s.push_user("Question?")
    s.generate(16, forbid_silence=True)
    assert s.history.messages[0] == ("user", "Question?", True)


def test_the_first_token_decides_silence():
    s = session("river_instant_short", token_ids=(SILENT_TOKEN_ID,), text="<|silent|>")
    s.push_preprocessed_frame(np.zeros((4, 4, 3), np.uint8), 0.0)
    assert s.generate(20) == ""
    assert s.history.messages[-1] == ("assistant", SILENT_TEXT)


def test_clean_drops_markers_and_the_punctuation_that_opens_a_reply():
    assert clean(": C") == "C"
    assert clean(".B") == "B"
    assert clean("<|im_end|>3") == "3"
    assert clean(".5") == ".5"


def test_fit_pixels_keeps_a_frame_within_the_bounds():
    pytest.importorskip("cv2")
    big = np.zeros((1080, 1920, 3), np.uint8)
    h, w = fit_pixels(big).shape[:2]
    assert h * w <= 448 * 448 and abs(w / h - 1920 / 1080) < 0.02
    h, w = fit_pixels(np.zeros((27, 104, 3), np.uint8)).shape[:2]
    assert h * w >= 65536
