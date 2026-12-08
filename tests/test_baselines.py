import sys
from types import ModuleType, SimpleNamespace

import torch

from eval import baselines
from eval.baselines import Baseline, BaselineSession, load_baseline
from eval.drives import run_stream
from eval.streams import Stream, Turn


class Recorder(BaselineSession):
    def __init__(self) -> None:
        self.log: list[str] = []

    def push_preprocessed_frame(self, frame: torch.Tensor, t: float) -> None:
        self.log.append(f"frame {t:g}")

    def push_user(self, text: str) -> None:
        self.log.append(f"user {text}")

    def push_silence(self) -> None:
        self.log.append("silence")

    def push_reply(self, text: str) -> None:
        self.log.append(f"reply {text}")

    def generate(self, max_new_tokens: int = 64, forbid_silence: bool = False) -> str:
        self.log.append(f"generate {max_new_tokens} {forbid_silence}")
        return "now"


class Dummy(Baseline):
    vision = SimpleNamespace(preprocess=lambda frame: frame)

    def __init__(self) -> None:
        self.session = Recorder()

    def new_session(self, cell: str) -> Recorder:
        return self.session


def stream(drive: str, turns: list[Turn]) -> Stream:
    frames = [torch.zeros(3, 4, 4)] * 3
    return Stream("0", drive, frames, [0.0, 1.0, 2.0], [0.0, 1.0, 2.0], turns)


def test_a_registered_baseline_is_loaded_by_name(monkeypatch):
    module = ModuleType("eval.baselines.dummy")
    module.Dummy = Dummy  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "eval.baselines.dummy", module)
    monkeypatch.setitem(baselines.BASELINES, "dummy", "dummy:Dummy")
    assert isinstance(load_baseline("dummy"), Dummy)


def test_a_prompted_stream_is_silent_until_the_question_on_the_last_frame():
    model = Dummy()
    replies = run_stream(model, stream("prompted", [Turn(2, "Q?")]), 16)
    assert replies == [(2, "now")]
    assert model.session.log == [
        "frame 0", "silence", "frame 1", "silence", "frame 2", "user Q?", "generate 16 True",
    ]  # fmt: skip


def test_a_proactive_stream_decides_at_every_frame_from_the_instruction():
    model = Dummy()
    replies = run_stream(model, stream("proactive", [Turn(1, "Tell me")]), 20)
    assert replies == [(1, "now"), (2, "now")]
    assert model.session.log == [
        "frame 0", "silence", "frame 1", "user Tell me", "generate 20 False",
        "frame 2", "generate 20 False",
    ]  # fmt: skip
