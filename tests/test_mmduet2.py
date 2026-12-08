from collections import deque
from types import SimpleNamespace

import torch

from eval.baselines import Baseline
from eval.baselines.mmduet2 import NO_REPLY, _Session
from eval.drives import run_stream
from eval.streams import Stream, Turn


class FakeClient:
    """The queue of the authors' ProactiveInferenceClient, with a scripted model: a skip turn or an
    assistant turn is recorded without generating, a user turn generates one reply."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = deque(replies)
        self.calls: list[dict] = []
        self.model = SimpleNamespace(generate=self.generate)
        self.reset()

    def reset(self) -> None:
        self.query_queue: deque = deque()
        self.history: list[dict] = []

    def generate(self, **kwargs) -> str:
        self.calls.append(kwargs)
        return self.replies.popleft()

    def inference(self) -> None:
        while self.query_queue:
            query = self.query_queue.popleft()
            self.history.append(query)
            if query["role"] in ("system", "assistant") or query.get("skip_inference"):
                continue
            self.history.append(
                {"role": "assistant", "content": self.model.generate(max_new_tokens=512)}
            )


def text_of(turn: dict) -> str:
    return (
        "".join(part.get("text", "<image>") for part in turn["content"])
        if isinstance(turn["content"], list)
        else turn["content"]
    )


class Dummy(Baseline):
    vision = SimpleNamespace(preprocess=lambda frame: frame)

    def __init__(self, client: FakeClient) -> None:
        self.client = client

    def new_session(self, cell: str) -> _Session:
        self.client.reset()
        self.client.query_queue.append({"role": "system", "content": "sys"})
        return _Session(self.client, banned=[[7]])


def stream(drive: str, turns: list[Turn]) -> Stream:
    frames = [torch.zeros(3, 4, 4)] * 3
    return Stream("0", drive, frames, [0.0, 1.0, 2.0], [0.0, 1.0, 2.0], turns)


def test_a_proactive_frame_before_the_instruction_is_taught_silence_without_generating():
    client = FakeClient(["NO REPLY", "A", "NO REPLY"])
    replies = run_stream(Dummy(client), stream("proactive", [Turn(1, "Tell me")]), 20)
    assert replies == [(1, "A"), (2, "")]
    assert [call["max_new_tokens"] for call in client.calls] == [20, 20, 20]
    assert all("bad_words_ids" not in call for call in client.calls)
    assert [text_of(turn) for turn in client.history] == [
        "sys",
        "<image>",
        NO_REPLY,
        "Tell me",
        NO_REPLY,
        "<image>",
        "A",
        "<image>",
        NO_REPLY,
    ]


def test_a_prompted_question_is_answered_after_silent_frames_with_the_silence_banned():
    client = FakeClient(["B"])
    replies = run_stream(Dummy(client), stream("prompted", [Turn(2, "Q?")]), 16)
    assert replies == [(2, "B")]
    assert client.calls == [{"max_new_tokens": 16, "bad_words_ids": [[7]]}]
    assert [text_of(turn) for turn in client.history] == (
        ["sys"] + ["<image>", NO_REPLY] * 3 + ["Q?", "B"]
    )
