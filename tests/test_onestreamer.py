from types import SimpleNamespace

from eval.baselines.onestreamer import MAX_ROUNDS, SILENCE, STANDBY, _Session, parse_reply


class FakeGenerate:
    """What ``model.generate`` is called with (the banned tokens of a forced answer)."""

    def __init__(self) -> None:
        self.kwargs: list[dict] = []

    def __call__(self, **kwargs):
        self.kwargs.append(kwargs)


class FakeEngine:
    """The authors' engine on a fixed reply: it records the chat it is given."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.chats: list[list[dict]] = []
        self.processor = SimpleNamespace(
            tokenizer=SimpleNamespace(
                convert_tokens_to_ids=lambda tag: {SILENCE: 1, STANDBY: 2}[tag]
            )
        )
        self.model = SimpleNamespace(generate=FakeGenerate())

    def infer(self, data: dict, max_tokens: int = 128, temperature: float = 0.0) -> str:
        self.chats.append(data["messages"])
        self.model.generate(max_new_tokens=max_tokens)
        return self.reply


def push(session: _Session, t: float, *turns: str) -> None:
    session.push_preprocessed_frame(f"frame{t:g}", t)
    for turn in turns:
        session.push_user(turn)


def test_a_reply_is_an_answer_only_if_it_starts_with_the_response_tag():
    assert parse_reply("</Response> A cat.") == "A cat."
    assert parse_reply("</Standby>") is None
    assert parse_reply("</Response>") == ""


def test_rounds_before_the_instruction_are_silent_and_not_generated():
    engine = FakeEngine("</Response> late")
    session = _Session(engine, "SYS")
    push(session, 0)
    session.push_silence()
    push(session, 1, "Tell me")
    assert session.generate(20) == "late"
    assert engine.chats == [[
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "<0s-1s>\n<image>"},
        {"role": "assistant", "content": SILENCE},
        {"role": "user", "content": "Tell me\n<1s-2s>\n<image>"},
    ]]  # fmt: skip


def test_a_forced_answer_bans_silence_and_drops_the_control_tags():
    engine = FakeEngine("</Response> A dog.")
    session = _Session(engine, "SYS")
    push(session, 0, "Q?")
    assert session.generate(16, forbid_silence=True) == "A dog."
    assert engine.model.generate.kwargs == [{"max_new_tokens": 16, "bad_words_ids": [[1], [2]]}]
    assert isinstance(engine.model.generate, FakeGenerate)


def test_a_carried_turn_stays_in_the_first_round_of_the_window():
    engine = FakeEngine(SILENCE)
    session = _Session(engine, "SYS")
    push(session, 0, "Remember this")
    session.push_silence()
    last = MAX_ROUNDS + 2
    first = last + 1 - MAX_ROUNDS
    for t in range(1, last):
        push(session, t)
        session.push_silence()
    push(session, last)
    session.generate(20)
    assert engine.chats[0][1]["content"] == f"Remember this\n<{first}s-{first + 1}s>\n<image>"
    assert len(engine.chats[0]) == 1 + 2 * MAX_ROUNDS - 1
