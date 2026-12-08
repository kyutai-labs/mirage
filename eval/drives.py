"""How a stream is driven through a model.

Each model sees every benchmark the same way: one stream at 1 FPS, its default system prompt,
greedy decoding, no speak bias. Only the user turns change:

* **prompted** (video QA, temporal grounding): the model stays silent on every frame, and the
  question comes with the last frame; silence is not allowed for that one reply.
* **proactive** (StreamingBench, RIVER, OmniMMI, ProactiveVideoQA): the model stays silent until the
  instruction arrives, then decides at every frame whether to reply.
* **sequential** (StreamingBench sequential QA): like prompted, with the earlier questions of the
  session asked at their own time and answered with their gold answers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from eval.baselines import Baseline
from eval.streams import Stream, Turn

if TYPE_CHECKING:
    from mirage.model import Mirage


def run_stream(
    model: Mirage | Baseline, stream: Stream, max_new_tokens: int, cell: str = ""
) -> list[tuple[int, str]]:
    """Drive ``stream`` through ``model``.

    :return: The ``(frame index, reply)`` of every reply the model generated (``""`` if silent).
    """
    if isinstance(model, Baseline):
        session = model.new_session(cell)
    else:
        from mirage.session import StreamingSession

        session = StreamingSession(model)
    # Several turns can arrive with one frame (a question and a subtitle in ProactiveVideoQA TV):
    # they are given as one user turn, joined by spaces
    turns: dict[int, list[Turn]] = {}
    for turn in stream.turns:
        turns.setdefault(turn.frame, []).append(turn)
    first_instruction = min(turns)
    last = len(stream.frames) - 1
    replies = []
    for i, (frame, t) in enumerate(zip(stream.frames, stream.times)):
        session.push_preprocessed_frame(frame, t)
        arrived = turns.get(i, [])
        if arrived:
            session.push_user(" ".join(turn.prompt for turn in arrived))
        answers = [turn.answer for turn in arrived if turn.answer is not None]
        if stream.drive == "proactive" and i >= first_instruction:
            replies.append((i, session.generate(max_new_tokens)))
        elif stream.drive != "proactive" and i == last:
            replies.append((i, session.generate(max_new_tokens, forbid_silence=True)))
        elif answers:
            session.push_reply(answers[-1])
        else:
            session.push_silence()
    return replies
