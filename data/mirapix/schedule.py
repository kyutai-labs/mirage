"""When each question of a stream is asked and when it is answered.

Every (question, answer) pair of a frame gets one of three horizons:

- ``inline``: asked at the frame and answered right away, about the current frame;
- ``proactive``: turned into a standing instruction, "when you see an image that can be described
  as X, output CODEWORD". The model stays silent until a frame matches, then speaks;
- ``retrospective``: asked later in the stream, about this frame (a look-back).

A fourth mode, ``poll``, is not drawn here: a family puts a question at a frame it chose with
:meth:`StreamSchedule.add_poll`.
"""

import random
from dataclasses import dataclass, field, replace
from typing import Literal

from .stream import CONDITIONABLE_KINDS, Frame, Stream
from .wording import CODEWORDS, normalize_condition_text

QuestionMode = Literal["inline", "poll", "proactive", "retrospective"]

# Answers that are not answers. Waiting for an image that "answers X" with "Unanswerable." would
# teach the model to speak up and say it cannot tell.
_NON_ANSWERS = (
    "unanswerable",
    "cannot be determined",
    "can't be determined",
    "cannot be answered",
    "not enough information",
    "insufficient information",
    "no information",
    "as an ai",
    "i cannot",
    "i'm sorry",
    "n/a",
)


@dataclass(frozen=True)
class ScheduledQuestion:
    """One question of a frame, and how it is asked.

    :param frame: the frame whose pairs hold the question.
    :param pair_index: index of the question in ``frame.pairs``.
    :param mode: the horizon of the question.
    :param span_end: last frame of the stretch a look-back is about, or None for a single frame.
    :param self_naming: whether the stored question already says what it is about, so a look-back
        adds no reference.
    :param ask_frame: frame the question is put at when that is not the frame owing the answer.
    """

    frame: Frame
    pair_index: int
    mode: QuestionMode
    span_end: Frame | None = None
    self_naming: bool = False
    ask_frame: Frame | None = None


@dataclass
class StreamSchedule:
    """The questions of a stream and how they are asked.

    :param questions: every scheduled question, in stream order.
    :param preamble_order: frames whose proactive instruction is given, in the order given.
    :param retrospective_order: frames asked about by a look-back.
    :param labels: proactive frame to its codeword.
    """

    questions: list[ScheduledQuestion]
    preamble_order: list[Frame]
    retrospective_order: list[Frame]
    labels: dict[Frame, str]
    by_frame: dict[Frame, list[ScheduledQuestion]] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        for question in self.questions:
            self.by_frame.setdefault(question.frame, []).append(question)

    def frame_question(self, frame: Frame, mode: QuestionMode) -> ScheduledQuestion:
        """The frame's question scheduled in ``mode``; a frame has at most one of each."""
        return next(q for q in self.by_frame.get(frame, ()) if q.mode == mode)

    def add_poll(self, frame: Frame, question: str, answer: str) -> None:
        """Put a question at ``frame``, about the stream as it stands there.

        :param frame: the frame the question is put at.
        :param question: what is put to the model.
        :param answer: what is owed in reply.
        """
        scheduled = ScheduledQuestion(frame, len(frame.pairs), "poll")
        frame.pairs.append((question, answer))
        self.questions.append(scheduled)
        self.by_frame.setdefault(frame, []).append(scheduled)

    def add_retrospective(
        self,
        frame: Frame,
        question: str,
        answer: str,
        span_end: Frame | None = None,
        *,
        self_naming: bool = False,
    ) -> None:
        """Register a look-back at ``frame``, asked once the stream has moved past it.

        :param frame: the frame the look-back is about, or the first frame of the stretch it covers.
        :param question: what is put to the model.
        :param answer: what is owed in reply.
        :param span_end: last frame of the stretch, when the look-back covers one.
        :param self_naming: whether the question already says what it is about.
        """
        scheduled = ScheduledQuestion(
            frame, len(frame.pairs), "retrospective", span_end, self_naming
        )
        frame.pairs.append((question, answer))
        self.questions.append(scheduled)
        self.by_frame.setdefault(frame, []).append(scheduled)
        self.retrospective_order.append(frame)

    def set_span_end(self, question: ScheduledQuestion, span_end: Frame) -> None:
        """Widen a look-back to a stretch that now ends at ``span_end``."""
        widened = replace(question, span_end=span_end)
        self.questions[self.questions.index(question)] = widened
        held = self.by_frame[question.frame]
        held[held.index(question)] = widened

    def move_question(
        self, question: ScheduledQuestion, frame: Frame, pair_index: int, ask_frame: Frame | None
    ) -> None:
        """Owe the answer of a question at a later frame than the one it was scheduled against.

        The caller puts the text at ``pair_index`` of ``frame`` first. The pair left behind stays
        in its frame, unscheduled.

        :param question: the question to move.
        :param frame: the frame that owes the answer from now on.
        :param pair_index: index of the question in ``frame.pairs``.
        :param ask_frame: frame the question is put at, or None to ask it where the answer is owed.
        """
        moved = replace(question, frame=frame, pair_index=pair_index, ask_frame=ask_frame)
        self.questions[self.questions.index(question)] = moved
        held = self.by_frame[question.frame]
        held.remove(question)
        if not held:
            del self.by_frame[question.frame]
        self.by_frame.setdefault(frame, []).append(moved)

    def unschedule(self, question: ScheduledQuestion) -> None:
        """Drop one question, by identity. A frame can carry several inline questions."""
        self.questions = [other for other in self.questions if other is not question]
        remaining = [
            other for other in self.by_frame.get(question.frame, ()) if other is not question
        ]
        if remaining:
            self.by_frame[question.frame] = remaining
        else:
            self.by_frame.pop(question.frame, None)


def answer_is_usable(text: str, max_chars: int) -> bool:
    """Whether an answer can be owed at a frame: a real answer, and short enough to be one.

    :param text: the answer as the model would have to produce it.
    :param max_chars: longest answer allowed, or 0 for no limit.
    """
    stripped = " ".join(text.split())
    if not stripped or (max_chars and len(stripped) > max_chars):
        return False
    lowered = stripped.casefold()
    return not any(phrase in lowered for phrase in _NON_ANSWERS)


def assign_schedule(
    stream: Stream,
    rng: random.Random,
    proactive_fraction: float,
    retrospective_fraction: float,
    margin: int,
    max_answer_chars: int,
) -> StreamSchedule:
    """Give every pair of the stream a horizon.

    Each frame draws its own mode with a single coin flip, so any mix is reachable (all inline, all
    look-backs, any count, any order) and the counts vary from stream to stream. A frame can be
    proactive from ``margin`` frames in, so something precedes the rule, and a look-back only up to
    ``margin`` frames from the end, so something follows it.

    :param stream: the stream, whose frames hold their pairs.
    :param rng: generator of the stream.
    :param proactive_fraction: chance that an eligible frame becomes a standing instruction.
    :param retrospective_fraction: chance that an eligible frame becomes a look-back.
    :param margin: frames kept free at the start for rules and at the end for look-backs.
    :param max_answer_chars: longest answer a look-back may owe, 0 for no limit.
    """
    frames = stream.frames
    count = len(frames)
    inline = StreamSchedule(
        [
            ScheduledQuestion(frame, pair, "inline")
            for frame in frames
            for pair in range(len(frame.pairs))
        ],
        [],
        [],
        {},
    )
    # The cutoff makes the proactive window (g >= margin) and the look-back one (g < count - margin)
    # overlap, so no stream is forced into a single mode by its length alone.
    if count < 2 * margin + 1 or (proactive_fraction == 0 and retrospective_fraction == 0):
        return inline

    # A caption frame owes no answer: its description is the condition and its answer is empty.
    answerable = [
        [
            pair
            for pair, (_, answer) in enumerate(frame.pairs)
            if frame.kind in CONDITIONABLE_KINDS or answer_is_usable(answer, max_answer_chars)
        ]
        for frame in frames
    ]
    conditionable = [
        list(range(len(frame.pairs))) if frame.kind in CONDITIONABLE_KINDS else []
        for frame in frames
    ]
    proactive_groups: list[int] = []
    retrospective_groups: list[int] = []
    for g, frame in enumerate(frames):
        if not frame.pairs:
            continue
        visual = frame.image is not None
        proactive_ok = g >= margin and visual and bool(conditionable[g])
        retrospective_ok = (
            g < count - margin
            and visual
            and frame.kind not in CONDITIONABLE_KINDS
            and bool(answerable[g])
        )
        r = rng.random()
        if proactive_ok and r < proactive_fraction:
            proactive_groups.append(g)
            continue
        base = proactive_fraction if proactive_ok else 0.0
        if retrospective_ok and base <= r < base + retrospective_fraction:
            retrospective_groups.append(g)

    chosen_pairs = {g: rng.choice(conditionable[g]) for g in proactive_groups}
    # Two instructions with the same condition are ambiguous, since nothing says which codeword a
    # matching image should emit. The repeat is dropped, not demoted to an inline question.
    dropped_pairs: dict[int, int] = {}
    seen: set[str] = set()
    kept: list[int] = []
    for g in sorted(proactive_groups):
        normalized = normalize_condition_text(frames[g].pairs[chosen_pairs[g]][0])
        if normalized in seen:
            dropped_pairs[g] = chosen_pairs[g]
            continue
        seen.add(normalized)
        kept.append(g)
    proactive_groups = kept

    preamble_order = list(proactive_groups)
    rng.shuffle(preamble_order)
    retrospective_order = list(retrospective_groups)
    rng.shuffle(retrospective_order)
    labels: dict[int, str] = {}
    for g in preamble_order:
        label = rng.choice(CODEWORDS)
        while label in labels.values():
            label = rng.choice(CODEWORDS)
        labels[g] = label
    retrospective_pairs = {g: rng.choice(answerable[g]) for g in retrospective_groups}
    questions = []
    for g, frame in enumerate(frames):
        for pair in range(len(frame.pairs)):
            if dropped_pairs.get(g) == pair:
                continue
            if g in labels and pair == chosen_pairs[g]:
                mode: QuestionMode = "proactive"
            elif g in retrospective_pairs and pair == retrospective_pairs[g]:
                mode = "retrospective"
            else:
                mode = "inline"
            questions.append(ScheduledQuestion(frame, pair, mode))
    return StreamSchedule(
        questions,
        [frames[g] for g in preamble_order],
        [frames[g] for g in retrospective_order],
        {frames[g]: label for g, label in labels.items()},
    )
