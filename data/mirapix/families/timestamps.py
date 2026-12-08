"""Look-back questions asking when something named in the stream was on screen.

The subject is a frame or a scene of the stream, named by its own description, a camera move named
by what it revealed, or a run that a family built and that the stream holds once. The answer is a moment, a range or a duration, spelled
as the frame tags of the stream so that the model reads the time off the stream and does not
convert between two clocks.
"""

from dataclasses import dataclass

from ..anchors import frame_anchors, scene_anchors
from ..config import MirapixConfig
from ..noun_phrases import agree
from ..plan import StreamContext, StreamPlan, register_family
from ..schedule import answer_is_usable
from ..stream import Frame, spans
from ..wording import caption_as_clause

_MOMENT_TEMPLATES = (
    "When was {subject} on screen?",
    "When did {subject} appear?",
)
_RANGE_TEMPLATES = (
    "When was {subject} on screen?",
    "During what time range was {subject} on screen?",
    "From when to when did the stream show {subject}?",
)
_GENERIC_RANGE_TEMPLATES = (
    "When was {subject} shown?",
    "During what time range was {subject} on screen?",
    "From when to when did the stream show {subject}?",
)
_PAN_RANGE_TEMPLATES = (
    "When was {subject}?",
    "During what time range was {subject}?",
)
_DURATION_TEMPLATES = ("How long was {subject} on screen?",)
_PAN_DURATION_TEMPLATES = ("How long was {subject}?",)
_PAN_REVEAL_TEMPLATES = (
    "When did {subject} come into view?",
    "At what time {verb} {subject} revealed?",
    "When did the camera reveal {subject}?",
)


@dataclass(frozen=True)
class _Candidate:
    """What a question can be about: a stretch of frames, how it is named, and what it is.

    :param kind: ``"pan_action"`` and ``"pan_reveal"`` for a camera move and its reveal,
        ``"generic"`` for a kind of run named by its kind, otherwise ``"still"`` or ``"scene"``.
    """

    start: Frame
    end: Frame
    subject: str
    kind: str


@register_family
class TimestampQuestions:
    ORDER = 101

    def is_active(self, config: MirapixConfig) -> bool:
        return bool(config.timestamp_question_fraction)

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        config = ctx.config
        if ctx.rng.random() >= config.timestamp_question_fraction:
            return
        frames = ctx.stream.positions().frames
        candidates = [
            _Candidate(anchor.start, anchor.end, "the frame showing " + anchor.phrase, "still")
            for anchor in frame_anchors(frames, plan.instructions)
        ]
        candidates += [
            _Candidate(
                anchor.start,
                anchor.end,
                "the scene showing " + caption_as_clause(anchor.phrase),
                "scene",
            )
            for anchor in scene_anchors(frames, plan.instructions)
        ]
        # A camera move can be named by what it revealed when the stream holds one.
        pans = [landmark for landmark in plan.landmarks if landmark.kind == "camera_pan"]
        if len(pans) == 1:
            landmark = pans[0]
            category = landmark.description.split(" to reveal ", 1)[1]
            candidates += [
                _Candidate(landmark.start, landmark.end, landmark.description, "pan_action"),
                _Candidate(landmark.end, landmark.end, category, "pan_reveal"),
            ]
        # A kind of run that the stream holds exactly once can be named by its kind.
        for kind, subject in (
            ("docci_scan", "the document scan"),
            ("image_diff", "the image-change clip"),
        ):
            runs = [run for run in spans(frames) if run[0].kind == kind]
            if len(runs) == 1:
                candidates.append(_Candidate(runs[0][0], runs[0][-1], subject, "generic"))
        candidates = list({candidate.start: candidate for candidate in candidates}.values())

        available = [
            candidate
            for candidate in candidates
            if not any(
                question.mode == "retrospective"
                for question in ctx.schedule.by_frame.get(candidate.start, ())
            )
        ]
        if len(available) < config.timestamp_question_min:
            return
        count = min(
            ctx.rng.randint(config.timestamp_question_min, config.timestamp_question_max),
            len(available),
        )
        snapshot = ctx.stream.positions()
        for candidate in ctx.rng.sample(available, count):
            start = snapshot.seconds(candidate.start)
            end = snapshot.seconds(candidate.end)
            if candidate.kind == "pan_reveal":
                question = ctx.rng.choice(_PAN_REVEAL_TEMPLATES).format(
                    subject=candidate.subject,
                    verb=agree(candidate.subject.removeprefix("the "), "was", "were"),
                )
                answer = f"At {plan.frame_time(candidate.start)}."
            elif start == end:
                question = ctx.rng.choice(_MOMENT_TEMPLATES).format(subject=candidate.subject)
                answer = f"At {plan.frame_time(candidate.start)}."
            elif ctx.rng.choice(("range", "duration")) == "duration":
                templates = (
                    _PAN_DURATION_TEMPLATES
                    if candidate.kind == "pan_action"
                    else _DURATION_TEMPLATES
                )
                question = ctx.rng.choice(templates).format(subject=candidate.subject)
                answer = f"{end - start:g} second" + ("." if end - start == 1 else "s.")
            else:
                if candidate.kind == "pan_action":
                    templates = _PAN_RANGE_TEMPLATES
                elif candidate.kind == "generic":
                    templates = _GENERIC_RANGE_TEMPLATES
                else:
                    templates = _RANGE_TEMPLATES
                question = ctx.rng.choice(templates).format(subject=candidate.subject)
                answer = (
                    f"From {plan.frame_time(candidate.start)} to {plan.frame_time(candidate.end)}."
                )
            if answer_is_usable(answer, config.max_answer_chars):
                ctx.schedule.add_retrospective(
                    candidate.start, question, answer, candidate.end, self_naming=True
                )
