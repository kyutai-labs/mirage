"""Hold a question, then answer it about a frame that has not been shown yet.

Every other unit is answered at once, from memory, or when a condition fires. None asks the model to
be told something now and act on it later, at a moment it cannot yet see. A deferred rule does: "On
the next new image after <anchor>, describe what you see". The rule arrives early, the anchor
arrives later, and the answer is owed on the frame after it.

The target's pixels do not exist earlier in the stream: the family draws it from a source and
inserts it directly after the anchor, so there is nothing to answer early. The anchor identifies the
target by position and never by content, so a stream may hold many similar frames without the
reference becoming ambiguous. Frames between delivery and anchor are ordinary supervised silence,
and the gap between delivery and anchor is drawn per item, so "speak k frames after the rule" is
wrong too.

Three families share the construction. They differ in where the answer comes from: a caption of
a drawn image, the answer to a drawn question, or the letter of a drawn multiple choice question.
"""

from typing import ClassVar

from ..anchors import frame_anchors, scene_anchors
from ..config import MirapixConfig
from ..mcq import STREAMINGBENCH_PREAMBLE, parse_multiple_choice, render_mcq_layout
from ..plan import StreamContext, StreamPlan, register_family, target_available
from ..stream import Frame, PositionSnapshot
from ..wording import expand_wordings, frame_word, sample_template
from .support import SourceImage, sample_caption_rows, sample_qa_row

# Subsets whose questions parse as multiple choice, so that the draw does not decode images
# searching for the rare such rows elsewhere.
MCQ_SUBSETS = frozenset(
    {
        "ai2d_merged",
        "figureqa(mathv360k)",
        "iconqa",
        "iconqa(mathv360k)",
        "intergps",
        "mavis_math_rule_geo",
        "scienceqa",
        "visual7w",
    }
)

_ASK = (
    "say what it shows",
    "describe what you see",
    "tell me what is in it",
    "give me a short description",
)
_SCENE_NEUTRAL_ASK = (
    "say what is shown",
    "describe what you see",
    "tell me what you see",
    "give me a short description of the scene",
)
_REPLY = ("answer this", "answer this question", "give me the answer", "tell me the answer")

# The sentence frames of a rule whose anchor is a single moment, and of one whose anchor is a
# stretch, a scene shown whole, then panned, then cut. A scene is spoken about as a scene, and the
# target stays a picture, because it is one.
_CAPTION_FRAMES = (
    'On the next new {image_word} after "{anchor}", {ask}.',
    'When "{anchor}" has been shown, look at the {image_word} that follows and {ask}.',
    'Once you see "{anchor}", wait for the next {image_word} and {ask}.',
    'After "{anchor}" appears, take the {image_word} straight after it and {ask}.',
    'The {image_word} that comes after "{anchor}" -- when it arrives, {ask}.',
    'Hold this until "{anchor}" has passed, then for the next {image_word}, {ask}.',
)
_SCENE_FRAMES = (
    "On the first new {image_word} after {anchor}, {ask}.",
    "When {anchor} has finished, look at the {image_word} that follows and {ask}.",
    "Once {anchor} is over, wait for the next {image_word} and {ask}.",
    "After {anchor} ends, take the {image_word} straight after it and {ask}.",
    "The {image_word} that comes once {anchor} has run its course -- {ask}.",
    "Hold this until {anchor} has passed, then for the next {image_word}, {ask}.",
)
_SCENE_NEUTRAL_CAPTION_FRAMES = (
    'In what comes after "{anchor}", {ask}.',
    'In the next scene after "{anchor}", {ask}.',
    'Once "{anchor}" is over, {ask}.',
)
_SCENE_NEUTRAL_SCENE_FRAMES = (
    "In what comes after {anchor}, {ask}.",
    "In the next scene after {anchor}, {ask}.",
    "Once {anchor} is over, {ask}.",
)

CAPTION_TEMPLATES = expand_wordings(_CAPTION_FRAMES, ask=_ASK)
SCENE_TEMPLATES = expand_wordings(_SCENE_FRAMES, ask=_ASK)
SCENE_NEUTRAL_CAPTION_TEMPLATES = expand_wordings(
    _SCENE_NEUTRAL_CAPTION_FRAMES, ask=_SCENE_NEUTRAL_ASK
)
SCENE_NEUTRAL_SCENE_TEMPLATES = expand_wordings(_SCENE_NEUTRAL_SCENE_FRAMES, ask=_SCENE_NEUTRAL_ASK)

# The held question comes last, since set inside the sentence it reads as a subordinate clause of
# the rule and not as the thing being asked.
QUESTION_TEMPLATES = expand_wordings(
    (
        'On the next new {image_word} after "{anchor}", {reply}. {question}',
        'When "{anchor}" has been shown, look at the {image_word} that follows and {reply}. '
        "{question}",
        'Once you see "{anchor}", wait for the next {image_word} and {reply}. {question}',
        'After "{anchor}" appears, take the {image_word} straight after it and {reply}. {question}',
        'The {image_word} that comes after "{anchor}" -- when it arrives, {reply}. {question}',
        'Hold this until "{anchor}" has passed, then for the next {image_word}, {reply}. '
        "{question}",
    ),
    reply=_REPLY,
)
QUESTION_SCENE_TEMPLATES = expand_wordings(
    (
        "On the first new {image_word} after {anchor}, {reply}. {question}",
        "When {anchor} has finished, look at the {image_word} that follows and {reply}. {question}",
        "Once {anchor} is over, wait for the next {image_word} and {reply}. {question}",
        "After {anchor} ends, take the {image_word} straight after it and {reply}. {question}",
        "The {image_word} that comes once {anchor} has run its course -- {reply}. {question}",
        "Hold this until {anchor} has passed, then for the next {image_word}, {reply}. {question}",
    ),
    reply=_REPLY,
)
QUESTION_SCENE_NEUTRAL_CAPTION_TEMPLATES = expand_wordings(
    (
        'In what comes after "{anchor}", {reply}. {question}',
        'In the next scene after "{anchor}", {reply}. {question}',
        'Once "{anchor}" is over, {reply}. {question}',
    ),
    reply=_REPLY,
)
QUESTION_SCENE_NEUTRAL_SCENE_TEMPLATES = expand_wordings(
    (
        "In what comes after {anchor}, {reply}. {question}",
        "In the next scene after {anchor}, {reply}. {question}",
        "Once {anchor} is over, {reply}. {question}",
    ),
    reply=_REPLY,
)

# RIVER's evaluation instruction, verbatim, among rewordings of it, so that what the model learns
# is the meaning of "watch, then answer" and not one string. Rewordings that mention options go
# only on multiple choice rules.
RIVER_WATCH_CUE = (
    "Carefully watch the video and pay attention to the cause and sequence of events, the detail "
    "and movement of objects, and the action and pose of persons. Based on your observations, "
    "select the best option that accurately addresses the question."
)
_RIVER_STYLE_CUES = (
    "Carefully watch the video and pay attention to the sequence of events and the details of what "
    "appears.",
    "Watch the video closely, paying attention to the order of events and to how objects and "
    "people move.",
    "Pay careful attention to the video: the events, the details of objects and what people do.",
    "Carefully follow the video and keep track of what happens, in what order, and to what.",
)
_RIVER_STYLE_OPTION_CUES = (
    RIVER_WATCH_CUE,
    "Carefully watch the video and pay attention to the sequence of events and the details of "
    "objects and persons. Based on what you observe, choose the option that best answers the "
    "question.",
    "Watch the video closely, noting the order of events and how objects and people move. Then "
    "pick the best option.",
    "Pay attention to the cause and order of events, the objects and the people in the video, and "
    "select the option that best answers the question.",
)
_GENERIC_WATCH_CUES = (
    "Watch the video carefully; the answer comes later.",
    "Keep watching -- answer once you have seen it.",
    "Pay close attention and wait for the relevant scene before answering.",
    "Watch carefully and answer only when the needed scene arrives.",
    "Keep observing; respond when you have seen what is needed.",
    "Follow the video closely and wait to answer.",
    "Stay attentive; the evidence for the answer appears later.",
    "Continue watching carefully before giving the answer.",
    "Observe what follows and answer when the evidence is visible.",
    "Watch closely; do not answer until you have seen the relevant scene.",
)
WATCH_CUES = _RIVER_STYLE_CUES + _GENERIC_WATCH_CUES
OPTION_WATCH_CUES = _RIVER_STYLE_OPTION_CUES + WATCH_CUES


class _Deferred:
    """One deferred rule: told early, answered on a frame inserted after its anchor."""

    # Before the families that repaint caption pixels: the anchor is quoted by its own words, so
    # nothing may rewrite what it shows.
    ORDER = 26

    CAPTION_TEMPLATES: ClassVar[tuple[str, ...]] = CAPTION_TEMPLATES
    SCENE_TEMPLATES: ClassVar[tuple[str, ...]] = SCENE_TEMPLATES
    SCENE_NEUTRAL_CAPTION_TEMPLATES: ClassVar[tuple[str, ...]] = SCENE_NEUTRAL_CAPTION_TEMPLATES
    SCENE_NEUTRAL_SCENE_TEMPLATES: ClassVar[tuple[str, ...]] = SCENE_NEUTRAL_SCENE_TEMPLATES
    # Whether two rules may owe the same answer. They may when it is a letter.
    SHARES_ANSWERS = False
    CUES: ClassVar[tuple[str, ...]] = WATCH_CUES

    def _share(self, config: MirapixConfig) -> float:
        """The chance, per item, that this family builds one."""
        raise NotImplementedError

    def _target(
        self, ctx: StreamContext, anchor: Frame
    ) -> tuple[SourceImage, str, dict[str, str]] | None:
        """The image to insert, the answer owed on it, and any further fields of the template."""
        raise NotImplementedError

    def is_active(self, config: MirapixConfig) -> bool:
        return bool(self._share(config))

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        for _ in range(ctx.config.deferred_max_items):
            if ctx.rng.random() >= self._share(ctx.config) or not self._build_one(ctx, plan):
                return

    def _build_one(self, ctx: StreamContext, plan: StreamPlan) -> bool:
        """Place one deferred rule, or return False when this stream cannot carry another."""
        config = ctx.config
        snapshot = ctx.stream.positions()
        candidates = [
            *frame_anchors(snapshot.frames, plan.instructions),
            *scene_anchors(snapshot.frames, plan.instructions),
        ]
        dependencies = {
            snapshot.index(frame) for frame in plan.image_dependencies if frame in snapshot.frames
        }
        gap = config.deferred_min_gap
        # Room for the rule to be delivered before the anchor starts, and for the target to be
        # inserted after the anchor ends, which for a scene are different frames.
        eligible = [
            candidate
            for candidate in candidates
            if snapshot.index(candidate.start) >= gap
            and candidate.after(snapshot) <= len(snapshot.frames) - 1
            and all(abs(snapshot.index(candidate.start) - index) >= gap for index in dependencies)
            and all(abs(candidate.after(snapshot) - index) >= gap for index in dependencies)
        ]
        if not eligible:
            return False
        anchor = ctx.rng.choice(eligible)
        # After the whole anchor: for a scene, past its last frame and never inside it.
        if not ctx.stream.can_insert_after(anchor.end):
            return False
        carrier = self._carrier(ctx, plan, snapshot, snapshot.index(anchor.start))
        if carrier is None:
            return False
        drawn = self._target(ctx, anchor.start)
        if drawn is None:
            return False
        source, answer, fields = drawn
        answer = answer.strip()
        if self.SHARES_ANSWERS and any(
            target.owner == type(self).__name__ and answer in answers
            for target, answers in plan.extra_fires.items()
        ):
            return False
        # Two rules owing the same words make each one's supervision ambiguous.
        if not answer or (
            not self.SHARES_ANSWERS and not target_available(answer, plan, ctx.schedule)
        ):
            return False

        (target,) = ctx.stream.insert_after(
            anchor.end, 1, kind="deferred_target", owner=type(self).__name__
        )
        ctx.stream.locked.add(anchor.end)
        target.show(source.image, source.img_id)
        target.describable = False
        stretch = anchor.end is not anchor.start
        templates = self.SCENE_TEMPLATES if stretch else self.CAPTION_TEMPLATES
        scene_neutral = ctx.rng.random() < config.deferred_scene_neutral_fraction
        if scene_neutral:
            templates = (
                self.SCENE_NEUTRAL_SCENE_TEMPLATES
                if stretch
                else self.SCENE_NEUTRAL_CAPTION_TEMPLATES
            )
        # The caption templates quote the anchor, the scene ones do not.
        template_fields = {"anchor": anchor.phrase, **fields}
        if not scene_neutral:
            template_fields["image_word"] = frame_word(ctx.rng, 1)
        instruction = sample_template(ctx.rng, templates, **template_fields)
        if ctx.rng.random() < config.deferred_watch_cue_fraction:
            instruction = f"{ctx.rng.choice(self.CUES)} {instruction}"
        plan.instructions[target] = instruction
        plan.deliver_at[target] = carrier
        plan.extra_fires.setdefault(target, []).append(answer)
        plan.fires_for.setdefault(target, []).append((target, answer))
        if not self.SHARES_ANSWERS:
            plan.instruction_subjects.add(answer)
        # The anchor is quoted by its own words and the target is what the answer describes, so
        # neither may be repainted by a later family.
        plan.image_dependencies.update((anchor.start, anchor.end, target))
        return True

    def _carrier(
        self, ctx: StreamContext, plan: StreamPlan, snapshot: PositionSnapshot, anchor_index: int
    ) -> Frame | None:
        """A frame before the anchor to deliver the rule at, or None when none is free.

        Delivered midstream, since a rule quoting an anchor has to arrive before it and the
        preamble cannot express "before". A frame that already says or is told something is left
        alone: a user turn and an assistant turn on one frame read as one answer replacing the
        other.
        """
        gap = ctx.config.deferred_min_gap
        free = [
            frame
            for frame in snapshot.frames[: anchor_index - gap + 1]
            if frame.owner is None
            and frame not in plan.instructions
            and frame not in plan.deliver_at.values()
            and frame not in ctx.announce_map
            and frame not in plan.extra_fires
            and not self._occupied(frame, ctx, plan)
        ]
        return ctx.rng.choice(free) if free else None

    @staticmethod
    def _occupied(frame: Frame, ctx: StreamContext, plan: StreamPlan) -> bool:
        """Whether ``frame`` already owes a turn of its own, spoken or asked."""
        due = ctx.schedule.by_frame.get(frame, ())
        speaks = frame not in plan.suppressed and any(q.mode == "proactive" for q in due)
        asks = any(q.mode == "poll" for q in due) or (
            frame.kind not in ("caption", "detection") and any(q.mode == "inline" for q in due)
        )
        return speaks or asks or frame in ctx.schedule.retrospective_order


@register_family
class DeferredCaption(_Deferred):
    """The answer is the one short caption describing the frame that was inserted."""

    def _share(self, config: MirapixConfig) -> float:
        return config.deferred_caption_fraction

    def _target(
        self, ctx: StreamContext, anchor: Frame
    ) -> tuple[SourceImage, str, dict[str, str]] | None:
        rows = sample_caption_rows(ctx, 1, anchor.img_id)
        if not rows:
            return None
        source, caption = rows[0]
        return source, caption, {}


@register_family
class DeferredQuestion(_Deferred):
    """Hold a question, and answer it on a frame that had not been shown when it was asked.

    The frame is the drawn row's own image, which is what makes the answer true of it and a
    question worded deictically ("in the current frame") resolve at answer time.
    """

    CAPTION_TEMPLATES = QUESTION_TEMPLATES
    SCENE_TEMPLATES = QUESTION_SCENE_TEMPLATES
    SCENE_NEUTRAL_CAPTION_TEMPLATES = QUESTION_SCENE_NEUTRAL_CAPTION_TEMPLATES
    SCENE_NEUTRAL_SCENE_TEMPLATES = QUESTION_SCENE_NEUTRAL_SCENE_TEMPLATES

    def _share(self, config: MirapixConfig) -> float:
        return config.deferred_question_fraction

    def _target(
        self, ctx: StreamContext, anchor: Frame
    ) -> tuple[SourceImage, str, dict[str, str]] | None:
        row = sample_qa_row(ctx, excluded=ctx.config.deferred_excluded_subsets)
        if row is None:
            return None
        source, question, answer = row
        return source, answer, {"question": question}


@register_family
class DeferredMultipleChoice(DeferredQuestion):
    """Hold a multiple choice question and answer with its bare gold letter on the target frame."""

    ORDER = 27
    SHARES_ANSWERS = True
    CUES = OPTION_WATCH_CUES

    def _share(self, config: MirapixConfig) -> float:
        return config.deferred_mcq_fraction

    def _target(
        self, ctx: StreamContext, anchor: Frame
    ) -> tuple[SourceImage, str, dict[str, str]] | None:
        row = sample_qa_row(
            ctx,
            accept=lambda question, answer: parse_multiple_choice(question, answer) is not None,
            subsets=MCQ_SUBSETS,
            excluded=ctx.config.deferred_excluded_subsets,
        )
        if row is None:
            return None
        source, question, answer = row
        choice = parse_multiple_choice(question, answer)
        assert choice is not None
        rendered = render_mcq_layout(choice, ctx.rng).removeprefix(f"{STREAMINGBENCH_PREAMBLE}\n\n")
        return source, chr(ord("A") + choice.gold), {"question": rendered}
