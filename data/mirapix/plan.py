"""The interface between the stream builder and the families that add events to a stream.

The builder draws frames from the sources, schedules their questions (``schedule.py``) and then
runs every active family in ``ORDER``. A family is a class with three members, registered with
:func:`register_family`::

    @register_family
    class CameraPan:
        ORDER = 95

        def is_active(self, config: MirapixConfig) -> bool: ...

        def apply(self, ctx: StreamContext, plan: StreamPlan) -> None: ...

``apply`` edits ``ctx.stream`` (repainting free frames, inserting its own with
:meth:`Stream.insert_after`), and records what the dialogue must say in ``plan``. Its draws must come
from ``ctx.rng``, which is the generator of the whole stream, so a stream stays a pure function of
its seed. The builder then runs the passes shared by every family (``passes.py``) over the plan
and renders it (``render.py``).
"""

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from math import ceil, floor
from typing import Literal, Protocol, runtime_checkable

from .config import MirapixConfig
from .landmarks import Landmark
from .schedule import ScheduledQuestion, StreamSchedule
from .sources import Source
from .stream import Frame, PositionSnapshot, Stream
from .wording import cardinal_word, format_seconds, format_timestamp

TimeRounding = Literal["exact", "down", "up"]

# A frame's time is its position, and a later pass can insert frames ahead of it. Text that names a
# time carries this marker until every pass has run, see :meth:`StreamPlan.frame_time`.
_TIME_MARKER = "@@time:{index}@@"

# The same for a count of appearances, which depends on where the question ends up being asked.
_COUNT_MARKER = "@@count:{index}@@"

# The grains an approximate time is spoken on. A stated time reads as approximate ("around 60s"),
# so it is rounded onto one of these, and the grain follows the clip's cadence.
_TIME_GRAINS = (1.0, 2.0, 5.0, 10.0)


@dataclass
class StreamPlan:
    """What the families decided about the dialogue, read by the shared passes and the renderer."""

    # A family's own wording of a frame's standing instruction, instead of the plain one.
    instructions: dict[Frame, str] = field(default_factory=dict)
    # Proactive frame to what the model says when it fires, instead of its codeword.
    fire_targets: dict[Frame, str] = field(default_factory=dict)
    # Proactive frames whose emission is quoted in the instruction.
    quoted_targets: set[Frame] = field(default_factory=set)
    # Strings an instruction announced as what to say, so that no other rule emits them.
    instruction_subjects: set[str] = field(default_factory=set)
    # Frame to the strings the model says there for rules whose condition holds again.
    extra_fires: dict[Frame, list[str]] = field(default_factory=dict)
    # Proactive frame to every (frame, string) it wrote into ``extra_fires``, so that removing the
    # rule removes its answers with it.
    fires_for: dict[Frame, list[tuple[Frame, str]]] = field(default_factory=dict)
    # Proactive frames that do not fire at their own frame.
    suppressed: set[Frame] = field(default_factory=set)
    # Proactive frame to the frame its instruction has to be given at.
    deliver_at: dict[Frame, Frame] = field(default_factory=dict)
    # User turns a family writes at a frame, rendered after the instructions delivered there.
    user_lines: dict[Frame, str] = field(default_factory=dict)
    # Frames a look-back may not be asked at, such as the middle of a run of frames of one event.
    protected: set[Frame] = field(default_factory=set)
    # Proactive frame to the cell of its grid the instruction names.
    grid_cells: dict[Frame, str] = field(default_factory=dict)
    # Frames whose pixels an answer rests on, so that no family repaints them.
    image_dependencies: set[Frame] = field(default_factory=set)
    # Proactive frame to the first frame of the event its rule waits for.
    earliest_event: dict[Frame, Frame] = field(default_factory=dict)
    landmarks: list[Landmark] = field(default_factory=list)
    # Frames whose silence carries no loss: a tick of several pieces has one decision to make.
    unsupervised_silence: set[Frame] = field(default_factory=set)
    time_references: list[tuple[Frame, TimeRounding]] = field(default_factory=list)
    count_references: list[tuple[Frame, ...]] = field(default_factory=list)

    def frame_time(self, frame: Frame, rounding: TimeRounding = "exact") -> str:
        """A stand-in for ``frame``'s time, filled in once every pass has run.

        :param frame: the frame whose time the text names.
        :param rounding: ``"exact"`` names the time of the frame; ``"down"`` and ``"up"`` round it
            outwards onto the grain of the stream's cadence, for text that hedges ("around 60s").
        """
        self.time_references.append((frame, rounding))
        return _TIME_MARKER.format(index=len(self.time_references) - 1)

    def appearances_by_now(self, frames: Sequence[Frame]) -> str:
        """A stand-in for how many of ``frames`` have been shown by the time the question is asked.

        The question is placed after every family has run, so "how many so far" has no value yet.
        """
        self.count_references.append(tuple(frames))
        return _COUNT_MARKER.format(index=len(self.count_references) - 1)


@dataclass
class StreamContext:
    """What a family can read and draw from.

    :param stream: the frames, which the family may repaint or insert into.
    :param schedule: the questions, which the family may extend with polls and look-backs.
    :param config: the data config.
    :param rng: generator of the whole stream.
    :param sources: the sources the stream was drawn from, for families that need more material.
    :param announce_map: carrier frame to the proactive frames whose instruction it delivers.
    :param draw_row: draws a row index from the sources among the given ones, weighted by size.
    """

    stream: Stream
    schedule: StreamSchedule
    config: MirapixConfig
    rng: random.Random
    sources: Sequence[Source]
    announce_map: dict[Frame, list[Frame]]
    draw_row: Callable[[list[int], random.Random], tuple[int, int]]

    def source[T](self, cls: type[T]) -> T:
        """The source of class ``cls`` among the ones the stream was drawn from."""
        for source in self.sources:
            if isinstance(source, cls):
                return source
        raise ValueError(f"the families need a {cls.__name__} among the sources")

    def image_headroom(self) -> int:
        """How many more images the stream may gain before it passes ``max_images_per_stream``."""
        shown = sum(frame.image is not None for frame in self.stream.frames)
        return self.config.max_images_per_stream - shown


class Family(Protocol):
    ORDER: int

    def is_active(self, config: MirapixConfig) -> bool: ...

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None: ...


@runtime_checkable
class CaptionFamily(Family, Protocol):
    """A family that repaints caption frames, which are shared out between such families.

    ``fraction`` is the share of the streams that carry it.
    """

    def fraction(self, config: MirapixConfig) -> float: ...


_REGISTRY: list[type[Family]] = []


def register_family(cls: type[Family]) -> type[Family]:
    """Class decorator that adds a family to the ones the builder runs."""
    _REGISTRY.append(cls)
    return cls


def unnamed_source(owner: str, token: object) -> str:
    """An identity for pixels that no source image names, living as long as ``token`` does."""
    return f"{owner}:{id(token):x}"


def deliver_instruction_at(plan: StreamPlan, target: Frame, carrier: Frame) -> None:
    """Give the instruction of ``target`` at ``carrier`` instead of in the preamble."""
    plan.deliver_at[target] = carrier


def active_families(config: MirapixConfig) -> list[Family]:
    """The registered families switched on by ``config``, in the order they run."""
    families = [cls() for cls in _REGISTRY]
    return sorted(
        (family for family in families if family.is_active(config)),
        key=lambda family: (family.ORDER, type(family).__name__),
    )


def is_announcement_carrier(frame: Frame, ctx: StreamContext, plan: StreamPlan) -> bool:
    """Whether an instruction is delivered at ``frame``."""
    return frame in ctx.announce_map or frame in plan.deliver_at.values()


def is_replaceable(frame: Frame, ctx: StreamContext, plan: StreamPlan) -> bool:
    """Whether a family may repaint ``frame`` without breaking something already planned.

    A frame is replaceable when it is a free caption or detection frame: owned by no family, not a
    target of the schedule or of the plan, not a carrier of an instruction, and nothing
    renderer-visible depends on it. The inline question such a frame carries is not one, since it is
    never rendered.
    """
    schedule = ctx.schedule
    if frame.owner is not None or is_announcement_carrier(frame, ctx, plan):
        return False
    due = schedule.by_frame.get(frame, ())
    if any(question.mode in ("poll", "proactive", "retrospective") for question in due):
        return False
    if any(question.mode == "inline" for question in due) and frame.kind not in (
        "caption",
        "detection",
    ):
        return False
    referenced = set(plan.earliest_event) | set(plan.earliest_event.values())
    return frame.kind in ("caption", "detection") and not (
        frame in referenced
        or frame in plan.instructions
        or frame in plan.grid_cells
        or frame in schedule.labels
        or frame in plan.extra_fires
        or frame in plan.suppressed
        or frame in plan.image_dependencies
    )


def target_available(target: str, plan: StreamPlan, schedule: StreamSchedule) -> bool:
    """Whether no other rule of the stream has claimed ``target`` as its output.

    Two rules asking for the same string would make each one's supervision ambiguous.
    """
    return (
        target not in plan.fire_targets.values()
        and target not in schedule.labels.values()
        and target not in plan.instruction_subjects
    )


def fire_target(ctx: StreamContext, plan: StreamPlan, frame: Frame, category: str) -> str:
    """Choose and record what the model says when the rule of ``frame`` fires.

    ``content_fire_target_fraction`` of the time it is ``category`` (an ordinary phrase) and
    otherwise the codeword, unless another rule already claimed the phrase.

    :param ctx: context carrying the schedule, config and generator.
    :param plan: plan receiving the chosen target.
    :param frame: the proactive frame.
    :param category: the phrase announced for the event.
    """
    available = target_available(category, plan, ctx.schedule)
    plan.instruction_subjects.add(category)
    fraction = ctx.config.content_fire_target_fraction
    use_content = bool(fraction and ctx.rng.random() < fraction)
    target = category if use_content and available else ctx.schedule.labels[frame]
    plan.fire_targets[frame] = target
    return target


def fire_at(plan: StreamPlan, target: Frame, label: str, frames: Sequence[Frame]) -> None:
    """Move the answer of the rule of ``target`` to ``frames``, which may be none at all."""
    plan.suppressed.add(target)
    for frame in frames:
        plan.extra_fires.setdefault(frame, []).append(label)
        plan.fires_for.setdefault(target, []).append((frame, label))


@dataclass(frozen=True)
class TickTurns:
    """What one frame renders: the codewords it owes and the questions put to it.

    The single description of a frame's turns, read by :func:`passes.enforce_one_turn_per_tick`
    and by the renderer, so that the rule and the rendering cannot disagree. Silence is not
    represented: a frame that owes nothing renders a silence turn.

    :param fires: strings the model owes here, all said in one assistant turn.
    :param inline: the questions of the source row asked here. A caption frame has none, since its
        pair is a description and not a question.
    :param polls: questions a family put here.
    :param lookback: the frame a look-back asked here is about, once look-backs are placed.
    """

    fires: tuple[str, ...]
    inline: tuple[ScheduledQuestion, ...]
    polls: tuple[ScheduledQuestion, ...]
    lookback: Frame | None

    @property
    def assistant_turns(self) -> int:
        return bool(self.fires) + len(self.inline) + len(self.polls) + (self.lookback is not None)

    @property
    def speaks(self) -> bool:
        """Whether the model has to say something here on its own initiative."""
        return bool(self.fires)

    @property
    def asks(self) -> bool:
        """Whether something is put to the model here."""
        return bool(self.inline or self.polls)


def tick_turns(
    frame: Frame,
    schedule: StreamSchedule,
    plan: StreamPlan,
    lookback: Frame | None = None,
) -> TickTurns:
    """What ``frame`` renders, read off the schedule and the plan."""
    due = schedule.by_frame.get(frame, ())
    scheduled = () if frame in plan.suppressed else [q for q in due if q.mode == "proactive"]
    fires = [plan.fire_targets.get(q.frame, schedule.labels[q.frame]) for q in scheduled]
    fires.extend(plan.extra_fires.get(frame, []))
    inline = (
        ()
        if frame.kind in ("caption", "detection")
        else tuple(q for q in due if q.mode == "inline")
    )
    polls = tuple(q for q in due if q.mode == "poll")
    return TickTurns(tuple(fires), inline, polls, lookback)


def time_grain(seconds_per_frame: float) -> float:
    """The coarseness an approximate time is spoken on at the cadence of the stream."""
    return next((one for one in _TIME_GRAINS if one >= seconds_per_frame), _TIME_GRAINS[-1])


def approximate_seconds(t: float, seconds_per_frame: float, rounding: TimeRounding) -> float:
    """Round ``t`` onto the grain of the stream's cadence, outwards.

    Outwards, so that a stated stretch always covers the one it was derived from.
    """
    if rounding == "exact":
        return t
    grain = time_grain(seconds_per_frame)
    steps = t / grain
    return (floor(steps) if rounding == "down" else ceil(steps)) * grain


def resolve_frame_times(plan: StreamPlan, stream: Stream) -> None:
    """Replace every time stand-in with the time its frame ended up at.

    Text the user speaks (instructions and questions) names a time in seconds. Text the model emits
    (answers) spells it as the tag of the frame it points at, so the model reads the time off the
    stream and does not convert between two clocks. Run after the last pass that can insert frames.
    """
    snapshot = stream.positions()
    times = [
        approximate_seconds(snapshot.seconds(frame), stream.seconds_per_frame, rounding)
        for frame, rounding in plan.time_references
    ]

    def resolved(text: str, render: Callable[[float], str]) -> str:
        for index, time in enumerate(times):
            text = text.replace(_TIME_MARKER.format(index=index), render(time))
        return text

    plan.instructions = {
        frame: resolved(text, format_seconds) for frame, text in plan.instructions.items()
    }
    for frame in stream.frames:
        frame.pairs = [
            (resolved(question, format_seconds), resolved(answer, format_timestamp))
            for question, answer in frame.pairs
        ]


def resolve_counts(text: str, plan: StreamPlan, snapshot: PositionSnapshot, asked_at: Frame) -> str:
    """Fill in every count stand-in of ``text`` against the frame the question is asked at.

    :param text: an answer that may name a count.
    :param plan: plan holding the frames each stand-in counts.
    :param snapshot: positions of the finished stream.
    :param asked_at: the frame the question is asked at.
    """
    limit = snapshot.index(asked_at)
    for index, frames in enumerate(plan.count_references):
        seen = sum(snapshot.index(frame) <= limit for frame in frames)
        text = text.replace(_COUNT_MARKER.format(index=index), cardinal_word(seen))
    return text
