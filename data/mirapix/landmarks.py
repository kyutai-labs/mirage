"""Naming a stretch of the stream by what else it contains.

A look-back over a stretch can say "the clip just after the red bus" instead of "the clip from 6s
to 9s". The landmarks are the moments of the stream that can be named: each caption frame that is
described in a way no other frame is, and the events families build.
"""

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .schedule import StreamSchedule
from .stream import CONDITIONABLE_KINDS, Frame, PositionSnapshot, Stream
from .wording import (
    AFTER_SPAN_TEMPLATES,
    BEFORE_SPAN_TEMPLATES,
    BETWEEN_TEMPLATES,
    CLOSED_SPAN_TEMPLATES,
    OPEN_SPAN_TEMPLATES,
    caption_as_clause,
    format_seconds,
    normalize_condition_text,
)

if TYPE_CHECKING:
    from .plan import StreamPlan


@dataclass(frozen=True)
class Landmark:
    """Something identifiable that happened over a run of frames.

    :param start: first frame of the run.
    :param end: last frame of the run, the same as ``start`` for a single frame.
    :param description: how a person would refer to it, e.g. "the camera moving to the bed".
    :param kind: the family that built it.
    """

    start: Frame
    end: Frame
    description: str
    kind: str


def publish_caption_landmarks(stream: Stream, schedule: StreamSchedule, plan: "StreamPlan") -> None:
    """Declare each unambiguously described caption frame as a landmark of the stream.

    The description has to be unique in the stream, and no family may have claimed or repainted the
    frame, or the text would describe something the stream no longer shows. Run after every family.
    """
    described: dict[str, list[Frame]] = {}
    for frame in stream.frames:
        if frame.kind not in CONDITIONABLE_KINDS or frame.owner is not None or not frame.pairs:
            continue
        description = normalize_condition_text(frame.pairs[0][0])
        if description:
            described.setdefault(description, []).append(frame)
    for frames in described.values():
        frame = frames[0]
        if len(frames) == 1 and frame not in plan.instructions and frame not in schedule.labels:
            plan.landmarks.append(
                Landmark(frame, frame, caption_as_clause(frame.pairs[0][0]), "caption")
            )
    snapshot = stream.positions()
    plan.landmarks.sort(key=lambda landmark: snapshot.index(landmark.start))


def _adjacent(snapshot: PositionSnapshot, earlier: Frame, later: Frame) -> bool:
    """Whether nothing a viewer would see as coming between ``earlier`` and ``later`` lies there.

    "Just after X" is false once another moment has passed since X. Frames on the tick of either
    end do not count, and neither does a scene transition, which is the cut itself.
    """
    ticks = (snapshot.tick(earlier), snapshot.tick(later))
    return not any(
        frame.kind != "scene_transition" and snapshot.tick(frame) not in ticks
        for frame in snapshot.between(earlier, later)
    )


def span_reference(
    frame: Frame,
    span_end: Frame,
    plan: "StreamPlan",
    snapshot: PositionSnapshot,
    rng: random.Random,
) -> str | None:
    """Phrase a stretch against the landmarks of the stream rather than against its clock.

    An outside landmark anchors the stretch only when it is adjacent to it and its description
    names it alone. Falls back to naming times when no anchor is safe. A stretch within one tick,
    such as the pieces of one page, is a moment and has no such reference.

    :param frame: first frame of the stretch.
    :param span_end: last frame of the stretch.
    :param plan: plan holding the landmarks of the stream.
    :param snapshot: positions of the finished stream.
    :param rng: generator used for the wording.
    :return: the reference, or None when the stream has no landmark outside the stretch.
    """
    if snapshot.tick(frame) == snapshot.tick(span_end):
        return None
    first, last = snapshot.index(frame), snapshot.index(span_end)
    landmarks = [
        landmark
        for landmark in plan.landmarks
        if not first <= snapshot.index(landmark.start) <= last
    ]
    if not landmarks:
        return None
    anchors = [
        landmark
        for landmark in landmarks
        if landmark.description
        and sum(other.description == landmark.description for other in landmarks) == 1
    ]
    before = [
        landmark
        for landmark in anchors
        if snapshot.index(landmark.end) < first and _adjacent(snapshot, landmark.end, frame)
    ]
    after = [
        landmark
        for landmark in anchors
        if snapshot.index(landmark.start) > last and _adjacent(snapshot, span_end, landmark.start)
    ]
    start = format_seconds(snapshot.seconds(frame))
    choices = [
        (
            rng.choice(CLOSED_SPAN_TEMPLATES),
            {"start": start, "end": format_seconds(snapshot.seconds(span_end))},
        )
    ]
    if last == len(snapshot.frames) - 1:
        choices.append((rng.choice(OPEN_SPAN_TEMPLATES), {"start": start}))
    if before:
        choices.append((rng.choice(AFTER_SPAN_TEMPLATES), {"anchor": before[-1].description}))
    if after:
        choices.append((rng.choice(BEFORE_SPAN_TEMPLATES), {"anchor": after[0].description}))
    if before and after:
        choices.append(
            (
                rng.choice(BETWEEN_TEMPLATES),
                {"anchor": before[-1].description, "other": after[0].description},
            )
        )
    template, values = rng.choice(choices)
    return template.format(**values)
