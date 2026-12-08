"""Naming one earlier moment, or one earlier stretch, of a stream unambiguously.

A reference such as "the image after X" is only answerable if exactly one thing in the stream
answers to X. A frame can be quoted when its caption describes it, no family claimed it, and no
other frame carries the same words. A scene, an indivisible run of frames whose first frame
describes itself, can be quoted the same way.
"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass

from .stream import CONDITIONABLE_KINDS, Frame, PositionSnapshot, spans
from .wording import caption_as_clause, normalize_condition_text


@dataclass(frozen=True)
class Anchor:
    """One earlier moment or stretch of a stream, and the words that name it.

    :param start: first frame the anchor names.
    :param end: last frame it names, the same as ``start`` for a single moment.
    :param phrase: what the text quotes to identify it.
    """

    start: Frame
    end: Frame
    phrase: str

    def after(self, snapshot: PositionSnapshot) -> int:
        """The position of the next new frame after the anchor."""
        return snapshot.index(self.end) + 1


def carries_text(frame: Frame) -> bool:
    """Whether the frame carries words that could be mistaken for the description of another."""
    return frame.kind in CONDITIONABLE_KINDS and bool(frame.pairs)


def is_self_describing(frame: Frame) -> bool:
    """Whether the frame offers a description of what it shows.

    A pair of pictures does not: its text is what changed between them, so it describes neither.
    """
    return frame.kind != "image_diff" and carries_text(frame) and frame.describable


def description_counts(frames: Sequence[Frame]) -> dict[str, int]:
    """How many frames of the stream answer to each description, claimed ones included."""
    counts: dict[str, int] = {}
    for frame in frames:
        if carries_text(frame):
            normalized = normalize_condition_text(frame.pairs[0][0])
            if normalized:
                counts[normalized] = counts.get(normalized, 0) + 1
    return counts


def caption_sightings(frames: Sequence[Frame]) -> dict[str, list[Frame]]:
    """Every frame that showed each description, for the descriptions nothing shadows.

    A description is shadowed when some frame carries it as text without showing what it says,
    which would make "when did you see it" ambiguous. Unlike an anchor, the description may occur
    several times: it still has one first sighting.
    """
    sightings: dict[str, list[Frame]] = {}
    shadowed: set[str] = set()
    for frame in frames:
        if not carries_text(frame):
            continue
        normalized = normalize_condition_text(frame.pairs[0][0])
        if not normalized:
            continue
        if is_self_describing(frame):
            sightings.setdefault(normalized, []).append(frame)
        else:
            shadowed.add(normalized)
    return {text: seen for text, seen in sightings.items() if text not in shadowed}


def frame_anchors(frames: Sequence[Frame], instructed: Collection[Frame]) -> list[Anchor]:
    """Every unclaimed frame whose description names one moment of the stream.

    :param frames: the frames of the stream, in order.
    :param instructed: frames carrying a family's own instruction, which are not quotable.
    """
    counts = description_counts(frames)
    return [
        Anchor(frame, frame, caption_as_clause(frame.pairs[0][0]))
        for frame in frames
        if is_self_describing(frame)
        and frame.owner is None
        and frame not in instructed
        and counts.get(normalize_condition_text(frame.pairs[0][0])) == 1
    ]


def scene_anchors(frames: Sequence[Frame], instructed: Collection[Frame]) -> list[Anchor]:
    """Every indivisible run whose first frame describes itself and whose description is unique.

    The frames of a run are owned by the family that built it, so the first frame is vouched for
    by its builder instead of by the ownership test of :func:`frame_anchors`.
    """
    counts = description_counts(frames)
    return [
        Anchor(run[0], run[-1], caption_as_clause(run[0].pairs[0][0]))
        for run in spans(frames)
        if is_self_describing(run[0])
        and run[0] not in instructed
        and counts.get(normalize_condition_text(run[0].pairs[0][0])) == 1
    ]


def anchor_before(
    frame: Frame, snapshot: PositionSnapshot, instructed: Collection[Frame]
) -> str | None:
    """The words that name the frame right before ``frame``, if they name it unambiguously.

    "In the image after X" is only answerable when exactly one frame of the stream answers to X,
    and the subject itself has to be untouched by the families. A scene transition leading into the
    subject is the start of its scene, so "after X" names the last frame before it.

    :param frame: the look-back's subject.
    :param snapshot: positions of the finished stream.
    :param instructed: frames carrying a family's own instruction, whose captions are not quotable.
    :return: the description to quote, or None.
    """
    preceding = [one for one in snapshot.before(frame) if one.kind != "scene_transition"]
    if not preceding or frame.owner is not None:
        return None
    return {
        anchor.start: anchor.phrase for anchor in frame_anchors(snapshot.frames, instructed)
    }.get(preceding[-1])
