"""Frames of a stream, before any question is attached to them.

A stream is an ordered list of frames. Each frame shows one image (or nothing, for a text-only
source row) and carries the question and answer pairs of the source row it came from. The
scheduler (``schedule.py``) decides which of those pairs are asked now, answered later, or turned
into a standing instruction. Frames compare by identity, so a frame stays the same key in every
dictionary and set of the pipeline while others are inserted around it.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from PIL import Image

# A condition has to come from text that describes its frame, so that some frames satisfy it and
# others do not. A question about an image is satisfied by every image ("is the picture blurry?"),
# so only the frames of these kinds can be proactive. Their pair is not a question: it holds a
# description (the objects of a detection still, the change of an image pair) and an empty answer,
# and a family that claims such a frame writes its own instruction.
CONDITIONABLE_KINDS = frozenset({"caption", "detection", "image_diff"})


@dataclass(eq=False)
class Frame:
    """One moment of a stream.

    :param image: the picture shown, or None for a source row without one.
    :param pairs: the (question, answer) pairs of the source row. A caption frame holds its
        description as the question and an empty answer.
    :param kind: ``"qa"`` for a question answering row, ``"caption"`` for a described image.
    :param img_id: identity of the source image, which stays the same when a family repaints the
        frame from it.
    :param owner: name of the family that claimed the frame, or None while it is free.
    :param describable: whether the text of the frame describes it. A frame whose text only names
        what it holds can carry a standing instruction only if a family writes one.
    :param annotations: what the source knows about the picture: the boxes of a detection still, the
        edit of an image pair.
    :param edited_image: for an image pair, the picture the frame turns into. A family spreads the
        pair over a clip, and a pair no family takes becomes an ordinary frame.
    :param span: identity of the indivisible run the frame belongs to, or None. Frames sharing a
        span are one thing shown over several frames, and nothing is inserted between them.
    :param piece_index: which piece of one item shown in pieces this frame is, the item itself
        counting as 0, or None. The pieces of an item share one clock tick, such as the tiles of a
        page.
    """

    image: Image.Image | None
    pairs: list[tuple[str, str]]
    kind: str
    img_id: object | None = None
    owner: str | None = None
    describable: bool = True
    annotations: list[dict] | None = None
    edited_image: Image.Image | None = None
    span: object | None = None
    piece_index: int | None = None

    def show(self, image: Image.Image, source: object) -> None:
        """Repaint the frame with ``image``, a view of ``source``, the identity of what it shows.

        An image pair repainted this way is no longer a pair: its edited picture is dropped.
        """
        self.image = image
        self.edited_image = None
        self.img_id = source


def spans(frames: Sequence[Frame]) -> list[tuple[Frame, ...]]:
    """Every indivisible run of ``frames``, in order."""
    runs = []
    start = 0
    while start < len(frames):
        end = start
        span = frames[start].span
        while span is not None and end + 1 < len(frames) and frames[end + 1].span is span:
            end += 1
        if span is not None:
            runs.append(tuple(frames[start : end + 1]))
        start = end + 1
    return runs


class PositionSnapshot:
    """The positions of a stream at one moment. Take a new one after inserting frames."""

    def __init__(self, frames: Iterable[Frame], seconds_per_frame: float) -> None:
        self.frames = tuple(frames)
        self.seconds_per_frame = seconds_per_frame
        self._index = {frame: position for position, frame in enumerate(self.frames)}
        self._tick = {}
        tick = -1
        for frame in self.frames:
            if not frame.piece_index:
                tick += 1
            self._tick[frame] = tick

    def index(self, frame: Frame) -> int:
        return self._index[frame]

    def tick(self, frame: Frame) -> int:
        """The clock tick the frame arrives on, which the pieces of one item share."""
        return self._tick[frame]

    def seconds(self, frame: Frame) -> float:
        """The time the frame arrives at: its tick times the stream's constant cadence."""
        return self._tick[frame] * self.seconds_per_frame

    def before(self, frame: Frame) -> tuple[Frame, ...]:
        return self.frames[: self._index[frame]]

    def after(self, frame: Frame) -> tuple[Frame, ...]:
        return self.frames[self._index[frame] + 1 :]

    def between(self, start: Frame, end: Frame) -> tuple[Frame, ...]:
        """The frames strictly between ``start`` and ``end``."""
        return self.frames[self._index[start] + 1 : self._index[end]]

    def distance(self, left: Frame, right: Frame) -> int:
        """The signed number of positions from ``left`` to ``right``."""
        return self._index[right] - self._index[left]

    def carrier(self, frame: Frame) -> Frame:
        """The last frame of the clock tick ``frame`` arrives on.

        The pieces of one item arrive as one rendering, so a turn put on an interior piece would be
        answered before the pieces behind it have been shown.
        """
        last = frame
        for following in self.after(frame):
            if self._tick[following] != self._tick[frame]:
                break
            last = following
        return last

    def ordered(self, frames: Iterable[Frame]) -> list[Frame]:
        """The given frames in stream order."""
        return sorted(frames, key=self._index.__getitem__)


@dataclass
class Stream:
    """The frames of one stream, played at a constant cadence.

    :param frames: the frames in arrival order.
    :param seconds_per_frame: time between two frames. One stream plays at one speed.
    :param locked: frames after which nothing may be inserted.
    """

    frames: list[Frame]
    seconds_per_frame: float
    locked: set[Frame] = field(default_factory=set)

    def positions(self) -> PositionSnapshot:
        return PositionSnapshot(self.frames, self.seconds_per_frame)

    def can_insert_after(self, frame: Frame) -> bool:
        """Whether a frame may be inserted right after ``frame``.

        Not inside a span, and not at a boundary a family locked.
        """
        position = self.frames.index(frame)
        inside_span = (
            frame.span is not None
            and position + 1 < len(self.frames)
            and self.frames[position + 1].span is frame.span
        )
        return not inside_span and frame not in self.locked

    def insert_after(self, anchor: Frame, count: int, *, kind: str, owner: str) -> list[Frame]:
        """Insert ``count`` empty frames owned by ``owner`` right after ``anchor``."""
        position = self.frames.index(anchor) + 1
        inserted = [Frame(None, [], kind, owner=owner) for _ in range(count)]
        self.frames[position:position] = inserted
        return inserted

    def run(self, start: Frame, count: int, *, kind: str, owner: str) -> list[Frame]:
        """The ``count`` frames of a run that begins at ``start``, inserting all but the first."""
        return [start, *self.insert_after(start, count - 1, kind=kind, owner=owner)]
