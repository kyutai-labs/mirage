"""The image-text datasets a stream is drawn from."""

from dataclasses import dataclass
from typing import Literal, Protocol

from PIL import Image


@dataclass
class Row:
    """One row of a source, ready to become a frame.

    :param images: the pictures of the row. A frame shows at most one.
    :param pairs: the (question, answer) pairs of the row. A caption row holds its description as
        the question and an empty answer.
    :param kind: ``"qa"`` for a question answering row, ``"caption"`` for a described image,
        ``"detection"`` for a still with the boxes of its objects, ``"image_diff"`` for a pair of
        pictures, the second an edited version of the first, ``"dense_caption"`` for a photograph with
        a long description.
    :param img_id: identity of the picture in its dataset.
    :param annotations: what the source knows about the picture, for the families that build on it.
    :param describable: whether the text of the row describes its picture. The objects of a
        detection still only name what it holds.
    """

    images: list[Image.Image]
    pairs: list[tuple[str, str]]
    kind: Literal["qa", "caption", "detection", "image_diff", "dense_caption"]
    img_id: object
    annotations: list[dict] | None = None
    describable: bool = True


class Source(Protocol):
    """A map-style dataset of rows.

    The sources of ``"regions"`` and ``"cutouts"`` are banks that only a family reads, with their
    own interface instead of rows. The stream builder leaves them alone.

    :param name: the name of the subset the rows come from, or None for a source with no subsets.
    :param kind: the kind of every row of the source.
    """

    name: str | None
    kind: Literal["qa", "caption", "detection", "image_diff", "dense_caption", "regions", "cutouts"]

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> Row | None:
        """The row, or None when it cannot be a frame (a caption subset row without a caption)."""
        ...
