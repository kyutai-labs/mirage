"""Cutting a high resolution page into tiles, followed by an overview of the page.

A stream draws every frame at one resolution, so a 1,580 px document scan arrives downscaled
2.4 times and its body text stops being legible. The remedy is to show the page more than once:
fixed windows of it, each covering enough less of the page that it keeps more of its detail, and
then the page itself. The page is downscaled until its grid of windows fits ``max_tiles``, and that
downscale is the only detail given up.
"""

from dataclasses import dataclass

from PIL import Image

from .sources.finevision import DOCUMENT_SUBSETS

# Resize filter of the one downscale this introduces, and the colour a window past the edge of a
# page too small to fill it is padded with, which reads as margin where black reads as content.
PAGE_RESAMPLE = Image.Resampling.LANCZOS
PAGE_PAD = "white"


@dataclass(frozen=True)
class TilePlan:
    """The windows one page is cut into, in arrival order.

    :param page_px: ``(width, height)`` the page is resized to before it is cut.
    :param boxes: ``(left, top, right, bottom)`` of every window in ``page_px`` coordinates, in
        reading order.
    """

    page_px: tuple[int, int]
    boxes: tuple[tuple[int, int, int, int], ...]

    @property
    def frames(self) -> int:
        """Frames the page costs in the stream, counting the overview."""
        return 1 + len(self.boxes)

    @property
    def padded_px(self) -> tuple[int, int]:
        """The canvas the windows are cut from, larger than the page on an axis too small for one
        window."""
        return (
            max(self.page_px[0], max(box[2] for box in self.boxes)),
            max(self.page_px[1], max(box[3] for box in self.boxes)),
        )


def qualifies(img_id: object, width: int, height: int, frame_px: int, min_downscale: float) -> bool:
    """Whether a page is a document, chart or the like that loses enough detail to need tiling.

    The downscale is the one of a model that caps the area of a frame at ``frame_px`` squared, the
    geometric mean of the sides over ``frame_px``.

    :param img_id: the row identity, ``"<subset>:<index>"``.
    :param width: page width in pixels.
    :param height: page height in pixels.
    :param frame_px: the resolution a frame is drawn at.
    :param min_downscale: least loss of detail, as a linear factor, that makes tiling worth it.
    """
    subset = img_id.rsplit(":", 1)[0] if isinstance(img_id, str) and ":" in img_id else None
    downscale = max(1.0, (width * height) ** 0.5 / frame_px)
    return subset in DOCUMENT_SUBSETS and downscale >= min_downscale


def _axis_count(dim: int, tile_px: int, stride: int) -> int:
    """How many windows one axis is cut into: the count nearest to the nominal stride, and at
    least the number it takes to cover the axis."""
    if dim <= tile_px:
        return 1
    nearest = round((dim - tile_px) / stride) + 1
    covering = -(-(dim - tile_px) // tile_px) + 1
    return max(nearest, covering)


def _axis_anchors(dim: int, tile_px: int, count: int) -> tuple[int, ...]:
    """Left edges of ``count`` windows spread evenly over one axis."""
    if count < 2 or dim <= tile_px:
        return (0,)
    span = dim - tile_px
    return tuple(round(index * span / (count - 1)) for index in range(count))


def plan_tiles(width: int, height: int, tile_px: int, overlap: float, max_tiles: int) -> TilePlan:
    """Fit a page into a budget of fixed size windows, downscaling the page and not the windows.

    The page is downscaled to the largest size whose grid still fits ``max_tiles`` and is cut into
    windows of exactly ``tile_px``. The grid is never trimmed, so every part of the page is shown.

    :param width: page width in pixels.
    :param height: page height in pixels.
    :param tile_px: side of the square window.
    :param overlap: nominal share of a window its neighbour repeats. What the windows really share
        floats around it, since they are spread evenly along each axis.
    :param max_tiles: most windows the page may be cut into.
    """
    stride = max(1, round(tile_px * (1 - overlap)))
    longest = max(width, height)

    def resized(long_side: int) -> tuple[int, int]:
        scale = long_side / longest
        return max(1, round(width * scale)), max(1, round(height * scale))

    def fits(long_side: int) -> bool:
        page_width, page_height = resized(long_side)
        windows = _axis_count(page_height, tile_px, stride) * _axis_count(
            page_width, tile_px, stride
        )
        return windows <= max_tiles

    low, high = tile_px, max(tile_px, longest)
    while low < high:
        middle = (low + high + 1) // 2
        if fits(middle):
            low = middle
        else:
            high = middle - 1
    page_px = resized(low)
    xs = _axis_anchors(page_px[0], tile_px, _axis_count(page_px[0], tile_px, stride))
    ys = _axis_anchors(page_px[1], tile_px, _axis_count(page_px[1], tile_px, stride))
    return TilePlan(page_px, tuple((x, y, x + tile_px, y + tile_px) for y in ys for x in xs))


def render_tiles(image: Image.Image, plan: TilePlan) -> list[Image.Image]:
    """The frames a page is shown as: each window in reading order, then the whole page.

    The overview is last so that an answer due at the final frame is given with the page in view.
    It is the page itself, at the resolution it came in at.
    """
    page = image if plan.page_px == image.size else image.resize(plan.page_px, PAGE_RESAMPLE)
    if plan.padded_px != plan.page_px:
        padded = Image.new(page.mode, plan.padded_px, PAGE_PAD)
        padded.paste(page, (0, 0))
        page = padded
    return [*(page.crop(box) for box in plan.boxes), image]
