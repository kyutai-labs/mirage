"""What the families share: placing copies apart, and drawing more rows."""

import random
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import TypeVar

from PIL import Image

from ..plan import StreamContext
from ..stream import Frame, PositionSnapshot
from ..tiles import qualifies

T = TypeVar("T")


def description_clause(text: str) -> str:
    """A caption as a clause: stripped, without its full stop, and lowercased unless a name."""
    description = text.strip().rstrip(".")
    return description[:1].lower() + description[1:]


def composite_source(*sources: object) -> str:
    """One identity for a frame built from several source images, whatever their order."""
    return "composite(" + "+".join(sorted({str(source) for source in sources})) + ")"


def weighted_choice(rng: random.Random, choices: Sequence[tuple[T, float]]) -> T:
    """Draw one value according to its weight."""
    draw = rng.random() * sum(weight for _, weight in choices)
    for value, weight in choices:
        draw -= weight
        if draw < 0:
            return value
    return choices[-1][0]


def spread_out(
    snapshot: PositionSnapshot,
    candidates: Sequence[Frame],
    count: int,
    showing: Collection[Frame],
) -> list[Frame]:
    """Take candidates in order without placing two showings of one image next to each other.

    Two showings back to back read as one continuous showing, so counting them separately would
    make the answer a number nobody watching could arrive at.

    :param snapshot: positions defining adjacency.
    :param candidates: frames to consider, in selection order.
    :param count: most frames to take.
    :param showing: frames already showing the image.
    """
    taken: list[Frame] = []
    for frame in candidates:
        if len(taken) == count:
            break
        position = snapshot.index(frame)
        neighbours = [
            snapshot.frames[neighbour]
            for neighbour in (position - 1, position + 1)
            if 0 <= neighbour < len(snapshot.frames)
        ]
        if not any(neighbour in showing or neighbour in taken for neighbour in neighbours):
            taken.append(frame)
    return taken


def spread_out_or_in_order(
    snapshot: PositionSnapshot,
    candidates: Sequence[Frame],
    count: int,
    showing: Collection[Frame],
) -> list[Frame]:
    """Like :func:`spread_out`, falling back to stream order when the given order falls short."""
    taken = spread_out(snapshot, candidates, count, showing)
    if len(taken) < count:
        return spread_out(snapshot, snapshot.ordered(candidates), count, showing)
    return taken


@dataclass(frozen=True)
class SourceImage:
    """An image drawn from a source, with the identity of the row it came from."""

    image: Image.Image
    img_id: object


def _caption_sources(ctx: StreamContext) -> list[int]:
    return [index for index, source in enumerate(ctx.sources) if source.kind == "caption"]


def sample_caption_images(ctx: StreamContext, count: int, excluded_id: object) -> list[SourceImage]:
    """Draw ``count`` distinct caption images, none of them the one with ``excluded_id``.

    The search is bounded, and a short draw is padded by repeating images.
    """
    sources = _caption_sources(ctx)
    if not sources:
        return []
    drawn: list[SourceImage] = []
    seen = {excluded_id}
    for _ in range(count * 32):
        if len(drawn) == count:
            break
        source = ctx.sources[ctx.rng.choice(sources)]
        row = source[ctx.rng.randrange(len(source))]
        if row is None or row.img_id in seen:
            continue
        drawn.append(SourceImage(row.images[0], row.img_id))
        seen.add(row.img_id)
    while 0 < len(drawn) < count:
        drawn.append(ctx.rng.choice(drawn))
    return drawn


def sample_caption_rows(
    ctx: StreamContext, count: int, excluded_id: object
) -> list[tuple[SourceImage, str]]:
    """Draw ``count`` distinct caption rows, each with the caption describing its image.

    Unlike :func:`sample_caption_images`, a short draw stays short: two cells showing the same
    image would leave a question about which is which with two right answers.
    """
    sources = _caption_sources(ctx)
    if not sources:
        return []
    drawn: list[tuple[SourceImage, str]] = []
    seen = {excluded_id}
    for _ in range(count * 32):
        if len(drawn) == count:
            break
        source = ctx.sources[ctx.rng.choice(sources)]
        row = source[ctx.rng.randrange(len(source))]
        if row is None or row.img_id in seen:
            continue
        caption = row.pairs[0][0].strip()
        if not caption:
            continue
        drawn.append((SourceImage(row.images[0], row.img_id), caption))
        seen.add(row.img_id)
    return drawn


def sample_qa_row(
    ctx: StreamContext,
    accept: Callable[[str, str], bool] | None = None,
    subsets: Collection[str] | None = None,
    excluded: Collection[str] = (),
) -> tuple[SourceImage, str, str] | None:
    """Draw one question answering row with a single image: the image, the question, the answer.

    Rows are drawn weighted by the size of their source, like the frames of the stream. A page
    that would be tiled is skipped, since its question asks for detail a single frame loses.

    :param ctx: the stream context, whose sources are drawn from.
    :param accept: a test the question and the answer have to pass.
    :param subsets: the subsets to draw from, or None for all of them.
    :param excluded: subsets never drawn from.
    :return: the row, or None when no source yields one.
    """
    sources = [
        index
        for index, source in enumerate(ctx.sources)
        if source.kind == "qa"
        and len(source)
        and source.name not in excluded
        and (subsets is None or source.name in subsets)
    ]
    if not sources:
        return None
    config = ctx.config
    for _ in range(32):
        index, row_index = ctx.draw_row(sources, ctx.rng)
        row = ctx.sources[index][row_index]
        if row is None or len(row.images) != 1:
            continue
        image = row.images[0]
        if qualifies(row.img_id, *image.size, config.image_size, config.anyres_min_downscale):
            continue
        question, answer = (text.strip() for text in row.pairs[0])
        if not question or not answer:
            continue
        if accept is not None and not accept(question, answer):
            continue
        return SourceImage(image, row.img_id), question, answer
    return None
