"""Sharing the free caption frames of a stream out between the families that repaint them.

Families run in a fixed order, and when each one takes what it finds the last ones in the order
find nothing left. So the families drawn into a stream each get a block of the free caption frames
to themselves: a family sees only its own block, plus the frames that carry a proactive
instruction, which are targets to build toward rather than material to consume.
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

from .plan import CaptionFamily, Family, StreamContext, StreamPlan, is_replaceable
from .stream import Frame

# Owner of the frames kept out of a family's reach for the length of its turn. Every eligibility
# test refuses an owned frame, so a family needs to know nothing about the block it works in.
_RESERVED = "__reserved__"


def partition_free_frames(
    ctx: StreamContext, plan: StreamPlan, families: Sequence[Family]
) -> dict[str, set[Frame]]:
    """Draw which caption families take part in the stream, and give each a block of frames.

    A family takes part with the chance ``fraction`` of the streams that carry it. The free caption
    frames are dealt out in stream order in blocks that differ in size by at most one, and which
    family gets which stretch is shuffled.

    :param ctx: the stream, schedule, config and generator.
    :param plan: the plan, read for the frames something already depends on.
    :param families: the active families, in the order they run.
    :return: the block of every family that takes part, by class name.
    """
    claimable = [
        frame
        for frame in ctx.stream.positions().frames
        if frame.kind == "caption" and is_replaceable(frame, ctx, plan)
    ]
    participants = [
        type(family).__name__
        for family in families
        if isinstance(family, CaptionFamily)
        and family.fraction(ctx.config) > 0
        and ctx.rng.random() < family.fraction(ctx.config)
    ]
    blocks: dict[str, set[Frame]] = {name: set() for name in participants}
    if not claimable or not participants:
        return blocks
    order = list(participants)
    ctx.rng.shuffle(order)
    size, extra = divmod(len(claimable), len(order))
    start = 0
    for index, name in enumerate(order):
        end = start + size + (index < extra)
        blocks[name] = set(claimable[start:end])
        start = end
    return blocks


@contextmanager
def only_its_own_block(
    blocks: dict[str, set[Frame]], name: str, ctx: StreamContext
) -> Iterator[None]:
    """Park every free caption frame outside the block of ``name`` for the length of one turn.

    A family that does not take part in the sharing has no block and sees the whole stream.
    """
    if name not in blocks:
        yield
        return
    parked = [
        frame
        for frame in ctx.stream.frames
        if frame.kind == "caption"
        and frame.owner is None
        and frame not in blocks[name]
        and frame not in ctx.schedule.labels
    ]
    for frame in parked:
        frame.owner = _RESERVED
    try:
        yield
    finally:
        for frame in parked:
            if frame.owner == _RESERVED:
                frame.owner = None


def run_families(ctx: StreamContext, plan: StreamPlan, families: Sequence[Family]) -> None:
    """Run the families in order, each caption family only in the streams it was drawn into."""
    blocks = partition_free_frames(ctx, plan, families)
    for family in families:
        name = type(family).__name__
        if isinstance(family, CaptionFamily) and name not in blocks:
            continue
        with only_its_own_block(blocks, name, ctx):
            family.apply(ctx, plan)
