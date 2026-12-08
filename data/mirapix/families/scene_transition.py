"""Short visual transitions between the scenes of a stream: cross-fade, dip to black, wipe, slide.

A transition is a few frames put between two frames that show different pictures. Its frames belong
to the scene they lead into: they carry the identity of the next picture, and a rule about that
picture fires on the first frame after the transition, not inside it. The pass runs after every
family that inserts frames, so the budget it fills is the one they left.
"""

from math import floor

from PIL import Image

from ..config import MirapixConfig
from ..plan import StreamContext, StreamPlan, register_family
from ..stream import Frame, Stream
from ..transitions import UNSUPERVISED_FROM, blend


def _dip_to_black(a: Image.Image, b: Image.Image, weight: float) -> Image.Image:
    black = a.point(lambda _: 0)
    if weight < 0.5:
        return blend(a, black, 2 * weight)
    return blend(black, b, 2 * weight - 1)


def _wipe(a: Image.Image, b: Image.Image, weight: float) -> Image.Image:
    """``b`` revealed in place from the left edge, over ``a``."""
    frame = a.copy()
    edge = round(a.width * weight)
    frame.paste(b.crop((0, 0, edge, a.height)), (0, 0))
    return frame


def _slide(a: Image.Image, b: Image.Image, weight: float) -> Image.Image:
    """``b`` sliding in from the left edge, over ``a``."""
    frame = a.copy()
    edge = round(a.width * weight)
    frame.paste(b.crop((a.width - edge, 0, a.width, a.height)), (0, 0))
    return frame


STYLES = (blend, _dip_to_black, _wipe, _slide)


def _qualifies(stream: Stream, prev: Frame, following: Frame) -> bool:
    """Whether a transition may be put between the adjacent frames ``prev`` and ``following``."""
    return (
        stream.can_insert_after(prev)
        and all(
            frame.image is not None and frame.edited_image is None for frame in (prev, following)
        )
        and prev.img_id != following.img_id
        and not following.piece_index
        # A run is one family's construction, and nothing is spliced into it.
        and not (prev.owner is not None and prev.owner == following.owner)
        and following.kind != "deferred_target"
    )


@register_family
class SceneTransition:
    ORDER = 99

    def is_active(self, config: MirapixConfig) -> bool:
        return config.scene_transition_fraction > 0

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        config = ctx.config
        if ctx.rng.random() >= config.scene_transition_fraction:
            return
        frames = tuple(ctx.stream.frames)
        rendered = sum(frame.image is not None for frame in frames)
        allowed = min(
            floor(config.scene_transition_max_share * len(frames)),
            config.max_images_per_stream - rendered,
        )
        boundaries = [
            (prev, following)
            for prev, following in zip(frames, frames[1:])
            if _qualifies(ctx.stream, prev, following)
        ]
        ctx.rng.shuffle(boundaries)
        owner = type(self).__name__
        for prev, following in boundaries:
            if allowed < config.scene_transition_min_frames:
                break
            count = ctx.rng.randint(
                config.scene_transition_min_frames, config.scene_transition_max_frames
            )
            if count > allowed:
                continue
            incoming = following.image.convert("RGB")
            outgoing = prev.image.convert("RGB").resize(incoming.size, Image.Resampling.LANCZOS)
            style = ctx.rng.choice(STYLES)
            run = ctx.stream.insert_after(prev, count, kind="scene_transition", owner=owner)
            span = object()
            for index, frame in enumerate(run, 1):
                frame.span = span
                weight = index / (count + 1)
                frame.show(style(outgoing, incoming, weight), following.img_id)
                frame.describable = False
                if weight >= UNSUPERVISED_FROM:
                    plan.unsupervised_silence.add(frame)
            plan.protected.update(run)
            allowed -= count
