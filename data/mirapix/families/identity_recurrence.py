"""Name an image by its identity and speak when it comes back.

Every other caption family states its condition in words, and a caption is ambiguous often enough
that some of those instructions have more than one right answer. This one points at pixels, "this
image, the one you are looking at now", so the recurrences are exactly the frames the family
planted and nothing else in the stream is one. Because the instruction quotes nothing, it is
delivered at its target: "this image" says nothing before the image is on screen.
"""

from enum import Enum, auto

from PIL import Image

from ..augment import APPEARANCE_ONLY, apply_transform, sample_transform
from ..config import MirapixConfig
from ..plan import StreamContext, StreamPlan, fire_at, is_replaceable, register_family
from ..stream import Frame
from ..wording import sample_template
from .support import spread_out, spread_out_or_in_order, weighted_choice

# The wording never claims the return is pixel-identical, because it often is not: what is asked for
# is recognition of the same picture, and an exact match would invite matching on appearance.
EVERY_TEMPLATES = (
    "Keep an eye on the image you are looking at now. Every time it comes back, output {label}.",
    "Remember this image. Output {label} whenever you see it again, however it looks.",
    "Watch for this picture turning up again; each time it does, say {label}.",
    "Take note of the image on screen. Respond {label} on every later appearance of it.",
    "This image: output {label} each time it shows up again, even if it looks different.",
)
FIRST_ONLY_TEMPLATES = (
    "Remember this image. The first time it comes back, output {label} -- and only that once.",
    "Take note of the image on screen. Say {label} the first time you see it again, then stop.",
    "Watch for this picture turning up again. Output {label} on its first return only.",
    "Keep this image in mind. Output {label} once, when it first reappears, and not after.",
)

# Frames whose signatures differ by at most this many bits are the same picture to a viewer.
_HAMMING_DISTANCE = 12


class RecurrenceVariant(Enum):
    EVERY = auto()
    FIRST_ONLY = auto()
    NEVER = auto()


def _signature(image: Image.Image) -> bytes:
    """A compact signature of an image: its 16 by 16 greyscale, thresholded at the mean."""
    pixels = image.convert("L").resize((16, 16), Image.Resampling.BILINEAR).tobytes()
    mean = sum(pixels) / len(pixels)
    return bytes(
        sum((pixels[offset + bit] >= mean) << bit for bit in range(8))
        for offset in range(0, len(pixels), 8)
    )


@register_family
class IdentityRecurrence:
    # After the families that read a frame's caption, so the frames it repaints are ones no wording
    # depends on, and before the ones that rewrite pixels for their own reasons.
    ORDER = 35

    def is_active(self, config: MirapixConfig) -> bool:
        return bool(config.identity_recurrence_fraction)

    def fraction(self, config: MirapixConfig) -> float:
        return config.identity_recurrence_fraction

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        config = ctx.config
        snapshot = ctx.stream.positions()
        signatures = {
            frame: _signature(frame.image) for frame in snapshot.frames if frame.image is not None
        }
        recurrences: set[Frame] = set()
        references: set[Frame] = set()
        targets = [
            frame
            for frame in snapshot.ordered(ctx.schedule.labels)
            if frame.owner is None and frame.image is not None
        ]
        for target in targets:
            if any(
                other is not target
                and sum((a ^ b).bit_count() for a, b in zip(signatures[target], signature))
                <= _HAMMING_DISTANCE
                for other, signature in signatures.items()
            ):
                continue
            never = config.identity_recurrence_never_fire_fraction
            first_only = config.identity_recurrence_first_only_fraction
            variant = weighted_choice(
                ctx.rng,
                (
                    (RecurrenceVariant.NEVER, never),
                    (RecurrenceVariant.FIRST_ONLY, first_only),
                    (RecurrenceVariant.EVERY, max(0.0, 1 - never - first_only)),
                ),
            )
            wanted = ctx.rng.randint(
                config.identity_recurrence_min_occurrences,
                config.identity_recurrence_max_occurrences,
            )
            # Only a second return gives the first-only variant a recurrence to stay silent through.
            if variant is RecurrenceVariant.FIRST_ONLY:
                wanted = max(wanted, 2)
            free = [
                frame
                for frame in snapshot.after(target)
                if is_replaceable(frame, ctx, plan) and frame not in recurrences
            ]
            if len(free) < wanted:
                continue
            count = 0 if variant is RecurrenceVariant.NEVER else wanted
            if count and len(spread_out(snapshot, free, wanted, {target})) < wanted:
                continue
            order = ctx.rng.sample(free, len(free)) if count else []
            placed = sorted(
                spread_out_or_in_order(snapshot, order, count, {target}), key=free.index
            )
            for frame in placed:
                # The frame now shows the target's picture, and its own question goes with the
                # pixels it was about.
                frame.show(target.image, target.img_id)
                frame.pairs = []
                frame.kind = "caption"
                frame.owner = IdentityRecurrence.__name__
            recurrences.update(placed)
            label = ctx.schedule.labels[target]
            fires = placed[:1] if variant is RecurrenceVariant.FIRST_ONLY else placed
            fire_at(plan, target, label, fires)
            templates = (
                FIRST_ONLY_TEMPLATES if variant is RecurrenceVariant.FIRST_ONLY else EVERY_TEMPLATES
            )
            plan.instructions[target] = sample_template(ctx.rng, templates, label=label)
            # "This image" cannot be said before the image is shown, so the instruction is pinned
            # to its own target instead of being hoisted into the preamble.
            plan.deliver_at[target] = target
            plan.earliest_event[target] = placed[0] if placed else target
            target.owner = IdentityRecurrence.__name__
            references.add(target)
            # The answer is "these pixels came back", so nothing later may repaint either end.
            plan.image_dependencies.add(target)
            plan.image_dependencies.update(placed)
        self._decorrelate(ctx, plan, recurrences, references)

    def _decorrelate(
        self,
        ctx: StreamContext,
        plan: StreamPlan,
        recurrences: set[Frame],
        references: set[Frame],
    ) -> None:
        """Transform recurrences and the other frames at the same rate.

        A transform applied only where the answer is due makes "looks transformed" a perfect
        predictor of "speak", and the model would learn the transform instead of the memory. So the
        same roll is made over every frame, recurrences, references and the rest alike. A transform
        changes how a frame looks and not what it shows, so a frame carrying its own question or
        standing as someone's condition is still eligible. The frames an answer quotes the pixels
        of are not, which leaves a small residue: the two rates are equal up to them.

        :param ctx: the stream context.
        :param plan: the plan, whose image dependencies mark the frames an answer quotes.
        :param recurrences: the frames this family planted.
        :param references: the frames whose images those recurrences repeat.
        """
        fraction = ctx.config.identity_recurrence_transform_fraction
        if not fraction:
            return
        for frame in ctx.stream.positions().frames:
            if frame not in recurrences | references and frame in plan.image_dependencies:
                continue
            if frame.image is None or ctx.rng.random() >= fraction:
                continue
            transform = sample_transform(ctx.rng, allowed=APPEARANCE_ONLY)
            frame.show(apply_transform(frame.image, transform), frame.img_id)
