"""A transformed image: speak when a named transformation of an earlier image appears.

The family inserts an earlier frame showing the target's image, transforms the target itself, and
words the target's instruction against the time of the earlier frame. Decoys apply another
transform to that image, or the instructed transform to another image, so that both the image and
the transformation have to match.
"""

from ..augment import (
    COLOR_ALTERING_TRANSFORMS,
    apply_transform,
    describe_transform,
    is_colourless,
    sample_transform,
)
from ..config import MirapixConfig
from ..plan import StreamContext, StreamPlan, is_replaceable, register_family
from ..wording import sample_template
from .support import sample_caption_images

TRANSFORM_INSTRUCTION_TEMPLATES = (
    "Tell me the first time you see a {cue} version of the image shown at {time}; output {label}.",
    "The next time a {cue} version of the image from {time} appears, output {label}.",
    "Watch for the image shown at {time} to reappear {cue}; respond with {label} the first time it "
    "does.",
    "Output {label} the next time you see a {cue} version of the image presented at {time}.",
    "Signal {label} the next time the image from {time} returns in a {cue} form.",
)


@register_family
class TransformDetection:
    ORDER = 50

    def is_active(self, config: MirapixConfig) -> bool:
        return bool(config.caption_transform_aug_fraction)

    def fraction(self, config: MirapixConfig) -> float:
        return config.caption_transform_aug_fraction

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        owner = TransformDetection.__name__
        targets = [
            frame
            for frame in ctx.stream.positions().ordered(ctx.schedule.labels)
            if frame.kind == "caption" and frame.owner is None
        ]
        for target in targets:
            # Read per target, since inserting the anchor invalidates every earlier snapshot.
            snapshot = ctx.stream.positions()
            free_before = [
                frame
                for frame in snapshot.before(target)
                if frame.kind == "caption" and is_replaceable(frame, ctx, plan)
            ]
            # Two are needed: the anchor is inserted after the earliest, and a decoy has to be
            # built from what is left. Without a decoy the only transformed frame is the one that
            # fires, which gives the answer away.
            if len(free_before) < 2 or not ctx.stream.can_insert_after(free_before[0]):
                continue
            # Inserted rather than repainted, which would spend the scarcest frames the family has.
            anchor_frame = ctx.stream.insert_after(free_before[0], 1, kind="caption", owner=owner)[
                0
            ]
            free_before = free_before[1:]
            anchor_image = target.image
            # A greyscale instruction on a monochrome source names a change nothing can detect.
            transform = sample_transform(
                ctx.rng, exclude=COLOR_ALTERING_TRANSFORMS if is_colourless(anchor_image) else ()
            )
            anchor_frame.show(anchor_image, target.img_id)
            target.show(apply_transform(anchor_image, transform), target.img_id)
            target.kind = "caption"
            target.owner = owner
            plan.earliest_event[target] = anchor_frame

            label = ctx.schedule.labels[target]
            plan.instructions[target] = sample_template(
                ctx.rng,
                TRANSFORM_INSTRUCTION_TEMPLATES,
                cue=describe_transform(transform),
                time=plan.frame_time(anchor_frame),
                label=label,
            )

            ctx.rng.shuffle(free_before)
            # At least one decoy whenever the config allows any.
            low = min(1, ctx.config.caption_transform_max_negatives)
            count = min(
                ctx.rng.randint(low, ctx.config.caption_transform_max_negatives), len(free_before)
            )
            for decoy in free_before[:count]:
                others = (
                    sample_caption_images(ctx, 1, target.img_id) if ctx.rng.random() >= 0.5 else []
                )
                if others:
                    # The instructed transform, applied to a different image.
                    image = apply_transform(others[0].image, transform)
                    source = others[0].img_id
                else:
                    # Another transform of the instructed image, which is also the fallback when
                    # no distinct image is available: leaving the frame silent would give the
                    # target away.
                    image = apply_transform(
                        anchor_image, sample_transform(ctx.rng, exclude=[transform.key])
                    )
                    source = target.img_id
                decoy.show(image, source)
                decoy.kind = "caption"
                decoy.owner = owner
