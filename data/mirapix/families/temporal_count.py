"""Count appearances of an image and speak on the requested one.

The family takes a proactive caption target and copies identity preserving transforms of its image
into earlier and sometimes later free caption frames. The instruction asks for an output on the
nth appearance. A positive example reaches that appearance at the target. A never-fire example has
fewer appearances than requested, which teaches the model to stay silent when the stream stops
short of the instructed count.
"""

from enum import Enum, auto

from ..augment import (
    COLOR_ALTERING_TRANSFORMS,
    IDENTITY_PRESERVING,
    apply_transform,
    mentions_color,
    sample_transform,
)
from ..config import MirapixConfig
from ..plan import StreamContext, StreamPlan, is_replaceable, register_family
from ..wording import normalize_condition_text, ordinal_word, sample_template
from .support import spread_out, spread_out_or_in_order, weighted_choice

INSTRUCTION_TEMPLATES = (
    'Tell me when an image that can be described as "{description}" appears for the {ordinal} '
    "time; output {label}.",
    'When you see an image described as "{description}" for the {ordinal} time, output {label}.',
    'Count appearances of an image described as "{description}" and output {label} on the '
    "{ordinal} one.",
    'Watch for images matching the description "{description}"; on the {ordinal} appearance, '
    "output {label}.",
    'Output {label} when an image describable as "{description}" is shown for the {ordinal} time.',
)


class TemporalCountVariant(Enum):
    POSITIVE = auto()
    NEVER_FIRE = auto()


@register_family
class TemporalCount:
    ORDER = 55

    def is_active(self, config: MirapixConfig) -> bool:
        return bool(config.caption_temporal_count_fraction)

    def fraction(self, config: MirapixConfig) -> float:
        return config.caption_temporal_count_fraction

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        config = ctx.config
        snapshot = ctx.stream.positions()
        owner = TemporalCount.__name__
        targets = [
            frame
            for frame in snapshot.ordered(ctx.schedule.labels)
            if frame.kind == "caption" and frame.owner is None
        ]
        for target in targets:
            pair = ctx.schedule.frame_question(target, "proactive").pair_index
            description = target.pairs[pair][0].rstrip(".")
            normalized = normalize_condition_text(description)
            matching_before = [
                frame
                for frame in snapshot.before(target)
                if frame.pairs and normalize_condition_text(frame.pairs[0][0]) == normalized
            ]
            free_before = [
                frame
                for frame in snapshot.before(target)
                if frame.kind == "caption"
                and is_replaceable(frame, ctx, plan)
                and frame not in targets
                and frame not in matching_before
            ]
            matching_stream = [
                frame
                for frame in snapshot.frames
                if frame.pairs and normalize_condition_text(frame.pairs[0][0]) == normalized
            ]
            showing = {target, *matching_stream}
            # The room the stream has for earlier appearances, counted before the ordinal is drawn
            # so that the instruction asks for what the stream can supply instead of declining.
            room = (
                1
                + len(matching_before)
                + len(spread_out(snapshot, free_before, len(free_before), showing))
            )
            if room < config.caption_temporal_count_min_ordinal:
                continue
            ordinal = min(
                ctx.rng.randint(
                    config.caption_temporal_count_min_ordinal,
                    config.caption_temporal_count_max_ordinal,
                ),
                room,
            )
            if len(matching_before) >= ordinal:
                continue
            missing_before = ordinal - 1 - len(matching_before)

            never_fire_fraction = config.caption_temporal_count_never_fire_fraction
            variant = weighted_choice(
                ctx.rng,
                (
                    (TemporalCountVariant.NEVER_FIRE, never_fire_fraction),
                    (TemporalCountVariant.POSITIVE, 1 - never_fire_fraction),
                ),
            )
            never_fire = variant is TemporalCountVariant.NEVER_FIRE
            if never_fire and len(matching_stream) >= ordinal:
                continue
            occurrences = (
                ctx.rng.randint(1, ordinal - 1)
                if never_fire
                else ctx.rng.randint(ordinal, config.caption_temporal_count_max_occurrences)
            )
            image = target.image
            description = description[:1].lower() + description[1:]
            label = ctx.schedule.labels[target]
            # Recurrences keep matching the caption: no colour-altering transform if it names one.
            color_exclude = COLOR_ALTERING_TRANSFORMS if mentions_color(description) else ()

            ctx.rng.shuffle(free_before)
            before_count = (
                max(0, occurrences - len(matching_stream)) if never_fire else missing_before
            )
            placed_before = snapshot.ordered(
                spread_out_or_in_order(snapshot, free_before, before_count, showing)
            )
            for frame in placed_before:
                transform = sample_transform(
                    ctx.rng, allowed=IDENTITY_PRESERVING, exclude=color_exclude
                )
                frame.show(apply_transform(image, transform), target.img_id)
                frame.pairs = [target.pairs[pair]]
                frame.kind = "caption"
                frame.owner = owner

            target.owner = owner
            if not never_fire:
                free_after = [
                    frame
                    for frame in snapshot.after(target)
                    if frame.kind == "caption"
                    and is_replaceable(frame, ctx, plan)
                    and frame not in targets
                ]
                ctx.rng.shuffle(free_after)
                placed_after = spread_out_or_in_order(
                    snapshot, free_after, occurrences - ordinal, showing | set(placed_before)
                )
                for frame in placed_after:
                    transform = sample_transform(ctx.rng, allowed=IDENTITY_PRESERVING)
                    frame.show(apply_transform(image, transform), target.img_id)
                    frame.pairs = [target.pairs[pair]]
                    frame.kind = "caption"
                    frame.owner = owner

            # The target arrives transformed like every other appearance of it. Left pristine it
            # would be the only untransformed copy, and "answer on the pristine one" would settle
            # the instruction without counting anything.
            transform = sample_transform(
                ctx.rng, allowed=IDENTITY_PRESERVING, exclude=color_exclude
            )
            target.show(apply_transform(image, transform), target.img_id)

            if never_fire:
                plan.suppressed.add(target)
            plan.instructions[target] = sample_template(
                ctx.rng,
                INSTRUCTION_TEMPLATES,
                description=description,
                ordinal=ordinal_word(ordinal),
                label=label,
            )
            plan.earliest_event[target] = placed_before[0] if placed_before else target
            # The ordinal counts frames this family did not create. They are otherwise unowned, so
            # a later target would overwrite one and leave the instruction asking for an appearance
            # that no longer occurs.
            plan.image_dependencies.update(matching_before)
