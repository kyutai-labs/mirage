"""An ordered sequence of images: speak once the last of them has appeared, in order.

The family takes the captions of several frames before a proactive target and states them as an
ordered sequence in the target's instruction. The frames do not move: the instruction comes before
the first cue and the answer stays on the target.
"""

from itertools import combinations

from ..config import MirapixConfig
from ..plan import StreamContext, StreamPlan, is_replaceable, register_family
from ..wording import caption_as_clause, normalize_condition_text, sample_template

SEQUENCE_TEMPLATES = (
    "Tell me when you have seen the sequence: {sequence}. When it is complete, output {label}.",
    "Watch for this ordered sequence: {sequence}. After the final image, output {label}.",
    "Wait until these cues appear in order: {sequence}. Once the sequence is complete, say "
    "{label}.",
    "Track the following image sequence: {sequence}. Emit {label} only after all cues have "
    "appeared.",
    "Look for these images in order: {sequence}. When the last cue arrives, respond {label}.",
)


@register_family
class OrderedSequence:
    ORDER = 30

    def is_active(self, config: MirapixConfig) -> bool:
        return bool(config.caption_sequence_aug_fraction)

    def fraction(self, config: MirapixConfig) -> float:
        return config.caption_sequence_aug_fraction

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        config = ctx.config
        snapshot = ctx.stream.positions()
        targets = [
            frame
            for frame in snapshot.ordered(ctx.schedule.labels)
            if frame.kind == "caption" and frame.owner is None
        ]
        for target in targets:
            # A cue may not precede the frame the instruction is delivered at: a cue that already
            # went by is a step the model cannot act on, and if it is the first one the sequence
            # can never complete as stated.
            delivered_at = next(
                (
                    snapshot.index(carrier)
                    for carrier, announced in ctx.announce_map.items()
                    if target in announced
                ),
                -1,
            )
            candidates = [
                frame
                for frame in snapshot.before(target)
                if frame.kind == "caption"
                and snapshot.index(frame) > delivered_at
                and is_replaceable(frame, ctx, plan)
            ]
            if 1 + len(candidates) < config.caption_sequence_min_length:
                continue
            length = min(
                ctx.rng.randint(
                    config.caption_sequence_min_length, config.caption_sequence_max_length
                ),
                1 + len(candidates),
            )
            spaced = [
                cues
                for cues in combinations(candidates, length - 1)
                if all(
                    snapshot.distance(left, right) > 1
                    for left, right in zip((*cues, target), (*cues, target)[1:])
                )
            ]
            cues = (
                ctx.rng.choice(spaced)
                if spaced
                else tuple(snapshot.ordered(ctx.rng.sample(candidates, length - 1)))
            )
            pair = ctx.schedule.frame_question(target, "proactive").pair_index
            descriptions = [caption_as_clause(frame.pairs[0][0]) for frame in cues]
            descriptions.append(caption_as_clause(target.pairs[pair][0]))
            normalized = [normalize_condition_text(text) for text in descriptions]
            # The target's own description is the one the instruction quotes, so it is compared by
            # that pair and every other frame by its first.
            shown = {
                frame: normalize_condition_text(frame.pairs[pair if frame is target else 0][0])
                for frame in snapshot.frames
                if frame.pairs
            }
            # An order only means something if it is not already complete earlier: with captions
            # "a, b, a, b" and the target on the final "b", the words are satisfied at the second
            # frame while the answer would be due at the fourth.
            progress = 0
            first_completion = None
            for frame in snapshot.frames:
                if shown.get(frame) == normalized[progress]:
                    progress += 1
                    if progress == len(normalized):
                        first_completion = frame
                        break
            if first_completion is not target:
                continue
            sequence = ", then ".join(f'"{description}"' for description in descriptions)
            label = ctx.schedule.labels[target]
            plan.instructions[target] = sample_template(
                ctx.rng, SEQUENCE_TEMPLATES, sequence=sequence, label=label
            )
            plan.earliest_event[target] = cues[0]
            for frame in (*cues, target):
                frame.owner = OrderedSequence.__name__
