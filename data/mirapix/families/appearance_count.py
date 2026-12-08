"""Ask how many times an image has been shown, answered against the moment the question is put.

Other counting shapes act at a threshold, and nothing else asks for a number. The answer is not
written here: the look-back is placed after every family has run and may be asked anywhere from a
few frames later to the end of the stream, and "how many times so far" has a different value at
each. So the plan records which frames count, and the number is taken against wherever the question
landed. One family therefore covers both a running count and a final total. The ground truth is
exact because the appearances are the ones this family planted, identified by pixel identity and
not by matching caption text.
"""

from ..augment import (
    COLOR_ALTERING_TRANSFORMS,
    IDENTITY_PRESERVING,
    apply_transform,
    mentions_color,
    sample_transform,
)
from ..config import MirapixConfig
from ..plan import StreamContext, StreamPlan, is_replaceable, register_family
from ..stream import Frame, PositionSnapshot
from ..wording import expand_wordings, sample_template
from .support import spread_out, spread_out_or_in_order

COUNT_QUESTIONS = expand_wordings(
    (
        "How many times have you seen this {image_word} so far?",
        "Counting from the start, how many times has this {image_word} been shown?",
        "How many times has this {image_word} come up so far?",
        "How many showings of this {image_word} have there been up to now?",
    ),
    image_word=("image", "picture", "frame"),
)


def _eligible(frame: Frame, ctx: StreamContext, plan: StreamPlan) -> bool:
    return frame.kind == "caption" and is_replaceable(frame, ctx, plan) and frame.image is not None


@register_family
class AppearanceCount:
    # After every family that plants recurrences of its own, so the frames this one counts are the
    # ones it planted and nothing else has a claim on.
    ORDER = 70

    def is_active(self, config: MirapixConfig) -> bool:
        return bool(config.appearance_count_fraction)

    def fraction(self, config: MirapixConfig) -> float:
        return config.appearance_count_fraction

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        snapshot = ctx.stream.positions()
        seen = [frame.img_id for frame in snapshot.frames]
        for reference in snapshot.frames:
            # An image the stream already shows elsewhere would be an appearance this family did
            # not plant and does not count.
            if _eligible(reference, ctx, plan) and seen.count(reference.img_id) == 1:
                # One unit per stream: the frames a plant consumes are the ones the next reference
                # would have needed.
                if self._plant(ctx, plan, snapshot, reference):
                    return

    def _plant(
        self, ctx: StreamContext, plan: StreamPlan, snapshot: PositionSnapshot, reference: Frame
    ) -> bool:
        """Show ``reference``'s image again a few times and ask how many times it has been shown.

        :param ctx: the stream context.
        :param plan: the plan, recording what counts as an appearance and holding the pixels.
        :param snapshot: positions as they stand for this family.
        :param reference: the frame whose image is repeated and asked about.
        :return: whether the unit was built.
        """
        config = ctx.config
        free_after = [
            frame
            for frame in snapshot.after(reference)
            if _eligible(frame, ctx, plan) and frame.img_id != reference.img_id
        ]
        capacity = len(spread_out(snapshot, free_after, len(free_after), {reference}))
        if capacity < config.appearance_count_min_occurrences:
            return False
        # Asked for what the stream can supply, since the number is written at question time from
        # the appearances actually planted: a shorter run is exact ground truth.
        wanted = min(
            ctx.rng.randint(
                config.appearance_count_min_occurrences, config.appearance_count_max_occurrences
            ),
            capacity,
        )
        ctx.rng.shuffle(free_after)
        planted = snapshot.ordered(
            spread_out_or_in_order(snapshot, free_after, wanted, {reference})
        )

        description = reference.pairs[0][0] if reference.pairs else ""
        color_exclude = COLOR_ALTERING_TRANSFORMS if mentions_color(description) else ()
        for frame in planted:
            transform = sample_transform(
                ctx.rng, allowed=IDENTITY_PRESERVING, exclude=color_exclude
            )
            frame.show(apply_transform(reference.image, transform), reference.img_id)
            frame.kind = "caption"
            frame.owner = AppearanceCount.__name__
            # The repeated frame no longer shows what its caption describes, and other families
            # match their conditions against that caption.
            frame.pairs = []
        reference.owner = AppearanceCount.__name__

        appearances = (reference, *planted)
        plan.image_dependencies.update(appearances)
        question = sample_template(ctx.rng, COUNT_QUESTIONS)
        ctx.schedule.add_retrospective(
            reference, question, f"{plan.appearances_by_now(appearances)}."
        )
        return True
