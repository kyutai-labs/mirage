"""A recap: ask what several images of the stream showed, answered with their own captions.

A handful of captioned images is claimed, preferring a consecutive stretch and otherwise naming
each image by its time. The answer is built from the captions the images already carry, so nothing
is invented and the model has to have kept several frames rather than one.
"""

import random

from ..config import MirapixConfig
from ..plan import StreamContext, StreamPlan, is_replaceable, register_family
from ..stream import Frame, PositionSnapshot
from ..wording import expand_wordings, frame_word, sample_template
from .support import description_clause

RECAP_QUESTIONS = expand_wordings(
    (
        "What did the {image_word} show?",
        "Describe the {image_word}.",
        "Tell me what each of the {image_word} showed.",
        "Walk me through the {image_word}, in order.",
        "What was shown across these {image_word}?",
        "Recap the {image_word} for me.",
    )
)
RECAP_TIMED_QUESTIONS = expand_wordings(
    (
        "What did the {image_word} at {times} show?",
        "Describe the {image_word} at {times}.",
        "Tell me what each of the {image_word} at {times} showed.",
        "Walk me through the {image_word} at {times}, in order.",
        "What was shown across the {image_word} at {times}?",
        "Recap the {image_word} at {times} for me.",
    )
)

# How the captions are strung together. Each shape works for two descriptions and for five, so none
# names a fixed count and the ordering words carry the sequence.
RECAP_ANSWER_JOINERS = ("; ", ", then ")
RECAP_ANSWER_TEMPLATES = (
    "{listing}.",
    "In order: {listing}.",
    "First {first}. Then {rest}.",
)


def _answer(rng: random.Random, descriptions: list[str]) -> str:
    """Read back the captions in stream order, varying how they are strung together."""
    template = rng.choice(RECAP_ANSWER_TEMPLATES)
    joiner = rng.choice(RECAP_ANSWER_JOINERS)
    if "{first}" in template:
        return template.format(first=descriptions[0], rest=joiner.join(descriptions[1:]))
    return template.format(listing=joiner.join(descriptions))


def _adjacent_run(
    snapshot: PositionSnapshot, eligible: list[Frame], minimum: int
) -> tuple[Frame, ...]:
    """The first maximal consecutive run of eligible frames of at least ``minimum`` frames."""
    run: list[Frame] = []
    for frame in snapshot.frames:
        if frame in eligible:
            run.append(frame)
        else:
            if len(run) >= minimum:
                return tuple(run)
            run = []
    return tuple(run) if len(run) >= minimum else ()


@register_family
class CaptionRecap:
    # Ahead of the families that rewrite caption pixels, so a claimed frame keeps showing what its
    # caption says it does.
    ORDER = 25

    def is_active(self, config: MirapixConfig) -> bool:
        return bool(config.caption_recap_fraction)

    def fraction(self, config: MirapixConfig) -> float:
        return config.caption_recap_fraction

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        config = ctx.config
        snapshot = ctx.stream.positions()
        eligible = [
            frame
            for frame in snapshot.frames
            if frame.kind == "caption"
            and is_replaceable(frame, ctx, plan)
            and frame.pairs
            and frame.pairs[0][0].strip()
        ]
        while len(eligible) >= config.caption_recap_min_images:
            wanted = ctx.rng.randint(
                config.caption_recap_min_images,
                min(len(eligible), config.caption_recap_max_images),
            )
            # Prefer a true stretch, whose wording covers every frame between its endpoints. When
            # gaps make that impossible, name each claimed image by its own time.
            run = _adjacent_run(snapshot, eligible, config.caption_recap_min_images)
            claimed = tuple(run[:wanted]) if run else tuple(eligible[:wanted])
            self._claim(ctx, plan, claimed, stretch=bool(run))
            eligible = [frame for frame in eligible if frame not in claimed]

    def _claim(
        self, ctx: StreamContext, plan: StreamPlan, claimed: tuple[Frame, ...], stretch: bool
    ) -> None:
        """Attach the look-back to the first claimed frame and hold every claimed frame's pixels.

        :param ctx: the stream context.
        :param plan: the plan, which records that the answer describes the claimed images.
        :param claimed: the frames being read back, in stream order.
        :param stretch: whether the claimed images fill every position between their endpoints.
        """
        descriptions = [description_clause(frame.pairs[0][0]) for frame in claimed]
        image_word = frame_word(ctx.rng, len(claimed))
        if stretch:
            question = sample_template(ctx.rng, RECAP_QUESTIONS, image_word=image_word)
            ctx.stream.locked.update(claimed[:-1])
            ctx.schedule.add_retrospective(
                claimed[0], question, _answer(ctx.rng, descriptions), claimed[-1]
            )
        else:
            times = [plan.frame_time(frame) for frame in claimed]
            named_times = ", ".join(times[:-1]) + " and " + times[-1]
            question = sample_template(
                ctx.rng, RECAP_TIMED_QUESTIONS, image_word=image_word, times=named_times
            )
            ctx.schedule.add_retrospective(
                claimed[0], question, _answer(ctx.rng, descriptions), claimed[-1], self_naming=True
            )
        for frame in claimed:
            frame.owner = CaptionRecap.__name__
            # The answer quotes what these images show, so no later family may repaint them.
            plan.image_dependencies.add(frame)
