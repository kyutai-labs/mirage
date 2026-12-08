"""Read a four panel frame: what a named panel held, or which panel held a named thing.

:mod:`grid` builds the same composite and asks the model to speak when its target lands in a named
cell. This one asks it to read a panel instead, and together the two teach that a position in a
frame can be spoken about. The answers are the panels' own captions, so the ground truth is exact.
A grid whose panels cannot be told apart is refused, since a question naming one by what it holds
would have two right answers.
"""

from ..augment import GRID_POSITIONS, render_grid
from ..config import MirapixConfig
from ..plan import StreamContext, StreamPlan, is_replaceable, register_family
from ..stream import Frame
from ..wording import expand_wordings, normalize_condition_text, sample_template
from .support import composite_source, description_clause, sample_caption_rows

_PANEL_WORDS = ("panel", "quarter")

WHAT_IN_CELL_QUESTIONS = expand_wordings(
    (
        "What was in the {cell} {panel}?",
        "Describe the {cell} {panel}.",
        "What did the {cell} {panel} show?",
        "Tell me what was in its {cell} {panel}.",
    ),
    panel=_PANEL_WORDS,
)
WHICH_CELL_QUESTIONS = expand_wordings(
    (
        "Which {panel} showed {description}?",
        "In which {panel} did {description} appear?",
        "Whereabouts was {description}, which {panel}?",
    ),
    panel=_PANEL_WORDS,
)


@register_family
class GridReading:
    # After every family that states a condition over caption text, and before `grid`, which is the
    # other family that repaints a frame into a composite.
    ORDER = 65

    def is_active(self, config: MirapixConfig) -> bool:
        return bool(config.caption_grid_reading_fraction)

    def fraction(self, config: MirapixConfig) -> float:
        return config.caption_grid_reading_fraction

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        for frame in ctx.stream.positions().frames:
            if frame.kind == "caption" and is_replaceable(frame, ctx, plan):
                self._build(ctx, plan, frame)

    def _build(self, ctx: StreamContext, plan: StreamPlan, frame: Frame) -> None:
        """Repaint ``frame`` as a four panel composite and ask one question about it.

        :param ctx: the stream context.
        :param plan: the plan, which records that the frame's pixels are what the answer describes.
        :param frame: the frame replaced by the composite.
        """
        rows = sample_caption_rows(ctx, len(GRID_POSITIONS), frame.img_id)
        if len(rows) < len(GRID_POSITIONS):
            return
        descriptions = [description_clause(caption) for _, caption in rows]
        # Told apart by their wording, which is what the question and the answer are made of.
        if len({normalize_condition_text(text) for text in descriptions}) < len(GRID_POSITIONS):
            return

        cells = list(GRID_POSITIONS)
        ctx.rng.shuffle(cells)
        occupants = {cell: rows[index][0].image for index, cell in enumerate(cells)}
        held = {cell: descriptions[index] for index, cell in enumerate(cells)}

        frame.show(
            render_grid(occupants, frame.image.size),
            composite_source(*(row.img_id for row, _ in rows)),
        )
        frame.kind = "caption"
        frame.owner = GridReading.__name__
        # The frame no longer shows what its caption described, and other families match their
        # conditions against that caption.
        frame.pairs = []

        cell = ctx.rng.choice(cells)
        if ctx.rng.random() < 0.5:
            question = sample_template(ctx.rng, WHAT_IN_CELL_QUESTIONS, cell=cell)
            answer = f"{held[cell][:1].upper()}{held[cell][1:]}."
        else:
            question = sample_template(ctx.rng, WHICH_CELL_QUESTIONS, description=held[cell])
            answer = f"{cell[:1].upper()}{cell[1:]}."
        ctx.schedule.add_retrospective(frame, question, answer)
        plan.image_dependencies.add(frame)
