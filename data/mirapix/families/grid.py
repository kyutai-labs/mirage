"""Place a target image in a four panel grid and speak only when it is in the instructed cell.

The family combines a proactive caption target with three distractor images and replaces the target
frame with the grid. The instruction names the cell, and the answer stays due on the target frame.
Earlier grids put the target in another cell, which teaches that the image alone is not enough
without the instructed position.
"""

from ..augment import GRID_POSITIONS, render_caption_grid
from ..config import MirapixConfig
from ..plan import StreamContext, StreamPlan, is_replaceable, register_family
from .support import composite_source, sample_caption_images, weighted_choice


@register_family
class Grid:
    ORDER = 90

    def is_active(self, config: MirapixConfig) -> bool:
        return bool(config.caption_grid_aug_fraction)

    def fraction(self, config: MirapixConfig) -> float:
        return config.caption_grid_aug_fraction

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        config = ctx.config
        snapshot = ctx.stream.positions()
        cells = tuple(GRID_POSITIONS)
        caption_frames = [frame for frame in snapshot.frames if frame.kind == "caption"]
        has_negative = False
        for frame in caption_frames:
            if is_replaceable(frame, ctx, plan):
                has_negative = True
            elif (
                has_negative
                and config.caption_grid_max_negatives
                and frame.owner is None
                and frame in ctx.schedule.labels
            ):
                plan.grid_cells[frame] = ctx.rng.choice(cells)
        if not plan.grid_cells:
            return

        silence_frames = [frame for frame in caption_frames if is_replaceable(frame, ctx, plan)]
        used_negatives = set()
        for target in snapshot.ordered(plan.grid_cells):
            cell = plan.grid_cells[target]
            image = target.image
            # Read before the grid is painted over the frame, since the draws below keep excluding
            # the frame's own source.
            source = target.img_id
            distractors = sample_caption_images(ctx, 3, source)
            if len(distractors) < 3:
                del plan.grid_cells[target]
                continue
            wrong_cells = [other for other in cells if other != cell]
            candidates = [
                frame
                for frame in silence_frames
                if snapshot.index(frame) < snapshot.index(target)
                and is_replaceable(frame, ctx, plan)
                and frame not in used_negatives
            ]
            ctx.rng.shuffle(candidates)
            negative_count = weighted_choice(
                ctx.rng,
                tuple((count, 1.0) for count in range(1, config.caption_grid_max_negatives + 1)),
            )
            built = 0
            for negative in candidates[: min(negative_count, len(candidates))]:
                negative_distractors = sample_caption_images(ctx, 3, source)
                if len(negative_distractors) < 3:
                    continue
                used_negatives.add(negative)
                built += 1
                negative.owner = Grid.__name__
                wrong = weighted_choice(ctx.rng, tuple((other, 1.0) for other in wrong_cells))
                negative.show(
                    render_caption_grid(
                        image, [one.image for one in negative_distractors], wrong, image.size
                    ),
                    composite_source(source, *(one.img_id for one in negative_distractors)),
                )
                negative.kind = "caption"
            if not built:
                del plan.grid_cells[target]
                continue
            target.show(
                render_caption_grid(image, [one.image for one in distractors], cell, image.size),
                composite_source(source, *(one.img_id for one in distractors)),
            )
            target.kind = "caption"
            target.owner = Grid.__name__
