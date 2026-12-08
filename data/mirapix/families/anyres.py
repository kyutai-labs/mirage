"""Show a high resolution page as tiles of itself followed by an overview.

Every frame is drawn at one resolution, so a document scan arrives downscaled and its body text
stops being legible, while the row's question is still about that text. This family gives such a
page more of the stream: windows of it, each keeping more of the detail, and then the page itself
(:mod:`..tiles`).

The tiles are separate frames that share one clock tick, told apart by their ``piece_index``. They
stay separate frames because several images of one frame would be an unordered bag, and "the top
left of the page" would name nothing. The run replaces the page at its own position, and what waits
is the answer, which has to come after the last frame of the run, the overview.

* A look-back is asked long after the page, so it only has to be told what it is about: its
  ``span_end`` moves to the last frame of the run, which is one tick and so reads as one moment.
* A question asked at once would be answered at the first tile, off one crop. So its answer moves to
  the overview, and the question is asked at the first tile, which is the order a person reads a
  document in: told what to look for, then shown the page.

The run is indivisible, so no other family splices a clip between two tiles. A page that is not
tiled loses its questions, since a model must never be asked about a page it cannot read: it is
refused when its run would push the stream past ``max_images_per_stream``, or at a locked boundary,
and stays as one downscaled frame.
"""

from ..config import MirapixConfig
from ..plan import StreamContext, StreamPlan, register_family
from ..schedule import ScheduledQuestion
from ..stream import Frame
from ..tiles import plan_tiles, qualifies, render_tiles
from ..wording import strip_frame_reference


def _drop_questions(ctx: StreamContext, questions: list[ScheduledQuestion]) -> None:
    """Unschedule the questions of a page that will not be tiled."""
    for question in questions:
        ctx.schedule.unschedule(question)
        if question.mode == "retrospective":
            ctx.schedule.retrospective_order = [
                subject
                for subject in ctx.schedule.retrospective_order
                if subject is not question.frame
            ]


@register_family
class AnyResTiles:
    # Last of the families that insert frames: a tiled page is owned and spanned, so running
    # earlier would take frames out from under every family that builds on an unowned frame.
    ORDER = 98

    def is_active(self, config: MirapixConfig) -> bool:
        return bool(config.anyres_fraction or config.anyres_immediate_fraction)

    @staticmethod
    def _fraction(config: MirapixConfig, mode: str) -> float:
        """The chance drawn for one question, which is per trigger and not per family."""
        return (
            config.anyres_fraction if mode == "retrospective" else config.anyres_immediate_fraction
        )

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        config = ctx.config
        owner = AnyResTiles.__name__
        # One entry per page with every question asked of it: a page asked both ways would
        # otherwise be offered twice.
        targets: list[tuple[Frame, list[ScheduledQuestion]]] = []
        for frame in ctx.stream.positions().frames:
            if (
                frame.kind != "qa"
                or frame.owner is not None
                or frame.span is not None
                or frame.image is None
                or not qualifies(
                    frame.img_id, *frame.image.size, config.image_size, config.anyres_min_downscale
                )
            ):
                continue
            asks = [
                question
                for question in ctx.schedule.by_frame.get(frame, ())
                if question.mode in ("retrospective", "inline") and question.span_end is None
            ]
            if asks:
                targets.append((frame, asks))
        for target, asks in targets:
            # Drawn per question, and the page is tiled if any of them is drawn.
            if all(ctx.rng.random() >= self._fraction(config, ask.mode) for ask in asks):
                continue
            image = target.image
            tiling = plan_tiles(
                *image.size,
                tile_px=config.anyres_tile_px,
                overlap=config.anyres_tile_overlap,
                max_tiles=config.anyres_max_tiles,
            )
            images = sum(frame.image is not None for frame in ctx.stream.frames)
            if tiling.frames - 1 > config.max_images_per_stream - images or not (
                ctx.stream.can_insert_after(target)
            ):
                _drop_questions(ctx, asks)
                continue
            span = object()
            target.owner = owner
            target.span = span
            run = [
                target,
                *ctx.stream.insert_after(target, tiling.frames - 1, kind="qa", owner=owner),
            ]
            for index, (frame, tile) in enumerate(
                zip(run, render_tiles(image, tiling), strict=True)
            ):
                frame.show(tile, target.img_id)
                frame.span = span
                frame.piece_index = index
                # A tile is a fragment of a page, so nothing built on "the image showing ..." may
                # name it. The overview is the page and keeps its describability.
                if index != tiling.frames - 1:
                    frame.describable = False

            for question in asks:
                asked, owed = target.pairs[question.pair_index]
                # "In the current frame" is true of no single frame of the run.
                asked = strip_frame_reference(asked)
                target.pairs[question.pair_index] = (asked, owed)
                if question.mode == "retrospective":
                    ctx.schedule.set_span_end(question, run[-1])
                    continue
                # The answer moves to the overview so that it is given with the whole page in view,
                # and the question is asked at the first tile.
                run[-1].pairs.append((asked, owed))
                ctx.schedule.move_question(question, run[-1], len(run[-1].pairs) - 1, run[0])
            plan.image_dependencies.add(target)
