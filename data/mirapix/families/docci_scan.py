"""Reveal one dense-caption photograph as an indivisible moving-camera scan.

The family replaces one unused frame with the first crop of a camera path over a DOCCI photograph
and inserts the rest of the path after it. No overview is shown. The look-back asks for a
description of the whole scene, which has to be composed across the run and not recovered from one
complete view.

It runs after every other family that inserts frames, because it is admitted against the length of
the stream, which is final only then. A scan admitted in part would lose the look-back and its
answer when the stream is cut to its image budget.
"""

from ..config import MirapixConfig
from ..docci_trajectories import BANK, aspect_is_supported, render_path, transposed
from ..plan import StreamContext, StreamPlan, is_replaceable, register_family
from ..wording import expand_wordings

QUESTION_TEMPLATES = expand_wordings(
    (
        "The frames you have just seen are a camera {moving} over one still photograph. "
        "Describe the whole scene.",
        "You just saw one static photograph through a camera {moving} over it. "
        "Describe the complete scene.",
        "A camera {traversed} a single still photograph in the preceding frames. "
        "Describe everything in the scene.",
        "The preceding views came from a camera {moving} across one unchanging photograph. "
        "Give a description of the full scene.",
    ),
    moving=("moving", "travelling", "scanning"),
    traversed=("moved over", "travelled across", "scanned"),
)


@register_family
class DocciScan:
    """At most one scan per stream, on a frame nobody else wanted."""

    ORDER = 99

    def is_active(self, config: MirapixConfig) -> bool:
        return bool(config.docci_scan_fraction)

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        # One draw and no loop, so that two scans cannot each pass an image budget check that only
        # held for one of them.
        if ctx.rng.random() >= ctx.config.docci_scan_fraction:
            return
        # The anchor is a frame the stream already has, so a path of n frames adds n - 1.
        budget = ctx.image_headroom() + 1
        if budget < 1:
            return
        candidates = [
            frame
            for frame in ctx.stream.frames
            if is_replaceable(frame, ctx, plan) and ctx.stream.can_insert_after(frame)
        ]
        if not candidates:
            return
        anchor = ctx.rng.choice(candidates)

        photos = [
            source for source in ctx.sources if source.kind == "dense_caption" and len(source)
        ]
        for _ in range(32):
            source = ctx.rng.choice(photos)
            row = source[ctx.rng.randrange(len(source))]
            if row is not None:
                break
        else:
            return
        image, caption = row.images[0], row.pairs[0][0]
        if not aspect_is_supported(image.size):
            return
        limit = min(budget, ctx.config.docci_scan_max_frames)
        paths = [path for path in BANK if path.frames_max <= limit]
        if not paths:
            return
        if image.height > image.width:
            paths = [transposed(path) for path in paths]
        path = ctx.rng.choice(paths)
        windows = render_path(path, image.size, ctx.rng)
        if windows is None or len(windows) > budget:
            return

        name = type(self).__name__
        anchor.owner = name
        for question in list(ctx.schedule.by_frame.get(anchor, ())):
            ctx.schedule.unschedule(question)
        run = ctx.stream.run(anchor, len(windows), kind="docci_scan", owner=name)
        span = object()
        for frame, window in zip(run, windows, strict=True):
            frame.show(image.crop(window), row.img_id)
            frame.span = span
            frame.kind = "docci_scan"
            frame.describable = False
            plan.image_dependencies.add(frame)
            plan.protected.add(frame)
        # The question says a camera moved over one still photograph, which keeps the "in the
        # foreground" and "wide shot" of the description true, and not which way it moved:
        # composing the layout from where the crops went is the task.
        question = ctx.rng.choice(QUESTION_TEMPLATES)
        ctx.schedule.add_retrospective(anchor, question, caption, span_end=run[-1])
