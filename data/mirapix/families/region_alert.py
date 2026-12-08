"""State a condition as a region caption and have the model repeat that caption when it comes true.

Every other proactive family names the string to emit, a codeword or the object category, so the
instruction ends "output movo". OmniMMI, and deployment, state the condition and say nothing about
the output. This family is the shape nothing else trains: the instruction quotes a description, and
what the model emits when the description comes true is that same description, word for word, so
that the emission is checkable by exact match.

Three shapes of condition, drawn per alert:

1. one frame: a described region of a single photograph;
2. one frame and the next: two described photographs in a row, the second completing the condition;
3. a described sub-region, the camera travelling to a second sub-region of the same photograph, and
   then a change of scene to a fully captioned shot. Sherlock states regions and no caption of the
   whole image, so the closing description comes from the captioned source of the stream.

Each alert is also drawn live or retrospective. Live, the instruction is standing and the emission
lands on the frame that completes the condition. Retrospective, nothing is asked in advance and the
same construction is told afterwards by a look-back about its run of frames.

The point of the family is the waiting. A stream carries at most four alerts whatever its length,
each preceded by a run of unrelated frames, so most of what it teaches is silence. A live alert
states which stretch of the clip it covers, the waiting frames included, see :mod:`..bounds`.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from PIL import Image

from ..bounds import bound_to_window
from ..camera_window import (
    Window,
    interpolate_windows,
    sample_bow,
    sample_progress,
    window_at,
    window_position,
)
from ..config import MirapixConfig
from ..plan import (
    StreamContext,
    StreamPlan,
    fire_at,
    is_replaceable,
    register_family,
    unnamed_source,
)
from ..sources.sherlock import Region, SherlockRegions
from ..stream import Frame, Stream
from ..wording import caption_as_clause, expand_wordings, sample_template
from .support import SourceImage, sample_caption_images, sample_caption_rows, weighted_choice

# Every template of a pool takes the same fields, so each shape has a pool of its own.
SINGLE_TEMPLATES = expand_wordings(
    (
        "{watch} for {condition}. When you {see} it, {repeat} back exactly: {quoted}.",
        "The moment {condition} is on screen, {say} {quoted}.",
        "As soon as you {see} {condition}, {repeat} back the words {quoted}.",
        "{watch} the stream for {condition}, and {say} {quoted} when it turns up.",
        "Stay silent until you {see} {condition}; then {say} {quoted} and nothing else.",
        "There will be {condition} at some point. {when} there is, {say} {quoted}.",
    ),
    watch=("Watch", "Look", "Keep watch"),
    see=("see", "spot", "notice"),
    repeat=("repeat", "read", "say"),
    say=("say", "output", "reply with"),
    when=("When", "The moment", "As soon as"),
)

PAIR_TEMPLATES = expand_wordings(
    (
        "{watch} for {first}, and then {second} straight after it. {when} the second one is on "
        "screen, {say} {quoted}.",
        "First there will be {first}, then {second}. {when} that second shot arrives, {say} {quoted}.",
        "{watch} for {first} followed immediately by {second}; when that happens, {repeat} back "
        "{quoted}.",
        "Two shots in a row: {first}, then {second}. {when} you reach the second, {say} {quoted}.",
        "Stay silent until you {see} {first} and then {second}; at that point {say} {quoted}.",
    ),
    watch=("Watch", "Look", "Keep watch"),
    see=("see", "spot", "notice"),
    repeat=("repeat", "read", "say"),
    say=("say", "output", "reply with"),
    when=("When", "The moment", "As soon as"),
)

MOVE_TEMPLATES = expand_wordings(
    (
        "{watch} closely: {first}, then the view travels across to {second}. {when} the shot after "
        "that shows {closing}, {say} {quoted}.",
        "You start on {first}, the camera moves over to {second}, and then the scene changes. If "
        "the new scene shows {closing}, {say} {quoted}.",
        "{watch} the camera go from {first} over to {second}. Once the following shot shows "
        "{closing}, {repeat} back {quoted}.",
        "First {first}, then the view slides to {second}, then a new scene. {when} that new scene "
        "shows {closing}, {say} {quoted}.",
        "Stay silent through {first} and the move to {second}. {when} the next scene shows "
        "{closing}, {say} {quoted}.",
    ),
    watch=("Watch", "Look", "Keep watching"),
    repeat=("repeat", "read", "say"),
    say=("say", "output", "reply with"),
    when=("When", "The moment", "As soon as"),
)

# The wording of the look-back itself comes from the span wordings, "the clip from 6s to 12s", so
# these only say what is asked about that clip.
RECAP_QUESTIONS = expand_wordings(
    (
        "{tell} me what happened, in order.",
        "{describe} what was shown, from start to finish.",
        "What did it show? {tell} me in order.",
        "{walk} me through what happened there.",
        "{tell} me what you saw across it.",
    ),
    tell=("Tell", "Talk to"),
    describe=("Describe", "Recap"),
    walk=("Walk", "Take"),
)

SINGLE_RECAP = expand_wordings(
    ("{first}.", "{just} {first}.", "It showed {first}."), just=("Just",)
)
PAIR_RECAP = expand_wordings(
    (
        "{first}, {then} {second}.",
        "First {first}, {then} {second}.",
        "{first}. {after} that, {second}.",
    ),
    then=("then", "and then", "followed by"),
    after=("After", "Following"),
)
MOVE_RECAP = expand_wordings(
    (
        "{first}, {then} the view {moved} across to {second}, and the shot changed to {closing}.",
        "It opened on {first}, the view {moved} over to {second}, and {then} the scene became "
        "{closing}.",
        "{first}; the camera {moved} to {second}; {then} a new scene showing {closing}.",
    ),
    then=("then", "and then"),
    moved=("moved", "travelled", "slid"),
)


@dataclass(frozen=True)
class Alert:
    """One condition: everything needed to show it and to word it.

    :param views: the constructed frames with the scene each one shows, in the order they are
        shown. The last one completes the condition. Every view cropped from one photograph shares
        its identity, they are views of one scene.
    :param templates: the instruction pool of this shape.
    :param values: the fields of that pool.
    :param emitted: what the model owes, word for word, when the condition completes.
    :param recap_templates: the pool the answer of the retrospective arm is worded from.
    :param recap_values: the fields of that pool.
    """

    views: list[SourceImage]
    templates: tuple[str, ...]
    values: dict[str, str]
    emitted: str
    recap_templates: tuple[str, ...]
    recap_values: dict[str, str]


def _window(image: Image.Image, region: Region, scale: float, minimum: int) -> Window:
    """A square crop centred on ``region``, ``scale`` times as wide as its longer side.

    Floored at ``minimum`` pixels because a tighter crop is upsampled mush once the frame is resized
    back, and capped at the shorter edge because a window cannot leave the picture.
    """
    width, height = image.size
    box = (
        region.box[0] * width,
        region.box[1] * height,
        region.box[2] * width,
        region.box[3] * height,
    )
    extent = max(box[2] - box[0], box[3] - box[1])
    side = min(max(minimum, round(extent * scale)), min(image.size))
    return window_at(window_position(image.size, box, side), side)


def _view(image: Image.Image, window: Window) -> Image.Image:
    return image.crop(window).resize(image.size)


# Words carrying no content, so two captions are compared on what they are about.
_STOPWORDS = frozenset(
    "a an the of on in at to with and or for is are was were be being been this that these those"
    " his her its their there it they he she you i we as by from into over under near next".split()
)
# Overlap at which two descriptions are treated as describing the same thing.
_SAME_DESCRIPTION = 0.6


def _content_words(text: str) -> set[str]:
    words = "".join(char if char.isalnum() or char.isspace() else " " for char in text.lower())
    return {word for word in words.split() if word not in _STOPWORDS and len(word) > 2}


def _frames_describing(stream: Stream, phrase: str, exclude: Sequence[Frame]) -> list[Frame]:
    """Frames outside ``exclude`` whose own caption describes what ``phrase`` describes.

    A caption is one sentence about a picture holding many things, so this is a floor on the frames
    that satisfy the condition and not all of them.
    """
    covered = set(exclude)
    wanted = _content_words(phrase)
    if not wanted:
        return []
    described = []
    for frame in stream.frames:
        if frame in covered or not frame.pairs:
            continue
        held = _content_words(frame.pairs[0][0])
        if held and len(wanted & held) / len(wanted | held) >= _SAME_DESCRIPTION:
            described.append(frame)
    return described


@register_family
class RegionAlert:
    # After the families that read a stretch of stream back, and before the ones that repaint
    # caption pixels. Every frame it builds it owns, so nothing later repaints them.
    ORDER = 45

    def fraction(self, config: MirapixConfig) -> float:
        return config.region_alert_fraction

    def is_active(self, config: MirapixConfig) -> bool:
        return bool(self.fraction(config))

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        config = ctx.config
        asks = weighted_choice(ctx.rng, tuple(zip((1, 2, 3, 4), config.region_alert_ask_weights)))
        bank = ctx.source(SherlockRegions)
        built = 0
        # Bounded and not "until enough are built": a stream whose caption block is exhausted
        # would retry forever.
        for _ in range(asks * 3):
            if built >= asks:
                break
            if self._build_one(ctx, plan, bank):
                built += 1

    def _build_one(self, ctx: StreamContext, plan: StreamPlan, bank: SherlockRegions) -> bool:
        """Draw one alert, claim a frame for it and splice its frames into the stream.

        The material is assembled before a frame is claimed, so a draw that cannot be built costs
        nothing but its own random numbers.
        """
        config = ctx.config
        retrospective = ctx.rng.random() < config.region_alert_retrospective_fraction
        shape = weighted_choice(ctx.rng, tuple(zip((1, 2, 3), config.region_alert_shape_weights)))
        target = self._claim(ctx, plan, retrospective)
        if target is None:
            return False
        if shape == 1:
            alert = self._single(ctx, bank)
        elif shape == 2:
            alert = self._pair(ctx, bank)
        else:
            alert = self._move(ctx, bank, target)
        if alert is None:
            return False
        lead = ctx.rng.randint(
            config.region_alert_min_lead_frames, config.region_alert_max_lead_frames
        )
        # The claimed frame keeps its picture and is the first of the unrelated frames, so one fewer
        # has to be drawn. Its caption stays true of what it shows.
        waiting = sample_caption_images(ctx, lead - 1, target.img_id)
        name = type(self).__name__
        target.owner = name
        run = ctx.stream.run(
            target, 1 + len(waiting) + len(alert.views), kind="caption", owner=name
        )
        for frame, one in zip(run[1:], waiting + alert.views, strict=True):
            frame.show(one.image, one.img_id)
        opening = run[1 + len(waiting)]
        ctx.stream.locked.update(run[1 + len(waiting) : -1])
        if retrospective:
            ctx.schedule.add_retrospective(
                opening,
                sample_template(ctx.rng, RECAP_QUESTIONS),
                sample_template(ctx.rng, alert.recap_templates, **alert.recap_values),
                run[-1],
            )
        else:
            self._instruct(ctx, plan, run, opening, alert)
        return True

    def _claim(self, ctx: StreamContext, plan: StreamPlan, retrospective: bool) -> Frame | None:
        """A free caption frame to hang one alert on, or None when the block holds none.

        The two arms need different frames. A live alert needs a frame the schedule already made
        proactive, which is what carries a standing instruction into the preamble or a midstream
        carrier. A retrospective alert needs one that is not: it states nothing in advance, and a
        codeword left over from the schedule would be an instruction that never fires.
        """
        snapshot = ctx.stream.positions()
        if retrospective:
            candidates = [
                frame
                for frame in snapshot.frames
                if frame.kind == "caption" and is_replaceable(frame, ctx, plan)
            ]
        else:
            candidates = [
                frame
                for frame in snapshot.ordered(ctx.schedule.labels)
                if frame.kind == "caption"
                and frame.owner is None
                and frame not in plan.instructions
            ]
        # The frames of the alert are inserted right after the target.
        candidates = [frame for frame in candidates if ctx.stream.can_insert_after(frame)]
        return ctx.rng.choice(candidates) if candidates else None

    def _region_view(self, ctx: StreamContext, image: Image.Image, region: Region) -> SourceImage:
        window = _window(
            image,
            region,
            ctx.config.region_alert_context_scale,
            ctx.config.region_alert_min_window_pixels,
        )
        return SourceImage(_view(image, window), unnamed_source(type(self).__name__, image))

    def _single(self, ctx: StreamContext, bank: SherlockRegions) -> Alert | None:
        """One photograph, framed around the region its phrase describes."""
        drawn = bank.draw(ctx.rng, 1)
        if drawn is None:
            return None
        image, (region,) = drawn
        phrase = caption_as_clause(region.phrase)
        if len(phrase) > ctx.config.region_alert_max_caption_chars:
            return None
        return Alert(
            [self._region_view(ctx, image, region)],
            SINGLE_TEMPLATES,
            {"condition": phrase, "quoted": f'"{phrase}"'},
            phrase,
            SINGLE_RECAP,
            {"first": phrase},
        )

    def _pair(self, ctx: StreamContext, bank: SherlockRegions) -> Alert | None:
        """Two photographs in a row. The second completes the condition and is what is repeated."""
        views, phrases = [], []
        for _ in range(2):
            drawn = bank.draw(ctx.rng, 1)
            if drawn is None:
                return None
            image, (region,) = drawn
            phrase = caption_as_clause(region.phrase)
            if len(phrase) > ctx.config.region_alert_max_caption_chars or phrase in phrases:
                return None
            phrases.append(phrase)
            views.append(self._region_view(ctx, image, region))
        first, second = phrases
        return Alert(
            views,
            PAIR_TEMPLATES,
            {"first": first, "second": second, "quoted": f'"{second}"'},
            second,
            PAIR_RECAP,
            {"first": first, "second": second},
        )

    def _move(self, ctx: StreamContext, bank: SherlockRegions, target: Frame) -> Alert | None:
        """A sub-region, the camera travelling to a second one, then a captioned new scene."""
        config = ctx.config
        drawn = bank.draw(ctx.rng, 2)
        if drawn is None:
            return None
        image, (near, far) = drawn
        rows = sample_caption_rows(ctx, 1, target.img_id)
        if not rows:
            return None
        closing_source, caption = rows[0]
        closing = caption_as_clause(caption)
        first, second = caption_as_clause(near.phrase), caption_as_clause(far.phrase)
        if any(
            len(text) > config.region_alert_max_caption_chars for text in (first, second, closing)
        ):
            return None
        scale = ctx.rng.uniform(
            config.region_alert_zoom_scale_min, config.region_alert_zoom_scale_max
        )
        minimum = config.region_alert_min_window_pixels
        start = _window(image, near, scale, minimum)
        end = _window(image, far, scale, minimum)
        frames = ctx.rng.randint(
            config.region_alert_min_pan_frames, config.region_alert_max_pan_frames
        )
        windows = interpolate_windows(
            image.size, start, end, frames, sample_progress(ctx.rng, frames), sample_bow(ctx.rng)
        )
        hold = config.region_alert_hold_frames
        scene = unnamed_source(type(self).__name__, image)
        views = [
            SourceImage(_view(image, window), scene)
            for window in [start] * (hold - 1) + windows + [end] * (hold - 1)
        ]
        views.append(closing_source)
        return Alert(
            views,
            MOVE_TEMPLATES,
            {"first": first, "second": second, "closing": closing, "quoted": f'"{closing}"'},
            closing,
            MOVE_RECAP,
            {"first": first, "second": second, "closing": closing},
        )

    def _instruct(
        self,
        ctx: StreamContext,
        plan: StreamPlan,
        run: Sequence[Frame],
        opening: Frame,
        alert: Alert,
    ) -> None:
        """Hang the standing instruction on the first frame of the run and owe the caption at its last.

        The codeword of the schedule is left unused and the fire of the frame itself suppressed: what
        this family owes is the description the instruction quoted. Recording it as the fire target
        is what lets the delivery check find it.

        :param run: the family's own frames. The instruction hangs on the first, the emission is due
            on the last.
        :param opening: first frame of the condition, where its evidence begins and so the latest
            moment the instruction can have been given.
        """
        target = run[0]
        instruction = sample_template(ctx.rng, alert.templates, **alert.values)
        plan.fire_targets[target] = alert.emitted
        plan.earliest_event[target] = opening
        plan.instructions[target] = bound_to_window(
            ctx, plan, instruction, run, _frames_describing(ctx.stream, alert.emitted, run)
        )
        fire_at(plan, target, alert.emitted, [run[-1]])
