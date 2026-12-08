"""An image is replaced by its edited version partway through a clip, and the model reports it.

Every other family presents its event as an unrelated still swapped into the stream, so "the
moment something happens" would only be a frame index. Here the event is a real visual change: one
scene, one camera moving over it, and at one moment the scene itself becomes different. The source
is a pair of pictures, an image and its edit (OmniEdit), together with the box of the change.

The clip has three parts, each of a drawn length:

    [ pre-roll ]        [ ... wait ... ]  swap  [ tail ]
     no instruction      instruction given
     yet                 at the end of the pre-roll

The pre-roll breaks the link between a clip starting and an instruction arriving, and on half of
the clips it keeps the change out of view. The tail stops "fire on the last frame" from being a
perfect policy that never looks at the scene, and it is where the model has to stay silent having
already spoken. The camera keeps the change box in view for the baseline before the swap, since a
change can only be seen against what it changed from. A share of the swaps is spread over blended
frames, a cross-fade of the two pictures.

Variants of the clip:

- positive: the instruction names what to say, and the model says it at the swap;
- describe: the instruction says to ignore the camera and describe the scene change, and the model
  describes it;
- never: no swap happens, and the model stays silent;
- wrong_diff: the instruction describes another pair's change, which does not happen, and the model
  stays silent.
"""

import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from ..config import MirapixConfig
from ..omniedit_phrasing import change_phrases
from ..plan import StreamContext, StreamPlan, fire_at, register_family
from ..stream import Frame
from ..transitions import blend
from ..wording import expand_wordings

Window = tuple[int, int, int, int]
# A clip built around a located change must move: holding still would make the swap the only
# thing that ever changes in the frame.
MOVING_CAMERA_MODES = ("pan", "zoom_in", "zoom_out", "drift")

# Moving modes need a crop smaller than the frame, since a full-frame window has no slack to move in.
MOVING_MARGIN = 0.9

# A crop hides the change when it keeps at most this share of the change box. Not the complement
# of showing it: a window showing half the change is neither a baseline nor a pre-roll that hides.
HIDDEN_FRACTION = 0.1
# Frames a camera needs between hiding the change and holding it, for one smooth move to do both.
HIDDEN_TRANSITION_FRAMES = 2

IMAGE_DIFF_INSTRUCTION_TEMPLATES = expand_wordings(
    (
        "{watch} the stream. The moment {difference}, say {label}. Stay silent otherwise.",
        "Your cue is when {difference}. {say} {label} the frame it happens, and nothing before it.",
        "Stay silent until {difference}. Then {emit} {label}.",
        "Watch for when {difference}. {say} {label} as soon as you see it, and say nothing if it "
        "never happens.",
    ),
    # `{say}` opens a sentence and `{emit}` does not, so their cases are not interchangeable.
    emit=("emit", "output", "say"),
    say=("Say", "Output", "Emit"),
    watch=("Watch", "Observe", "Follow"),
)

IMAGE_DIFF_DESCRIBE_TEMPLATES = expand_wordings(
    (
        "{ignore} camera movement, zoom, and reframing. When the scene itself changes, describe only "
        "that change.",
        "{ignore} any panning or zooming of the camera. Report what changes in the scene itself, at "
        "the moment it happens.",
        "Camera motion and framing changes do not count. When the underlying scene changes, say what "
        "changed.",
        "{watch} through any camera pan or zoom. Describe only the first real scene change, and stay "
        "silent otherwise.",
    ),
    ignore=("Ignore", "Disregard", "Look past", "See through"),
    watch=("Watch", "Look", "Observe"),
)


def changed_share(before: Image.Image, after: Image.Image) -> float:
    """The share of a rendered view's pixels that meaningfully differ.

    The camera guarantee is about the change box, which comes from a pixel delta. An OmniEdit edit
    is a full regeneration, so every pixel differs a little and the box can settle on regeneration
    noise rather than on the object the prompt names. This asks the question the box cannot: does
    the view the model is shown change.

    :param before: the cropped view shown up to the swap.
    :param after: the cropped view shown from the swap.
    """
    if before.size != after.size:
        return 0.0
    delta = np.abs(
        np.asarray(before.convert("L"), dtype=np.int16)
        - np.asarray(after.convert("L"), dtype=np.int16)
    ).astype(np.uint8)
    blurred = np.asarray(Image.fromarray(delta).filter(ImageFilter.BoxBlur(3)), dtype=np.float32)
    return float((blurred >= 18.0).mean())


def box_visible_fraction(window: Window, box: Window) -> float:
    """The share of a box's area that a crop keeps.

    :param window: crop window in source picture coordinates.
    :param box: bounding box of the changed pixels.
    """
    width = max(0, min(window[2], box[2]) - max(window[0], box[0]))
    height = max(0, min(window[3], box[3]) - max(window[1], box[1]))
    area = (box[2] - box[0]) * (box[3] - box[1])
    return width * height / area if area else 0.0


def _ease(fraction: float) -> float:
    return fraction * fraction * (3.0 - 2.0 * fraction)


def anchored_camera_path(
    size: tuple[int, int],
    n_frames: int,
    mode: str,
    region_box: Window,
    tight: float,
    wide: float,
    rng: random.Random,
    hold_from: int,
) -> list[Window] | None:
    """Build a camera move that fully contains a box from a given frame onward.

    :param size: source picture size.
    :param n_frames: number of windows to construct.
    :param mode: camera motion mode.
    :param region_box: bounding box that must be visible.
    :param tight: smallest crop side relative to the shorter source edge.
    :param wide: largest crop side relative to the shorter source edge.
    :param rng: generator used to sample path geometry.
    :param hold_from: first window required to contain the box.
    """
    width, height = size
    short = min(width, height)
    box_width = region_box[2] - region_box[0]
    box_height = region_box[3] - region_box[1]
    minimum = max(box_width, box_height)
    if minimum > short or n_frames < 1:
        return None

    hold_from = min(max(hold_from, 0), n_frames - 1)
    last = max(1, n_frames - 1)

    def anchored_window(side: int, x_fraction: float = 0.5, y_fraction: float = 0.5) -> Window:
        side = min(max(side, minimum), short)
        left_min = max(0, region_box[2] - side)
        left_max = min(region_box[0], width - side)
        top_min = max(0, region_box[3] - side)
        top_max = min(region_box[1], height - side)
        left = round(left_min + (left_max - left_min) * x_fraction)
        top = round(top_min + (top_max - top_min) * y_fraction)
        return (left, top, left + side, top + side)

    tight_side = max(minimum, int(short * tight))
    wide_side = max(tight_side, int(short * wide))
    wide_side = min(wide_side, short)
    x_fraction, y_fraction = rng.random(), rng.random()

    if mode in {"zoom_in", "zoom_out"}:
        start_side, end_side = (
            (wide_side, tight_side) if mode == "zoom_in" else (tight_side, wide_side)
        )
        if start_side == end_side:
            return None
        return [
            anchored_window(
                int(round(start_side + (end_side - start_side) * _ease(i / last))),
                x_fraction,
                y_fraction,
            )
            for i in range(n_frames)
        ]

    side = max(tight_side, int(short * min(wide, MOVING_MARGIN))) if mode == "drift" else tight_side
    side = min(side, short)
    left_min = max(0, region_box[2] - side)
    left_max = min(region_box[0], width - side)
    top_min = max(0, region_box[3] - side)
    top_max = min(region_box[1], height - side)

    if mode == "drift":
        if left_min == left_max and top_min == top_max:
            return None
        phase = rng.uniform(0, 6.28)
        windows = [
            anchored_window(
                side,
                (np.sin(phase + 2.4 * i / last) + 1) / 2,
                (np.sin(phase * 1.7 + 3.1 * i / last) + 1) / 2,
            )
            for i in range(n_frames)
        ]
        return windows if len(set(windows)) > 1 else None

    settle = anchored_window(side, x_fraction, y_fraction)
    horizontal = width - side >= height - side
    if hold_from == 0:
        start_window = anchored_window(side, 1.0 - x_fraction, 1.0 - y_fraction)
        start = start_window[:2]
    elif horizontal:
        start = (0 if settle[0] > (width - side) / 2 else width - side, settle[1])
    else:
        start = (settle[0], 0 if settle[1] > (height - side) / 2 else height - side)
    travel_last = max(1, hold_from)
    windows = []
    for index in range(n_frames):
        fraction = _ease(min(index, travel_last) / travel_last)
        left = round(start[0] + (settle[0] - start[0]) * fraction)
        top = round(start[1] + (settle[1] - start[1]) * fraction)
        windows.append((left, top, left + side, top + side))
    return windows if len(set(windows)) > 1 else None


@dataclass
class Photometry:
    """Linear brightness, saturation and hue ramps applied across a clip.

    :param brightness: brightness factor at the start and at the end of the clip.
    :param saturation: saturation factor at the start and at the end.
    :param hue_degrees: hue shift in degrees at the start and at the end.
    """

    brightness: tuple[float, float]
    saturation: tuple[float, float]
    hue_degrees: tuple[float, float]


def gentle_drift(rng: random.Random) -> Photometry:
    """A subtle photometric drift for a clip whose camera already moves."""
    return Photometry(
        (1.0, rng.uniform(0.85, 1.15)),
        (1.0, rng.uniform(0.80, 1.25)),
        (0.0, rng.uniform(-14.0, 14.0)),
    )


def _shift_hue(image: Image.Image, degrees: float) -> Image.Image:
    if abs(degrees) < 0.5:
        return image
    hsv = np.array(image.convert("HSV"), dtype=np.int16)
    hsv[..., 0] = (hsv[..., 0] + int(round(degrees / 360.0 * 255.0))) % 256
    return Image.fromarray(hsv.astype(np.uint8), mode="HSV").convert("RGB")


def _lerp(span: tuple[float, float], fraction: float) -> float:
    return span[0] + (span[1] - span[0]) * fraction


def apply_photometry(image: Image.Image, ramp: Photometry, fraction: float) -> Image.Image:
    """Render a picture at one position along a photometric ramp.

    :param image: source crop to transform.
    :param ramp: photometric ramp applied to the crop.
    :param fraction: position from zero to one along the clip.
    """
    out = ImageEnhance.Brightness(image).enhance(_lerp(ramp.brightness, fraction))
    out = ImageEnhance.Color(out).enhance(_lerp(ramp.saturation, fraction))
    return _shift_hue(out, _lerp(ramp.hue_degrees, fraction))


@dataclass
class Clip:
    """The shape one clip was drawn to have, in frames from its own start.

    :param frames: length of the clip.
    :param pre_roll: frames before the instruction.
    :param swap: frame at which the swap starts.
    :param variant: ``"positive"``, ``"describe"``, ``"never"`` or ``"wrong_diff"``.
    :param hidden_pre_roll: whether the pre-roll keeps the change out of view.
    :param fade: blended frames the swap is spread over, 0 for a cut.
    """

    frames: int
    pre_roll: int
    swap: int
    variant: str
    hidden_pre_roll: bool
    fade: int


@register_family
class ImageDiff:
    ORDER = 75

    def is_active(self, config: MirapixConfig) -> bool:
        return config.image_diff_fraction > 0

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        # A pair is the clip's source and nothing else, so the ones that are not turned into a clip
        # are settled by `settle_unclaimed_pairs` once every family has run.
        targets = [
            frame
            for frame in ctx.stream.frames
            if frame.kind == "image_diff"
            and frame.owner is None
            and frame.edited_image is not None
            and frame in ctx.schedule.labels
            and any(q.mode == "proactive" for q in ctx.schedule.by_frame.get(frame, ()))
        ]
        for target in targets:
            if ctx.rng.random() < ctx.config.image_diff_fraction:
                self._build(ctx, plan, target)

    def _draw_clip(self, ctx: StreamContext) -> Clip | None:
        """Draw how long each segment of one clip is, or None when none of them fit.

        Drawn before anything is built and independently of the variant, so a never-fire clip is
        the same shape as a firing one. Each segment bounds the next: the pre-roll may not eat the
        wait, and the wait may not eat the tail, which is why the fade is drawn before the swap.
        """
        config = ctx.config
        frames = ctx.rng.randint(config.image_diff_min_frames, config.image_diff_max_frames)
        spare = frames - config.image_diff_min_gap_frames - config.image_diff_min_tail_frames - 1
        if spare < 0:
            return None
        pre_roll = ctx.rng.randint(0, min(config.image_diff_pre_roll_max_frames, spare))
        fade = 0
        if ctx.rng.random() < config.image_diff_fade_fraction:
            fade = ctx.rng.choice((2, 3))
        first_swap = pre_roll + config.image_diff_min_gap_frames
        last_swap = frames - config.image_diff_min_tail_frames - fade
        if last_swap <= first_swap:
            return None
        swap = ctx.rng.randrange(first_swap, last_swap)
        draw = ctx.rng.random()
        never = config.image_diff_never_fire_fraction
        wrong = never + config.image_diff_wrong_diff_fraction
        describe = wrong + config.image_diff_describe_fraction
        variant = (
            "never"
            if draw < never
            else "wrong_diff"
            if draw < wrong
            else "describe"
            if draw < describe
            else "positive"
        )
        # Only worth asking for when the camera has frames to travel in: the pre-roll has to end
        # with the change out of view and the baseline has to begin with it in view.
        travel = swap - config.image_diff_min_gap_frames - pre_roll
        hidden = (
            pre_roll > 0
            and travel >= HIDDEN_TRANSITION_FRAMES
            and ctx.rng.random() < config.image_diff_pre_roll_hidden_fraction
        )
        return Clip(frames, pre_roll, swap, variant, hidden, fade)

    def _camera(
        self, ctx: StreamContext, size: tuple[int, int], clip: Clip, change_box: Window
    ) -> list[Window] | None:
        """Find one camera move over the whole clip that shows what the clip has to show.

        The change box must be in view from ``min_gap`` frames before the swap onward: a change is
        only detectable against a baseline, and a camera that first reaches the box at the swap
        shows an "after" with no "before". On a hidden clip the pre-roll must also keep the box out
        of view, which stops the start of the clip from announcing that an instruction is coming.
        A path meeting only the first requirement is kept as a fallback, so asking for the second
        never costs the baseline. If no move can hold the box, the clip is abandoned.

        :param ctx: context supplying the configuration and generator.
        :param size: source picture size.
        :param clip: the drawn segment lengths.
        :param change_box: bounding box of the change.
        """
        config = ctx.config
        hold_from = clip.swap - config.image_diff_min_gap_frames
        fallback: list[Window] | None = None
        for _ in range(config.image_diff_camera_attempts):
            windows = anchored_camera_path(
                size,
                clip.frames,
                ctx.rng.choice(MOVING_CAMERA_MODES),
                change_box,
                config.image_diff_tight_crop,
                config.image_diff_wide_crop,
                ctx.rng,
                hold_from,
            )
            if windows is None:
                continue
            if fallback is None:
                fallback = windows
            if not clip.hidden_pre_roll or all(
                box_visible_fraction(window, change_box) <= HIDDEN_FRACTION
                for window in windows[: clip.pre_roll]
            ):
                return windows
        return fallback

    def _build(self, ctx: StreamContext, plan: StreamPlan, target: Frame) -> None:
        """Spread one image pair over a camera run and hang the instruction on it.

        Gives up, leaving the pair to be settled, when the clip cannot be built: the draws do not
        fit, the pair has no decoy or no phrasing, no camera path holds the change, or too little
        of the view changes.

        :param ctx: context supplying the stream, schedule, config and generator.
        :param plan: plan receiving the instruction, its delivery frame and the answers.
        :param target: the pair frame the clip is built from and starts at.
        """
        annotation = target.annotations[0]
        clip = self._draw_clip(ctx)
        if clip is None:
            return
        decoy = annotation["decoy_difference"]
        if clip.variant == "wrong_diff" and not decoy:
            return
        left, right = target.image, target.edited_image
        right = right if right.size == left.size else right.resize(left.size)
        difference = target.pairs[0][0]
        described = decoy if clip.variant == "wrong_diff" else difference
        phrases = change_phrases(described, annotation["reversed_direction"], ctx.rng)
        if phrases is None:
            return
        windows = self._camera(ctx, left.size, clip, annotation["change_box"])
        if windows is None:
            return
        ramp = gentle_drift(ctx.rng)

        variant = clip.variant
        # The never arm shows one picture throughout, so there is nothing to compare.
        if variant != "never":
            swap_window = windows[min(clip.swap, len(windows) - 1)]
            side = min(left.size)
            if (
                changed_share(
                    left.crop(swap_window).resize((side, side), Image.Resampling.LANCZOS),
                    right.crop(swap_window).resize((side, side), Image.Resampling.LANCZOS),
                )
                < ctx.config.image_diff_min_changed_share
            ):
                return

        name = type(self).__name__
        target.owner = name
        run = [
            target,
            *ctx.stream.insert_after(target, clip.frames - 1, kind="image_diff", owner=name),
        ]
        # The crop window is square, so the rendered frame is too. Resizing it back to a non-square
        # picture would stretch every frame of the run.
        side = min(left.size)
        # The pair carries one id for two pictures, and the whole point of the clip is that the
        # picture changes partway through: before and after are two scenes, and the blend that
        # joins them shows both.
        # The clip is one stretch of time, so no other family may splice into it.
        span = object()
        before = f"{target.img_id}#before"
        after = f"{target.img_id}#after"
        for index, (frame, window) in enumerate(zip(run, windows, strict=True)):

            def crop(image: Image.Image) -> Image.Image:
                return image.crop(window).resize((side, side), Image.Resampling.LANCZOS)

            if variant == "never" or index < clip.swap:
                view, source = crop(left), before
            elif index < clip.swap + clip.fade:
                # A blended frame holds a known mixture of both pictures, so neither speaking nor
                # staying silent can be demanded of it.
                plan.unsupervised_silence.add(frame)
                view = blend(crop(left), crop(right), (index - clip.swap + 1) / (clip.fade + 1))
                source = f"composite({after}+{before})"
            else:
                view, source = crop(right), after
            frame.show(apply_photometry(view, ramp, index / max(1, clip.frames - 1)), source)
            frame.span = span

        label = ctx.schedule.labels[target]
        plan.instructions[target] = (
            ctx.rng.choice(IMAGE_DIFF_DESCRIBE_TEMPLATES)
            if variant == "describe"
            else ctx.rng.choice(IMAGE_DIFF_INSTRUCTION_TEMPLATES).format(
                difference=phrases.condition.rstrip("."), label=label
            )
        )
        # Not at the first frame of the run: the pre-roll is time the clip spends before anything
        # is asked of the model, which stops "this clip just began" from predicting "an instruction
        # is coming".
        plan.deliver_at[target] = run[clip.pre_roll]
        fire = run[clip.swap + clip.fade]
        if variant == "positive":
            fire_at(plan, target, label, [fire])
        elif variant == "describe":
            fire_at(plan, target, phrases.outcome, [fire])
        else:
            plan.suppressed.add(target)
