"""A camera pans or zooms over a still until a named object comes into view.

The family builds on a detection still, a picture with the boxes of its objects. It turns the still
into a run of cropped and resized views whose window travels across the picture or widens, or, for
a share of the runs, into a cross-fade between two views of it. The standing instruction of the
still says what the camera is to reveal, and the model answers on the first frame where the object
is revealed, never on the first frame of the move.

Two kinds of run teach the model to stay silent when the announced event does not happen. In a
never-fire run the object stays hidden; in a wrong-object run another object is revealed.

A detection class is a generic marker, since other frames of the stream may show a person as well.
The instruction therefore states the stretch of the stream the move occupies, and means only that.
"""

import random
from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot

from ..bounds import bound_to_window
from ..camera_window import (
    MIN_ZOOM_OUT_AREA_RATIO,
    TAIL_HOLD_FRAMES,
    CameraMechanism,
    candidate_positions,
    constructed_mechanism,
    smooth_variable_windows,
    smooth_windows,
    window_at,
    window_position,
)
from ..config import MirapixConfig
from ..landmarks import Landmark
from ..noun_phrases import agree, with_article
from ..plan import (
    StreamContext,
    StreamPlan,
    fire_at,
    fire_target,
    register_family,
    target_available,
    time_grain,
)
from ..stream import Frame, Stream
from ..transitions import UNSUPERVISED_FROM, blend
from ..wording import expand_wordings

Box = tuple[float, float, float, float]
Window = tuple[int, int, int, int]


@dataclass(frozen=True)
class PanDirection:
    name: str
    dx: int
    dy: int


DIRECTIONS = (
    PanDirection("left-to-right", 1, 0),
    PanDirection("right-to-left", -1, 0),
    PanDirection("top-to-bottom", 0, 1),
    PanDirection("bottom-to-top", 0, -1),
    PanDirection("top-left to bottom-right", 1, 1),
    PanDirection("top-right to bottom-left", -1, 1),
    PanDirection("bottom-left to top-right", 1, -1),
    PanDirection("bottom-right to top-left", -1, -1),
)

# Wordings of "becomes visible", each with its plural. A template carries the placeholder of the
# wording, and `agreeing_template` fills in whichever form the announced category needs.
COMES_INTO_VIEW = {
    "comes_into_view": ("comes into view", "come into view"),
    "becomes_visible": ("becomes visible", "become visible"),
    "appears": ("appears", "appear"),
    "shows_up": ("shows up", "show up"),
}
COMES = tuple(f"{{{name}}}" for name in COMES_INTO_VIEW)

# `{heading}` carries its own leading space and is empty when the direction is not named, so every
# pan template takes it and no zoom template does.
CAMERA_PAN_INSTRUCTION_TEMPLATES = expand_wordings(
    (
        "Once the camera {sweeps}{heading} to reveal the {category}, output {label}.",
        "When the camera {sweeps}{heading} and the {category} {comes_into_view}, output {label}.",
        "As the camera {sweeps}{heading}, output {label} the moment the {category} {appears}.",
        "The camera is about to {sweep}{heading} — say {label} as soon as the {category} {be} in "
        "shot.",
        "Keep watching while the camera is {sweeping}{heading}, and output {label} once the "
        "{category} {be} visible.",
    ),
    sweeps=("pans", "sweeps", "tracks"),
    sweep=("pan", "sweep", "track"),
    sweeping=("panning", "sweeping", "tracking"),
)

CAMERA_ZOOM_OUT_INSTRUCTION_TEMPLATES = expand_wordings(
    (
        "Once the camera {widens} to reveal the {category}, output {label}.",
        "When the camera {widens} and the {category} {comes_into_view}, output {label}.",
        "As the view {widens}, output {label} the moment the {category} {appears}.",
        "The camera is about to {widen} — say {label} as soon as the {category} {be} in shot.",
        "Keep watching while the camera {widens}, and output {label} once the {category} {be} "
        "visible.",
    ),
    widens=("zooms out", "pulls back", "widens out"),
    widen=("zoom out", "pull back", "widen out"),
)

# Most instructions say only what has to become visible and not how the camera moves, which is
# the "tell me when X happens" of the streaming benchmarks.
CONDITION_ONLY_INSTRUCTION_TEMPLATES = expand_wordings(
    (
        "Output {label} once the {category} {comes}.",
        "Say {label} the moment {a_category} {comes}.",
        "Watch for the {category}; output {label} as soon as {it} {comes}.",
        "When {a_category} {comes}, output {label}.",
        "Keep watching, and output {label} once the {category} {comes}.",
        "If {a_category} {comes}, say {label}.",
    ),
    comes=COMES,
)

# The alert arm: the instruction states the event and never says what to emit, the way the
# proactive alerts of OmniMMI do. The emission is a sentence about the object. Many wordings, so
# that two rules announcing the same category in one stream do not emit the same string.
CAMERA_PAN_ALERT_TEMPLATES = expand_wordings(
    (
        "{tell} me when the {category} {comes}.",
        "{tell} me the moment the camera reveals the {category}.",
        "{point} the moment the {category} {comes}.",
        "Watch for the {category}. {tell} me when {it} {comes}.",
        "The moment the camera brings the {category} into shot, let me know.",
        "{find} the part where the {category} {comes}.",
    ),
    tell=("Tell", "Signal", "Notify", "Alert", "Cue"),
    point=("Identify", "Highlight", "Flag", "Spotlight"),
    find=("Find", "Show me"),
    comes=COMES,
)

CAMERA_PAN_ALERT_EMISSIONS = (
    "{a_category} came into view.",
    "{a_category} {have} come into view.",
    "The camera movement revealed {a_category}.",
    "{a_category} {be} now visible.",
    "I can see {a_category} now.",
    "{a_category} {have} come into shot.",
    "There {be} {a_category} in view now.",
    "{a_category} just appeared.",
)

# Workable sweeps collected before one is chosen, and start-stop pairs tried to find them. The
# search is bounded at both ends because it runs per stream in the data loader.
SWEEPS_CONSIDERED = 8
PAIRS_TRIED = 40
# Crop sizes tried when building a zoom-out. Sizes differing by a pixel are the same move to look at.
ZOOM_SIZES_TRIED = 6


def agreeing_template(
    rng: random.Random, templates: tuple[str, ...], category: str, **values: object
) -> str:
    """Draw one wording and fill in the article, verb and pronoun that ``category`` agrees with.

    :param rng: generator choosing the wording.
    :param templates: wordings to draw from.
    :param category: the announced object category.
    :param values: the remaining fields the wording needs, such as the label.
    """
    agreement = {
        "category": category,
        "a_category": with_article(category),
        "be": agree(category, "is", "are"),
        "have": agree(category, "has", "have"),
        "it": agree(category, "it", "they"),
    }
    for name, (singular, plural) in COMES_INTO_VIEW.items():
        agreement[name] = agree(category, singular, plural)
    return rng.choice(templates).format(**agreement, **values)


def _sample_variant(rng: random.Random, config: MirapixConfig, wrong_object_available: bool) -> str:
    """Choose whether the move reveals what it announced, another object, or nothing."""
    never_fire = config.camera_pan_never_fire_fraction
    wrong_object = config.camera_pan_wrong_object_fraction if wrong_object_available else 0.0
    weights = (
        ("never_fire", never_fire),
        ("wrong_object", (1 - never_fire) * wrong_object),
        ("positive", (1 - never_fire) * (1 - wrong_object)),
    )
    draw = rng.random() * sum(weight for _, weight in weights)
    for variant, weight in weights:
        draw -= weight
        if draw < 0:
            return variant
    return "positive"


def _intersection_over_bbox(window: Box, bbox: Box) -> float:
    """The share of the box that the window covers."""
    x1, y1, x2, y2 = bbox
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0:
        return 0.0
    intersection = max(0.0, min(window[2], x2) - max(window[0], x1)) * max(
        0.0, min(window[3], y2) - max(window[1], y1)
    )
    return intersection / (width * height)


def _intersection_over_window(window: Box, bbox: Box) -> float:
    """The share of the window that the box fills."""
    x1, y1, x2, y2 = bbox
    intersection = max(0.0, min(window[2], x2) - max(window[0], x1)) * max(
        0.0, min(window[3], y2) - max(window[1], y1)
    )
    return intersection / ((window[2] - window[0]) * (window[3] - window[1]))


def _is_prominent(window: Window, bbox: Box, config: MirapixConfig) -> bool:
    return (
        _intersection_over_bbox(window, bbox) >= config.camera_pan_reveal_fraction
        and _intersection_over_window(window, bbox) >= config.camera_pan_reveal_occupancy
    )


def _is_visible(window: Window, bbox: Box, config: MirapixConfig) -> bool:
    return _intersection_over_window(window, bbox) >= config.camera_pan_hidden_occupancy


def _window_size(image_size: tuple[int, int], bbox: Box, config: MirapixConfig) -> int | None:
    """Crop size for panning to ``bbox``, or None if this object cannot be panned to.

    The window is scaled to the object: a small object gets a tight crop it can fill, a big one a
    wide crop. An object that would need more than ``camera_pan_max_window_frac`` of the picture is
    skipped, since any window that shows it shows it from the first frame. The crop is resized to
    the frame, so it also has a floor in native pixels, below which the pan would be upsampled mush.
    """
    width, height = image_size
    shorter = min(width, height)
    extent = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
    area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
    if area < config.camera_pan_min_object_frac * width * height:
        return None
    largest = int(shorter * config.camera_pan_max_window_frac)
    smallest = max(
        config.camera_pan_min_window_pixels, int(shorter * config.camera_pan_min_window_frac)
    )
    size = round(config.camera_pan_window_object_scale * extent)
    if size > largest or smallest > largest or largest >= shorter:
        return None
    return max(smallest, min(largest, size))


def _reveal_index(windows: list[Window], bbox: Box, config: MirapixConfig) -> int | None:
    """First frame that reveals the object, or None if none does before the camera comes to rest."""
    return next(
        (
            index
            for index, window in enumerate(windows[:-TAIL_HOLD_FRAMES])
            if _is_prominent(window, bbox, config)
        ),
        None,
    )


def _zoom_window_sizes(
    image_size: tuple[int, int], bbox: Box, config: MirapixConfig
) -> tuple[int, list[int]] | None:
    """The size a zoom-out starts at and the sizes at which it reveals the object."""
    width, height = image_size
    area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
    if area < config.camera_pan_min_object_frac * width * height:
        return None
    shorter = min(image_size)
    start_size = max(
        config.camera_pan_min_window_pixels,
        int(shorter * config.camera_pan_min_window_frac),
    )
    largest = min(shorter, int(shorter * config.camera_pan_max_window_frac))
    if start_size >= largest:
        return None
    end_sizes = [
        size
        for size in range(start_size + 1, largest + 1)
        if size * size / (start_size * start_size) >= MIN_ZOOM_OUT_AREA_RATIO
        if _is_prominent(window_at(window_position(image_size, bbox, size), size), bbox, config)
    ]
    if not end_sizes:
        return None
    return start_size, end_sizes


def _dissolve_views(
    image_size: tuple[int, int],
    bbox: Box,
    category_bboxes: list[Box],
    size: int,
    config: MirapixConfig,
    rng: random.Random,
    never_fire: bool,
) -> tuple[list[Window], list[float]] | None:
    """A cut between two still views of the picture, as per-frame windows and incoming weights.

    View A shows no part of any instance of the category. View B shows the object prominently, or,
    for a never-fire move, is a second view hiding every instance. A is held, cross-fades into B,
    and B is held. Each frame's window is the view it is mostly of, and its weight is how much of B
    it shows.

    :param image_size: source image size.
    :param bbox: the target box in xyxy picture coordinates.
    :param category_bboxes: every box of the target's category.
    :param size: crop size for the target.
    :param config: the stream configuration.
    :param rng: generator of the stream.
    :param never_fire: whether B must hide the category as well.
    """
    end = window_position(image_size, bbox, size)
    hidden = sorted(
        {
            window_at(position, size)
            for position in candidate_positions(image_size, end, size, rng)
            if all(
                _intersection_over_bbox(window_at(position, size), other) == 0
                for other in category_bboxes
            )
        }
    )
    if never_fire:
        if len(hidden) < 2:
            return None
        first, last = rng.sample(hidden, 2)
    else:
        last = window_at(end, size)
        if not hidden or not _is_prominent(last, bbox, config):
            return None
        first = rng.choice(hidden)
    max_blended = min(
        config.scene_transition_max_frames,
        config.camera_pan_max_frames - 2 * TAIL_HOLD_FRAMES,
    )
    blended = rng.randint(config.scene_transition_min_frames, max_blended)
    weights = [
        *[0.0] * TAIL_HOLD_FRAMES,
        *(index / (blended + 1) for index in range(1, blended + 1)),
        *[1.0] * TAIL_HOLD_FRAMES,
    ]
    return [first if weight < 0.5 else last for weight in weights], weights


def _zoom_out_windows(
    image_size: tuple[int, int],
    bbox: Box,
    category_bboxes: list[Box],
    other_category_bboxes: list[Box],
    frames: int,
    config: MirapixConfig,
    rng: random.Random,
    never_fire: bool,
) -> list[list[Window]]:
    """Zoom-out moves that fit the picture, or none."""
    sizes = _zoom_window_sizes(image_size, bbox, config)
    if sizes is None:
        return []
    start_size, prominent_sizes = sizes
    largest = prominent_sizes[-1]
    end_sizes = list(range(start_size + 1, largest + 1)) if never_fire else list(prominent_sizes)
    # Crop sizes are integers, so the feasible ones number in the hundreds. Sizes one pixel apart
    # give the same move to the eye, so a handful drawn at random stands in for the range, and the
    # search stops as soon as it has enough sweeps to choose between.
    rng.shuffle(end_sizes)
    start_centered = window_position(image_size, bbox, start_size)
    starts = candidate_positions(image_size, start_centered, start_size, rng)
    rng.shuffle(starts)
    sweeps = []
    for end_size in end_sizes[:ZOOM_SIZES_TRIED]:
        if len(sweeps) >= SWEEPS_CONSIDERED:
            break
        end_centered = window_position(image_size, bbox, end_size)
        ends = (
            candidate_positions(image_size, end_centered, end_size, rng)
            if never_fire
            else [end_centered]
        )
        for start in starts:
            if len(sweeps) >= SWEEPS_CONSIDERED:
                break
            start_window = window_at(start, start_size)
            if any(
                _is_visible(start_window, category_bbox, config)
                for category_bbox in category_bboxes
            ):
                continue
            for end in ends:
                windows = smooth_variable_windows(
                    image_size,
                    start_window,
                    window_at(end, end_size),
                    frames,
                    rng,
                    max_step_frac=config.camera_pan_max_step_frac,
                    max_frames=config.camera_pan_max_frames,
                    reveal_tail=not never_fire,
                )
                if windows is None:
                    continue
                if constructed_mechanism(windows) is not CameraMechanism.ZOOM_OUT:
                    continue
                hidden_from = category_bboxes if never_fire else other_category_bboxes
                if any(
                    _is_visible(window, category_bbox, config)
                    for window in windows
                    for category_bbox in hidden_from
                ):
                    continue
                sweeps.append(windows)
    return sweeps


def _same_condition_is_clear(
    claimed: dict[str, list[tuple[Frame, Frame]]],
    stream: Stream,
    category: str,
    span: tuple[Frame, int],
) -> bool:
    """Whether a second rule on ``category`` can be stated here without shadowing the first.

    Two rules naming the same category in one stream demand two different codewords. Bounded to
    stretches far apart they are two well-posed obligations. Bounded to stretches that meet, a
    frame inside both would owe two strings. Meeting is judged with two grains of room on each
    side, because the stated times are rounded outwards onto the grain.

    :param claimed: stretches already claimed in this stream, by the category that claims them.
    :param stream: the stream as it stands.
    :param category: the category the new rule would name.
    :param span: the frame the new run starts at and how many frames it runs for.
    """
    snapshot = stream.positions()
    room = 2 * time_grain(stream.seconds_per_frame)
    start, length = span
    opens = snapshot.seconds(start)
    closes = opens + length * stream.seconds_per_frame
    return all(
        closes + room < snapshot.seconds(first) or snapshot.seconds(last) + room < opens
        for first, last in claimed.get(category, ())
    )


def _heading(start: tuple[int, int], end: tuple[int, int]) -> PanDirection:
    dx, dy = end[0] - start[0], end[1] - start[1]
    return max(
        DIRECTIONS,
        key=lambda direction: (
            (dx * direction.dx + dy * direction.dy) / hypot(direction.dx, direction.dy)
        ),
    )


def _pan_alert(ctx: StreamContext, plan: StreamPlan, frame: Frame, category: str) -> str | None:
    """An alert to emit for ``category``, or None to leave this rule naming a codeword.

    Drawn per rule from ``unnamed_target_fraction``, the same share the plain conditions use.
    Nothing is emitted when the drawn alert is already claimed by another rule of the stream.
    """
    if ctx.rng.random() >= ctx.config.unnamed_target_fraction:
        return None
    alert = agreeing_template(ctx.rng, CAMERA_PAN_ALERT_EMISSIONS, category)
    alert = alert[:1].upper() + alert[1:]
    if not target_available(alert, plan, ctx.schedule):
        return None
    plan.instruction_subjects.add(alert)
    plan.fire_targets[frame] = alert
    return alert


def _frames_showing(stream: Stream, category: str, exclude: Sequence[Frame]) -> list[Frame]:
    """Frames outside ``exclude`` whose annotations put ``category`` on screen.

    The annotations are incomplete, so this is a floor on the frames that satisfy the condition and
    not all of them. They are read with ``get`` because an OmniEdit row annotates its own edit and
    names no category.
    """
    covered = set(exclude)
    return [
        frame
        for frame in stream.frames
        if frame not in covered
        and frame.annotations
        and any(annotation.get("category") == category for annotation in frame.annotations)
    ]


@register_family
class CameraPan:
    ORDER = 95

    def is_active(self, config: MirapixConfig) -> bool:
        return config.camera_pan_fraction > 0

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        config = ctx.config
        snapshot = ctx.stream.positions()
        targets = [
            frame
            for frame in snapshot.ordered(ctx.schedule.labels)
            if frame.kind == "detection"
            and frame.owner is None
            and frame.annotations
            and any(q.mode == "proactive" for q in ctx.schedule.by_frame.get(frame, ()))
        ]
        # Which stretch each announced category has already claimed in this stream, so a second rule
        # on the same category cannot be stated over the first one's ground.
        claimed: dict[str, list[tuple[Frame, Frame]]] = {}
        for target in targets:
            if ctx.rng.random() >= config.camera_pan_fraction:
                continue
            frame_count = ctx.rng.randint(
                config.camera_pan_min_frames, config.camera_pan_max_frames
            )
            image = target.image
            annotations = target.annotations
            variant = _sample_variant(
                ctx.rng, config, len({annotation["category"] for annotation in annotations}) > 1
            )
            never_fire = variant == "never_fire"
            dissolve = ctx.rng.random() < config.camera_pan_dissolve_fraction
            # How much of the second view each frame of a dissolve shows; None for a camera move.
            weights: list[float] | None = None
            obj, reveal, windows, heading_direction, mechanism = None, None, [], None, None
            # The source marks the boxes that make good targets. All of them still count as
            # lookalikes that can block a sweep. Shuffled, since the first workable candidate is
            # used and the biggest object of a picture is the same few categories over and over.
            candidates = [annotation for annotation in annotations if annotation["candidate"]]
            ctx.rng.shuffle(candidates)
            for candidate in candidates:
                bbox = tuple(candidate["bbox"])
                category_bboxes = [
                    tuple(annotation["bbox"])
                    for annotation in annotations
                    if annotation["category"] == candidate["category"]
                ]
                other_category_bboxes = [
                    tuple(annotation["bbox"])
                    for annotation in annotations
                    if annotation is not candidate
                    and annotation["category"] == candidate["category"]
                ]
                translate_sweeps = []
                size = _window_size(image.size, bbox, config)
                if dissolve:
                    views = (
                        None
                        if size is None
                        else _dissolve_views(
                            image.size, bbox, category_bboxes, size, config, ctx.rng, never_fire
                        )
                    )
                    if views is None:
                        continue
                    obj, (windows, weights) = candidate, views
                    if not never_fire:
                        reveal = weights.index(1.0)
                    break
                if size is not None:
                    end = window_position(image.size, bbox, size)
                    positions = candidate_positions(image.size, end, size, ctx.rng)
                    excluded = category_bboxes if never_fire else other_category_bboxes
                    if never_fire:
                        survivors = [
                            (start, finish)
                            for start in positions
                            for finish in positions
                            if start < finish
                        ]
                    else:
                        # The camera does not have to stop on the object, only to pass over it:
                        # any finish will do provided the object is hidden at the start and gets
                        # revealed somewhere along the way.
                        survivors = [
                            (start, finish)
                            for start in positions
                            for finish in positions
                            if start != finish
                            and not _is_visible(window_at(start, size), bbox, config)
                        ]
                    ctx.rng.shuffle(survivors)
                    for start, finish in survivors[:PAIRS_TRIED]:
                        if len(translate_sweeps) >= SWEEPS_CONSIDERED:
                            break
                        pan = smooth_windows(
                            image.size,
                            start,
                            finish,
                            size,
                            frame_count,
                            ctx.rng,
                            max_step_frac=config.camera_pan_max_step_frac,
                            max_frames=config.camera_pan_max_frames,
                            reveal_tail=not never_fire,
                        )
                        if pan is None:
                            continue
                        if any(
                            _is_visible(window, excluded_bbox, config)
                            for window in pan
                            for excluded_bbox in excluded
                        ):
                            continue
                        if never_fire or _reveal_index(pan, bbox, config) is not None:
                            translate_sweeps.append((pan, _heading(start, finish)))

                sweeps = _zoom_out_windows(
                    image.size,
                    bbox,
                    category_bboxes,
                    other_category_bboxes,
                    frame_count,
                    config,
                    ctx.rng,
                    never_fire,
                )
                zoom_sweeps = [
                    pan
                    for pan in sweeps
                    if never_fire or _reveal_index(pan, bbox, config) is not None
                ]
                if not translate_sweeps and not zoom_sweeps:
                    continue
                if translate_sweeps and zoom_sweeps:
                    use_zoom = ctx.rng.random() < config.camera_pan_zoom_out_fraction
                else:
                    use_zoom = bool(zoom_sweeps)
                # Uniformly among the sweeps that work, since the longest one every time would make
                # the move the same length in almost every stream, and with it the answer's frame.
                if use_zoom:
                    pan = ctx.rng.choice(zoom_sweeps)
                    heading_direction = None
                else:
                    pan, heading_direction = ctx.rng.choice(translate_sweeps)
                mechanism = constructed_mechanism(pan)
                if mechanism is None:
                    continue
                obj, windows = candidate, pan
                if not never_fire:
                    reveal = _reveal_index(pan, bbox, config)
                break
            if obj is None:
                continue
            frame_count = len(windows)

            other_objects = [
                annotation
                for annotation in annotations
                if annotation["category"] != obj["category"]
                and max(
                    _intersection_over_bbox(tuple(annotation["bbox"]), tuple(obj["bbox"])),
                    _intersection_over_bbox(tuple(obj["bbox"]), tuple(annotation["bbox"])),
                )
                < config.camera_pan_reveal_fraction
                and not any(
                    _is_visible(window, tuple(other["bbox"]), config)
                    for window in windows
                    for other in annotations
                    if other["category"] == annotation["category"]
                )
            ]
            wrong_object = variant == "wrong_object"
            if wrong_object and not other_objects:
                continue
            announced = ctx.rng.choice(other_objects) if wrong_object else obj

            alert = _pan_alert(ctx, plan, target, announced["category"])
            label = alert or fire_target(ctx, plan, target, announced["category"])
            named_direction = ctx.rng.random() < config.camera_pan_name_direction_fraction
            heading = (
                f" {heading_direction.name}"
                if named_direction and heading_direction is not None
                else ""
            )
            # A dissolve moves no camera, so only the wordings that name no move describe it.
            names_move = ctx.rng.random() < config.camera_pan_name_move_fraction and weights is None
            templates = CONDITION_ONLY_INSTRUCTION_TEMPLATES
            if names_move:
                templates = (
                    CAMERA_ZOOM_OUT_INSTRUCTION_TEMPLATES
                    if mechanism is CameraMechanism.ZOOM_OUT
                    else CAMERA_PAN_INSTRUCTION_TEMPLATES
                )
            template_values = {"label": label}
            if names_move and mechanism is CameraMechanism.TRANSLATE:
                template_values["heading"] = heading
            if alert is not None:
                # The alert names no output, so it names no camera move either.
                templates = CAMERA_PAN_ALERT_TEMPLATES
                template_values = {}
            instruction = agreeing_template(
                ctx.rng, templates, announced["category"], **template_values
            )

            if not _same_condition_is_clear(
                claimed, ctx.stream, announced["category"], (target, frame_count)
            ):
                continue
            # The move continues past its own frame, so the extra frames are spliced in rather than
            # written over whatever the stream had scheduled next.
            target.owner = type(self).__name__
            run = [
                target,
                *ctx.stream.insert_after(
                    target, frame_count - 1, kind="detection", owner=type(self).__name__
                ),
            ]
            # The move is one stretch of time, so no other family may splice into it.
            span = object()
            for frame, run_frame in enumerate(run):
                if weights is None:
                    rendered = image.crop(windows[frame]).resize(image.size)
                else:
                    rendered = blend(
                        image.crop(windows[0]).resize(image.size),
                        image.crop(windows[-1]).resize(image.size),
                        weights[frame],
                    )
                run_frame.show(rendered, target.img_id)
                run_frame.span = span
            plan.instructions[target] = bound_to_window(
                ctx,
                plan,
                instruction,
                run,
                _frames_showing(ctx.stream, announced["category"], run),
            )
            claimed.setdefault(announced["category"], []).append((run[0], run[-1]))

            # The reveal is never the move's first frame, since every start the search accepted
            # hides the object, so the answer always lands away from the instruction.
            if never_fire or wrong_object:
                plan.suppressed.add(target)
            else:
                fire_at(plan, target, label, [run[reveal]])
                # Between the band floor and the reveal threshold the object is already partly in
                # shot, so "it has not come into view" cannot be demanded of those frames. A
                # dissolve's band is its cross-fade frames that are mostly the revealing view.
                if weights is None:
                    plan.unsupervised_silence.update(
                        run[index]
                        for index in range(reveal)
                        if _intersection_over_bbox(windows[index], tuple(obj["bbox"]))
                        >= config.camera_pan_reveal_band_floor
                    )
                else:
                    plan.unsupervised_silence.update(
                        run[index] for index in range(reveal) if weights[index] >= UNSUPERVISED_FROM
                    )
                # The frame the move starts from is the last one before the picture changes: a pan
                # leaves its first frame at once, a dissolve holds the first view for a moment.
                if weights is not None:
                    movement = "view changing"
                elif mechanism is CameraMechanism.ZOOM_OUT:
                    movement = "camera zooming out"
                else:
                    movement = "camera panning"
                plan.landmarks.append(
                    Landmark(
                        run[0] if weights is None else run[TAIL_HOLD_FRAMES - 1],
                        run[reveal],
                        f"the {movement} to reveal the {announced['category'].lower()}",
                        "camera_pan",
                    )
                )
