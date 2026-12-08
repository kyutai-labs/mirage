"""The crop window a camera move looks through, and how it travels.

A move is a list of square crop windows, one per frame, that translate across the picture or widen
until the announced object is in view. This module owns the geometry of the window alone. The
camera pan family owns every decision about what a move should reveal.

Two things here are easy to lose in a refactor. The step limit is checked on every adjacent pair
of windows and not on the endpoints, because ``sample_progress`` can spend most of a move on one
frame and ``sample_bow`` adds travel perpendicular to the straight line. And the draws happen in a
fixed order: the bow once for the whole move, the progress again on every attempt.
"""

import random
from enum import Enum, auto
from math import ceil, cos, hypot, pi, sin

Window = tuple[int, int, int, int]

# A zoom-out has to widen the field of view by enough to be visible as one; below this it is a pan in
# all but name. Measured sweeps cluster either well above it or at x1.0-x1.1, with little between.
MIN_ZOOM_OUT_AREA_RATIO = 1.5
# Frames the camera holds still on the target after arriving, so "when it is revealed" cannot be
# learned as "on the last frame of the move".
TAIL_HOLD_FRAMES = 2
# Start and stop positions drawn from inside the image, on top of the corners and edge midpoints.
INTERIOR_POSITIONS = 10
# How often the camera travels in a straight line, and how far off it the rest bend at the midpoint,
# as a fraction of the path's length.
STRAIGHT_FRACTION = 0.25
MIN_BOW = 0.08
MAX_BOW = 0.30
# How often a frame crawls instead of travelling at the rate `sample_progress` drew for it, and how
# far it travels when it does, relative to the 0.25..1.25 a normal frame draws. Two separate 0.15s:
# the first is a probability, the second a step.
CRAWL_CHANCE = 0.15
CRAWL_STEP = 0.15


class CameraMechanism(Enum):
    TRANSLATE = auto()
    ZOOM_OUT = auto()


def sample_progress(rng: random.Random, frames: int) -> list[float]:
    """How far along the move the camera is at each frame, from 0 to 1.

    Uneven on purpose, and sometimes barely moving for a frame. A camera travelling at a constant
    rate would make "answer N frames after the move starts" a winning policy, a clock instead of
    a reading of the pictures. The steps are drawn rather than eased so no single speed profile is
    learnable either.

    The slow frame is a crawl and not a stop: a step of exactly zero leaves two consecutive frames
    pixel-identical and the video stutters. A crawl against the 0.25..1.25 of a normal frame is
    still an eightfold swing in speed.

    :param rng: this sample's generator.
    :param frames: number of frames the move spans.
    """
    if frames < 2:
        return [0.0] * frames
    # A floor under every step, and a slower one now and then: a move has to be able to dawdle
    # without any frame of it standing still.
    steps = [
        CRAWL_STEP if rng.random() < CRAWL_CHANCE else 0.25 + rng.random()
        for _ in range(frames - 1)
    ]
    total = sum(steps)
    progress = [0.0]
    for step in steps:
        progress.append(progress[-1] + step / total)
    return progress


def sample_bow(rng: random.Random) -> float:
    """How far the path bends away from the straight line, as a fraction of its length.

    A camera swung by hand does not travel on a ruled line, and a family whose every move is straight
    teaches the line rather than the reveal. Kept gentle and single-signed, one smooth arc and not a
    wander, so the move still reads as one deliberate sweep.

    :param rng: this sample's generator.
    """
    if rng.random() < STRAIGHT_FRACTION:
        return 0.0
    return rng.uniform(MIN_BOW, MAX_BOW) * rng.choice((-1, 1))


def interpolate_windows(
    image_size: tuple[int, int],
    start: Window,
    end: Window,
    frames: int,
    progress: list[float],
    bow: float,
) -> list[Window]:
    """The move's windows, bending off the straight line by ``bow`` at its midpoint.

    The offset is weighted by ``4t(1-t)``, which is zero at both ends: the first and last windows are
    exactly the ones the caller chose, so everything decided from them (the object hidden at the
    start, where the camera comes to rest) still holds.
    """
    delta_x, delta_y = end[0] - start[0], end[1] - start[1]
    length = hypot(delta_x, delta_y)
    perpendicular = (-delta_y / length, delta_x / length) if length else (0.0, 0.0)
    start_width, end_width = start[2] - start[0], end[2] - end[0]
    start_height, end_height = start[3] - start[1], end[3] - end[1]
    windows = []
    for frame in range(frames):
        travelled = progress[frame]
        window_width = round(start_width + (end_width - start_width) * travelled)
        window_height = round(start_height + (end_height - start_height) * travelled)
        arc = bow * length * 4 * travelled * (1 - travelled)
        left = round(start[0] + delta_x * travelled + perpendicular[0] * arc)
        top = round(start[1] + delta_y * travelled + perpendicular[1] * arc)
        left = max(0, min(image_size[0] - window_width, left))
        top = max(0, min(image_size[1] - window_height, top))
        windows.append((left, top, left + window_width, top + window_height))
    return windows


def corner_displacement(start: Window, end: Window) -> float:
    """Maximum displacement of corresponding corners, combining translation and window growth."""
    return max(
        hypot(end[0] - start[0], end[1] - start[1]),
        hypot(end[2] - start[2], end[3] - start[3]),
    )


def smooth_variable_windows(
    image_size: tuple[int, int],
    start: Window,
    end: Window,
    frames: int,
    rng: random.Random,
    *,
    max_step_frac: float,
    max_frames: int,
    reveal_tail: bool = False,
    tail_hold: int = TAIL_HOLD_FRAMES,
) -> list[Window] | None:
    """The windows of a move from ``start`` to ``end``, lengthened until every step is small enough.

    :param image_size: source image size.
    :param start: first window.
    :param end: last window of the moving part.
    :param frames: frames the move should have, raised when the step limit needs more.
    :param rng: this sample's generator.
    :param max_step_frac: furthest a corner may move between two frames, as a fraction of the
        shorter side of the picture.
    :param max_frames: most frames the move may have, or None is returned.
    :param reveal_tail: whether the camera holds on the last window for ``tail_hold`` frames.
    :param tail_hold: frames of the hold.
    """
    max_step = max_step_frac * min(image_size)
    required = ceil(corner_displacement(start, end) / max_step) + 1
    frames = max(frames, required)
    # One arc for the whole move: redrawing it per attempt would make the path a property of how many
    # frames it took to satisfy the step limit rather than of the move.
    bow = sample_bow(rng)
    while frames <= max_frames:
        moving_frames = frames - tail_hold if reveal_tail else frames
        windows = interpolate_windows(
            image_size, start, end, moving_frames, sample_progress(rng, moving_frames), bow
        )
        if reveal_tail:
            # The camera comes to rest once it arrives, so the reveal is never the last frame of the
            # run and the model has to keep quiet while the object stays in view.
            windows.extend([windows[-1]] * tail_hold)
        if all(
            corner_displacement(window, next_window) <= max_step
            for window, next_window in zip(windows, windows[1:], strict=False)
        ):
            return windows
        frames += 1
    return None


def smooth_windows(
    image_size: tuple[int, int],
    start: tuple[int, int],
    end: tuple[int, int],
    size: int,
    frames: int,
    rng: random.Random,
    *,
    max_step_frac: float,
    max_frames: int,
    reveal_tail: bool = False,
    tail_hold: int = TAIL_HOLD_FRAMES,
) -> list[Window] | None:
    """:func:`smooth_variable_windows` for a window of one size, given by its corner."""
    return smooth_variable_windows(
        image_size,
        (start[0], start[1], start[0] + size, start[1] + size),
        (end[0], end[1], end[0] + size, end[1] + size),
        frames,
        rng,
        max_step_frac=max_step_frac,
        max_frames=max_frames,
        reveal_tail=reveal_tail,
        tail_hold=tail_hold,
    )


def constructed_mechanism(
    windows: list[Window],
) -> CameraMechanism | None:
    """Name the move from the geometry it actually has, so the wording cannot contradict it.

    A window that never changes size translates; one that widens by a visible margin zooms out. A
    sweep that only creeps outwards is neither: calling it a zoom-out teaches the word on a clip
    where nothing perceptibly widens.

    :param windows: the crop windows of the move, in frame order.
    """
    sizes = [(window[2] - window[0], window[3] - window[1]) for window in windows]
    if all(size == sizes[0] for size in sizes):
        return CameraMechanism.TRANSLATE
    areas = [width * height for width, height in sizes]
    grows = all(later >= area for area, later in zip(areas, areas[1:], strict=False))
    if grows and areas[-1] / areas[0] >= MIN_ZOOM_OUT_AREA_RATIO:
        return CameraMechanism.ZOOM_OUT
    return None


def window_at(position: tuple[int, int], size: int) -> Window:
    """The square window of side ``size`` whose top left corner is ``position``."""
    return (position[0], position[1], position[0] + size, position[1] + size)


def window_position(
    image_size: tuple[int, int], bbox: tuple[float, float, float, float], size: int
) -> tuple[int, int]:
    """The position of the window of side ``size`` centred on ``bbox``, kept inside the picture."""
    max_x, max_y = image_size[0] - size, image_size[1] - size
    return (
        max(0, min(max_x, round((bbox[0] + bbox[2] - size) / 2))),
        max(0, min(max_y, round((bbox[1] + bbox[3] - size) / 2))),
    )


def candidate_positions(
    image_size: tuple[int, int], position: tuple[int, int], size: int, rng: random.Random
) -> list[tuple[int, int]]:
    """Where a move may begin or come to rest.

    The corners and edge midpoints alone make every move a full sweep of the image, and a full sweep
    takes the same number of frames every time, which fixes the length of the run and, with it, the
    frame the answer falls on. Interior positions give a move a LENGTH: a start close to the object
    reveals it after two frames, one across the picture after seven.

    :param image_size: source image size.
    :param position: window position framing the object, kept as an edge-aligned candidate.
    :param size: crop size, which bounds how far a window can be placed.
    :param rng: this sample's generator, drawing the interior positions.
    """
    max_x, max_y = image_size[0] - size, image_size[1] - size
    positions = [
        (0, 0),
        (position[0], 0),
        (max_x, 0),
        (0, position[1]),
        (max_x, position[1]),
        (0, max_y),
        (position[0], max_y),
        (max_x, max_y),
        *((rng.randrange(max_x + 1), rng.randrange(max_y + 1)) for _ in range(INTERIOR_POSITIONS)),
    ]
    return list(dict.fromkeys(positions))


def panning_windows(
    rng: random.Random,
    image_size: tuple[int, int],
    frames: int,
    *,
    frame_aspect: float,
    max_step_frac: float,
    min_window_frac: float,
    max_window_frac: float,
    min_window_pixels: int,
    attempts: int = 8,
) -> list[Window] | None:
    """A camera move of exactly ``frames`` frames, for a background to slide under something else.

    The frame count belongs to the question asked about what is on top of the background, so the
    endpoints are drawn to fit the frames available and the realised steps are checked afterwards.
    The window keeps the aspect of the frame it will be resized into.

    :param rng: generator of the stream.
    :param image_size: size of the source image.
    :param frames: how many frames the move must span, exactly.
    :param frame_aspect: width over height of the frames being rendered.
    :param max_step_frac: largest movement of a window corner per frame, as a fraction of the
        shorter source edge.
    :param min_window_frac: smallest crop, as a fraction of the shorter source edge.
    :param max_window_frac: largest crop, as a fraction of the shorter source edge.
    :param min_window_pixels: smallest crop in source pixels, below which the move is upsampled mush.
    :param attempts: draws before giving up.
    """
    width, height = image_size
    shorter = min(width, height)
    smallest = max(min_window_pixels, int(shorter * min_window_frac))
    largest = int(shorter * max_window_frac)
    if smallest >= largest or frames < 2:
        return None
    max_step = max_step_frac * shorter
    for _ in range(attempts):
        window_height = rng.randint(smallest, largest)
        window_width = round(window_height * frame_aspect)
        if window_width > width or window_height > height:
            continue
        room_x = width - window_width
        room_y = height - window_height
        if room_x <= 0 or room_y <= 0:
            continue
        # The speed profile is drawn first and the distance derived from it, since a move that
        # pauses and hurries cannot be held to a limit only an even move meets.
        progress = sample_progress(rng, frames)
        bow = sample_bow(rng)
        peak = max(
            (later - earlier for earlier, later in zip(progress, progress[1:], strict=False)),
            default=1.0,
        )
        # Room for the arc, which adds to the per-frame displacement the cap is measured on.
        reach = rng.uniform(0.6, 1.0) * (max_step / peak) * (1.0 - MAX_BOW) if peak else 0.0
        angle = rng.uniform(0.0, 2 * pi)
        travel_x, travel_y = reach * cos(angle), reach * sin(angle)
        # Kept inside the image by shrinking the travel, so the direction stays what was drawn.
        limit = min(
            1.0,
            room_x / abs(travel_x) if travel_x else 1.0,
            room_y / abs(travel_y) if travel_y else 1.0,
        )
        travel_x, travel_y = travel_x * limit, travel_y * limit
        start = (
            rng.randint(max(0, round(-travel_x)), min(room_x, round(room_x - travel_x))),
            rng.randint(max(0, round(-travel_y)), min(room_y, round(room_y - travel_y))),
        )
        end = (round(start[0] + travel_x), round(start[1] + travel_y))
        windows = interpolate_windows(
            image_size,
            (start[0], start[1], start[0] + window_width, start[1] + window_height),
            (end[0], end[1], end[0] + window_width, end[1] + window_height),
            frames,
            progress,
            bow,
        )
        # A move that holds one rectangle for a frame stutters like a still background.
        if any(window == following for window, following in zip(windows, windows[1:])):
            continue
        if all(
            corner_displacement(window, following) <= max_step
            for window, following in zip(windows, windows[1:], strict=False)
        ):
            return windows
    return None
