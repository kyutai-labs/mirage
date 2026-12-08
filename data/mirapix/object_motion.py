"""Sample and render the path of a cut-out object across a run of frames.

This is the geometry and pixel layer of the moving object clips. It samples a track, measures which
frames the object is really visible in, and composites the run. It states no instruction and
schedules no answer: the family asks whatever question the geometry supports, how many times the
object crossed or when it reached a region.
"""

import random
from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from .camera_window import Window, panning_windows

# The height of an object as a share of the frame, before the keyframed scale.
OBJECT_HEIGHT = 0.22
MAX_ROTATION = 15.0
MAX_SHEAR = 0.15
CROSSING_SCALE = (0.85, 1.2)
ARRIVAL_SCALE = (0.9, 1.1)

# A pan that carries the background under the objects, see :func:`moving_background`.
BACKGROUND_MAX_STEP_FRAC = 0.07
BACKGROUND_MIN_WINDOW_FRAC = 0.35
BACKGROUND_MAX_WINDOW_FRAC = 0.6
BACKGROUND_MIN_WINDOW_PIXELS = 200

# How an object may vary along its path: tone only. Colour is an identity cue, a bird that changes
# colour is a different bird.
OBJECT_TRANSFORMS = ("brightness", "contrast", "blur")

# Effects on the whole frame, applied after compositing so the object is not the only thing in the
# clip that changes, which would make it findable as "the region that moves". Each ramps from the
# identity, so a saturation of 0 is a smooth fade to grey and not a switch. Two run at most.
FRAME_EFFECTS: dict[str, tuple[float, float]] = {
    "saturation": (0.0, 2.0),
    "brightness": (0.55, 1.5),
    "contrast": (0.6, 1.55),
}
MAX_FRAME_EFFECTS = 2

# An object counts as in frame when this much of its own opaque area is inside the frame.
MIN_VISIBLE_FRACTION = 0.35

# The object must be this far outside the frame edge, in multiples of its own longest side, for an
# off-frame waypoint to hide it completely.
OFF_FRAME_MARGIN = 0.8


@dataclass(frozen=True)
class Placement:
    """Where the object sits in one frame, how it is skewed, and how much of it can be seen.

    :param centre: centre of the object.
    :param size: width and height it is drawn at, before rotation.
    :param rotation: degrees.
    :param shear: horizontal shear, as a fraction of the height.
    :param extent: the opaque pixels of the drawn object (after rotation and shear), in frame
        coordinates. Not the rectangle around ``centre`` of ``size``, which is not what a viewer sees.
    :param visible_fraction: share of the opaque pixels that are inside the frame.
    """

    centre: tuple[float, float]
    size: tuple[int, int]
    rotation: float
    shear: float
    extent: tuple[float, float, float, float]
    visible_fraction: float

    @property
    def visible(self) -> bool:
        return self.visible_fraction >= MIN_VISIBLE_FRACTION


@dataclass(frozen=True)
class ObjectTrack:
    """The rendered path of one object, and the ground truth it settles."""

    placements: tuple[Placement, ...]

    @property
    def episodes(self) -> tuple[tuple[int, int], ...]:
        """Inclusive frame ranges in which the object is continuously visible."""
        spans: list[tuple[int, int]] = []
        start: int | None = None
        for index, placement in enumerate(self.placements):
            if placement.visible and start is None:
                start = index
            elif not placement.visible and start is not None:
                spans.append((start, index - 1))
                start = None
        if start is not None:
            spans.append((start, len(self.placements) - 1))
        return tuple(spans)

    @property
    def crossings(self) -> int:
        """How many separate times the object was in frame."""
        return len(self.episodes)

    def arrival(self, box: tuple[int, int, int, int]) -> int | None:
        """First frame whose visible object sits wholly inside ``box``.

        Measured on the extent the frame draws, not on the placement rectangle, which reports an
        arrival a frame early whenever the pose has grown the object past it. The extent is
        half-open (one past the last painted pixel) while a region names the last pixel it covers,
        so the region is widened by one before comparing.
        """
        limit = (box[0], box[1], box[2] + 1, box[3] + 1)
        for index, placement in enumerate(self.placements):
            if not placement.visible:
                continue
            left, top, right, bottom = placement.extent
            inside_x = max(0.0, min(right, limit[2]) - max(left, limit[0]))
            inside_y = max(0.0, min(bottom, limit[3]) - max(top, limit[1]))
            if inside_x * inside_y >= (right - left) * (bottom - top) - 1.0:
                return index
        return None

    def inside_fraction(self, index: int, box: tuple[int, int, int, int]) -> float:
        """Share of the drawn extent of the object that lies inside ``box`` on one frame."""
        left, top, right, bottom = self.placements[index].extent
        area = (right - left) * (bottom - top)
        if area <= 0:
            return 0.0
        # Half-open extent against a region that names its last covered pixel, as in `arrival`.
        inside_x = max(0.0, min(right, box[2] + 1) - max(left, box[0]))
        inside_y = max(0.0, min(bottom, box[3] + 1) - max(top, box[1]))
        return inside_x * inside_y / area

    def ambiguous_frames(self, box: tuple[int, int, int, int], margin: float) -> tuple[int, ...]:
        """Frames where the object is neither clearly wholly inside ``box`` nor clearly outside it.

        :param box: region in frame coordinates, xyxy.
        :param margin: half-width of the band below a full overlap that counts as undecided.
        """
        return tuple(
            index
            for index, placement in enumerate(self.placements)
            if placement.visible and abs(self.inside_fraction(index, box) - 1.0) < margin
        )


def _object_at(
    image: Image.Image, size: tuple[int, int], rotation: float, shear: float = 0.0
) -> Image.Image:
    """The cut-out resized, sheared and rotated as one frame shows it.

    The affine part is small. It gives the object a little change of pose along its path, so no two
    frames hold identical pixels, and taken far it would look unphysical.
    """
    result = image.resize(size)
    if shear:
        width = size[0] + round(abs(shear) * size[1])
        result = result.transform(
            (width, size[1]),
            Image.Transform.AFFINE,
            (1.0, -shear, min(0.0, shear * size[1]), 0.0, 1.0, 0.0),
            resample=Image.Resampling.BICUBIC,
        )
    if rotation:
        result = result.rotate(rotation, resample=Image.Resampling.BICUBIC, expand=True)
    return result


def _paste_xy(centre: tuple[float, float], drawn: Image.Image) -> tuple[int, int]:
    return (round(centre[0] - drawn.width / 2), round(centre[1] - drawn.height / 2))


def _drawn_extent(drawn: Image.Image, xy: tuple[int, int]) -> tuple[float, float, float, float]:
    """The bounding box of the opaque pixels of a drawn object, in frame coordinates."""
    alpha = np.asarray(drawn.getchannel("A")) > 127
    rows, columns = np.where(alpha)
    if not len(rows):
        return (float(xy[0]), float(xy[1]), float(xy[0]), float(xy[1]))
    return (
        float(xy[0] + columns.min()),
        float(xy[1] + rows.min()),
        float(xy[0] + columns.max() + 1),
        float(xy[1] + rows.max() + 1),
    )


def _visible_fraction(
    drawn: Image.Image, xy: tuple[int, int], frame_size: tuple[int, int]
) -> float:
    alpha = np.asarray(drawn.getchannel("A")) > 127
    total = int(alpha.sum())
    if total == 0:
        return 0.0
    x, y = xy
    left, top = max(0, -x), max(0, -y)
    right = min(drawn.width, frame_size[0] - x)
    bottom = min(drawn.height, frame_size[1] - y)
    if right <= left or bottom <= top:
        return 0.0
    return float(alpha[top:bottom, left:right].sum()) / total


def _interpolate(
    waypoints: list[tuple[float, float]], steps: list[int]
) -> list[tuple[float, float]]:
    """Walk a polyline, spending ``steps[i]`` moves on leg ``i`` and landing on the last waypoint."""
    track = [waypoints[0]]
    for leg, count in enumerate(steps):
        start, end = waypoints[leg], waypoints[leg + 1]
        for step in range(1, count + 1):
            fraction = step / count
            track.append(
                (
                    start[0] + (end[0] - start[0]) * fraction,
                    start[1] + (end[1] - start[1]) * fraction,
                )
            )
    return track


def _split_frames(rng: random.Random, frames: int, legs: int, minimum: int = 1) -> list[int]:
    """Split ``frames`` moves over ``legs`` legs unevenly, so the speed is not constant."""
    if frames < legs * minimum:
        raise ValueError(f"{frames} moves cannot cover {legs} legs of at least {minimum}")
    weights = [rng.random() + 0.2 for _ in range(legs)]
    spare = frames - legs * minimum
    total = sum(weights)
    counts = [minimum + int(spare * weight / total) for weight in weights]
    for index in range(frames - sum(counts)):
        counts[index % legs] += 1
    return counts


def _keyframed(
    rng: random.Random, frames: int, low: float, high: float, keys: int = 4
) -> list[float]:
    """Interpolate a value through keyframes whose positions are drawn, not fixed.

    A course that is the same in every clip, its turning point always halfway, is a cue in its own
    right. Drawing the positions leaves the envelope uncorrelated with the event.

    :param rng: generator of the stream.
    :param frames: length of the returned curve.
    :param low: lowest value a keyframe may take.
    :param high: highest value a keyframe may take.
    :param keys: requested number of keyframes, capped by what the length allows.
    """
    if frames < 2:
        return [rng.uniform(low, high)] * max(0, frames)
    keys = max(2, min(keys, 1 + (frames - 1) // 2))
    legs = _split_frames(rng, frames - 1, keys - 1, minimum=2)
    values = [rng.uniform(low, high) for _ in range(len(legs) + 1)]
    curve = [values[0]]
    for index, length in enumerate(legs):
        for step in range(1, length + 1):
            curve.append(values[index] + (values[index + 1] - values[index]) * step / length)
    return curve


def _edge_point(
    rng: random.Random, frame_size: tuple[int, int], margin: float
) -> tuple[float, float]:
    """A centre position fully outside one edge of the frame."""
    width, height = frame_size
    side = rng.choice(("left", "right", "top", "bottom"))
    if side in ("left", "right"):
        x = -margin if side == "left" else width + margin
        return (x, rng.uniform(0.0, float(height)))
    y = -margin if side == "top" else height + margin
    return (rng.uniform(0.0, float(width)), y)


def _inside_point(rng: random.Random, frame_size: tuple[int, int]) -> tuple[float, float]:
    """A centre position comfortably inside the frame."""
    width, height = frame_size
    return (rng.uniform(0.2 * width, 0.8 * width), rng.uniform(0.2 * height, 0.8 * height))


def mean_colour(cutout: Image.Image) -> tuple[float, float, float]:
    """Average colour of the opaque pixels of a cut-out."""
    pixels = np.asarray(cutout.convert("RGBA"), dtype=float)
    opaque = pixels[..., 3] > 127
    if not opaque.any():
        return (0.0, 0.0, 0.0)
    channels = pixels[..., :3][opaque]
    return (
        float(channels[:, 0].mean()),
        float(channels[:, 1].mean()),
        float(channels[:, 2].mean()),
    )


def tells_apart(first: Image.Image, second: Image.Image, *, minimum: float = 90.0) -> bool:
    """Whether two cut-outs are far enough apart in colour to be told apart in one frame.

    Two objects with different names can still be the same brown elongated blob at frame scale, and
    then "how many times did the thermos cross" has no answer a viewer could give.

    :param first: one RGBA object.
    :param second: the other.
    :param minimum: least distance in RGB between their mean opaque colours.
    """
    left, right = mean_colour(first), mean_colour(second)
    return sum((one - other) ** 2 for one, other in zip(left, right)) ** 0.5 >= minimum


def object_size(
    cutout: Image.Image, frame_size: tuple[int, int], scale: float = 1.0
) -> tuple[int, int]:
    """The size a cut-out is drawn at, for sizing a region around it."""
    height = max(8, round(OBJECT_HEIGHT * frame_size[1] * scale))
    return (max(8, round(height * cutout.width / cutout.height)), height)


def sample_target_region(
    rng: random.Random,
    frame_size: tuple[int, int],
    drawn_size: tuple[int, int],
    *,
    scale_range: tuple[float, float] = (1.6, 2.4),
) -> tuple[int, int, int, int]:
    """A target region comfortably larger than the object, wholly inside the frame.

    The region has to exceed the object for "inside the region" to be a state a viewer can see
    and not a pixel alignment to measure.

    :param rng: generator of the stream.
    :param frame_size: width and height of the frames.
    :param drawn_size: width and height of the object at its largest drawn scale.
    :param scale_range: region size as a multiple of the extent of the object.
    """
    scale = rng.uniform(*scale_range)
    width = min(frame_size[0], round(drawn_size[0] * scale))
    height = min(frame_size[1], round(drawn_size[1] * scale))
    left = rng.randint(0, frame_size[0] - width)
    top = rng.randint(0, frame_size[1] - height)
    return (left, top, left + width, top + height)


def _start_clear_of(
    rng: random.Random,
    frame_size: tuple[int, int],
    box: tuple[int, int, int, int],
    drawn_size: tuple[int, int],
) -> tuple[float, float]:
    """A start position as far from ``box`` as the frame allows, the best of twelve draws.

    A start inside the region would make the arrival frame 0, which is no event at all.
    """
    middle = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    candidates = [
        (
            rng.uniform(drawn_size[0] / 2, frame_size[0] - drawn_size[0] / 2),
            rng.uniform(drawn_size[1] / 2, frame_size[1] - drawn_size[1] / 2),
        )
        for _ in range(12)
    ]
    return max(candidates, key=lambda point: hypot(point[0] - middle[0], point[1] - middle[1]))


def _build(
    rng: random.Random,
    cutout: Image.Image,
    frame_size: tuple[int, int],
    track: list[tuple[float, float]],
    scale_range: tuple[float, float],
) -> ObjectTrack:
    """Turn a track of centres into placements, measuring what each frame really shows."""
    frames = len(track)
    scales = _keyframed(rng, frames, *scale_range)
    rotations = _keyframed(rng, frames, -MAX_ROTATION, MAX_ROTATION)
    shears = _keyframed(rng, frames, -MAX_SHEAR, MAX_SHEAR)
    aspect = cutout.width / cutout.height
    base_height = OBJECT_HEIGHT * frame_size[1]
    placements = []
    for index, centre in enumerate(track):
        height = max(8, round(base_height * scales[index]))
        size = (max(8, round(height * aspect)), height)
        drawn = _object_at(cutout, size, rotations[index], shears[index])
        xy = _paste_xy(centre, drawn)
        placements.append(
            Placement(
                centre,
                size,
                rotations[index],
                shears[index],
                _drawn_extent(drawn, xy),
                _visible_fraction(drawn, xy, frame_size),
            )
        )
    return ObjectTrack(tuple(placements))


def max_crossings_for(frames: int) -> int:
    """Most passes a run of ``frames`` frames can hold.

    A pass costs two legs, in from an edge and back out, and a leg needs two frames to read as
    movement and not as a jump.
    """
    return max(0, (frames - 1) // 4)


def sample_crossing_trajectory(
    rng: random.Random,
    cutout: Image.Image,
    frame_size: tuple[int, int],
    frames: int,
    *,
    crossings: int,
    windows: Sequence[Window] | None = None,
) -> ObjectTrack:
    """A path that enters and leaves the frame ``crossings`` times.

    The path alternates off-frame and in-frame anchors, so every crossing is a real exit and
    re-entry and not a fade. The realised count is measured from the geometry afterwards, since a
    leg that clips a corner may not reach ``MIN_VISIBLE_FRACTION``, and the caller has to check
    :attr:`ObjectTrack.crossings` and not trust the request.

    :param rng: generator of the stream.
    :param cutout: RGBA object to animate.
    :param frame_size: width and height of the frames.
    :param frames: number of frames of the run.
    :param crossings: how many times the object should pass through the frame. With none, the
        object travels but only outside.
    :param windows: crop windows of a panning background, if there is one. The track is then motion
        in the scene mapped through them, so the camera carries the object too.
    """
    base_height = OBJECT_HEIGHT * frame_size[1]
    aspect = max(1.0, cutout.width / cutout.height)
    margin = OFF_FRAME_MARGIN * base_height * CROSSING_SCALE[1] * aspect
    waypoints = [_edge_point(rng, frame_size, margin)]
    for _ in range(crossings):
        waypoints.append(_inside_point(rng, frame_size))
        waypoints.append(_edge_point(rng, frame_size, margin))
    if not crossings:
        waypoints.append(_edge_point(rng, frame_size, margin))
    steps = _split_frames(rng, frames - 1, len(waypoints) - 1, minimum=2)
    track = _interpolate(waypoints, steps)
    if windows is not None:
        track = lock_to_scene(track, windows, frame_size)
    return _build(rng, cutout, frame_size, track, CROSSING_SCALE)


def sample_arrival_trajectory(
    rng: random.Random,
    cutout: Image.Image,
    frame_size: tuple[int, int],
    frames: int,
    *,
    box: tuple[int, int, int, int],
    reaches: bool,
) -> ObjectTrack:
    """A path that wanders in frame, reaches ``box`` and carries on past it.

    The object is present throughout, so the event is the arrival at a place and not the appearance
    of a paste. The path continues after the region, since otherwise "speak at the end" would be a
    perfect policy that never looks at the object.

    :param rng: generator of the stream.
    :param cutout: RGBA object to animate.
    :param frame_size: width and height of the frames.
    :param frames: number of frames of the run.
    :param box: the target region, xyxy.
    :param reaches: whether the middle aim point enters the region. A path that does not reuses the
        structure of one that does, so its speed, direction and length do not give it away.
    """
    drawn = object_size(cutout, frame_size, ARRIVAL_SCALE[1])
    # Every leg needs two frames to read as movement, so a short clip cannot hold all the wander
    # points. The tail is protected first.
    budget = (frames - 1) // 2
    if budget < 2:
        raise ValueError(f"an arrival needs at least 5 frames, got {frames}")
    after = min(2, budget - 1)
    before = min(2, budget - 1 - after)
    waypoints = [_start_clear_of(rng, frame_size, box, drawn)]
    waypoints.extend(_inside_point(rng, frame_size) for _ in range(before))
    if reaches:
        # A centre far enough inside the region that the whole object fits within it.
        inset_x = max(0.0, (box[2] - box[0] - drawn[0]) / 2)
        inset_y = max(0.0, (box[3] - box[1] - drawn[1]) / 2)
        middle = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        aim = (
            rng.uniform(middle[0] - inset_x, middle[0] + inset_x),
            rng.uniform(middle[1] - inset_y, middle[1] + inset_y),
        )
    else:
        margin = 4.0
        half_width, half_height = drawn[0] / 2, drawn[1] / 2
        side = rng.choice(("left", "right", "top", "bottom"))
        if side in ("left", "right"):
            x = box[0] - half_width - margin if side == "left" else box[2] + half_width + margin
            aim = (
                min(max(x, half_width), frame_size[0] - half_width),
                rng.uniform(max(half_height, box[1]), min(frame_size[1] - half_height, box[3])),
            )
        else:
            y = box[1] - half_height - margin if side == "top" else box[3] + half_height + margin
            aim = (
                rng.uniform(max(half_width, box[0]), min(frame_size[0] - half_width, box[2])),
                min(max(y, half_height), frame_size[1] - half_height),
            )
    waypoints.append(aim)
    waypoints.extend(_inside_point(rng, frame_size) for _ in range(after))
    steps = _split_frames(rng, frames - 1, len(waypoints) - 1, minimum=2)
    return _build(rng, cutout, frame_size, _interpolate(waypoints, steps), ARRIVAL_SCALE)


def moving_background(
    rng: random.Random, scene: Image.Image, frames: int, frame_size: tuple[int, int]
) -> tuple[list[Image.Image], list[Window]] | None:
    """A run of background frames looking through a crop that travels, and the windows it used.

    The background makes object motion something to separate from camera motion and not "the part
    of the picture that changes". The windows are passed back to :func:`sample_crossing_trajectory`
    so that the objects are carried along too.

    :param rng: generator of the stream.
    :param scene: the photograph the crop travels across.
    :param frames: number of frames of the run.
    :param frame_size: width and height of the rendered frames.
    :return: the frames and their windows, or None when no move fits.
    """
    windows = panning_windows(
        rng,
        scene.size,
        frames,
        frame_aspect=frame_size[0] / frame_size[1],
        max_step_frac=BACKGROUND_MAX_STEP_FRAC,
        min_window_frac=BACKGROUND_MIN_WINDOW_FRAC,
        max_window_frac=BACKGROUND_MAX_WINDOW_FRAC,
        min_window_pixels=BACKGROUND_MIN_WINDOW_PIXELS,
    )
    if windows is None:
        return None
    return [scene.crop(window).resize(frame_size) for window in windows], windows


def lock_to_scene(
    track: list[tuple[float, float]], windows: Sequence[Window], frame_size: tuple[int, int]
) -> list[tuple[float, float]]:
    """Re-express a track so the object travels with the scene and not with the viewport.

    The track is read as motion in the coordinates of the first view and mapped back through the
    window of each frame. What the object then does on screen is not what was asked for, a pan can
    carry it out of view, and that is left alone: the label is taken from the drawn geometry, and a
    clip whose count no longer matches is rejected.

    :param track: centre positions in the view of the first frame.
    :param windows: crop window of each frame, xyxy in source coordinates.
    :param frame_size: width and height of the rendered frames.
    """
    first = windows[0]
    scale_x = frame_size[0] / (first[2] - first[0])
    scale_y = frame_size[1] / (first[3] - first[1])
    located = []
    for index, (x, y) in enumerate(track):
        scene = (first[0] + x / scale_x, first[1] + y / scale_y)
        window = windows[min(index, len(windows) - 1)]
        located.append(
            (
                (scene[0] - window[0]) * frame_size[0] / (window[2] - window[0]),
                (scene[1] - window[1]) * frame_size[1] / (window[3] - window[1]),
            )
        )
    return located


def _tone_drift(rng: random.Random, cutout: Image.Image, count: int) -> list[Image.Image]:
    """One tone change for the clip, brighter or darker, higher contrast or blurred, ramped in.

    Consecutive frames then differ a little, so pixel matching cannot stand in for recognition, and
    an object looks different on each crossing.
    """
    key = rng.choice(OBJECT_TRANSFORMS)
    if key == "blur":
        amount = rng.uniform(1.5, 3.0)
    else:
        low, high = rng.choice(((0.55, 0.8), (1.25, 1.6)))
        amount = rng.uniform(low, high)
    alpha = cutout.getchannel("A")
    rgb = cutout.convert("RGB")
    variants = []
    for strength in _keyframed(rng, count, 0.0, 1.0):
        if key == "blur":
            toned = rgb.filter(ImageFilter.GaussianBlur(amount * strength))
        else:
            enhance = ImageEnhance.Brightness if key == "brightness" else ImageEnhance.Contrast
            toned = enhance(rgb).enhance(1.0 + (amount - 1.0) * strength)
        variant = toned.convert("RGBA")
        variant.putalpha(alpha)
        variants.append(variant)
    return variants


def _frame_effect(frame: Image.Image, effect: str, target: float, strength: float) -> Image.Image:
    """A whole-frame effect at a fraction of its strength, 0 being the identity."""
    factor = 1.0 + (target - 1.0) * strength
    if effect == "saturation":
        return ImageEnhance.Color(frame).enhance(factor)
    if effect == "brightness":
        return ImageEnhance.Brightness(frame).enhance(factor)
    return ImageEnhance.Contrast(frame).enhance(factor)


def _effect_target(rng: random.Random, low: float, high: float, dead: float = 0.15) -> float:
    """An enhancement factor, skipping the band around 1.0 where the effect does nothing."""
    below, above = max(0.0, 1.0 - dead - low), max(0.0, high - (1.0 + dead))
    if rng.random() * (below + above) < below:
        return rng.uniform(low, 1.0 - dead)
    return rng.uniform(1.0 + dead, high)


def render_trajectory(
    background: Image.Image | Sequence[Image.Image],
    cutout: Image.Image,
    track: ObjectTrack,
    rng: random.Random,
    extra: Sequence[tuple[Image.Image, ObjectTrack]] = (),
) -> list[Image.Image]:
    """Composite the path of an object into a run of frames.

    :param background: one frame-sized image reused for every frame, or one per frame, which is how
        a background pans under the objects.
    :param cutout: RGBA object to animate.
    :param track: its path.
    :param rng: generator of the stream, which draws the tone and frame effects.
    :param extra: further objects with their own paths, drawn under the named one. They are what
        stops "the thing that does not belong" from answering a question about a named object.
    """
    count = len(track.placements)
    layers = [(cutout, track), *extra]
    variants = [_tone_drift(rng, layer, count) for layer, _ in layers]
    effects: list[tuple[str, float, list[float]]] = []
    keys = sorted(FRAME_EFFECTS)
    rng.shuffle(keys)
    for key in keys[: rng.randint(1, MAX_FRAME_EFFECTS)]:
        low, high = FRAME_EFFECTS[key]
        effects.append((key, _effect_target(rng, low, high), _keyframed(rng, count, 0.0, 1.0)))

    scenes = [background] * count if isinstance(background, Image.Image) else list(background)
    frames = []
    for index in range(count):
        frame = scenes[index].convert("RGB").copy()
        for layer in (*range(1, len(layers)), 0):
            path = layers[layer][1]
            placement = path.placements[index]
            drawn = _object_at(
                variants[layer][index], placement.size, placement.rotation, placement.shear
            )
            frame.paste(drawn, _paste_xy(placement.centre, drawn), drawn)
        for key, target, strengths in effects:
            frame = _frame_effect(frame, key, target, strengths[index])
        frames.append(frame)
    return frames
