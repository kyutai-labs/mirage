"""Pre-validated camera scans for DOCCI photographs.

The bank (``pools/docci_trajectories.json``, built by ``scripts/build_docci_trajectories.py``) is
authored on landscape 4:3 images and transposed for portrait ones. The long-to-short aspect ratios
of the DOCCI train photographs run from 1.0 to 1.78. The paths are normalised so that they keep
their promised coverage up to ``MAX_ASPECT``, which holds for 99.9% of the photographs, and the
wider ones are declined.
"""

import json
import random
from dataclasses import dataclass
from math import ceil
from pathlib import Path

from .camera_window import Window, smooth_variable_windows

# The cap the bank was validated at. Changing it invalidates every recorded frame count, so it must
# only change together with a rebuild of the bank.
MAX_STEP_FRAC = 0.25
MAX_ASPECT = 1.42
BANK_FILE = Path(__file__).parent / "pools" / "docci_trajectories.json"


@dataclass(frozen=True)
class Waypoint:
    """A camera stop, in image-relative terms so one path serves every image size.

    :param cx: window centre x, as a fraction of the image width.
    :param cy: window centre y, as a fraction of the image height.
    :param size: window side, as a fraction of the shorter edge of the image. The window is square.
    """

    cx: float
    cy: float
    size: float


@dataclass(frozen=True)
class Trajectory:
    """One scan path, with what it was measured to cost and to cover.

    :param name: stable identifier, e.g. ``serpentine_rows_tl_right_p070_s050``.
    :param waypoints: the stops, in order. Consecutive pairs are the legs.
    :param frames_max: largest number of frames measured over the corpus's own image sizes and many
        generator states. A budget for choosing a path, the caller still checks the frames it got.
    :param coverage: smallest share of the image covered by the union of the windows in those draws.
    """

    name: str
    waypoints: tuple[Waypoint, ...]
    frames_max: int
    coverage: float


def transposed(trajectory: Trajectory) -> Trajectory:
    """The same path on a portrait image, with x and y exchanged."""
    return Trajectory(
        trajectory.name,
        tuple(Waypoint(point.cy, point.cx, point.size) for point in trajectory.waypoints),
        trajectory.frames_max,
        trajectory.coverage,
    )


def load_bank(path: Path = BANK_FILE) -> tuple[Trajectory, ...]:
    """The trajectories of a bank file, in file order."""
    return tuple(
        Trajectory(
            entry["name"],
            tuple(Waypoint(*point) for point in entry["waypoints"]),
            entry["frames_max"],
            entry["coverage"],
        )
        for entry in json.loads(path.read_text())
    )


BANK = load_bank()


def aspect_is_supported(image_size: tuple[int, int]) -> bool:
    """Whether the paths of the bank cover an image of this shape."""
    return max(image_size) / min(image_size) <= MAX_ASPECT


def denormalise(waypoint: Waypoint, image_size: tuple[int, int]) -> Window:
    """The pixel crop box a waypoint names on an image, clamped to be a valid crop."""
    width, height = image_size
    side = max(1, min(min(image_size), round(waypoint.size * min(image_size))))
    left = round(waypoint.cx * width - side / 2)
    top = round(waypoint.cy * height - side / 2)
    left = max(0, min(width - side, left))
    top = max(0, min(height - side, top))
    return left, top, left + side, top + side


def leg_frames(start: Waypoint, end: Waypoint, image_size: tuple[int, int]) -> int:
    """The frames a leg is authored with, before the allowance for uneven progress."""
    # Legs spanning at least 1.9 capped steps get three extra frames of headroom for a progress
    # that spends most of the travel on one frame, shorter legs get one. A barely moving leg still
    # needs two frames to name both endpoints.
    start_box = denormalise(start, image_size)
    end_box = denormalise(end, image_size)
    distance = max(
        ((end_box[0] - start_box[0]) ** 2 + (end_box[1] - start_box[1]) ** 2) ** 0.5,
        ((end_box[2] - start_box[2]) ** 2 + (end_box[3] - start_box[3]) ** 2) ** 0.5,
    )
    steps = distance / (MAX_STEP_FRAC * min(image_size))
    return max(2, ceil(steps) + (3 if steps >= 1.9 else 1))


def render_path(
    trajectory: Trajectory, image_size: tuple[int, int], rng: random.Random
) -> list[Window] | None:
    """The crop windows of one scan, leg by leg.

    The junction frame shared by two legs is emitted once. The frame count can exceed ``frames_max``
    on an image shape the bank was not measured on, which is why the caller checks it.

    :param trajectory: the path to render.
    :param image_size: size of the photograph.
    :param rng: generator of the stream.
    :return: the windows, or None when a leg exhausted its retries.
    """
    windows: list[Window] = []
    for start, end in zip(trajectory.waypoints, trajectory.waypoints[1:], strict=False):
        frames = leg_frames(start, end, image_size)
        leg = smooth_variable_windows(
            image_size,
            denormalise(start, image_size),
            denormalise(end, image_size),
            frames,
            rng,
            max_step_frac=MAX_STEP_FRAC,
            max_frames=5 * frames,
        )
        if leg is None:
            return None
        windows.extend(leg if not windows else leg[1:])
    return windows
