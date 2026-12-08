"""Build and validate the bank of camera scans for DOCCI photographs.

Every candidate path (serpentine rows and columns, spirals, diagonals, at five window sizes and two
pitches) is rendered with many generator states on fourteen image sizes. It enters the bank only if
every render succeeds, no step between adjacent windows exceeds the cap, and the windows cover at
least 95% of the image. The frame count and the coverage it was measured with are stored beside it.

    python -m data.mirapix.scripts.build_docci_trajectories [--draws 128] [--output FILE]
"""

import argparse
import json
import random
from collections import Counter
from collections.abc import Iterable
from math import ceil
from pathlib import Path

from data.mirapix.camera_window import Window, corner_displacement
from data.mirapix.docci_trajectories import (
    BANK_FILE,
    MAX_STEP_FRAC,
    Trajectory,
    Waypoint,
    leg_frames,
    render_path,
    transposed,
)

REFERENCE_SIZE = (2048, 1536)
GRID_SIZE = (256, 192)
SIZES = (0.60, 0.50, 0.42, 0.35, 0.28)
PITCHES = (0.85, 0.70)
# The first eight sizes are the most common and cover about 90% of the 9,647 DOCCI train headers.
# The rest exercise the short edge and the aspect extremes at small and large scales.
VALIDATION_SIZES = (
    (2048, 1536),
    (1536, 2048),
    (2048, 1535),
    (1535, 2048),
    (4032, 3024),
    (480, 360),
    (360, 480),
    (2180, 1634),
    (341, 341),
    (3024, 3024),
    (480, 341),
    (341, 480),
    (3024, 2148),
    (2148, 3024),
)


def _axis_centres(length: int, short: int, size: float, pitch: float) -> list[float]:
    side = size * short
    start, end = side / 2, length - side / 2
    steps = max(1, ceil((end - start) / (pitch * side)))
    return [(start + (end - start) * index / steps) / length for index in range(steps + 1)]


def _grid_axes(size: float, pitch: float) -> tuple[list[float], list[float]]:
    xs = _axis_centres(REFERENCE_SIZE[0], REFERENCE_SIZE[1], size, pitch)
    ys = _axis_centres(REFERENCE_SIZE[1], REFERENCE_SIZE[1], size, pitch)
    return xs, ys


def _serpentine(size: float, pitch: float, rows: bool, corner: str) -> tuple[Waypoint, ...]:
    xs, ys = _grid_axes(size, pitch)
    lines = ys if rows else xs
    spans = xs if rows else ys
    if rows:
        starts_at_last_line = corner[0] == "b"
        starts_at_last_span = corner[1] == "r"
    else:
        starts_at_last_line = corner[1] == "r"
        starts_at_last_span = corner[0] == "b"
    if starts_at_last_line:
        lines.reverse()
    if starts_at_last_span:
        spans.reverse()
    points: list[Waypoint] = []
    for index, line in enumerate(lines):
        across = spans if index % 2 == 0 else list(reversed(spans))
        for span in across:
            x, y = (span, line) if rows else (line, span)
            points.append(Waypoint(x, y, size))
    return tuple(points)


def _spiral(size: float, pitch: float, clockwise: bool, outward: bool) -> tuple[Waypoint, ...]:
    xs, ys = _grid_axes(size, pitch)
    points: list[Waypoint] = []
    left, right, top, bottom = 0, len(xs) - 1, 0, len(ys) - 1
    while left <= right and top <= bottom:
        ring = (
            [(xs[x], ys[top]) for x in range(left, right + 1)]
            + [(xs[right], ys[y]) for y in range(top + 1, bottom + 1)]
            + [(xs[x], ys[bottom]) for x in range(right - 1, left - 1, -1)]
            + [(xs[left], ys[y]) for y in range(bottom - 1, top, -1)]
        )
        if not clockwise:
            ring = [ring[0], *reversed(ring[1:])]
        points.extend(Waypoint(x, y, size) for x, y in ring)
        left += 1
        right -= 1
        top += 1
        bottom -= 1
    if outward:
        points.reverse()
    return tuple(points)


def _diagonal(size: float, pitch: float, reverse: bool) -> tuple[Waypoint, ...]:
    # Alternating diagonals of the same overlapping grid are a boustrophedon traversal whose
    # endpoints stay on the image boundary instead of jumping between passes.
    xs, ys = _grid_axes(size, pitch)
    points: list[Waypoint] = []
    for diagonal in range(len(xs) + len(ys) - 1):
        cells = [(x, diagonal - x) for x in range(len(xs)) if 0 <= diagonal - x < len(ys)]
        if diagonal % 2:
            cells.reverse()
        points.extend(Waypoint(xs[x], ys[y], size) for x, y in cells)
    if reverse:
        points.reverse()
    return tuple(points)


def _candidates() -> Iterable[tuple[str, tuple[Waypoint, ...]]]:
    for size in SIZES:
        for pitch in PITCHES:
            suffix = f"p{round(pitch * 100):03d}_s{round(size * 100):03d}"
            for corner in ("tl", "tr", "bl", "br"):
                yield (
                    f"serpentine_rows_{corner}_right_{suffix}",
                    _serpentine(size, pitch, True, corner),
                )
                yield (
                    f"serpentine_columns_{corner}_down_{suffix}",
                    _serpentine(size, pitch, False, corner),
                )
            for clockwise, direction in ((True, "clockwise"), (False, "anticlockwise")):
                yield f"spiral_inward_{direction}_{suffix}", _spiral(size, pitch, clockwise, False)
                yield f"spiral_outward_{direction}_{suffix}", _spiral(size, pitch, clockwise, True)
            yield f"diagonal_boustrophedon_tl_br_{suffix}", _diagonal(size, pitch, False)
            yield f"diagonal_boustrophedon_br_tl_{suffix}", _diagonal(size, pitch, True)


def _coverage(windows: list[Window], image_size: tuple[int, int]) -> float:
    grid_size = GRID_SIZE if image_size[0] >= image_size[1] else tuple(reversed(GRID_SIZE))
    covered = [0] * grid_size[1]
    for left, top, right, bottom in windows:
        grid_left = left * grid_size[0] // image_size[0]
        grid_top = top * grid_size[1] // image_size[1]
        grid_right = ceil(right * grid_size[0] / image_size[0])
        grid_bottom = ceil(bottom * grid_size[1] / image_size[1])
        mask = ((1 << (grid_right - grid_left)) - 1) << grid_left
        for y in range(grid_top, grid_bottom):
            covered[y] |= mask
    return sum(row.bit_count() for row in covered) / (grid_size[0] * grid_size[1])


def _most_frames(trajectory: Trajectory, image_size: tuple[int, int]) -> int:
    """The frames a path takes if every leg uses its whole retry allowance."""
    return sum(
        5 * leg_frames(start, end, image_size)
        for start, end in zip(trajectory.waypoints, trajectory.waypoints[1:])
    ) - (len(trajectory.waypoints) - 2)


def _validate(name: str, waypoints: tuple[Waypoint, ...], draws: int) -> Trajectory | str:
    """The measured trajectory, or the reason the path was dropped."""
    bare = Trajectory(name, waypoints, 2, 0.0)
    sized = [bare if size[0] >= size[1] else transposed(bare) for size in VALIDATION_SIZES]
    allowance = max(
        _most_frames(trajectory, size) for trajectory, size in zip(sized, VALIDATION_SIZES)
    )
    counts: list[int] = []
    coverages: list[float] = []
    for trajectory, size in zip(sized, VALIDATION_SIZES):
        candidate = Trajectory(name, trajectory.waypoints, allowance, 0.0)
        limit = MAX_STEP_FRAC * min(size)
        for seed in range(draws):
            windows = render_path(candidate, size, random.Random(seed))
            if windows is None:
                return "path did not render"
            if any(corner_displacement(a, b) > limit for a, b in zip(windows, windows[1:])):
                return "a step between adjacent windows exceeded the cap"
            coverage = _coverage(windows, size)
            if coverage < 0.95:
                return "coverage fell below 95%"
            counts.append(len(windows))
            coverages.append(coverage)
    return Trajectory(name, waypoints, max(counts), min(coverages))


def _entry(trajectory: Trajectory) -> str:
    waypoints = [
        [round(point.cx, 8), round(point.cy, 8), round(point.size, 2)]
        for point in trajectory.waypoints
    ]
    return json.dumps(
        {
            "name": trajectory.name,
            "waypoints": waypoints,
            "frames_max": trajectory.frames_max,
            "coverage": round(trajectory.coverage, 6),
        },
        separators=(",", ":"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=128, help="generator states per image size")
    parser.add_argument("--output", type=Path, default=BANK_FILE)
    args = parser.parse_args()

    bank: list[Trajectory] = []
    dropped: Counter[str] = Counter()
    for name, waypoints in _candidates():
        result = _validate(name, waypoints, args.draws)
        if isinstance(result, str):
            dropped[result] += 1
            print(f"dropped {name}: {result}")
        else:
            bank.append(result)
    bank.sort(key=lambda trajectory: (trajectory.frames_max, trajectory.name))
    seen: set[tuple[Waypoint, ...]] = set()
    unique = []
    for trajectory in bank:
        if trajectory.waypoints in seen:
            dropped["duplicate waypoint path"] += 1
            print(f"dropped {trajectory.name}: duplicate waypoint path")
        else:
            seen.add(trajectory.waypoints)
            unique.append(trajectory)
    assert any(trajectory.frames_max <= 22 for trajectory in unique), "no short trajectory"

    args.output.write_text("[\n" + ",\n".join(_entry(t) for t in unique) + "\n]\n")
    print(f"kept {len(unique)}, dropped {sum(dropped.values())}: {dict(sorted(dropped.items()))}")
    print(f"frames_max histogram: {dict(sorted(Counter(t.frames_max for t in unique).items()))}")


if __name__ == "__main__":
    main()
