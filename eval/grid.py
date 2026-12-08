"""The nominal second of a frame of a 1 FPS stream."""

import math


def grid_second(t: float) -> float:
    """The second of the 1 FPS grid a frame at time ``t`` belongs to (111.98 is 112): a decoded
    frame is a few milliseconds before the second it was asked at, so the nearest second
    recovers it (halves up). Scores and the stamps of replies use this one rule."""
    return float(math.floor(t + 0.5))
