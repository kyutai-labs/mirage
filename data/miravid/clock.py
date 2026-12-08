"""Timestamps as the annotator sees and writes them.

Frames, narration and turns are all labelled ``MM:SS.mmm``, the spelling of Gemma's own video
timestamps with milliseconds added so that frames of a high frame rate get distinct labels.
"""

import math


def format_time(t: float) -> str:
    """``MM:SS.mmm`` of a time in seconds."""
    minutes, rest = divmod(round(t * 1000), 60_000)
    seconds, milliseconds = divmod(rest, 1000)
    return f"{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def frame_prefix(label: str, first: bool) -> str:
    """The text before a frame in an interleaved prompt: the label, then a space (Gemma's layout)."""
    return f"{label} " if first else f" {label} "


def parse_time(text: str, default: float) -> float:
    """Seconds of a time the model wrote (``MM:SS.mmm``, ``MM:SS``, or plain seconds).

    :param default: Returned if the text is empty or not a time.
    """
    text = text.strip().removeprefix("t=")
    if ":" not in text:
        text = text.removesuffix("s")
    seconds = 0.0
    try:
        for part in text.split(":"):
            seconds = seconds * 60 + float(part)
    except ValueError:
        return default
    return seconds if math.isfinite(seconds) else default
