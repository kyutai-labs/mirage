"""Questions and answers of temporal grounding ("when was this on screen?") in varied wordings.

The answer is written in the clock the question asks for. A question that does not ask for one is
answered with the timestamps of the stream, so that an answer names times as the frames are tagged.
"""

import math
import random
from dataclasses import dataclass
from typing import Literal

from mirage.stream import format_timestamp

Clock = Literal["stream", "seconds", "mmss", "hhmmss"]


@dataclass(frozen=True)
class AnswerFormat:
    clock: Clock
    shape: str
    requests: tuple[str, ...]


FORMATS = (
    AnswerFormat(
        "stream",
        "From {start} to {end}.",
        ("Use the stream's timestamps.", "Answer with the frame timestamps."),
    ),
    AnswerFormat("stream", "{start} - {end}", ("Give the frame timestamps as start - end.",)),
    AnswerFormat(
        "mmss", "{start} - {end}", ("Give start and end as mm:ss.", "Use mm:ss for both times.")
    ),
    AnswerFormat(
        "seconds",
        "From {start} to {end} seconds.",
        ("Answer in seconds.", "Give both times in seconds."),
    ),
    AnswerFormat(
        "seconds",
        "{start} - {end} seconds",
        (
            "Use seconds, with a dash between the two times.",
            "Reply with two numbers of seconds joined by a dash.",
        ),
    ),
    AnswerFormat("hhmmss", "{start} to {end}", ("Give the times as hh:mm:ss.", "Use HH:MM:SS.")),
)
DEFAULT_FORMAT = FORMATS[0]
RANGE_WORDINGS = (
    "Between which two times was {subject} visible?",
    "When did {subject} start and stop?",
    "Which stretch of the stream contained {subject}?",
    "Over which interval was {subject} visible?",
    "Give the start and end of {subject}.",
    "At what times did {subject} begin and end?",
    "How far into the stream did {subject} begin, and when did it end?",
)
QUOTED_RANGE_WORDINGS = (
    'When does this happen: "{sentence}"',
    'Here is an event: "{sentence}" When did it start and end?',
    '"{sentence}" Between which two times does that take place?',
)
REQUEST_FRACTION = 0.75
#: The seconds family, which the official prompts ask for, is drawn twice as often as the others
REQUEST_FORMATS = FORMATS + tuple(f for f in FORMATS if f.clock == "seconds")
#: Requests that write the shape of the answer out, with placeholders or as an example
PLACEHOLDERS: dict[Clock, tuple[tuple[str, str], ...]] = {
    "stream": (
        ("<start time>", "<end time>"),
        ("<start>", "<end>"),
        ("[start]", "[end]"),
        ("START", "END"),
        ("{t0}", "{t1}"),
        ("start_time", "end_time"),
        ("T1", "T2"),
    ),
    "mmss": (("mm:ss", "mm:ss"), ("MM:SS", "MM:SS"), ("<mm:ss>", "<mm:ss>")),
    "hhmmss": (("hh:mm:ss", "hh:mm:ss"), ("HH:MM:SS", "HH:MM:SS"), ("<hh:mm:ss>", "<hh:mm:ss>")),
}
PLACEHOLDERS["seconds"] = PLACEHOLDERS["stream"]
TEMPLATE_REQUESTS = (
    "Answer in this format: {shape}",
    "Reply exactly as: {shape}",
    "Format: {shape}",
    "Use the template {shape}",
    "Fill in the times: {shape}",
)
EXAMPLE_REQUESTS = (
    "For example: {shape}",
    "Answer as in this example: {shape}",
    "e.g. {shape}",
    "An answer looks like this: {shape}",
    "Follow the format of this example: {shape}",
)


def render_clock(t: float, clock: Clock) -> str:
    t = round(t, 2)
    if clock == "stream":
        return format_timestamp(t)
    if clock == "seconds":
        return f"{t:.2f}".rstrip("0").rstrip(".")
    s = math.floor(t + 0.5)
    if clock == "mmss":
        return f"{s // 60:02d}:{s % 60:02d}"
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def whole_seconds(start: float, end: float) -> tuple[float, float]:
    rounded_start = math.floor(round(start, 2) + 0.5)
    rounded_end = math.floor(round(end, 2) + 0.5)
    if rounded_end <= rounded_start:
        rounded_end = rounded_start + 1
    return float(rounded_start), float(rounded_end)


def render_range(fmt: AnswerFormat, start: float, end: float) -> str:
    if fmt.clock in ("mmss", "hhmmss"):
        start, end = whole_seconds(start, end)
    return fmt.shape.format(start=render_clock(start, fmt.clock), end=render_clock(end, fmt.clock))


def draw_format(rng: random.Random) -> tuple[AnswerFormat, str | None]:
    """A format and the request that states it, or the default format and no request."""
    if rng.random() < REQUEST_FRACTION:
        fmt = rng.choice(REQUEST_FORMATS)
        return fmt, rng.choice(fmt.requests)
    return DEFAULT_FORMAT, None


def _quoted(request: str, shape: str) -> str:
    request = request.format(shape=f'"{shape}"')
    return request if request.endswith('."') else request + "."


def draw_shown_format(rng: random.Random, start: float, end: float) -> tuple[AnswerFormat, str]:
    """A format and a request that writes its shape out. An example never shows the answer's times."""
    fmt = rng.choice(REQUEST_FORMATS)
    if rng.random() < 0.5:
        first, second = rng.choice(PLACEHOLDERS[fmt.clock])
        shape = fmt.shape.format(start=first, end=second)
        return fmt, _quoted(rng.choice(TEMPLATE_REQUESTS), shape)
    answer = tuple(
        render_clock(t, fmt.clock)
        for t in (whole_seconds(start, end) if fmt.clock in ("mmss", "hhmmss") else (start, end))
    )
    while True:
        example_start = round(rng.uniform(0, max(2 * end, 60)), 1)
        example_end = round(example_start + rng.uniform(1, 2 * (end - start) + 5), 1)
        shape = render_range(fmt, example_start, example_end)
        if fmt.clock in ("mmss", "hhmmss"):
            example_start, example_end = whole_seconds(example_start, example_end)
        if all(render_clock(t, fmt.clock) not in answer for t in (example_start, example_end)):
            return fmt, _quoted(rng.choice(EXAMPLE_REQUESTS), shape)


def as_sentence(text: str) -> str:
    text = text.strip()
    text = text[:1].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else text + "."


def varied_grounding(
    rng: random.Random,
    clause: str,
    sentence: str,
    start: float,
    end: float,
    native_wordings: tuple[str, ...],
    prompting: float,
) -> tuple[str, str]:
    """A grounding question and its answer.

    :param clause: The subject as it sits inside a question ("the scene showing ...").
    :param sentence: The query as a sentence that can be quoted.
    :param start: Start of the span in seconds of the clip.
    :param end: End of the span in seconds of the clip.
    :param native_wordings: The wordings of the evaluation, which are drawn with the others.
    :param prompting: Share of the questions whose request writes the shape of the answer out.
    """
    choices = [
        *((template, "subject") for template in native_wordings),
        *((template, "subject") for template in RANGE_WORDINGS),
        *((template, "sentence") for template in QUOTED_RANGE_WORDINGS),
    ]
    template, kind = rng.choice(choices)
    question = (
        template.format(subject=clause) if kind == "subject" else template.format(sentence=sentence)
    )
    if prompting and rng.random() < prompting:
        fmt, request = draw_shown_format(rng, start, end)
    else:
        fmt, request = draw_format(rng)
    if request is not None:
        question = f"{request} {question}" if rng.random() < 0.5 else f"{question} {request}"
    return question, render_range(fmt, start, end)
