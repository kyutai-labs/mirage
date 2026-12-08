"""Stage 1 of MIRAVID: narrate a video, chunk by chunk.

The video is sampled at 8 FPS and shown to the VLM in chunks of 32 frames (4 s). For every frame the
VLM writes a one-line caption if the frame shows a meaningful change since the narration so far, and
nothing otherwise. It also writes, per chunk, optional spans describing motion that lives across
frames. The narration of the previous chunks is given back as text, so the narration reads as one
log of the video.

Frames are labelled with a clock that ticks one second per frame, which gives each frame a distinct
``MM:SS`` mark; the marks the model writes are mapped back to the real time of the frames.
"""

import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .assets import prompt
from .clock import frame_prefix
from .config import NarrationConfig
from .frames import extract_frames, image_part, long_edge_scale
from .vlm import VLM

SYSTEM_PROMPT = prompt("narration.md")
REMINDER = (
    "Reminder: only emit descriptions for meaningful updates at the candidate timestamps: "
    "{candidates}. When something that is mentioned in the logs is not visible anymore, say so at "
    "the first frame; If a previous interpretation was wrong, mention the correction explicitly."
)
CHANGES = {"first_frame", "scene", "content", "camera", "none"}
# ``t=MM:SS [tag]: description``; the ``t=`` and the colon are optional
LINE = re.compile(
    r"^(?:t\s*=\s*)?(?:(?P<mm>\d{1,2}):(?P<ss>\d{2}(?:\.\d+)?)|(?P<sec>\d+(?:\.\d+)?))"
    r"\s*s?\s*\[(?P<tag>\w+)\]\s*:?\s*(?P<desc>.*?)$",
    re.IGNORECASE,
)
# ``SUMMARY: [...]``, possibly dressed up in markdown
SUMMARY = re.compile(
    r"^[\s*_#>`\-]*\[?\s*(?:segment\s+)?summary\s*\]?[\s*_`]*\s*[:\-–—]\s*(?P<rest>.*)$",
    re.IGNORECASE,
)
MARK = re.compile(r"^\s*(?:(\d{1,2}):(\d{2}(?:\.\d+)?)|(\d+(?:\.\d+)?))\s*s?\s*$")


@dataclass
class Frame:
    """A narration entry: a caption at time ``t``, or a span ``[t, t_end]`` if ``change`` is
    ``summary``. The change is ``first_frame``, ``scene``, ``camera`` or ``content``."""

    t: float
    change: str
    description: str
    t_end: float | None = None


@dataclass
class Narration:
    """The narration of a video; ``frames`` only holds the frames that were captioned."""

    video: str
    model: str
    fps: float
    duration: float
    frames: list[Frame]

    @classmethod
    def load(cls, path: Path) -> "Narration":
        data = json.loads(path.read_text())
        return cls(**{**data, "frames": [Frame(**f) for f in data["frames"]]})

    def log(self, start: float, end: float) -> list[Frame]:
        """The entries with ``start <= t < end``."""
        return [f for f in self.frames if start <= f.t < end and f.description.strip()]


def mark(n: int) -> str:
    """``MM:SS`` of the ``n``-th second of the clock that ticks once per frame."""
    return f"{n // 60:02d}:{n % 60:02d}"


def parse_mark(value: object) -> float | None:
    """Seconds of a ``MM:SS`` or plain seconds mark written by the model."""
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str) or (m := MARK.match(value.strip())) is None:
        return None
    return float(m[3]) if m[3] is not None else int(m[1]) * 60 + float(m[2])


def split_summary(reply: str) -> tuple[list[tuple[float | None, float | None, str]], str]:
    """Split a reply into the spans of its ``SUMMARY:`` line and the lines before it.

    The spans are ``(start, end, action)`` with the marks of the clock the model was shown. A recap
    that is not valid JSON is kept as one span without marks.
    """
    lines = reply.splitlines()
    found = [(i, m) for i, line in enumerate(lines) if (m := SUMMARY.match(line.strip()))]
    if not found:
        return [], reply
    index, match = found[0]
    blob = "\n".join([match["rest"], *lines[index + 1 :]]).strip()
    blob = re.sub(r"^```(?:json)?\s*|\s*```$", "", blob, flags=re.IGNORECASE).strip()
    try:
        items = json.loads(blob) if blob else None
    except ValueError:
        items = None
    if isinstance(items, dict):
        items = [items]
    spans: list[tuple[float | None, float | None, str]] = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        action = str(item.get("action") or item.get("desc") or item.get("description") or "")
        if action.strip():
            start, end = item.get("start", item.get("from")), item.get("end", item.get("to"))
            spans.append((parse_mark(start), parse_mark(end), action.strip()))
    if not spans and (fallback := blob.strip("*_`[] \n")):
        spans = [(None, None, fallback)]
    return spans, "\n".join(lines[:index])


def parse_lines(text: str, labels: list[float]) -> list[tuple[str, str]]:
    """``(change, description)`` of every frame, given the lines ``MM:SS [tag]: description``.

    :param labels: Seconds of the clock the model was shown, for each frame. A line is matched to
        the frame whose label it names; frames without a line, and lines naming no frame, are
        ``none``.
    """
    result = [("none", "")] * len(labels)
    for line in text.strip().splitlines():
        m = LINE.match(line.strip())
        if m is None:
            continue
        seconds = float(m["sec"]) if m["sec"] is not None else int(m["mm"]) * 60 + float(m["ss"])
        i = min(range(len(labels)), key=lambda i: abs(labels[i] - seconds))
        if abs(labels[i] - seconds) > 0.1:
            continue
        change = m["tag"].lower()
        if change not in CHANGES:
            change = "content"
        result[i] = (change, "" if change == "none" else m["desc"].strip())
    return result


def build_messages(
    history: list[tuple[float, str]],
    images: list[dict],
    labels: list[float],
    start: float,
    config: NarrationConfig,
) -> list[dict]:
    """The conversation for one chunk: the narration so far, as text, then the frames.

    :param history: ``(start time, reply)`` of the previous chunks.
    :param images: The image parts of the chunk's frames.
    :param labels: Seconds of the clock the model is shown, for each frame.
    :param start: Time of the first frame of the chunk in the video.
    """
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history and start - history[0][0] > config.max_history_seconds:
        history = [h for h in history if h[0] >= start - config.history_drop_to_seconds]
    log = "\n".join(reply.strip() for _, reply in history if reply.strip())
    if log:
        messages.append({"role": "assistant", "content": log})
    marks = [mark(int(label)) for label in labels]
    parts: list[dict] = []
    for i, (image, text) in enumerate(zip(images, marks)):
        parts += [{"type": "text", "text": frame_prefix(text, first=i == 0)}, image]
    parts.append({"type": "text", "text": "\n" + REMINDER.format(candidates=", ".join(marks))})
    messages.append({"role": "user", "content": parts})
    return messages


def nearest_time(label: float | None, labels: list[float], times: list[float], default: float):
    """Time of the frame whose label is the closest to ``label``."""
    if label is None:
        return default
    return times[min(range(len(labels)), key=lambda i: abs(labels[i] - label))]


def narrate(vlm: VLM, video: Path, config: NarrationConfig = NarrationConfig()) -> Narration:
    """Narrate a video."""
    with tempfile.TemporaryDirectory() as tmp:
        paths = extract_frames(video, config.fps, long_edge_scale(config.max_edge_px), Path(tmp))
        times = [round(i / config.fps, 2) for i in range(len(paths))]
        history: list[tuple[float, str]] = []
        frames: list[Frame] = []
        summaries: list[Frame] = []
        for first in range(0, len(paths), config.frames_per_chunk):
            last = min(first + config.frames_per_chunk, len(paths))
            labels = [float(i) for i in range(first, last)]
            images = [image_part(p) for p in paths[first:last]]
            messages = build_messages(history, images, labels, times[first], config)
            reply = vlm.chat(messages, temperature=config.temperature)
            history.append((times[first], reply))
            spans, text = split_summary(reply)
            captions = parse_lines(text, labels)
            for t, (change, description) in zip(times[first:last], captions):
                if change != "none":
                    frames.append(Frame(t, change, description))
            for start, end, action in spans:
                t = nearest_time(start, labels, times[first:last], times[first])
                t_end = nearest_time(end, labels, times[first:last], times[last - 1])
                summaries.append(Frame(min(t, t_end), "summary", action, max(t, t_end)))
    frames = sorted(frames + summaries, key=lambda f: (f.t, f.change == "summary"))
    duration = times[-1] if times else 0.0
    return Narration(str(video), vlm.model, config.fps, duration, frames)
