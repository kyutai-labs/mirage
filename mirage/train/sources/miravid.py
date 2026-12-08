"""MIRAVID exports as streams: the dialogues of a video, or its narration.

The export has one JSON line per video (see ``data/miravid/export.py``). A video is sampled at a
frame rate drawn from ``fps`` among those at which it fits in ``max_frames`` frames, from its start.

* In a **dialogue** the user and the assistant speak at the times of the export, and the assistant
  is silent in between. A turn comes with the first frame shown at or after its time. The times written in the text of a turn ("at 00:12.50") are moved to the
  frame that was shown at that time, as the model reads the stream at its own frame rate.
* In a **narration** the assistant describes each change of the video at the time of its caption,
  half a second later (the captions mark the frame a change first appears in, which is earlier
  than it can be described). A video that is too long for any frame rate is cut to a window of
  ``max_frames`` at a random start, and the narration before that window is shown as text.
"""

import json
import math
import random
import re
from pathlib import Path
from typing import Any

from torchcodec.decoders import VideoDecoder

from mirage.stream import format_timestamp
from mirage.train.render import Stream, Turn
from mirage.train.sources.prompts import prompt
from mirage.train.sources.video import (
    END_MARGIN,
    Retrying,
    Utterance,
    causal_time,
    count_frames,
    decode,
    eval_video_keys,
    frame_stream,
    open_video,
    video_start,
    windows,
)

#: A narration is spoken this long after the caption time
NARRATION_DELAY = 0.5

_CLOCK = re.compile(
    r"(?<![\d:.\"'“‘|\-])(\d{2}|\d(?=:[0-5]\d\.\d)):([0-5]\d)(?:\.(\d+))?"
    r"(?![\d:|\-]|\.\d|\s?[aApP]\.?[mM]\b)"
)
_USER_CLOCK = re.compile(
    r"(?<![\d:.\"'“‘|\-])(\d{1,2}):([0-5]\d)\.(\d+)(?![\d:|\-]|\.\d|\s?[aApP]\.?[mM]\b)"
)
#: A time read in a text beyond the end of the clip by more than this is taken for on-screen text
CLOCK_MARGIN = 2.0


def snap_times(text: str, fps: float, count: int, turn_time: float, user: bool) -> str:
    """The clock times of a text moved to the nearest frame that is shown by ``turn_time``."""

    def replace(match: re.Match[str]) -> str:
        minutes, seconds, fraction = match.groups()
        t = int(minutes) * 60 + int(seconds)
        if fraction is not None:
            t += int(fraction) / 10 ** len(fraction)
        if t > (count - 1) / fps + CLOCK_MARGIN:
            return match.group(0)
        frame = math.floor(t * fps + 0.5 + 1e-6)
        frame = max(0, min(frame, int(turn_time * fps), count - 1))
        return format_timestamp(frame / fps)

    return (_USER_CLOCK if user else _CLOCK).sub(replace, text)


def delay(utterances: list[Utterance], fps: float, count: int) -> list[Utterance]:
    """Every utterance later by the narration delay, rounded once to a whole number of frames so
    that the lines of a frame stay in it and in order. Those it pushes past the end go to the last
    frame, those already past it stay there."""
    frames = math.floor(NARRATION_DELAY * fps + 0.5)
    out = []
    for u in utterances:
        position = u.time * fps
        frame = int(position)
        if frame >= count:
            out.append(u)
            continue
        phase = 0.25 + 0.5 * (position - frame)
        out.append(Utterance(u.role, (min(frame + frames, count - 1) + phase) / fps, u.text))
    return out


class MiraVid(Retrying):
    """The videos of an export, one stream each.

    :param export: The ``jsonl`` file of the export.
    :param narration: The narration of the videos if true, else their dialogues.
    :param fps: Frame rates to draw from. A single one is used as it is, and a longer video is
        cut to ``max_frames``.
    :param max_frames: Frames of a stream.
    :param seed: Seed of the frame rate and of the start of a cut video.
    """

    def __init__(
        self,
        export: str | Path,
        narration: bool,
        fps: tuple[float, ...] = (1.0, 2.0, 4.0),
        max_frames: int = 315,
        seed: int = 0,
    ) -> None:
        self.export = Path(export)
        self.narration = narration
        self.fps = fps
        self.max_frames = max_frames
        self.seed = seed
        self.system_prompt = prompt("narration")
        eval_videos = eval_video_keys()
        self.offsets: list[int] = []
        self.durations: list[float] = []
        with self.export.open("rb") as file:
            offset = 0
            for line in file:
                record = json.loads(line)
                if self._usable(record) and not _is_eval_video(record["video"], eval_videos):
                    self.offsets.append(offset)
                    self.durations.append(record["duration"])
                offset += len(line)

    def _usable(self, record: dict[str, Any]) -> bool:
        if self.narration:
            return any(_is_caption(f) for f in record["narration"])
        return any(t["text"].strip() for t in record["turns"])

    def __len__(self) -> int:
        return len(self.offsets)

    def _record(self, index: int) -> dict[str, Any]:
        with self.export.open("rb") as file:
            file.seek(self.offsets[index])
            return json.loads(file.readline())

    def _rate(self, index: int, duration: float) -> tuple[float, bool]:
        """The frame rate of video ``index``, and whether it is cut to a window."""
        if len(self.fps) == 1:
            return self.fps[0], False
        allowed = [rate for rate in self.fps if duration * rate <= self.max_frames]
        if allowed:
            return random.Random(f"{self.seed}:fps:{index}").choice(allowed), False
        return min(self.fps), True

    def frames_of(self, index: int) -> int:
        """The number of frames of stream ``index``, from the duration of its video."""
        fps, cut = self._rate(index, self.durations[index])
        if cut:
            return self.max_frames
        return min(int(fps * (self.durations[index] - END_MARGIN)), self.max_frames)

    def build(self, index: int, rng: random.Random) -> Stream:
        record = self._record(index)
        video = open_video(record["video"])
        fps, cut = self._rate(index, self.durations[index])
        if self.narration:
            return self._narration(index, record, video, fps, cut)
        count = count_frames(video, video_start(video), fps, self.max_frames)
        said = []
        for turn in sorted(record["turns"], key=lambda turn: turn["t"]):
            if turn["text"].strip():
                time = causal_time(turn["t"], fps)
                text = snap_times(turn["text"], fps, count, time, turn["role"] == "user")
                said.append(Utterance(turn["role"], time, text, turn["loss"]))
        frames = decode(video, video_start(video), fps, count)
        preamble = [Turn("user", record["preamble"])] if record.get("preamble") else []
        return frame_stream(frames, fps, said, record["system_prompt"], preamble)

    def _narration(
        self, index: int, record: dict, video: VideoDecoder, fps: float, cut: bool
    ) -> Stream:
        duration = self.durations[index]
        said = sorted(
            (
                Utterance("assistant", f["t"], f["text"].strip())
                for f in record["narration"]
                if _is_caption(f)
            ),
            key=lambda u: u.time,
        )
        start = video_start(video)
        length = -1.0
        first = 0
        if cut:
            length = self.max_frames / fps
            start = random.Random(f"{self.seed}:mid_start:{index}").random() * (duration - length)
            first = int(start * fps)
            # The frames of the window are on a grid that starts before ``start``
            grid = start - first / fps
            said = [Utterance(u.role, causal_time(u.time - grid, fps), u.text) for u in said]
            said = delay(said, fps, int(duration * fps))
        else:
            said = [Utterance(u.role, causal_time(u.time, fps), u.text) for u in said]
            said = delay(said, fps, count_frames(video, start, fps, self.max_frames))
        count = count_frames(video, start, fps, self.max_frames, length)
        preamble = []
        if cut:
            before = [u for u in said if int(u.time * fps) < first]
            said = [
                Utterance(u.role, u.time - first / fps, u.text)
                for u in said
                if int(u.time * fps) >= first
            ]
            shown = windows(before, fps, first)
            preamble = [
                Turn("assistant", " ".join(u.text for u in shown[w] if u.text), supervised=False)
                for w in sorted(shown)
                if any(u.text for u in shown[w])
            ]
        frames = decode(video, start, fps, count)
        return frame_stream(frames, fps, said, self.system_prompt, preamble)


def _is_caption(frame: dict[str, Any]) -> bool:
    """A caption of one frame, not a span of several (which has an end)."""
    return frame["t_end"] is None and bool(frame["text"].strip())


def _is_eval_video(video: str, eval_videos: set[str]) -> bool:
    """Whether the path ends with the ``<data source>/<video>`` of a video of an evaluation."""
    parts = Path(video).with_suffix("").parts
    return any("/".join(parts[i:]) in eval_videos for i in range(len(parts)))
