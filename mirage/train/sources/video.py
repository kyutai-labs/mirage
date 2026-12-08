"""What the video loaders share: decoding the frames of a clip and writing its dialogue as a
:class:`~mirage.train.render.Stream`.

A clip is sampled at a fixed rate from a start time. The dialogue is given as utterances with a
time in the clip; each one falls in the window of the frame shown at that time, and every frame is
answered with one assistant turn (a silence if nothing is said).
"""

import math
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import Dataset
from torchcodec.decoders import VideoDecoder

from mirage.train.render import Frame, Stream, Turn

#: The container end of some videos is later than their last frame: the end is cut by this margin
#: when the length of a clip is not given.
END_MARGIN = 0.5
#: Attempts to build an item: the first ones redraw the choices of the same record, the next
#: ones take a random record
ATTEMPTS = 8
SAME_RECORD = 3


@dataclass
class Utterance:
    """One thing said at ``time`` seconds into the clip.

    :param supervised: Whether the model is trained to say it (assistant only). An empty
        supervised-off assistant utterance exempts the silence of its frame from the loss.
    """

    role: Literal["user", "assistant"]
    time: float
    text: str
    supervised: bool = True


def causal_time(time: float, fps: float) -> float:
    """The midpoint of the first frame shown at or after ``time``, where frame ``i`` shows
    ``i / fps``. A turn put there cannot come before what it is about."""
    return (math.ceil(time * fps - 1e-6) + 0.5) / fps


def open_video(source: str | Path | bytes) -> VideoDecoder:
    return VideoDecoder(source, device="cpu", num_ffmpeg_threads=3, seek_mode="approximate")


def video_start(video: VideoDecoder) -> float:
    return video.metadata.begin_stream_seconds or 0.0


def video_end(video: VideoDecoder) -> float:
    """The end of the video in seconds, or of its last frame if that comes first."""
    meta = video.metadata
    end = meta.end_stream_seconds
    assert end is not None
    if meta.num_frames and meta.average_fps:
        end = min(end, (meta.begin_stream_seconds or 0.0) + meta.num_frames / meta.average_fps)
    return end


def count_frames(
    video: VideoDecoder, start: float, fps: float, max_frames: int, length: float = -1
) -> int:
    """The number of frames sampled at ``fps`` in ``length`` seconds from ``start`` (up to the end
    of the video when negative), at most ``max_frames``."""
    end = video_end(video)
    if length < 0:
        length = end - start - END_MARGIN
    return min(int(fps * min(length, end - start)), max_frames)


def decode(video: VideoDecoder, start: float, fps: float, count: int) -> torch.Tensor:
    """The ``count`` frames at ``start + i / fps``, see :func:`decode_at`."""
    return decode_at(video, [start + i / fps for i in range(count)])


def decode_at(video: VideoDecoder, times: list[float]) -> torch.Tensor:
    """The frames shown at ``times`` as a ``(len(times), 3, H, W)`` uint8 tensor.

    A video whose container end is wrong has no frame at its last timestamps: those are dropped,
    and the caller sees the shorter clip.
    """
    last = video_end(video) - 1e-3
    times = [max(min(t, last), video_start(video) + 1e-3) for t in times]
    for _ in range(5):
        try:
            return video.get_frames_played_at(times).data
        except (RuntimeError, ValueError, IndexError) as error:
            if "no more frames" not in str(error) and "Invalid frame index" not in str(error):
                raise
            times = times[:-1]
    raise RuntimeError("no decodable frames")


def windows(utterances: list[Utterance], fps: float, count: int) -> dict[int, list[Utterance]]:
    """What is said in the window of each of the ``count`` frames. The assistant utterances of
    the same time are joined, and what is said after the last frame is dropped."""
    merged: list[Utterance] = []
    for utterance in utterances:
        last = merged[-1] if merged else None
        if (
            utterance.role == "assistant"
            and last is not None
            and last.role == "assistant"
            and last.time == utterance.time
        ):
            text = f"{last.text} {utterance.text}".strip()
            supervised = last.supervised or utterance.supervised
            merged[-1] = Utterance("assistant", last.time, text, supervised)
        else:
            merged.append(utterance)
    out: dict[int, list[Utterance]] = {}
    for utterance in merged:
        if (index := int(utterance.time * fps)) < count:
            out.setdefault(index, []).append(utterance)
    return out


def frame_stream(
    frames: torch.Tensor,
    fps: float,
    utterances: list[Utterance],
    system_prompt: str | None,
    preamble: list[Turn] | None = None,
    tail: list[Turn] | None = None,
    timing_loss: bool = True,
) -> Stream:
    """The stream of a clip: frame ``i`` arrives at ``i / fps`` with the utterances said in its window.

    Assistant utterances of one window are joined into one reply. A silent window is supervised,
    except when an assistant utterance without text and without supervision is in it.

    :param tail: Turns of a last window with no frame of its own (after the clip).
    :param timing_loss: See :class:`~mirage.train.render.Stream`.
    """
    shown = windows(utterances, fps, len(frames))
    out = []
    for index, image in enumerate(frames):
        window = shown.get(index, [])
        users = [u for u in window if u.role == "user"]
        assert len(users) <= 1, f"two user turns at frame {index}"
        said = [u for u in window if u.role == "assistant" and u.text.strip()]
        exempt = any(
            u.role == "assistant" and not u.text.strip() and not u.supervised for u in window
        )
        supervised = any(u.supervised for u in said) if said else not exempt
        turns = [Turn("user", users[0].text.strip())] if users and users[0].text.strip() else []
        turns.append(Turn("assistant", " ".join(u.text.strip() for u in said), supervised))
        out.append(Frame(image, index / fps, turns))
    if tail:
        out[-1].turns += tail
    return Stream(system_prompt, out, preamble or [], timing_loss)


def last_window_qa(question: str, answer: str, count: int, fps: float) -> list[Utterance]:
    """One question and its answer in the window of the last frame."""
    time = (count - 0.5) / fps
    return [Utterance("user", time, question), Utterance("assistant", time, answer)]


def exempt_silences(utterances: list[Utterance], count: int, fps: float) -> list[Utterance]:
    """An exemption from the loss for the silence of every window that has no utterance."""
    taken = {int(u.time * fps) for u in utterances}
    return [
        Utterance("assistant", (index + 0.5) / fps, "", supervised=False)
        for index in range(count)
        if index not in taken
    ]


def load_exclusions(name: str) -> set[str]:
    """The ids of the training items that are on the videos of an evaluation benchmark."""
    path = Path(__file__).parent / "exclusions" / f"{name}.txt"
    return set(path.read_text().split("\n")) - {""}


def questions_after(
    video: VideoDecoder,
    start: float,
    count: int,
    pairs: list[tuple[str, str]],
    fps: float,
    max_frames: int,
    rng: random.Random,
) -> tuple[torch.Tensor, list[Utterance], list[Turn]]:
    """Frames and dialogue of a clip that is watched first and asked about after.

    Each (question, answer) pair gets a window after the clip, which shows its last frame again
    (these windows count in ``max_frames``, so the clip is cut to leave room for them). If there is
    no room for them, one pair drawn at random follows the last window instead.

    :param count: Frames of the clip.
    :return: The frames of the stream, what is said in them, and the turns after the last frame.
    """
    repeat = min(len(pairs), count)
    kept = min(count, max_frames - repeat)
    if kept <= 0:
        question, answer = pairs[int(rng.random() * len(pairs))]
        frames = decode(video, start, fps, count)
        return frames, [], [Turn("user", question), Turn("assistant", answer)]
    frames = decode(video, start, fps, kept)
    frames = frames[list(range(kept)) + [kept - 1] * repeat]
    total = kept + repeat
    said = []
    for i, (question, answer) in enumerate(pairs[-total:]):
        time = (total - min(len(pairs), total) + i + 0.5) / fps
        said += [Utterance("user", time, question), Utterance("assistant", time, answer)]
    return frames, said, []


def eval_video_keys() -> set[str]:
    """The ``<data source>/<video>`` of the LLaVA-Video videos of the evaluation benchmarks, without
    extension. A video of another corpus is matched by the end of its path."""
    return {os.path.splitext(key)[0] for key in load_exclusions("llava")}


_TAG = re.compile(r"^<image>\n")


def strip_image_tag(text: str) -> str:
    return _TAG.sub("", text)


class Retrying(Dataset):
    """A dataset whose items are built by ``build(index, rng)``, from a random generator fixed by
    ``(seed, epoch, index)``. A record that cannot be built (a video that does not decode, a window
    with nothing to say) is tried again with fresh choices, then replaced by a random record."""

    seed = 0
    epoch = 0

    def __len__(self) -> int:
        raise NotImplementedError

    def build(self, index: int, rng: random.Random) -> Stream:
        raise NotImplementedError

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __getitem__(self, index: int) -> Stream:
        rng = random.Random(f"{self.seed}/{self.epoch}/{index}")
        failure = None
        for attempt in range(ATTEMPTS):
            try:
                return self.build(index if attempt < SAME_RECORD else rng.randrange(len(self)), rng)
            except Exception as error:
                failure = error
        raise RuntimeError(f"{ATTEMPTS} attempts around record {index} failed") from failure
