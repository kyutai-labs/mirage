"""From a benchmark query to the stream a model is shown.

Every benchmark is a stream at 1 FPS, each frame resized to at most 448² pixels with its aspect
ratio kept, and no cap on their number. A query (one line of a ``queries/<cell>.jsonl`` file)
gives the video (relative to the videos folder of its benchmark, see :mod:`eval.cells`), the user
turns with their arrival time ``t`` (``-1`` for "at the end of the video"), and how they are
driven (see :mod:`eval.drives`). Optional fields:

* ``stream_until``: the stream stops there (RIVER: nothing later can be scored);
* ``clip_start`` / ``clip_end``: the stream shows this segment only, and its clock starts at 0;
* ``frames_dir`` / ``frame_pattern`` / ``frames_fps``: the video is a folder of frames (MVBench).

The frames of a stream are decoded and preprocessed 64 at a time, so only their preprocessed
form is ever kept in memory.
"""

import bisect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from torchcodec.decoders import VideoDecoder
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms.functional import pil_to_tensor

from eval.grid import grid_second

FPS = 1.0
#: The stream stops this long before the end of the video, whose last frames may not decode
END_MARGIN = 0.5
DECODE_WINDOW = 64


@dataclass
class Turn:
    """A user turn, delivered with frame ``frame``; ``answer`` is a teacher-forced reply."""

    frame: int
    prompt: str
    answer: str | None = None


@dataclass
class Stream:
    """Preprocessed frames, the time shown with each, and the user turns.

    :param times: The timestamp rendered with each frame (seconds from the start of the stream).
    :param video_times: The time of each frame in the video, for the timing of replies (the
        timestamp of the decoded frame, which is a few milliseconds before the second asked).
    :param grid_times: The second of the 1 FPS grid each frame was asked at, where it differs
        from ``video_times`` (``None``: it does not).
    """

    sample_id: str
    drive: str
    frames: list[torch.Tensor]
    times: list[float]
    video_times: list[float]
    turns: list[Turn]
    grid_times: list[float] | None = None


def load_queries(
    path: str | Path, videos: str | Path, shard: int = 0, num_shards: int = 1
) -> list[dict[str, Any]]:
    """The queries of one shard; queries on the same video stay in the same shard.

    :param videos: The folder of the videos of the benchmark, which ``video_path`` and
        ``frames_dir`` are relative to; the queries returned hold the full paths.
    """
    queries = [json.loads(line) for line in open(path)]
    groups: dict[str, list[dict[str, Any]]] = {}
    for query in queries:
        groups.setdefault(
            query.get("video_path") or query.get("frames_dir") or query["sample_id"], []
        ).append(query)
        for key in ("video_path", "frames_dir"):
            if key in query:
                query[key] = str(Path(videos) / query[key])
    return [q for group in list(groups.values())[shard::num_shards] for q in group]


def uniform_grid(start: float, end: float) -> list[float]:
    """Frame times over ``[start, end]`` at :data:`FPS`, both ends included."""
    return [start + i / FPS for i in range(int((max(end, start) - start) * FPS) + 1)]


def stream_end(decoder: VideoDecoder) -> float:
    """The end of the video stream, in seconds: the container's, or the end implied by the number
    of frames when that is earlier (VFR and WebM containers often report an inflated end, past the
    last frame that decodes)."""
    metadata = decoder.metadata
    end = metadata.end_stream_seconds
    if metadata.num_frames and metadata.average_fps:
        begin = metadata.begin_stream_seconds or 0.0
        end = min(end, begin + metadata.num_frames / metadata.average_fps)
    return end


#: What torchcodec before 0.8 says of a video whose end or number of frames it cannot tell
UNKNOWN = ("maximum pts value in seconds is unknown", "number of frames is unknown")


def open_decoder(path: str, seek_mode: str) -> VideoDecoder:
    """The decoder of a video. With the approximate seek mode, torchcodec before 0.8 cannot tell
    the end or the number of frames of some videos (the ``ValueError`` of :func:`stream_end`):
    they are opened in the exact mode, which scans them."""
    try:
        decoder = VideoDecoder(path, seek_mode=seek_mode)
        stream_end(decoder)
    except ValueError as error:
        if not any(message in str(error) for message in UNKNOWN):
            raise
        decoder = VideoDecoder(path, seek_mode="exact")
    return decoder


#: What torchcodec 0.7 says when the header of a video claims more frames than it has
NO_MORE_FRAMES = "no more frames left to decode"


def decode_video(
    path: str,
    seek_mode: str,
    times_of: Callable[[VideoDecoder], list[float]],
    preprocess: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[list[torch.Tensor], list[float], list[float]]:
    """Decode and preprocess the frames of a video at the times ``times_of(decoder)`` asks for;
    returns them with their pts and the times. With the approximate seek mode, torchcodec 0.7 can
    run out of frames before the end its header claims: the video is then decoded in the exact
    mode, which scans it."""
    decoder = open_decoder(path, seek_mode)
    try:
        times = times_of(decoder)
        frames, pts = _decode(decoder, times, preprocess)
    except RuntimeError as error:
        if seek_mode == "exact" or NO_MORE_FRAMES not in str(error):
            raise
        decoder = VideoDecoder(path, seek_mode="exact")
        times = times_of(decoder)
        frames, pts = _decode(decoder, times, preprocess)
    return frames, pts, times


def _decode(
    decoder: VideoDecoder, times: list[float], preprocess: Callable[[torch.Tensor], torch.Tensor]
) -> tuple[list[torch.Tensor], list[float]]:
    """Decode and preprocess the frames shown at ``times``; returns them with their pts."""
    metadata = decoder.metadata
    first = (metadata.begin_stream_seconds or 0.0) + 1e-3
    last = stream_end(decoder) - 1e-3
    frames, pts = [], []
    for lo in range(0, len(times), DECODE_WINDOW):
        window = [min(max(t, first), last) for t in times[lo : lo + DECODE_WINDOW]]
        batch = decoder.get_frames_played_at(window)
        frames += [preprocess(frame) for frame in batch.data]
        pts += batch.pts_seconds.tolist()
    return frames, pts


def matrix_stream(
    query: dict[str, Any], preprocess: Callable[[torch.Tensor], torch.Tensor], seek_mode: str
) -> Stream:
    """The stream of a query of the evaluation matrix (every cell but StreamingBench proactive)."""
    drive = query["drive"]
    if "clip_start" in query:
        # A segment of the video, shown from 0
        start, end = float(query["clip_start"]), float(query["clip_end"])
        times = uniform_grid(start, end + 1e-6)
        if "frames_dir" in query:
            fps = float(query["frames_fps"])
            files = [
                Path(query["frames_dir"]) / (query["frame_pattern"] % max(1, round(t * fps)))
                for t in times
            ]
            frames = [preprocess(decode_image(str(f), mode=ImageReadMode.RGB)) for f in files]
        else:
            frames, _, _ = decode_video(query["video_path"], seek_mode, lambda _: times, preprocess)
        shown = [t - times[0] for t in times[: len(frames)]]
        video_times = times[: len(frames)]
        grid_times = None
    else:
        turn_end = max(float(turn["t"]) for turn in query["user_turns"])

        def stream_grid(decoder: VideoDecoder) -> list[float]:
            end = stream_end(decoder) - END_MARGIN
            if drive in ("prompted", "sequential") and turn_end >= 0:
                end = min(end, turn_end)
            if query.get("stream_until") is not None:
                end = min(end, float(query["stream_until"]))
            return uniform_grid(0.0, end)

        frames, pts, _ = decode_video(query["video_path"], seek_mode, stream_grid, preprocess)
        shown, video_times, grid_times = pts, pts, [grid_second(t) for t in pts]

    turns = sorted(query["user_turns"], key=lambda turn: float(turn["t"]))
    last = len(frames) - 1
    if drive == "proactive":
        # Each turn arrives with the last frame shown by its time
        placed = [
            Turn(
                min(max(bisect.bisect_right(shown, float(turn["t"])) - 1, 0), last), turn["prompt"]
            )
            for turn in turns
        ]
    elif drive == "prompted":
        assert len(turns) == 1, "a prompted query asks one question, on the last frame"
        placed = [Turn(last, turns[0]["prompt"])]
    else:
        placed = _sequential_turns(turns, video_times, last)
    return Stream(str(query["sample_id"]), drive, frames, shown, video_times, placed, grid_times)


def image_stream(
    query: dict[str, Any], dataset: Any, preprocess: Callable[[torch.Tensor], torch.Tensor]
) -> Stream:
    """The stream of an image benchmark: one frame, with the question on it.

    :param dataset: The HuggingFace dataset of the benchmark, whose row ``query["image"]`` is shown.
    """
    image = dataset[int(query["image"])]["image"].convert("RGB")
    frame = preprocess(pil_to_tensor(image))
    (turn,) = query["user_turns"]
    return Stream(
        str(query["sample_id"]), query["drive"], [frame], [0.0], [0.0], [Turn(0, turn["prompt"])]
    )


def _sequential_turns(turns: list[dict[str, Any]], times: list[float], last: int) -> list[Turn]:
    """StreamingBench sequential QA: earlier questions come with their gold answers, at the first
    frame shown after their time (one per frame, before the last); the last one is asked on the
    last frame."""
    *context, current = turns
    assert last >= len(context), "every context question needs its own frame"
    placed, next_free = [], 0
    for turn in context:
        frame = next((i for i, t in enumerate(times) if t >= float(turn["t"])), last)
        frame = min(max(frame, next_free), last - 1)
        placed.append(Turn(frame, turn["prompt"], turn["answer"]))
        next_free = frame + 1
    return placed + [Turn(last, current["prompt"])]


def streamingbench_proactive_stream(
    question: dict[str, Any], preprocess: Callable[[torch.Tensor], torch.Tensor], seek_mode: str
) -> Stream:
    """StreamingBench proactive output, as StreamingBench poses it.

    The stream shows the clip ``[clip_start, clip_end)`` at 1 FPS, its clock starting at 0. The
    instruction arrives at the frame proportional to its time in the clip. Replies are timed in
    video seconds.

    :param question: A row of :func:`streamingbench_proactive_questions`.
    """
    start = question["clip_start"]

    def clip_times(decoder: VideoDecoder) -> list[float]:
        # The container's end (a time past the last frame decodes as the last frame, see _decode)
        duration = min(question["clip_end"] - start, decoder.metadata.end_stream_seconds - start)
        return [start + i / FPS for i in range(int(duration * FPS))]

    frames, pts, _ = decode_video(question["video_path"], seek_mode, clip_times, preprocess)
    offset = max(0.0, question["time"] - start)
    instruction = min(round(offset / (question["clip_end"] - start) * len(frames)), len(frames) - 1)
    return Stream(
        question["sample_id"],
        "proactive",
        frames,
        [t - start for t in pts],
        [start + i / FPS for i in range(len(frames))],
        [Turn(instruction, question["question"])],
    )


def _seconds(timestamp: str) -> int:
    return sum(int(x) * 60**i for i, x in enumerate(reversed(timestamp.split(":"))))


def streamingbench_proactive_questions(
    annotations: str | Path, videos: str | Path
) -> list[dict[str, Any]]:
    """The 250 StreamingBench proactive-output questions (``questions_proactive.json``).

    The clip of each question is widened to contain its instruction and its event (plus 5 s): the
    record's own window misses one of them on 70 of the 250 questions.

    :param videos: The folder of the StreamingBench videos.
    """
    questions = []
    for item in json.loads(Path(annotations).read_text()):
        start, end = (_seconds(s) for s in item["time"].strip("[]").split(" - "))
        path = Path(item["video_path"])
        # The videos on disk are named <sample>_Proactive_Output_<range>.mp4
        (video,) = Path(videos).glob("_".join(path.name.split("_")[:2]) + "_Proactive_Output*.mp4")
        for q in item["questions"]:
            time, gt_time = _seconds(q["time_stamp"]), _seconds(q["ground_truth_time_stamp"])
            questions.append(
                dict(
                    sample_id=f"{path.stem}/{q['time_stamp']}/{q['ground_truth_time_stamp']}",
                    video_path=str(video),
                    clip_start=min(start, time),
                    clip_end=max(end, gt_time + 5),
                    time=time,
                    question=q["question"],
                    gt_time=gt_time,
                    gt_output=q["ground_truth_output"],
                )
            )
    return questions
