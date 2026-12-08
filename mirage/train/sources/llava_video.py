"""LLaVA-Video-178K as streams: the video is watched without a word, then one of its questions
is asked and answered (see :func:`~mirage.train.sources.video.questions_after`).

Only the decisions on the question and its answer are what the stream teaches: the silence of the
other windows is left out of the loss.
"""

import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mirage.train.render import Stream
from mirage.train.sources.prompts import prompt
from mirage.train.sources.video import (
    Retrying,
    count_frames,
    eval_video_keys,
    exempt_silences,
    frame_stream,
    open_video,
    questions_after,
    strip_image_tag,
    video_start,
)

DURATIONS = ("0_30_s", "30_60_s", "1_2_m", "2_3_m")
SOURCES = ("academic_v0_1", "youtube_v0_1", "nextqa", "activitynetqa", "perceptiontest")
#: Videos that do not decode
CORRUPTED = {
    "30_60_s_youtube_v0_1/liwei_youtube_videos/videos/youtube_video_2024/ytb_FwoZBsssEXg.mp4",
    "30_60_s_youtube_v0_1/liwei_youtube_videos/videos/youtube_video_2024/ytb_93RkWNK3BZc.mp4",
}


class LlavaVideo(Retrying):
    """The questions of LLaVA-Video-178K, short answer and multiple choice.

    :param root: The ``llava_video_178k`` folder.
    :param sources: The subsets to read, ``("perceptiontest",)`` for the PerceptionTest ones only.
    :param fps: Frame rate of the streams.
    :param max_frames: Frames of a stream, with the windows of the question.
    :param seed: Seed of the random choices.
    """

    def __init__(
        self,
        root: str | Path,
        sources: tuple[str, ...] = SOURCES,
        fps: float = 1.0,
        max_frames: int = 400,
        seed: int = 0,
    ) -> None:
        self.root = Path(root)
        self.fps = fps
        self.max_frames = max_frames
        self.seed = seed
        self.system_prompt = prompt("qa")
        records = []
        for duration in DURATIONS:
            for source in sources:
                name = f"{duration}_{source}"
                if not (self.root / name).is_dir():
                    continue
                for file in sorted((self.root / name).iterdir()):
                    kind = re.match(
                        rf"{name.replace('_v0_1', '')}_([a-z]+)_.*.json",
                        file.name.replace("_v0_1", ""),
                    )
                    if kind is not None and kind.group(1) in {"mc", "oe"}:
                        records += json.loads(file.read_text())
        eval_videos = eval_video_keys()
        records = [
            r
            for r in records
            if os.path.splitext(os.path.join(r["data_source"], r["video"]))[0] not in eval_videos
        ]
        with ThreadPoolExecutor() as pool:
            exists = pool.map(self._usable, records)
        self.records = [r for r, ok in zip(records, exists) if ok]

    def _usable(self, record: dict) -> bool:
        path = os.path.join(record["data_source"], record["video"])
        return (self.root / path).exists() and path not in CORRUPTED

    def __len__(self) -> int:
        return len(self.records)

    def build(self, index: int, rng: random.Random) -> Stream:
        record = self.records[index]
        video = open_video(self.root / record["data_source"] / record["video"])
        count = count_frames(video, video_start(video), self.fps, self.max_frames)
        pairs = []
        conversation = record["conversations"]
        for human, gpt in zip(conversation[0::2], conversation[1::2]):
            question = strip_image_tag(human["value"]).strip()
            answer = gpt["value"].strip()
            if human["from"] == "human" and gpt["from"] == "gpt" and question and answer:
                pairs.append((question, answer))
        assert pairs, f"{record['id']} has no question with an answer"
        frames, said, tail = questions_after(
            video, video_start(video), count, pairs, self.fps, self.max_frames, rng
        )
        said += exempt_silences(said, len(frames), self.fps)
        return frame_stream(frames, self.fps, said, self.system_prompt, tail=tail)
