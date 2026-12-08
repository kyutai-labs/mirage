"""OneStreamer-1M as streams, read from an index with one JSON line per record.

A record has prompts (user turns) and events (assistant replies), with times in seconds of its
video. A record with no time at all (a global question about the video) is shown from the start and
asked at the end, one window per question after the last frame. Any other record is shown from its
annotated range, cut to a window of at most ``max_frames`` frames that holds a question and the
reply to it.
"""

import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np

from mirage.train.render import Stream, Turn
from mirage.train.sources.prompts import dialogue_prompt
from mirage.train.sources.video import (
    Retrying,
    Utterance,
    count_frames,
    decode,
    frame_stream,
    load_exclusions,
    open_video,
    questions_after,
)

#: Records without a user prompt that are usable with the task stated before the video
NO_PROMPT_TASKS = {
    "Anomaly_Warning_oops_train_4fps.jsonl": (
        "Task: watch the video and warn the user as soon as something goes wrong, such as an "
        "accident, a fall or a mishap."
    ),
}
REPLIES = frozenset({"response", "answer", "observe", "summary"})
_LETTER = re.compile(r"^\s*(?:\([A-D]\)|[A-D][.)])\s+")
#: Margin after the last annotated event, so that its window is decoded
TAIL = 1.0
#: Times clamped to the end of the clip land this far before it, inside its last frame
CLAMP = 1e-3


class OneStreamer(Retrying):
    """The records of the index, one stream each.

    :param index_dir: The converted index, one folder per category with the shards of its sources.
    :param fps: Frame rate of the streams.
    :param max_frames: Frames of a stream, tail windows included.
    :param exclude: Sources (a path below the category folder) that are left out.
    :param seed: Seed of the random choices (window, repeated prompts, question of a global QA).
    """

    def __init__(
        self,
        index_dir: str | Path,
        fps: float = 1.0,
        max_frames: int = 400,
        exclude: tuple[str, ...] = ("MMDuet2/Continuous_description",),
        seed: int = 0,
    ) -> None:
        self.fps = fps
        self.max_frames = max_frames
        self.cap = max_frames / fps
        self.seed = seed
        index_dir = Path(index_dir)
        eval_videos = load_exclusions("onestreamer")
        shards = sorted(index_dir.rglob("*.jsonl"))
        self.shards = [s for s in shards if not _is_excluded(s, index_dir, exclude)]
        shard_ids, offsets = [], []
        for shard_id, shard in enumerate(self.shards):
            with shard.open("rb") as file:
                offset = 0
                for line in file:
                    record = json.loads(line)
                    if record["uid"] not in eval_videos and self._usable(record, shard):
                        shard_ids.append(shard_id)
                        offsets.append(offset)
                    offset += len(line)
        self.shard_ids = np.asarray(shard_ids, dtype=np.int32)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.readers: dict[str, Any] = {}

    def _usable(self, record: dict[str, Any], shard: Path) -> bool:
        if not record["prompts"] and shard.name not in NO_PROMPT_TASKS:
            return False
        if not any(e["type"] in REPLIES and e.get("text", "").strip() for e in record["events"]):
            return False
        return record.get("text_time_max") is None or record["text_time_max"] < self.cap

    def __len__(self) -> int:
        return len(self.offsets)

    def _video(self, media: dict[str, Any]):
        if media["kind"] == "file":
            return open_video(media["path"])
        if media["index"] not in self.readers:
            import wids

            self.readers[media["index"]] = wids.ShardListDataset(
                media["index"], transformations=[], localname=lambda x: x, lru_size=4
            )
        sample = self.readers[media["index"]][media["sample_id"]]
        key = next(k for k in sample if not k.endswith(".json") and not k.startswith("__"))
        data = sample[key]
        return open_video(data.read() if hasattr(data, "read") else data)

    def build(self, index: int, rng: random.Random) -> Stream:
        shard = self.shards[self.shard_ids[index]]
        with shard.open("rb") as file:
            file.seek(int(self.offsets[index]))
            record = json.loads(file.readline())
        events = [e for e in record["events"] if e["type"] in REPLIES and e.get("text", "").strip()]
        prompts, events = _dedupe(record["prompts"], events, rng)
        task = NO_PROMPT_TASKS.get(record["uid"].split(":")[0].rsplit("/", 1)[-1])
        strip_letter = "mc_options_missing" in record["flags"]
        untimed = "untimed" in record["flags"]
        if untimed:
            start, end = 0.0, self.cap
        elif record.get("text_time_max") is not None:
            start, end = 0.0, min(self.cap, _annotated_end(record, prompts, events))
        else:
            start, end = _pick_window(record, prompts, events, self.cap, rng)

        video = self._video(record["media"])
        count = count_frames(video, start, self.fps, self.max_frames, end - start)
        assert count > 0, f"{record['uid']}: no frame in [{start:.1f}, {end:.1f}]s"
        tail = []
        if untimed:
            pairs = _untimed_pairs(prompts, events, strip_letter)
            assert pairs, f"{record['uid']}: untimed record with no answered prompt"
            frames, utterances, tail = questions_after(
                video, start, count, pairs, self.fps, self.max_frames, rng
            )
        else:
            utterances = _window_turns(prompts, events, start, count / self.fps, strip_letter)
            utterances = _merge_user_turns(utterances, self.fps)
            assert any(u.role == "assistant" and u.text for u in utterances), (
                f"{record['uid']}: no assistant text inside the decoded window"
            )
            frames = decode(video, start, self.fps, count)
        return frame_stream(
            frames,
            self.fps,
            utterances,
            dialogue_prompt(),
            [Turn("user", task)] if task else [],
            tail,
        )


def _is_excluded(shard: Path, index_dir: Path, exclude: tuple[str, ...]) -> bool:
    below_category = Path(*shard.relative_to(index_dir).parts[1:]).as_posix()
    return any(below_category == e or below_category.startswith(e + "/") for e in exclude)


def _dedupe(
    prompts: list[dict], events: list[dict], rng: random.Random
) -> tuple[list[dict], list[dict]]:
    """Collapse repeated prompt text when at most one copy has replies, keeping the first or the
    last at random and pointing the replies at it. Keep all the copies when several have replies."""
    by_text: dict[str, list[int]] = {}
    for i, prompt in enumerate(prompts):
        by_text.setdefault(prompt["text"].strip(), []).append(i)
    keep: set[int] = set()
    alias: dict[Any, Any] = {}
    replied = {e.get("prompt_id") for e in events}
    for indices in by_text.values():
        if sum(prompts[i]["id"] in replied for i in indices) >= 2:
            keep.update(indices)
            continue
        kept = indices[0] if rng.random() < 0.5 else indices[-1]
        keep.add(kept)
        alias.update({prompts[i]["id"]: prompts[kept]["id"] for i in indices})
    events = [
        {**e, "prompt_id": alias[e["prompt_id"]]} if e.get("prompt_id") in alias else e
        for e in events
    ]
    return [p for i, p in enumerate(prompts) if i in keep], events


def _annotated_end(record: dict, prompts: list[dict], events: list[dict]) -> float:
    times = [p["t"] for p in prompts if p["t"] is not None]
    times += [e["t"] for e in events if e.get("t") is not None]
    end = max(times) + TAIL if times else 0.0
    if record.get("observed"):
        end = max(end, max(b for _, b in record["observed"]))
    return end


def _pick_window(
    record: dict, prompts: list[dict], events: list[dict], cap: float, rng: random.Random
) -> tuple[float, float]:
    """The window inside the annotated range that holds a question and its reply."""
    low = min(a for a, _ in record["observed"]) if record.get("observed") else 0.0
    high = _annotated_end(record, prompts, events)
    if high - low <= cap:
        return low, high
    pairs = [
        (p["t"], e["t"])
        for p in prompts
        for e in events
        if p["t"] is not None
        and e.get("t") is not None
        and e.get("prompt_id") == p["id"]
        and low <= p["t"] <= e["t"]
    ]
    pairs = [(q, a) for q, a in pairs if a - q < cap - TAIL]
    if pairs:
        q, a = pairs[int(rng.random() * len(pairs))]
        earliest = max(low, a + TAIL - cap)
        latest = min(q, high - cap)
        start = earliest + rng.random() * max(0.0, latest - earliest)
    else:
        start = low + rng.random() * (high - cap - low)
    return start, start + cap


def _window_turns(
    prompts: list[dict], events: list[dict], start: float, length: float, strip_letter: bool
) -> list[Utterance]:
    """What is said inside ``[start, start + length)``, in clip time.

    A prompt asked before the window whose replies fall inside it is asked again at its start; the
    replies to other prompts are dropped. Times up to ``TAIL`` past the end are clamped to the last
    frame: the final answer is often stamped at the very end of the annotated range.
    """
    end = start + length

    def inside(t: float | None) -> bool:
        return t is not None and start <= t < end + TAIL

    def relative(t: float) -> float:
        return min(t - start, length - CLAMP)

    replied = {e.get("prompt_id") for e in events if inside(e.get("t"))}
    said: list[Utterance] = []
    live: set[Any] = set()
    for prompt in prompts:
        if inside(prompt["t"]):
            said.append(Utterance("user", relative(prompt["t"]), prompt["text"].strip()))
            live.add(prompt["id"])
        elif prompt["t"] is not None and prompt["t"] < start and prompt["id"] in replied:
            said.append(Utterance("user", 0.0, prompt["text"].strip()))
            live.add(prompt["id"])
    for event in events:
        if not inside(event.get("t")):
            continue
        if event.get("prompt_id") is not None and event["prompt_id"] not in live and prompts:
            continue
        text = event["text"].strip()
        if strip_letter:
            text = _LETTER.sub("", text)
        said.append(Utterance("assistant", relative(event["t"]), text))
    return sorted(said, key=lambda u: (u.time, u.role != "user"))


def _untimed_pairs(
    prompts: list[dict], events: list[dict], strip_letter: bool
) -> list[tuple[str, str]]:
    """The (question, answer) pairs of an untimed record. If no answer points at a prompt, the
    first prompt with the first answer."""
    pairs = []
    for prompt in prompts:
        answers = [e for e in events if e.get("prompt_id") == prompt["id"]]
        if answers:
            pairs.append((prompt["text"].strip(), " ".join(e["text"].strip() for e in answers)))
    if not pairs and prompts and events:
        pairs = [(prompts[0]["text"].strip(), events[0]["text"].strip())]
    return [(q, _LETTER.sub("", a) if strip_letter else a) for q, a in pairs]


def _merge_user_turns(said: list[Utterance], fps: float) -> list[Utterance]:
    """Merge the user turns that fall in the same window (a window has one)."""
    out: list[Utterance] = []
    for utterance in said:
        previous = next((u for u in reversed(out) if u.role == "user"), None)
        if (
            utterance.role == "user"
            and previous is not None
            and int(previous.time * fps) == int(utterance.time * fps)
        ):
            previous.text = f"{previous.text}\n{utterance.text}"
        else:
            out.append(Utterance(utterance.role, utterance.time, utterance.text))
    return out
