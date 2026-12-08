"""TimeLens2-93K as streams of two kinds, alerts and temporal grounding.

Each video has queries: sentences with the spans of the video where they hold.

* An **alert** asks to be told when the query happens, some seconds before an onset of it. A short
  reply follows each onset, and the window goes on past the last reply, so that silence is
  supervised before and after. Spans closer than ``MERGE_GAP`` are one occurrence, and no onset is
  shown without its reply. The silence is not trained on the onset frame and the 3 before it,
  since the labels are whole seconds and an onset is sometimes seen a few seconds late.
* A **grounding** question is asked at the last frame about a window that shows exactly one span of
  the query, and answered with the start and end of that span in the time of the clip.
"""

import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from mirage.stream import format_timestamp
from mirage.train.render import Stream
from mirage.train.sources.grounding import as_sentence, varied_grounding
from mirage.train.sources.prompts import dialogue_prompt
from mirage.train.sources.video import (
    Retrying,
    Utterance,
    decode_at,
    frame_stream,
    last_window_qa,
    load_exclusions,
    open_video,
)

MIN_WORDS = 8
MERGE_GAP = 3
REPLY_DELAY = 1
MIN_GAP = 2
MAX_LEAD_IN = 30
MIN_TAIL = 5
# Silence is not trained on the onset frame and the 3 before it: labels are whole seconds and a visual
# check of 40 alert windows found onsets 1-5 s late in 9 of them
ONSET_EXEMPT = 3
END_MARGIN = 0.5

_COMPLETION = re.compile(
    r"\b(?:finish\w*|complet\w*|conclu\w*|over|end|ends|ended|ending|done|"
    r"finali[sz]\w*|ready|after|afterwards?|final|finally|until|stops?|stopped)\b",
    re.I,
)
_POSITION = re.compile(
    r"\b(?:video|clip|footage|segment)\s+(?:begins|opens|starts|ends|concludes|closes|finishes|fades|wraps)\b|"
    r"\b(?:begins|opens|starts|ends|concludes|closes)\s+(?:the|this)\s+(?:video|clip)\b|"
    r"\bat the (?:very )?(?:start|beginning|end) of the (?:video|clip)\b|"
    r"\b(?:intro|outro|end screen|end card)\b|"
    r"\b(?:final|closing|opening)\s+(?:shot|scene|frame|screen)\b|"
    r"\bthanks for watching\b|\bsubscribe\b",
    re.I,
)
_LEADING = re.compile(
    r"^(?:the|this)\s+(?:video|clip|footage)\s+"
    r"(?:shows|displays|features|depicts|presents|contains)\s+",
    re.I,
)
# Speech is not visible in a silent stream, so "the presenter explains ..." has no visual onset to alert on.
_SPEECH = re.compile(
    r"\b(?:speak|speaks|speaking|talk|talks|talking|discuss|discusses|discussing|explain|explains|"
    r"explaining|describe|describes|describing|interview\w*|address|addresses|addressing|narrat\w*|"
    r"mention\w*|says|said|saying|asks|answers|comments|introduc\w*|lectur\w*)\b",
    re.I,
)

#: The wordings of the evaluation of grounding
NATIVE_WORDINGS = (
    "When was {subject} on screen?",
    "During what time range was {subject} on screen?",
    "From when to when did the stream show {subject}?",
)

WHEN = (
    'Give me a shout when this happens: "{q}"',
    'Speak up the moment you see this: "{q}"',
    'Flag it when this comes up: "{q}"',
    'Call it out when this starts: "{q}"',
    'Tell me the instant this happens: "{q}"',
    'Watch for this and say so when it starts: "{q}"',
)
EACH_TIME = (
    'Give me a shout each time this happens: "{q}"',
    'Speak up every time you see this: "{q}"',
    'Flag it each time this comes up: "{q}"',
    'Call it out every time this starts: "{q}"',
    'Tell me each time this happens: "{q}"',
    'Watch for this and say so every time it starts: "{q}"',
)
REPLIES = ("Now.", "There it is.", "It's happening now.", "It's starting now.", "Here it is.")


@dataclass(frozen=True)
class AlertPlan:
    """An alert window of ``n`` frames from the second ``w0``, with the second of the question and
    those of the onsets and of the replies that follow them."""

    w0: int
    n: int
    q: int
    replies: tuple[int, ...]
    onsets: tuple[int, ...]


@dataclass(frozen=True)
class GroundingPlan:
    """A grounding window of ``n`` frames from the second ``w0``, showing the span ``start..end``."""

    w0: int
    n: int
    start: float
    end: float


@dataclass(frozen=True)
class Query:
    """A sentence and the spans of the video (in seconds) where it holds."""

    text: str
    spans: tuple[tuple[float, float], ...]
    index: int


@dataclass(frozen=True)
class Entry:
    """A video and the queries that can be asked about it."""

    video_id: str
    path: Path
    queries: tuple[Query, ...]


def _last_ok(spans: list[tuple[float, float]], stream_end: float) -> int:
    last_ok = math.floor(stream_end - END_MARGIN)
    later_starts = [start for start, _ in spans if start >= last_ok]
    return min(last_ok, math.floor(min(later_starts)) - 1) if later_starts else last_ok


def _clamp_spans(
    spans: list[tuple[float, float]], stream_end: float
) -> tuple[list[tuple[float, float]], int]:
    last_ok = _last_ok(spans, stream_end)
    clamped = sorted((s, min(e, last_ok)) for s, e in spans if min(e, last_ok) > s)
    return clamped, last_ok


def _merge_occurrences(spans: list[tuple[float, float]]) -> list[list[float]]:
    occurrences: list[list[float]] = []
    for start, end in sorted(spans):
        if occurrences and start - occurrences[-1][1] < MERGE_GAP:
            occurrences[-1][1] = max(occurrences[-1][1], end)
        else:
            occurrences.append([start, end])
    return occurrences


def _alert_candidates(occurrences: list[list[float]], last_ok: float) -> list[int]:
    candidates = []
    for k, (start, _) in enumerate(occurrences):
        prev_end = occurrences[k - 1][1] if k else None
        q_min = prev_end + 2 if prev_end is not None else 0
        if start - q_min >= MIN_GAP and start + REPLY_DELAY + MIN_TAIL <= last_ok:
            candidates.append(k)
    return candidates


def plan_alert(
    spans: list[tuple[float, float]],
    stream_end: float,
    cap_s: float,
    fps: float,
    rng: random.Random,
) -> AlertPlan | None:
    """Plan an alert window with no visible occurrence lacking a reply."""
    raw, last_ok = _clamp_spans(spans, stream_end)
    occurrences = _merge_occurrences(raw)
    candidates = _alert_candidates(occurrences, last_ok)
    if not candidates:
        return None
    k = candidates[rng.randint(0, len(candidates) - 1)]
    start = occurrences[k][0]
    prev_end = occurrences[k - 1][1] if k else None
    q_min = prev_end + 2 if prev_end is not None else 0
    u = 0 if rng.random() < 0.5 else rng.randint(1, MAX_LEAD_IN)
    g_max = min(start - q_min, cap_s - REPLY_DELAY - MIN_TAIL - 1 - u)
    if g_max < MIN_GAP:
        u = 0
        g_max = min(start - q_min, cap_s - REPLY_DELAY - MIN_TAIL - 1)
    if g_max < MIN_GAP:
        return None
    gap = math.exp(rng.uniform(math.log(MIN_GAP), math.log(g_max)))
    q = max(math.ceil(q_min), math.floor(start) - math.ceil(gap))
    w0 = max(q - u, math.floor(prev_end) + 1 if prev_end is not None else 0)
    high = min(math.floor(w0 + cap_s - 1), last_ok)
    low = math.ceil(start + REPLY_DELAY + MIN_TAIL)
    if low > high:
        return None
    last = rng.randint(low, high)
    replies = [math.floor(start + REPLY_DELAY)]
    onsets = [math.floor(start)]
    for later_start, _ in occurrences[k + 1 :]:
        if later_start - ONSET_EXEMPT > last:  # its noisy-onset frames stay outside the window
            break
        if later_start + REPLY_DELAY + MIN_TAIL <= last:
            replies.append(math.floor(later_start + REPLY_DELAY))
            onsets.append(math.floor(later_start))
        else:
            last = math.floor(later_start - ONSET_EXEMPT - 1)
            if last < replies[-1] + MIN_TAIL:
                return None
            break
    n = int((last - w0) * fps) + 1
    return AlertPlan(w0, n, q, tuple(replies), tuple(onsets))


def plan_grounding(
    spans: list[tuple[float, float]],
    stream_end: float,
    cap_s: float,
    fps: float,
    rng: random.Random,
) -> GroundingPlan | None:
    """Plan a window containing exactly one raw occurrence."""
    spans, last_ok = _clamp_spans(spans, stream_end)
    candidates = [k for k, (start, end) in enumerate(spans) if end - start <= cap_s - 2]
    while candidates:
        k = candidates.pop(rng.randint(0, len(candidates) - 1))
        start, end = spans[k]
        lo = spans[k - 1][1] + 1 if k else 0
        hi = spans[k + 1][0] - 1 if k + 1 < len(spans) else last_ok
        w_lo = math.ceil(max(lo, end - (cap_s - 1)))
        w_hi = math.floor(start)
        if w_lo > w_hi:
            continue
        w0 = rng.randint(w_lo, w_hi)
        last_lo = math.ceil(end)
        last_hi = math.floor(min(hi, w0 + cap_s - 1))
        if last_lo > last_hi:
            continue
        last = rng.randint(last_lo, last_hi)
        n = int((last - w0) * fps) + 1
        return GroundingPlan(w0, n, start, end)
    return None


def _ascii_enough(text: str) -> bool:
    letters = [char for char in text if char.isalpha()]
    return not letters or sum(char.isascii() for char in letters) / len(letters) >= 0.9


def _clean(text: str) -> str:
    return _LEADING.sub("", text.strip()).rstrip(".")


class TimeLens2(Retrying):
    """One alert or grounding stream per video, planned at random.

    :param annotations: The raw annotations of TimeLens2-93K, one JSON object per line.
    :param videos: The folder of the videos, named by their id.
    :param fps: Frame rate of the streams.
    :param max_frames: Frames of a stream.
    :param alert_fraction: Share of the streams that are alerts.
    :param seed: Seed of the random choices.
    """

    #: Share of the grounding questions in varied wordings, and of those that write the answer out
    VARIETY = 0.5
    PROMPTING = 0.5

    def __init__(
        self,
        annotations: str | Path,
        videos: str | Path,
        fps: float = 1.0,
        max_frames: int = 400,
        alert_fraction: float = 0.5,
        seed: int = 0,
    ) -> None:
        assert fps >= 1
        self.fps = fps
        self.cap = max_frames / fps
        self.alert_fraction = alert_fraction
        self.seed = seed
        rows = [json.loads(line) for line in Path(annotations).open()]
        eval_videos = load_exclusions("timelens2")
        # How often each word starts a query and is inside one: a first word that is mostly
        # lower case in the middle of queries is lower-cased when the query follows a clause
        self.non_initial: Counter[str] = Counter()
        for row in rows:
            for annotation in row["annotations"]:
                self.non_initial.update(annotation["text"].split()[1:])
        self.alerts: list[Entry] = []
        self.groundings: list[Entry] = []
        for row in rows:
            if row["video_id"] in eval_videos:
                continue
            grounding, alerts = [], []
            for index, annotation in enumerate(row["annotations"]):
                text = _clean(annotation["text"])
                spans = tuple(
                    (float(start), float(end))
                    for start, end in annotation["timestamps"]
                    if end > start
                )
                if (
                    not spans
                    or len(text.split()) < MIN_WORDS
                    or not _ascii_enough(text)
                    or _POSITION.search(text)
                ):
                    continue
                query = Query(text, spans, index)
                grounding.append(query)
                if (
                    not _COMPLETION.search(text)
                    and not _SPEECH.search(text)
                    and _alert_candidates(_merge_occurrences(list(spans)), float("inf"))
                ):
                    alerts.append(query)
            path = Path(videos) / f"{row['video_id']}.mp4"
            if grounding:
                self.groundings.append(Entry(row["video_id"], path, tuple(grounding)))
            if alerts:
                self.alerts.append(Entry(row["video_id"], path, tuple(alerts)))
        self.length = len({entry.path for entry in self.alerts + self.groundings})

    def __len__(self) -> int:
        return self.length

    def _clause(self, text: str) -> str:
        first = text.split(maxsplit=1)[0]
        if (
            first != "I"
            and (len(first) == 1 or not first.isupper())  # keep acronyms such as "NASA"
            and self.non_initial[first.lower()] > self.non_initial[first]
        ):
            text = first.lower() + text[len(first) :]
        return text

    def build(self, index: int, rng: random.Random) -> Stream:
        alert = rng.random() < self.alert_fraction
        entries = self.alerts if alert else self.groundings
        entry = entries[index * len(entries) // len(self)]
        query = rng.choice(entry.queries)
        video = open_video(entry.path)
        stream_end = video.metadata.end_stream_seconds
        assert stream_end is not None
        if alert:
            plan = plan_alert(list(query.spans), stream_end, self.cap, self.fps, rng)
            assert plan is not None, f"{entry.video_id}:{query.index}: no alert window"
            said = self._alert(plan, query, rng)
        else:
            plan = plan_grounding(list(query.spans), stream_end, self.cap, self.fps, rng)
            assert plan is not None, f"{entry.video_id}:{query.index}: no grounding window"
            said = self._grounding(plan, query, rng)
        frames = decode_at(video, [plan.w0 + i / self.fps for i in range(plan.n)])
        return frame_stream(frames, self.fps, said, dialogue_prompt())

    def _alert(self, plan: AlertPlan, query: Query, rng: random.Random) -> list[Utterance]:
        templates = EACH_TIME if len(plan.replies) >= 2 or rng.random() >= 0.5 else WHEN
        prompt = rng.choice(templates).format(q=query.text)
        said = [Utterance("user", plan.q - plan.w0, prompt)]
        for onset, reply in zip(plan.onsets, plan.replies, strict=True):
            first = int((onset - ONSET_EXEMPT - plan.w0) * self.fps)
            last = int((onset - plan.w0) * self.fps)
            said += [
                Utterance("assistant", i / self.fps, "", supervised=False)
                for i in range(max(0, first), last + 1)
                if i / self.fps > plan.q - plan.w0
            ]
            said.append(Utterance("assistant", reply - plan.w0, rng.choice(REPLIES)))
        return sorted(said, key=lambda u: (u.time, u.role != "user"))

    def _grounding(self, plan: GroundingPlan, query: Query, rng: random.Random) -> list[Utterance]:
        start, end = plan.start - plan.w0, plan.end - plan.w0
        if rng.random() < self.VARIETY:
            question, answer = varied_grounding(
                rng,
                "the scene showing " + self._clause(query.text),
                as_sentence(query.text),
                start,
                end,
                NATIVE_WORDINGS,
                self.PROMPTING,
            )
        else:
            answer = f"From {format_timestamp(start)} to {format_timestamp(end)}."
            question = NATIVE_WORDINGS[1].format(
                subject="the scene showing " + self._clause(query.text)
            )
        return last_window_qa(question, answer, plan.n, self.fps)
