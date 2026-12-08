"""OneStreamer-4B, driven through the streaming session of its authors.

* Weights: ``MCG-NJU/OneStreamer-4B``, revision ``fba29e66908b424877951fa8de46459537c8aa23``
  (Apache 2.0; the third-party data it was trained on keeps its own terms), bf16, flash-attention
  2. They are read from the HF cache (``HF_HOME``), or from ``MIRAGE_ONESTREAMER`` if that
  names a local copy.
* Upstream code (Apache 2.0): ``Eval/Proactive_Eval/shared/inference_fast.py`` of
  https://github.com/MCG-NJU/OneStreamer at ``338e5fe``, a clone whose ``Eval/Proactive_Eval``
  directory is named by ``ONESTREAMER_HARNESS`` (required). Its ``Qwen3VLStreamEngine.infer`` (chat
  template, generation, decoding) and its ``SYSTEM`` prompt are used unmodified. Environment:
  ``onestreamer.requirements.txt``.
* System prompt: the generic ``SYSTEM`` of the authors, the same on every benchmark.
* Layout: the authors' proactive session, as in their ProactiveVideoQA and OmniMMI-PA evaluations.
  One round per frame, its user content ``"<turns>\\n<Ts-Us>\\n<image>"``; rounds before the first
  user turn are silent (``</Silence>``, written in and not generated); a reply is an answer only if
  it starts with ``</Response>``. A forced answer bans ``</Silence>`` and ``</Standby>``.
* Memory: the last 32 rounds (the authors' 1 fps setting). When a round slides out of the window,
  its user turns are carried on the first round still in it.

Differences from the authors' driver and from the protocol:

* A frame is shown at the whole second of its grid (not the decoded timestamp), and the frame is
  fitted to 448 x 448 pixels, the protocol's budget, rather than to their decoder's size.
* A reply is cut at ``max_new_tokens`` as the protocol's cell gives it (the authors used 128).
* The carry-over of user turns above, which their trim does not do: a mid-stream instruction would
  otherwise be forgotten after 32 s.
* The caption-memory pipeline of the authors (``+ captions``) is not here: it reads the video at
  4 fps, which the frames of a stream do not carry.
* Emissions on OmniMMI PA: 9.1 per row on average, against 6.3 in the paper's predictions. The
  paper's predictions stop at the 10th emission and no row there has more; this driver does not
  stop, so 61 rows have 11 to 59 emissions. Truncating ours at 10 leaves the score at 34.50, so the
  extra emissions do not change the headline. The cause is the protocol's stop, which the shared
  drive in ``eval/drives.py`` does not apply; the 20-token cap is not the cause, since the reply
  lengths match (67 vs 62 characters on average). Not verified on the other cells.
"""

import contextlib
import functools
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from eval.baselines import Baseline, BaselineSession
from eval.grid import grid_second

#: Torch intra-op threads per shard. Eight shards share a node; uncapped, they oversubscribe its
#: cores and starve the GPUs, since the engine re-preprocesses the window on the CPU each round.
THREADS = max(1, len(os.sched_getaffinity(0)) // 8)

REVISION = "fba29e66908b424877951fa8de46459537c8aa23"
#: The weights of ``REVISION`` in the shared HF cache, or a local copy (``MIRAGE_ONESTREAMER``)
CHECKPOINT = os.environ.get("MIRAGE_ONESTREAMER") or str(
    Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
    / "hub/models--MCG-NJU--OneStreamer-4B/snapshots"
    / REVISION
)
#: The ``Eval/Proactive_Eval`` directory of the authors' repository at ``338e5fe``
HARNESS = os.environ.get("ONESTREAMER_HARNESS")
FRAME_PIXELS = 448 * 448
#: The authors' ``max_pixels`` floor of the processor
MIN_PIXELS = 3136
#: Rounds kept in context: the authors' setting for 1 fps
MAX_ROUNDS = 32

RESPONSE = "</Response>"
SILENCE = "</Silence>"
STANDBY = "</Standby>"
#: Every control tag of the tokenizer that a forced answer can contain
CONTROL_TAGS = (RESPONSE, SILENCE, STANDBY, "</Summary>", "</Observe>")


def fit_pixels(image: Image.Image, budget: int = FRAME_PIXELS) -> Image.Image:
    """Downscale ``image`` to about ``budget`` pixels, keeping its aspect ratio."""
    w, h = image.size
    if w * h <= budget:
        return image
    scale = (budget / (w * h)) ** 0.5
    return image.resize((max(1, round(w * scale)), max(1, round(h * scale))))


def time_tag(start: float) -> str:
    """The ``<Ts-Us>`` tag of a round that shows the frame of the whole second ``start``."""
    return f"<{int(start)}s-{int(start) + 1}s>"


def parse_reply(raw: str) -> str | None:
    """The answer in ``raw``, or None when the round is not a response."""
    text = raw.strip()
    if not text.startswith(RESPONSE):
        return None
    return text[len(RESPONSE) :].lstrip(" \t:\n")


def strip_tags(raw: str) -> str:
    """A forced answer without its control tags."""
    for tag in CONTROL_TAGS:
        raw = raw.replace(tag, " ")
    return raw.lstrip(" \t:\n").strip()


@contextlib.contextmanager
def silence_banned(engine: Any):
    """Generate with ``</Silence>`` and ``</Standby>`` unreachable, as a forced answer needs.

    Both are single added tokens, so banning them bans nothing else.
    """
    tokenizer = engine.processor.tokenizer
    banned = [[tokenizer.convert_tokens_to_ids(tag)] for tag in (SILENCE, STANDBY)]
    original = engine.model.generate
    engine.model.generate = functools.partial(original, bad_words_ids=banned)
    try:
        yield
    finally:
        engine.model.generate = original


@dataclass
class _Round:
    image: Image.Image
    tag: str
    prompts: list[str]
    reply: str | None = None


class _Session(BaselineSession):
    """The chat of one stream: the system prompt, then a user turn and an assistant turn per round.

    The model holds no state between calls, so every call renders the whole window.

    :param engine: The authors' ``Qwen3VLStreamEngine``.
    :param system: The system prompt.
    """

    def __init__(self, engine: Any, system: str) -> None:
        self.engine = engine
        self.system = system
        self.rounds: list[_Round] = []
        #: User turns whose round has slid out of the window, oldest first
        self.carried: list[str] = []
        self.frame: tuple[Image.Image, int] | None = None
        self.prompts: list[str] = []

    def push_preprocessed_frame(self, frame: Image.Image, t: float) -> None:
        assert self.frame is None, "a frame is pushed after the decision on the previous one"
        self.frame = (frame, grid_second(t))
        self.prompts = []

    def push_user(self, text: str) -> None:
        self.prompts.append(text)

    def _add_round(self) -> _Round:
        """Add the round of the frame pushed last, with its user turns, to the window."""
        assert self.frame is not None, "a decision needs a frame"
        image, start = self.frame
        self.rounds.append(_Round(image, time_tag(start), self.prompts))
        while len(self.rounds) > MAX_ROUNDS:
            self.carried.extend(self.rounds.pop(0).prompts)
        self.frame = None
        return self.rounds[-1]

    def _asked(self) -> bool:
        return bool(self.carried) or any(round_.prompts for round_ in self.rounds)

    def _render(self) -> dict:
        messages = [{"role": "system", "content": self.system}]
        for index, round_ in enumerate(self.rounds):
            prompts = (self.carried if index == 0 else []) + round_.prompts
            messages.append(
                {"role": "user", "content": "\n".join([*prompts, f"{round_.tag}\n<image>"])}
            )
            if round_.reply is not None:
                messages.append({"role": "assistant", "content": round_.reply})
        return {"messages": messages, "images": [round_.image for round_ in self.rounds]}

    def push_silence(self) -> None:
        self._add_round().reply = SILENCE

    def push_reply(self, text: str) -> None:
        self._add_round().reply = f"{RESPONSE} {text}"

    def generate(self, max_new_tokens: int = 64, forbid_silence: bool = False) -> str:
        round_ = self._add_round()
        if forbid_silence:
            with silence_banned(self.engine):
                raw = self.engine.infer(self._render(), max_tokens=max_new_tokens)
            return strip_tags(raw)
        if not self._asked():
            round_.reply = SILENCE
            return ""
        round_.reply = raw = self.engine.infer(self._render(), max_tokens=max_new_tokens)
        return parse_reply(raw) or ""


class OneStreamer(Baseline):
    """OneStreamer-4B on the visible GPU."""

    def __init__(self) -> None:
        torch.set_num_threads(THREADS)
        if HARNESS is None:
            raise RuntimeError("set ONESTREAMER_HARNESS to the Eval/Proactive_Eval directory")
        sys.path.insert(0, HARNESS)
        from shared.inference_fast import SYSTEM, Qwen3VLStreamEngine

        self.system = SYSTEM
        self.engine = Qwen3VLStreamEngine(
            CHECKPOINT, min_pixels=MIN_PIXELS, max_pixels=FRAME_PIXELS
        )
        self.vision = SimpleNamespace(preprocess=lambda frame: fit_pixels(to_pil_image(frame)))

    def new_session(self, cell: str) -> _Session:
        return _Session(self.engine, self.system)
