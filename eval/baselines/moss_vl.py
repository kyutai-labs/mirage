"""MOSS-VL-Realtime 11B, driven through its own realtime loop.

* Weights: ``OpenMOSS-Team/MOSS-VL-Realtime``, revision ``ca541ad7e41229fedbae0fec082d6bfe0c2ac9ff``
  (Apache 2.0), loaded with the remote code of that revision, bf16, sdpa attention.
* Upstream code: the model's own ``_real_time_generate`` loop (``modeling_moss_vl.py`` of that
  revision), the loop that ``run_online_inference.py`` of https://github.com/OpenMOSS/MOSS-VL
  (Apache 2.0) uses. This module only decides, at every step of that loop, what the loop is given
  next, as the paper's own driver does: every frame is spliced as the
  live session would splice it (with its time token), the question arrives with the frame it is
  asked on, a teacher-forced silence is the ``<|silence|>`` the model would have said, and a reply
  is greedy decoding. Environment: ``moss_vl.requirements.txt``.
* System prompt: the realtime prompt of MOSS-VL (``SYSTEM_PROMPT``), the same on every benchmark.
* Memory policy: none, the model keeps every frame (it runs out of memory on a long stream, which
  counts as a wrong answer).

Differences from the protocol and from the paper's driver:

* The loop runs in a worker thread that waits for the next pushed event inside the logits
  processor, so frames can be pushed one at a time. The paper's driver gave it the whole stream
  at once; the tokens the loop sees are the same.
* A question that arrives with the first frame of a stream where the model decides when to reply is
  the prompt of the conversation, as in the paper's driver.
* Before the instruction the model is not asked, its silence is forced (the paper's driver let it
  choose). A reply that the model would have given before the instruction cannot be scored.
* A frame is shown at the whole second of the stream it belongs to (not the decoded timestamp).
* A frame is shown at the pixel budget of the protocol (200704 pixels), from the frames of
  :mod:`eval.streams` (decoded with torchcodec), where the paper's driver decoded with PyAV.
* A reply is cut at ``max_new_tokens`` as the official ``generate`` cuts it.
"""

import atexit
import math
import os
import queue
import re
import threading
from types import SimpleNamespace
from typing import Any

import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    LogitsProcessor,
    LogitsProcessorList,
)

from eval.baselines import Baseline, BaselineSession
from eval.grid import grid_second

REVISION = "ca541ad7e41229fedbae0fec082d6bfe0c2ac9ff"
#: The weights of ``REVISION`` as the hub has them, or a local copy of them (``MIRAGE_MOSS_VL``)
CHECKPOINT = os.environ.get("MIRAGE_MOSS_VL", "OpenMOSS-Team/MOSS-VL-Realtime")
FRAME_PIXELS = 448 * 448
#: The lower bound of the processor (``size.shortest_edge`` of its config is a pixel area)
MIN_PIXELS = 4096

SYSTEM_PROMPT = (
    "You are a helpful AI assistant. You perceive and understand the surrounding environment in "
    "real-time through the camera and interact with the user. Whether or not the user actively "
    "asks questions, you continuously observe and analyze visual information, maintaining "
    "awareness of the environment.\n\n"
    "Core Abilities:\n"
    "- Continuous Perception: Always observe and analyze the visual information captured by the "
    "camera in real-time. This perception does not stop even when there is no user interaction.\n"
    "- Observation-Based Answers: All answers must be based on visual observations, including "
    "both historical and real-time data. Do not make guesses without evidence from visual input.\n"
    "- Dynamic Adjustment: When you observe changes relevant to the user's question, promptly "
    "update and adjust your answers to ensure timeliness and accuracy.\n\n"
    "Interaction Rules:\n"
    "- Always base your answers on observed visual information.\n"
    "- If you notice significant changes related to the user's question, proactively and promptly "
    "update your answer.\n"
    "- When you are unable to answer or have finished answering, output `<|silence|>` "
    "directly.\n\n"
    'Your goal is to be the user\'s reliable "eyes", helping them understand and perceive the '
    "world around them."
)

#: The control markers MOSS-VL wraps a spoken turn in (``<|response|>3`` for the answer ``3``)
MARKER = re.compile(r"<\|[^|>]*\|>")


def fit_pixels(image: Image.Image, budget: int = FRAME_PIXELS) -> Image.Image:
    """Downscale ``image`` to about ``budget`` pixels, keeping its aspect ratio; an image under
    the processor's lower bound is scaled up to it."""
    w, h = image.size
    if w * h < MIN_PIXELS:
        scale = (MIN_PIXELS / (w * h)) ** 0.5
        return image.resize((math.ceil(w * scale), math.ceil(h * scale)), Image.BICUBIC)
    if w * h <= budget:
        return image
    scale = (budget / (w * h)) ** 0.5
    return image.resize((max(1, round(w * scale)), max(1, round(h * scale))))


def _force(scores: torch.Tensor, token_id: int) -> torch.Tensor:
    forced = torch.full_like(scores, float("-inf"))
    forced[:, token_id] = 0
    return forced


class _Driver(LogitsProcessor):
    """Decides, at every step of the realtime loop, which token it takes and which frame and
    prompts it is given next, from the events pushed by the session (``commands``).

    A step is the model's answer to the last thing it was given. When it ends an answer (the
    token ``<|silence|>``, or a stop token after a reply), the loop moves on to the next frame, so
    that step waits for the ``content`` event of the next frame and queues it for the loop.
    """

    def __init__(self, model: Any, processor: Any, commands: queue.Queue, results: queue.Queue):
        self.model = model
        self.tokenizer = processor.tokenizer
        self.commands = commands
        self.results = results
        self.frames: queue.Queue = queue.Queue()
        self.prompts: queue.Queue = queue.Queue()
        self.silence = self.tokenizer.convert_tokens_to_ids("<|silence|>")
        ellipsis = self.tokenizer.convert_tokens_to_ids(["<|...|>"])
        self.ellipsis = ellipsis[0] if ellipsis and ellipsis[0] is not None else -1
        self.stops = {self.silence}
        for stop in ("<|im_end|>", "<|endoftext|>"):
            stop_id = self.tokenizer.convert_tokens_to_ids(stop)
            if stop_id is not None:
                self.stops.add(stop_id)
        eos = self.tokenizer.eos_token_id
        self.stops.update([eos] if isinstance(eos, int) else eos or [])
        self.started = False
        self.forced: list[int | None] = []
        self.ask: tuple[int, bool] | None = None
        self.reply: list[int] = []

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.forced:
            token = self.forced.pop(0)
            return self._boundary(scores, self.silence) if token is None else _force(scores, token)
        if self.ask is not None:
            return self._answer(scores, *self.ask)
        if not self.started:
            # The answer to the prompt of the system: nothing, until the first frame
            self.started = True
            return self._boundary(scores, self.silence)
        command = self.commands.get()
        if command[0] == "silence":
            return self._boundary(scores, self.silence)
        if command[0] == "reply":
            ids = self.tokenizer(command[1], add_special_tokens=False)["input_ids"]
            self.forced = [*ids[1:], None]
            return _force(scores, ids[0]) if ids else self._boundary(scores, self.silence)
        if command[0] == "ask":
            self.ask = command[1:]
            return self._answer(scores, *self.ask)
        return self._boundary(scores, self.silence, command)

    def _answer(self, scores: torch.Tensor, max_new_tokens: int, forbid_silence: bool):
        """One step of the free answer of the model (greedy)."""
        scores = scores.clone()
        if forbid_silence and not self.reply:
            scores[:, self.silence] = float("-inf")
        elif not forbid_silence and self.ellipsis >= 0:
            scores[:, self.ellipsis] = float("-inf")
        token = int(torch.argmax(scores, dim=-1).item())
        stops = self.stops if forbid_silence else {self.silence}
        if token not in stops and len(self.reply) < max_new_tokens:
            self.reply.append(token)
            return _force(scores, token)
        # The answer ends, by the model or at the longest reply
        token = token if token in stops else self.silence
        text = self.tokenizer.decode(
            self.reply, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        self.results.put(("reply", MARKER.sub("", text).strip()))
        self.ask, self.reply = None, []
        return self._boundary(scores, token)

    def _boundary(self, scores: torch.Tensor, token: int, command: tuple | None = None):
        """Take ``token`` as the end of the answer, and queue the next frame for the loop."""
        command = command or self.commands.get()
        if command[0] == "stop":
            self.model.continue_generating = False
            return _force(scores, token)
        _, image, t, prompts = command
        for prompt in prompts:
            self.prompts.put(prompt)
        self.frames.put((image, t))
        return _force(scores, token)


class _Session(BaselineSession):
    """A stream: events are sent to the worker thread that runs the realtime loop of the model."""

    def __init__(self, model: Any, processor: Any) -> None:
        self.commands: queue.Queue = queue.Queue()
        self.results: queue.Queue = queue.Queue()
        self.pending: tuple[Image.Image, float, list[str]] | None = None
        self.driver = _Driver(model, processor, self.commands, self.results)
        self.model, self.processor = model, processor
        self.thread: threading.Thread | None = None

    def _run(self, initial_prompt: str) -> None:
        model, processor, driver = self.model, self.processor, self.driver
        started = False
        try:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": initial_prompt},
            ]
            input_ids = processor.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_tensors="pt"
            ).to(model.device)
            positions = (
                torch.arange(input_ids.shape[1], dtype=torch.long, device=model.device)
                .view(1, 1, -1)
                .expand(3, 1, -1)
                .contiguous()
            )
            model.start_real_time_generate()
            started = True
            model._real_time_generate(
                new_video_frames=driver.frames,
                new_prompts=driver.prompts,
                output_text_queue=None,
                processor=processor,
                inputs=input_ids,
                attention_mask=torch.ones_like(input_ids),
                position_ids=positions,
                realtime_next_position=input_ids.shape[1],
                full_vision_token_info=None,
                max_tokens_per_turn=86400,
                max_new_tokens=1 << 30,
                do_sample=False,
                logits_processor=LogitsProcessorList([driver]),
            )
        except BaseException as error:
            self.results.put(("error", error))
        finally:
            if started:
                model.stop_real_time_generate()

    def push_preprocessed_frame(self, frame: Image.Image, t: float) -> None:
        assert self.pending is None, "a frame is pushed with its decision"
        # The time MOSS-VL reads is the second of the frame, as in the paper's driver (the
        # presentation time of the stream is a decoded timestamp, a few ms off the second)
        self.pending = (frame, grid_second(t), [])

    def push_user(self, text: str) -> None:
        assert self.pending is not None
        self.pending[2].append(text)

    def _decide(self, *command: Any) -> None:
        assert self.pending is not None
        if self.thread is None:
            # A question that arrives with the first frame of a stream where the model decides
            # when to reply is the prompt of the conversation, as in the paper's driver
            asks = command[0] == "ask" and not command[2]
            prompts = self.pending[2]
            initial = prompts.pop(0) if asks and prompts else ""
            self.thread = threading.Thread(target=self._run, args=(initial,), daemon=True)
            self.thread.start()
        self.commands.put(("content", *self.pending))
        self.pending = None
        self.commands.put(command)

    def push_silence(self) -> None:
        self._decide("silence")

    def push_reply(self, text: str) -> None:
        self._decide("reply", text)

    def generate(self, max_new_tokens: int = 64, forbid_silence: bool = False) -> str:
        self._decide("ask", max_new_tokens, forbid_silence)
        while True:
            try:
                kind, value = self.results.get(timeout=5)
            except queue.Empty:
                assert self.thread and self.thread.is_alive(), (
                    "the realtime loop of MOSS-VL stopped"
                )
                continue
            if kind == "error":
                raise value
            return value

    def close(self) -> None:
        """Stop the loop (and so release the model for the next stream)."""
        if self.thread is not None:
            self.commands.put(("stop",))
            self.thread.join(timeout=60)
            if self.thread.is_alive():
                raise RuntimeError("the realtime loop of MOSS-VL did not stop")


class MossVL(Baseline):
    """MOSS-VL-Realtime, loaded on the visible GPU."""

    def __init__(self) -> None:
        revision = None if os.path.isdir(CHECKPOINT) else REVISION
        self.processor = AutoProcessor.from_pretrained(
            CHECKPOINT, revision=revision, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            CHECKPOINT,
            revision=revision,
            trust_remote_code=True,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        self.vision = SimpleNamespace(preprocess=lambda frame: fit_pixels(to_pil_image(frame)))
        self.session: _Session | None = None
        atexit.register(self.close)

    def close(self) -> None:
        """Stop the loop of the last stream."""
        if self.session is not None:
            self.session.close()
            self.session = None

    def new_session(self, cell: str) -> _Session:
        self.close()
        self.session = _Session(self.model, self.processor)
        return self.session
