"""MMDuet2 3B (official RL release), driven through the authors' own inference client.

* Weights: ``wangyueqian/MMDuet2``, revision ``3224235ebb6256e2af7c196f2c265d6cf20c311a``
  (Qwen2.5-VL-3B based; licence ``qwen-research``, non-commercial), read from the Hugging Face
  cache (``HF_HOME``) and loaded in bf16 with flash-attn 2 attention.
* Upstream code: ``ProactiveInferenceClient`` (``proactive_eval/inference.py``) and the local copy
  of the Qwen2.5-VL model of https://github.com/yellow-binary-tree/MMDuet2 at 7bd91d5 (Apache 2.0),
  read from ``$MMDUET2_HARNESS``. The client's generation is used unmodified; this module only
  decides which turns it is given, and when, as the paper's own driver does.
* System prompt: the default prompt of the authors' ``ProactiveTestArguments``, on every benchmark.
* Memory policy: none, the KV cache holds every frame. Past about 128k tokens (about 500 frames at
  448 px) generation is past the model's maximum length.
* Environment: ``mmduet2.requirements.txt``.

Differences from the protocol and from the paper's driver:

* A frame the model is not asked about is teacher-forced: it enters the context with the
  ``NO REPLY`` of the model, without generation (the paper's prompted driver does the same). The
  paper's proactive driver let the model choose before the instruction; the protocol does not.
* The reply of a proactive frame is capped at the ``max_new_tokens`` of the protocol, not at the 512
  of the authors' client. A prompted answer is generated with the silence signal of the model
  banned (``NO`` and `` NO`` as first tokens), as the paper's driver does.
* A frame is shown at the whole second of the stream it belongs to (not the decoded timestamp).
* Frames are decoded with torchcodec (:mod:`eval.streams`), where the paper's driver decoded with
  PyAV, and the flash-attn of the environment is 2.8.3, where the paper's used 2.6.3. With sdpa
  attention the vision encoder of the harness builds a mask of the square of the number of patches
  of the frames it is given at once, which runs out of memory (hundreds of GiB) on the videos
  of the evaluation: Video-MME Short scores 71.1 with flash-attn, and ran out of memory with sdpa.
* Several replies of one frame (the model may answer the instruction turn and the frame turn) are
  given as one reply, joined by spaces.
"""

import os
import re
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Iterator

import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from eval.baselines import Baseline, BaselineSession

REVISION = "3224235ebb6256e2af7c196f2c265d6cf20c311a"
CKPT = os.environ.get("MIRAGE_MMDUET2", "wangyueqian/MMDuet2")
HARNESS = os.environ.get("MMDUET2_HARNESS")
FRAME_PIXELS = 448 * 448
#: The silence signal of the model, verbatim from the authors' client
NO_REPLY = "NO REPLY"
#: The first words of ``NO REPLY``, banned when a reply is asked for
SILENCE_OPENERS = ("NO", " NO")
SYSTEM_PROMPT = (
    "You are a helpful assistant. Your task is to answer questions based on continuously "
    "incoming video frames. Your responses should include information from the video since your "
    "last reply (if any). If the information in this segment of the video cannot answer the "
    'question, output "NO REPLY".'
)
#: The control markers the model wraps its replies in, removed generically
MARKER = re.compile(r"<\|[^|>]*\|>")


def clean(text: str) -> str:
    """The reply with every control marker removed."""
    return MARKER.sub("", text).strip()


def is_silence(text: str) -> bool:
    """True when a reply is the silence signal of the model and nothing else."""
    return text.upper() == NO_REPLY


def fit_pixels(image: Image.Image, budget: int = FRAME_PIXELS) -> Image.Image:
    """Downscale ``image`` to about ``budget`` pixels, keeping its aspect ratio."""
    w, h = image.size
    if w * h <= budget:
        return image
    scale = (budget / (w * h)) ** 0.5
    return image.resize((max(1, round(w * scale)), max(1, round(h * scale))))


def _image_turn(image: Image.Image, **extra: Any) -> dict[str, Any]:
    return {"role": "user", "content": [{"type": "image", "image": image}], **extra}


def _text_turn(text: str, **extra: Any) -> dict[str, Any]:
    return {"role": "user", "content": [{"type": "text", "text": text}], **extra}


@contextmanager
def _generation(model: Any, max_new_tokens: int, banned: list[list[int]] | None) -> Iterator[None]:
    """The client's generation with the reply length of the protocol and, for a forced reply, the
    silence signal of the model banned. The client itself calls ``generate`` with 512 tokens."""
    original = model.generate

    def generate(*args: Any, **kwargs: Any) -> Any:
        kwargs["max_new_tokens"] = max_new_tokens
        if banned is not None:
            kwargs["bad_words_ids"] = banned
        return original(*args, **kwargs)

    model.generate = generate
    try:
        yield
    finally:
        model.generate = original


class _Session(BaselineSession):
    """A stream through the client. Frames are queued with the user turns of their second, in the
    order of the paper's driver; the replies are the client's own generations."""

    def __init__(self, client: Any, banned: list[list[int]]) -> None:
        self.client = client
        self.banned = banned
        self.pending: Image.Image | None = None
        self.texts: list[str] = []

    def _take(self) -> Image.Image:
        assert self.pending is not None, "a frame is pushed before its decision"
        frame, self.pending = self.pending, None
        return frame

    def _take_texts(self) -> list[str]:
        texts, self.texts = self.texts, []
        return texts

    def _teach(self, reply: str) -> None:
        """A frame the model is not asked about, with the reply it is given: queued for the context
        of the next generation, without generating."""
        queue = self.client.query_queue
        queue.append(_image_turn(self._take(), skip_inference=True))
        queue.append({"role": "assistant", "content": NO_REPLY})
        for text in self._take_texts():
            queue.append(_text_turn(text, skip_inference=True))
            queue.append({"role": "assistant", "content": reply})

    def push_preprocessed_frame(self, frame: Image.Image, t: float) -> None:
        assert self.pending is None, "a frame is pushed with its decision"
        self.pending = frame

    def push_user(self, text: str) -> None:
        self.texts.append(text)

    def push_silence(self) -> None:
        self._teach(NO_REPLY)

    def push_reply(self, text: str) -> None:
        self._teach(text)

    def generate(self, max_new_tokens: int = 64, forbid_silence: bool = False) -> str:
        queue = self.client.query_queue
        if forbid_silence:
            # The last frame is silent in the context; the question is answered on its own turn
            queue.append(_image_turn(self._take(), skip_inference=True))
            queue.append({"role": "assistant", "content": NO_REPLY})
            queue.extend(_text_turn(text) for text in self._take_texts())
        else:
            # The question of the frame, then the frame: the client decides after each user turn
            queue.extend(_text_turn(text) for text in self._take_texts())
            queue.append(_image_turn(self._take()))
        seen = len(self.client.history)
        with _generation(
            self.client.model, max_new_tokens, self.banned if forbid_silence else None
        ):
            self.client.inference()
        replies = [
            clean(turn["content"])
            for turn in self.client.history[seen:]
            if turn["role"] == "assistant"
        ]
        if forbid_silence:
            return replies[-1] if replies and not is_silence(replies[-1]) else ""
        return " ".join(reply for reply in replies if reply and not is_silence(reply))


class MMDuet2(Baseline):
    """MMDuet2 3B, loaded on the visible GPU."""

    def __init__(self) -> None:
        if HARNESS is None:
            raise RuntimeError("set MMDUET2_HARNESS to the proactive_eval directory of MMDuet2")
        sys.path.insert(0, HARNESS)
        from inference import ProactiveInferenceClient
        from qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(CKPT, revision=REVISION)
        model = (
            Qwen2_5_VLForConditionalGeneration.from_pretrained(
                CKPT,
                revision=REVISION,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
            )
            .eval()
            .to("cuda:0")
        )
        # The client reads these fields of its arguments; the harness fills them from a
        # TrainingArguments that the inference is never otherwise run with
        args = SimpleNamespace(
            system_prompt=SYSTEM_PROMPT,
            input_assistant_turns=False,
            do_sample=False,
            temperature=1.0,
            top_k=40,
        )
        self.client = ProactiveInferenceClient(args=args, model=model, processor=processor)
        self.client.set_fps(fps=1)
        self.banned = [
            processor.tokenizer(word, add_special_tokens=False)["input_ids"]
            for word in SILENCE_OPENERS
        ]
        self.vision = SimpleNamespace(preprocess=lambda frame: fit_pixels(to_pil_image(frame)))

    def new_session(self, cell: str) -> _Session:
        self.client.reset()
        self.client.query_queue.append({"role": "system", "content": SYSTEM_PROMPT})
        return _Session(self.client, self.banned)
