"""AURA 8B, driven through its own session history and chat template.

* Weights: ``aurateam/AURA``, revision ``88ee550629fcb4d84428cdbfb346d07f01ea6e03`` (Apache 2.0;
  Qwen3-VL-8B with a ``<|silent|>`` token, id 151669), served by vLLM 0.11.
* Upstream code: ``SessionHistory`` of the streaming server of https://github.com/aurateam2026/AURA
  (commit 82d78f0, Apache 2.0), imported from a clone at that commit (the directory named by
  ``MIRAGE_AURA_REPO``, required), so the sliding window and the pruning of the context are AURA's.
  Environment:
  ``aura.requirements.txt``, with ``aura_transformers.patch`` applied (the model is fed one-second
  chunks, which stock transformers refuses).
* System prompt: the one of the streaming server (``SYSTEM_PROMPT``, character for character the
  ``SYS`` of the paper's driver), the same on every benchmark.
* Memory policy: AURA's own, a window of 96 rounds that is pruned to its last 30 when it is full,
  so on a long video the model answers from the last 96 seconds (about 19 GiB, constant).

Each frame is one user turn of one second of video (the frame twice, as the server does for a
one-frame chunk) and the model's reply to it is ``<|silent|>`` or words, decided by its first
token. Differences from the protocol and from the paper's driver:

* A question that arrives during a stream where the model decides when to reply is answered by a
  fixed acknowledgement turn, ``OK, I will let you know then.``, as AURA's own benchmark adapter
  does and as the paper's own driver did for RIVER, OmniMMI PA and ProactiveVideoQA. No other model
  gets it (decision D2 of the evaluation protocol, deviation "AURA: forced acknowledgement turn").
  StreamingBench proactive was run without it (``aura_current_window.py``): the question rides on
  the video turn of its frame and the model answers it itself, so the cell ``sb_proactive`` has no
  acknowledgement.
* Before the instruction the model is not asked, its silence is forced.
* A frame is shown at the pixel budget of the protocol (200704 pixels), from the frames of
  :mod:`eval.streams` (decoded with torchcodec), where the paper's driver decoded with OpenCV.
"""

import math
import os
import re
import sys
from importlib import util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from eval.baselines import Baseline, BaselineSession

CHECKPOINT = "aurateam/AURA"
REVISION = "88ee550629fcb4d84428cdbfb346d07f01ea6e03"
FRAME_PIXELS = 448 * 448
#: The lower bound of the processor (a pixel area), under which a frame is refused
MIN_PIXELS = 65536
SILENT_TOKEN_ID = 151669
IM_END_TOKEN_ID = 151645
SILENT_TEXT = "<|silent|>"
ACK = "OK, I will let you know then."
#: The window of the session, in rounds, and the rounds it keeps when it is pruned
MAX_ROUNDS = 96
NUM_ROUNDS_KEEP = 30
MAX_CONTEXT_QAS = 10

SYSTEM_PROMPT = (
    "You are receiving a live video stream where the final frame is the present moment. "
    "Respond only when a response is needed based on the user's message or the visual context. "
    "Otherwise, output `<|silent|>` to signify silence."
)

#: A reply opens with the continuation token of the decision to speak (``: C``, ``. B``)
_LEADING_PUNCTUATION = re.compile(r"^(?:[,:;!?]+|\.+(?=\s|[A-Za-z]))\s*")
_MARKER = re.compile(r"<\|[^|>]*\|>")


def clean(text: str) -> str:
    """The reply without control markers nor the punctuation that opens it."""
    return _LEADING_PUNCTUATION.sub("", _MARKER.sub("", text).strip()).strip()


def fit_pixels(frame: np.ndarray, budget: int = FRAME_PIXELS) -> np.ndarray:
    """Scale a frame to within ``[MIN_PIXELS, budget]`` pixels, keeping its aspect ratio."""
    import cv2

    h, w = frame.shape[:2]
    if w * h < MIN_PIXELS:
        scale = (MIN_PIXELS / (w * h)) ** 0.5
        size = (math.ceil(w * scale), math.ceil(h * scale))
        return cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC)
    if w * h <= budget:
        return frame
    scale = (budget / (w * h)) ** 0.5
    return cv2.resize(
        frame, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
    )


def video_turn(frame: np.ndarray, fps: float = 1.0) -> tuple:
    """One frame as the video chunk of a turn: the frame twice (the temporal patch of Qwen3-VL is
    2), which the model merges into one position, as the server does for a one-frame chunk."""
    array = np.stack([frame, frame], axis=0)
    metadata = {
        "fps": fps,
        "duration": array.shape[0] / fps,
        "total_num_frames": array.shape[0],
        "frames_indices": list(range(array.shape[0])),
        "video_backend": "opencv",
        "do_sample_frames": False,
    }
    return array, metadata


def load_session_history_class() -> type:
    """``SessionHistory`` of the streaming server of AURA, from the clone ``MIRAGE_AURA_REPO``."""
    if "MIRAGE_AURA_REPO" not in os.environ:
        raise RuntimeError("set MIRAGE_AURA_REPO to a clone of AURA at commit 82d78f0")
    root = Path(os.environ["MIRAGE_AURA_REPO"])
    import vllm.v1.engine.async_llm as async_llm

    # Only vLLM 0.14 and later has this name, which the server imports and this module does not use
    if not hasattr(async_llm, "StreamingInput"):
        async_llm.StreamingInput = None
    sys.path.insert(0, str(root))  # the server imports its sibling ``context_manage``
    path = root / "Qwen3_VL_online_streaming_v2_ContextManaged.py"
    spec = util.spec_from_file_location("aura_streaming_server", path)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SessionHistory


class _Session(BaselineSession):
    """A stream: the history of AURA's session, and one generation per decision."""

    def __init__(self, aura: "Aura", ack: bool) -> None:
        self.aura = aura
        self.ack = ack
        self.history = aura.history_class(
            max_rounds=MAX_ROUNDS,
            num_rounds_keep=NUM_ROUNDS_KEEP,
            pruning_enabled=True,
            max_context_qas=MAX_CONTEXT_QAS,
        )
        self.history.system_prompt = SYSTEM_PROMPT
        self.history._system_msg = {"role": "system", "content": SYSTEM_PROMPT}
        self.history._reset()
        self.pending: tuple[np.ndarray, list[str]] | None = None

    def push_preprocessed_frame(self, frame: np.ndarray, t: float) -> None:
        assert self.pending is None, "a frame is pushed with its decision"
        self.pending = (frame, [])

    def push_user(self, text: str) -> None:
        assert self.pending is not None
        self.pending[1].append(text)

    def _take(self) -> tuple[tuple, list[str]]:
        assert self.pending is not None
        frame, prompts = self.pending
        self.pending = None
        return video_turn(frame), prompts

    def push_silence(self) -> None:
        video, prompts = self._take()
        self.history.add_user_message("\n".join(prompts), video_tuple=video)
        self.history.add_assistant_message(SILENT_TEXT)

    def push_reply(self, text: str) -> None:
        video, prompts = self._take()
        self.history.add_user_message("\n".join(prompts), video_tuple=video)
        self.history.add_assistant_message(text)

    def generate(self, max_new_tokens: int = 64, forbid_silence: bool = False) -> str:
        video, prompts = self._take()
        if forbid_silence or not self.ack:
            # The question rides on the video turn of its frame
            self.history.add_user_message("\n".join(prompts), video_tuple=video)
        else:
            for prompt in prompts:
                self.history.add_user_message(prompt)
                self.history.add_assistant_message(ACK)
            self.history.add_user_message("", video_tuple=video)
        output = self.aura.generate(self.history, max_new_tokens, forbid_silence)
        token_ids = list(output.token_ids)
        # AURA's rule: the first token decides whether the model speaks
        if not forbid_silence and token_ids and token_ids[0] in (SILENT_TOKEN_ID, IM_END_TOKEN_ID):
            self.history.add_assistant_message(SILENT_TEXT)
            return ""
        self.history.add_assistant_message(output.text)
        return clean(output.text)


class Aura(Baseline):
    """AURA, served by vLLM on the visible GPU."""

    def __init__(self) -> None:
        from vllm import LLM

        self.history_class = load_session_history_class()
        self.llm = LLM(
            model=CHECKPOINT,
            revision=REVISION,
            max_model_len=32768,
            gpu_memory_utilization=0.85,
            limit_mm_per_prompt={"video": MAX_ROUNDS + 1, "image": 0},
            # With the processor cache, vLLM asserts on a long session ("Expected a cached item")
            mm_processor_cache_gb=0,
        )
        self.vision = SimpleNamespace(preprocess=self._preprocess)

    @staticmethod
    def _preprocess(frame: torch.Tensor) -> np.ndarray:
        return fit_pixels(frame.permute(1, 2, 0).contiguous().numpy())

    def new_session(self, cell: str) -> _Session:
        return _Session(self, ack=cell != "sb_proactive")

    def generate(self, history: Any, max_new_tokens: int, forbid_silence: bool) -> Any:
        """One greedy generation from the history; with ``forbid_silence`` the first token cannot
        end the reply (vLLM masks the stop tokens at the first step only)."""
        from vllm import SamplingParams

        kwargs = {"stop_token_ids": [SILENT_TOKEN_ID, IM_END_TOKEN_ID], "min_tokens": 1}
        params = SamplingParams(
            temperature=0.0, max_tokens=max_new_tokens, **(kwargs if forbid_silence else {})
        )
        inputs = history.get_vllm_inputs()
        inputs["prompt"] = self.llm.get_tokenizer().apply_chat_template(
            history.history, tokenize=False, add_generation_prompt=True
        )
        return self.llm.generate(inputs, params, use_tqdm=False)[0].outputs[0]
