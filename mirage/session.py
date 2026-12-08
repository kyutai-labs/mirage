"""Streaming inference: feed frames and user turns, and let the model decide at every frame
whether to speak.

Example::

    model = load_model("kyutai/mirage-Qwen3.5-4B")
    session = StreamingSession(model)
    for t, frame in video:              # frame: (3, H, W) uint8 tensor, t: seconds
        session.push_frame(frame, t)
        if t == 3.0:
            session.push_user("Tell me when a dog appears.")
        reply = session.generate()      # "" when the model stays silent
"""

import torch

from mirage.model import Mirage
from mirage.stream import Chunk

#: Longest run of frames prefilled in one forward pass; longer chunks are prefilled in pieces
PREFILL_FRAMES = 256


class StreamingSession:
    """One stream, through one model; the model holds the state of one session at a time.

    Pushed turns are only rendered; they are sent to the model at the next :meth:`generate`.

    :param model: A loaded MIRAGE model.
    :param system_prompt: Defaults to the model's default system prompt.
    """

    def __init__(self, model: Mirage, system_prompt: str | None = None) -> None:
        self.model = model
        self.format = model.format
        self.cache = model.new_cache()
        self.position = 0
        self.frames: list[torch.Tensor] = []
        self.pending = Chunk()
        model.end_turn()
        self.format.begin(self.pending)
        self.format.system(self.pending, system_prompt or model.config.system_prompt)

    def push_frame(self, frame: torch.Tensor, t: float) -> None:
        """Add a ``(3, H, W)`` uint8 frame, shown at time ``t`` (seconds)."""
        self.push_preprocessed_frame(self.model.vision.preprocess(frame), t)

    def push_preprocessed_frame(self, frame: torch.Tensor, t: float) -> None:
        """Add a frame already preprocessed with ``model.vision.preprocess``."""
        self.format.frame(self.pending, t)
        self.frames.append(frame)

    def push_user(self, text: str) -> None:
        self.format.user(self.pending, text)

    def push_silence(self) -> None:
        """Make the model stay silent on the last frame, without asking it."""
        self.format.silence(self.pending)

    def push_reply(self, text: str) -> None:
        """Make the model say ``text`` on the last frame, without asking it."""
        self.format.reply(self.pending, text)

    @torch.no_grad()
    def generate(
        self, max_new_tokens: int = 64, speak_bias: float = 0.0, forbid_silence: bool = False
    ) -> str:
        """Answer the last frame with greedy decoding; returns ``""`` if the model stays silent.

        :param max_new_tokens: Longest reply, in tokens.
        :param speak_bias: Added to the logit of the speak token.
        :param forbid_silence: Force a reply, e.g. to a question asked at the end of a video.
        """
        assert self.frames, "a reply answers a frame: push one first"
        logits = self._prefill()
        silence, speak = self.format.silence_id, self.format.speak_id
        stop = {silence, self.format.im_end, self.format.tokenizer.eos_token_id}
        tokens: list[int] = []
        while True:
            logits = logits.float()
            logits[:, speak] += speak_bias
            if forbid_silence:
                logits[:, silence] = -float("inf")
            token = int(logits.argmax(dim=-1))
            tokens.append(token)
            # The last token is fed too, so that the stream continues from it
            logits, self.position = self.model(
                torch.tensor([[token]], device=self.model.device), self.cache, self.position
            )
            if token in stop or len(tokens) == max_new_tokens:
                break
        self.model.end_turn()
        if tokens[-1] == self.format.im_end:
            self.pending.input_ids += self.format.newline
        return self.format.decode(tokens)

    def _prefill(self) -> torch.Tensor:
        """Send the pending turns to the model, ``PREFILL_FRAMES`` frames at a time."""
        chunk, frames = self.pending, self.frames
        self.pending, self.frames = Chunk(), []
        logits = None
        for first in range(0, len(frames), PREFILL_FRAMES):
            last = min(first + PREFILL_FRAMES, len(frames))
            # Pieces are cut right before a frame's <|vision_start|>
            start = 0 if first == 0 else chunk.frame_positions[first] - 1
            end = len(chunk) if last == len(frames) else chunk.frame_positions[last] - 1
            if first > 0:
                self.model.end_turn()
            logits, self.position = self.model(
                torch.tensor([chunk.input_ids[start:end]], device=self.model.device),
                self.cache,
                self.position,
                frame_embeds=self.model.encode_frames(frames[first:last]),
                frame_positions=[p - start for p in chunk.frame_positions[first:last]],
            )
        assert logits is not None
        return logits
