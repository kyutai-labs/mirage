"""Text format of a MIRAGE stream.

A stream interleaves frames with dialogue turns. Every frame is tagged with image delimiters and
its timestamp, and the model answers each frame with either a silence token or a speak token
followed by its reply::

    <|im_start|>system\n{prompt}<|im_end|>\n
    <|vision_start|>[frame]<|vision_end|>00:00.00<|silence|>
    <|vision_start|>[frame]<|vision_end|>00:01.00<|im_start|>user\n{question}<|im_end|>\n
    <|start_speaking|>{reply}<|im_end|>\n
    ...

Frames are not tokens of the text stream: :class:`Chunk` records where each frame sits
(right after its ``<|vision_start|>``), and the model reads it there, through cross-attention.
"""

from dataclasses import dataclass, field

from transformers import PreTrainedTokenizerBase

SILENCE = "<|silence|>"
SPEAK = "<|start_speaking|>"


def format_timestamp(t: float, piece: int | None = None) -> str:
    """Render a frame time in seconds as ``MM:SS.cc``, followed by ``-piece`` for a frame that is
    one piece of an item shown in several (the pieces share the time of the item)."""
    minutes, centiseconds = divmod(round(t * 100), 6000)
    seconds, centiseconds = divmod(centiseconds, 100)
    suffix = "" if piece is None else f"-{piece}"
    return f"{minutes:02d}:{seconds:02d}.{centiseconds:02d}{suffix}"


@dataclass
class Chunk:
    """A piece of stream: token ids and the position of each frame in them.

    :param input_ids: Token ids of the text stream.
    :param frame_positions: For each frame, the index of the token that follows its
        ``<|vision_start|>`` token, i.e. where the frame is read in the stream.
    """

    input_ids: list[int] = field(default_factory=list)
    frame_positions: list[int] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.input_ids)


class StreamFormat:
    """Renders turns and frames into token ids, the way the MIRAGE models were trained.

    :param tokenizer: The backbone's tokenizer.
    :param silence_id: Id of the silence token, the first id after the backbone's vocabulary.
    :param add_bos: Whether the stream starts with the tokenizer's BOS token (LFM models).
    :param frame_delimiters: The tokens around a frame, ``<|vision_start|>`` / ``<|vision_end|>``
        (``<|image_start|>`` / ``<|image_end|>`` for LFM2.5).
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        silence_id: int,
        add_bos: bool,
        frame_delimiters: tuple[str, str],
    ) -> None:
        self.tokenizer = tokenizer
        self.silence_id = silence_id
        self.speak_id = silence_id + 1
        self.add_bos = add_bos
        self.vision_start = self._special(frame_delimiters[0])
        self.vision_end = self._special(frame_delimiters[1])
        self.im_start = self._special("<|im_start|>")
        self.im_end = self._special("<|im_end|>")
        self.newline = self.encode("\n", strip=False)

    def _special(self, token: str) -> int:
        token_id = self.tokenizer.convert_tokens_to_ids(token)
        assert isinstance(token_id, int) and token_id != self.tokenizer.unk_token_id, token
        return token_id

    def encode(self, text: str, strip: bool = True) -> list[int]:
        """Tokenize plain text; leading and trailing spaces are stripped, as in training."""
        return self.tokenizer.encode(text.strip() if strip else text, add_special_tokens=False)

    def decode(self, token_ids: list[int]) -> str:
        """Decode generated ids into the reply text, without the structural tokens."""
        token_ids = [i for i in token_ids if i < self.silence_id]
        return self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()

    def begin(self, chunk: Chunk) -> None:
        """Open a stream with the BOS token, if the backbone uses one."""
        if self.add_bos:
            chunk.input_ids.append(self.tokenizer.bos_token_id)

    def system(self, chunk: Chunk, prompt: str) -> None:
        chunk.input_ids += [self.im_start, *self.encode("system\n", strip=False)]
        chunk.input_ids += [*self.encode(prompt), self.im_end, *self.newline]

    def frame(self, chunk: Chunk, t: float, piece: int | None = None) -> None:
        chunk.input_ids.append(self.vision_start)
        chunk.frame_positions.append(len(chunk.input_ids))
        chunk.input_ids += [self.vision_end, *self.encode(format_timestamp(t, piece))]

    def user(self, chunk: Chunk, text: str) -> None:
        chunk.input_ids += [self.im_start, *self.encode("user\n", strip=False)]
        chunk.input_ids += [*self.encode(text), self.im_end, *self.newline]

    def silence(self, chunk: Chunk) -> None:
        chunk.input_ids.append(self.silence_id)

    def reply(self, chunk: Chunk, text: str) -> None:
        """A teacher-forced assistant reply."""
        chunk.input_ids += [self.speak_id, *self.encode(text), self.im_end, *self.newline]
