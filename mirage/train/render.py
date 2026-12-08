"""From a stream of frames and turns to the training tokens of a row.

The datasets of the three phases give :class:`Stream` objects, which do not depend on any
tokenizer (they are what ``data/mirapix`` and ``data/miravid`` are turned into). The model is
trained to produce the assistant tokens only:

* :func:`render_stream` (Phases 1 and 2) writes the stream exactly as :class:`StreamFormat` does at
  inference. Supervised tokens are the decision at every frame (``<|silence|>`` or
  ``<|start_speaking|>``) and the reply that follows it, up to the end of the turn. The system
  prompt, the user turns and the frame tags with their timestamps are context.
* :func:`render_chat` (Phase 0) writes an image sample as a plain chat, the images before the
  first user turn and no timestamps. Supervised tokens are the answers, up to the end of the turn.
"""

from dataclasses import dataclass, field
from typing import Literal

import torch

from mirage.losses import IGNORE
from mirage.stream import Chunk, StreamFormat


@dataclass
class Turn:
    """One turn of the dialogue.

    :param role: ``"user"`` or ``"assistant"``.
    :param text: What is said. For the assistant in a streamed dialogue, an empty text is a silence.
    :param supervised: Whether the model is trained to say it (an unsupervised assistant turn is
        only context).
    """

    role: Literal["user", "assistant"]
    text: str
    supervised: bool = True


@dataclass
class Frame:
    """A frame, as a ``(3, H, W)`` uint8 tensor, the time it arrives at, and the turns that follow.

    :param piece: Which piece of one item shown in several this frame is (the pieces share its
        time and are told apart by this index in their timestamp), or ``None``.
    """

    image: torch.Tensor
    time: float
    turns: list[Turn] = field(default_factory=list)
    piece: int | None = None


@dataclass
class Stream:
    """A system prompt and frames with their dialogue.

    :param preamble: Turns before the first frame: standing instructions of the user, or the
        narration of the part of a video that is not shown.
    :param timing_loss: Whether the decisions (``<|silence|>`` and ``<|start_speaking|>``) are
        supervised. When not, only the text of the replies is: used where the answer comes after
        the clip and its timing is not what is taught.
    """

    system_prompt: str | None
    frames: list[Frame]
    preamble: list[Turn] = field(default_factory=list)
    timing_loss: bool = True


@dataclass
class Rendered:
    """The tokens of a stream.

    :param input_ids: Token ids.
    :param labels: Next-token targets: ``labels[i]`` is ``input_ids[i + 1]`` if that token is
        supervised, else :data:`mirage.losses.IGNORE`.
    :param frame_positions: Position of each frame in ``input_ids``, see :class:`Chunk`.
    :param opens_window: Whether each frame opens a cross-attention window, see
        :class:`mirage.attention.Frames`.
    :param frames: The frames' images.
    """

    input_ids: list[int]
    labels: list[int]
    frame_positions: list[int]
    opens_window: list[bool]
    frames: list[torch.Tensor]


class _Writer:
    """A :class:`Chunk` that remembers which of its tokens are supervised."""

    def __init__(self) -> None:
        self.chunk = Chunk()
        self.supervised: list[bool] = []

    def write(self, writer, *args, supervised: bool = False) -> None:
        start = len(self.chunk)
        writer(self.chunk, *args)
        self.supervised += [supervised] * (len(self.chunk) - start)

    def add(self, ids: list[int], supervised: bool) -> None:
        self.chunk.input_ids += ids
        self.supervised += [supervised] * len(ids)

    def turn(self, fmt: StreamFormat, turn: Turn) -> None:
        """A turn of a stream: a user turn, a reply or a silence."""
        if turn.role == "user":
            self.write(fmt.user, turn.text)
        elif turn.text:
            self.write(fmt.reply, turn.text, supervised=turn.supervised)
        else:
            self.write(fmt.silence, supervised=turn.supervised)

    def image(self, fmt: StreamFormat) -> None:
        """The frame tags of a frame without timestamp."""
        self.add([fmt.vision_start], supervised=False)
        self.chunk.frame_positions.append(len(self.chunk))
        self.add([fmt.vision_end], supervised=False)

    def finish(
        self,
        frames: list[torch.Tensor],
        opens_window: list[bool],
        fmt: StreamFormat,
        timing_loss: bool = True,
    ) -> Rendered:
        ids = self.chunk.input_ids
        decisions = {fmt.silence_id, fmt.speak_id}
        targets = [
            i if s and (timing_loss or i not in decisions) else IGNORE
            for i, s in zip(ids[1:], self.supervised[1:])
        ]
        return Rendered(ids, targets + [IGNORE], self.chunk.frame_positions, opens_window, frames)


def render_stream(stream: Stream, fmt: StreamFormat) -> Rendered:
    """The tokens of a streamed dialogue, as the model reads it at inference."""
    out = _Writer()
    out.write(fmt.begin)
    if stream.system_prompt is not None:
        out.write(fmt.system, stream.system_prompt)
    for turn in stream.preamble:
        out.turn(fmt, turn)
    for frame in stream.frames:
        out.write(fmt.frame, frame.time, frame.piece)
        for turn in frame.turns:
            out.turn(fmt, turn)
    # One frame per tick: every frame opens its own window
    opens_window = [True] * len(stream.frames)
    return out.finish(
        [frame.image for frame in stream.frames], opens_window, fmt, stream.timing_loss
    )


def render_chat(stream: Stream, fmt: StreamFormat, think: bool = False) -> Rendered:
    """The tokens of an image sample as a chat: the images come first, then the turns of the
    dialogue (which are those of the first frame). The images are one window: the first opens it
    and the question and the answers read all of them.

    :param think: Whether the header of an assistant turn ends with an empty ``<think></think>``
        block, which is context and not supervised.
    """
    out = _Writer()
    out.write(fmt.begin)
    if stream.system_prompt is not None:
        out.write(fmt.system, stream.system_prompt)
    for _ in stream.frames:
        out.image(fmt)
    for turn in stream.frames[0].turns:
        header = f"{turn.role}\n" + (
            "<think></think>" if think and turn.role == "assistant" else ""
        )
        out.add([fmt.im_start, *fmt.encode(header, strip=False)], supervised=False)
        supervised = turn.role == "assistant" and turn.supervised
        out.add(fmt.encode(turn.text), supervised=supervised)
        out.add([fmt.im_end, *fmt.newline], supervised=supervised)
    opens_window = [i == 0 for i in range(len(stream.frames))]
    return out.finish([frame.image for frame in stream.frames], opens_window, fmt)
