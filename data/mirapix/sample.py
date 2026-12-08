"""The stream a :class:`~data.mirapix.dataset.MirapixDataset` produces, independent of any tokenizer.

A stream sample lists its frames in arrival order. The dialogue is attached to the frame it happens
at, in the order it is said, so a renderer (``mirage/stream.py``) can write the system prompt, then
for each frame the frame tag followed by its turns. The model answers every frame: a turn of the
assistant with an empty text is the silence token, any other is a spoken reply.
"""

from dataclasses import dataclass, field
from typing import Literal

from PIL import Image


@dataclass
class Turn:
    """One turn of the dialogue.

    :param role: ``"user"`` for what the user says, ``"assistant"`` for what the model must say.
    :param text: the words of the turn. For the assistant, an empty text means it stays silent.
    :param supervised: whether the turn is part of the loss. A silence within one tick of several
        pieces is not: the pieces arrive as one rendering and the model decides once.
    """

    role: Literal["user", "assistant"]
    text: str
    supervised: bool = True


@dataclass
class StreamFrame:
    """One frame of a stream and the turns attached to it.

    :param image: the picture shown, or None for a moment without a picture.
    :param time: arrival time of the frame in seconds, which is its tick times the cadence.
    :param piece: which piece of one item shown in pieces this frame is, the item counting as 0, or
        None. The pieces share the time of the item and are told apart by this index in their tag.
    :param turns: the turns that follow the frame, up to the next one. Every frame has at least one
        turn of the assistant: a silence, or the replies it owes.
    """

    image: Image.Image | None
    time: float
    turns: list[Turn] = field(default_factory=list)
    piece: int | None = None


@dataclass
class StreamSample:
    """A synthetic image stream with its dialogue.

    :param system_prompt: system prompt of the stream, or None for a stream without one.
    :param preamble: user turn that comes before the first frame and holds the standing
        instructions given up front, one per line, or None.
    :param frames: the frames, in arrival order.
    """

    system_prompt: str | None
    preamble: str | None
    frames: list[StreamFrame]
