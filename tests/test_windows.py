"""Cross-attention windows: which text tokens read which frames."""

import torch

from mirage.attention import Frames, Segments
from mirage.stream import StreamFormat
from mirage.train.packing import pack_row
from mirage.train.render import Frame, Stream, Turn, render_chat, render_stream

TOKENS = ["<|vision_start|>", "<|vision_end|>", "<|im_start|>", "<|im_end|>"]


class ToyTokenizer:
    """One id per character, and ids above 1000 for the special tokens."""

    unk_token_id = -1
    bos_token_id = 1

    def convert_tokens_to_ids(self, token):
        return 1000 + TOKENS.index(token)

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def image():
    return torch.zeros(3, 4, 4, dtype=torch.uint8)


def fmt():
    return StreamFormat(
        ToyTokenizer(), silence_id=2000, add_bos=False, frame_delimiters=tuple(TOKENS[:2])
    )


def windows(rendered, tokens_per_frame):
    """``(start, end, image tokens)`` of every window of a rendered stream."""
    frames = Frames.from_positions(
        len(rendered.input_ids),
        rendered.frame_positions,
        tokens_per_frame,
        None,
        torch.device("cpu"),
        rendered.opens_window,
    )
    q, k = frames.cu_seqlens_q.tolist(), frames.cu_seqlens_k.tolist()
    starts = frames.text_index[torch.tensor(q[:-1])].tolist()
    return [(s, s + q[i + 1] - q[i], k[i + 1] - k[i]) for i, s in enumerate(starts)]


def test_chat_images_share_one_window():
    """Three images in one user turn: the question and the answer read all of them."""
    chat = Stream(
        "sys",
        [Frame(image(), 0.0, [Turn("user", "what?"), Turn("assistant", "a")]), Frame(image(), 0.0)]
        + [Frame(image(), 0.0)],
    )
    out = render_chat(chat, fmt())
    assert out.opens_window == [True, False, False]
    first = out.frame_positions[0] - 1
    assert windows(out, [5, 7, 11]) == [(first, len(out.input_ids), 23)]


def test_stream_frames_open_their_own_window():
    """A frame per tick, pieces of one item included: a window per frame, up to the next frame."""
    frames = [
        Frame(image(), 0.0, [Turn("assistant", "")]),
        Frame(image(), 1.0, [Turn("assistant", "")], piece=0),
        Frame(image(), 1.0, [Turn("assistant", "hi")], piece=1),
    ]
    out = render_stream(Stream("sys", frames), fmt())
    assert out.opens_window == [True, True, True]
    starts = [p - 1 for p in out.frame_positions]
    assert windows(out, [5, 7, 11]) == [
        (starts[0], starts[1], 5),
        (starts[1], starts[2], 7),
        (starts[2], len(out.input_ids), 11),
    ]


def test_packed_row_windows_stop_at_their_stream():
    """A chat packed after a stream: its window ends with it, and the stream's last one with it."""
    stream = render_stream(Stream("s", [Frame(image(), 0.0, [Turn("assistant", "")])] * 2), fmt())
    chat = render_chat(
        Stream("s", [Frame(image(), 0.0, [Turn("user", "q"), Turn("assistant", "a")])] * 2), fmt()
    )
    row = pack_row([stream, chat])
    assert row.opens_window == [True, True, True, False]
    n = len(stream.input_ids)
    segments = Segments.from_index(torch.tensor([0] * n + [1] * len(chat.input_ids)))
    frames = Frames.from_segments(
        segments, row.frame_positions, [5, 7, 11, 13], None, torch.device("cpu"), row.opens_window
    )
    starts = [p - 1 for p in row.frame_positions]
    assert frames.tokens_per_window == [5, 7, 24]
    assert frames.cu_seqlens_k.tolist() == [0, 5, 12, 36]
    assert frames.cu_seqlens_q.diff().tolist() == [
        starts[1] - starts[0],
        n - starts[1],
        len(row.input_ids) - starts[2],
    ]
