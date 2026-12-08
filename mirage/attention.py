"""Windowed cross-attention to video frames.

A frame opens a *window* in the text stream: from its ``<|vision_start|>`` token up to the next
window's. The text tokens of a window cross-attend to the image tokens of its frames only, so the
model never keeps past frames around: once the next window opens, past frames are only visible
through the text tokens that attended to them. Text before the first frame reads no frame.

Usually every frame opens its own window (a stream: one frame per tick). The images of one message
of a chat share a window instead: the first opens it, and the others read in it, so that the
question and the answer see all of them.
"""

from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate

import torch
from flash_attn import flash_attn_varlen_func


@dataclass
class Segments:
    """The streams packed one after the other in a row of tokens (training).

    :param index: Stream of each token, ``(n,)``, non-decreasing.
    :param lengths: Number of tokens of each stream.
    :param cu_seqlens: Cumulative ``lengths``, int32, for flash attention.
    :param cu_seqlens_cpu: The same on the CPU, int64.
    """

    index: torch.Tensor
    lengths: list[int]
    cu_seqlens: torch.Tensor
    cu_seqlens_cpu: torch.Tensor

    @classmethod
    def from_index(cls, index: torch.Tensor) -> "Segments":
        lengths = torch.unique_consecutive(index, return_counts=True)[1].tolist()
        cu_seqlens = torch.tensor(list(accumulate(lengths, initial=0)))
        return cls(index, lengths, cu_seqlens.to(index.device, torch.int32), cu_seqlens)

    def positions(self) -> torch.Tensor:
        """Position of each token in its own stream, ``(n,)``."""
        starts = self.cu_seqlens[:-1].long()
        return torch.arange(len(self.index), device=self.index.device) - starts[self.index.long()]

    def flash_kwargs(self) -> dict[str, torch.Tensor | int]:
        """What HF's flash attention needs to keep the streams apart."""
        longest = max(self.lengths)
        return dict(
            cu_seq_lens_q=self.cu_seqlens,
            cu_seq_lens_k=self.cu_seqlens,
            max_length_q=longest,
            max_length_k=longest,
        )


def window_starts(frame_positions: list[int], opens_window: list[bool] | None) -> list[int]:
    """Index of the ``<|vision_start|>`` of the frame that opens each window."""
    if opens_window is None:
        opens_window = [True] * len(frame_positions)
    assert len(opens_window) == len(frame_positions)
    return [p - 1 for p, opens in zip(frame_positions, opens_window) if opens]


def window_tokens(tokens_per_frame: list[int], opens_window: list[bool] | None) -> list[int]:
    """Number of image tokens of each window: those of the frame that opens it and of the frames
    that join it."""
    if opens_window is None:
        return tokens_per_frame
    assert len(opens_window) == len(tokens_per_frame)
    tokens: list[int] = []
    for n, opens in zip(tokens_per_frame, opens_window):
        if opens:
            tokens.append(n)
        else:
            assert tokens, "the first frame has to open a window"
            tokens[-1] += n
    return tokens


@dataclass
class Frames:
    """The frames read by one forward pass, and the text window of each.

    :param embeds: Image tokens of every frame, concatenated, ``(num_image_tokens, dim)``. For
        Qwen3.5, the frame tokens are part of the stream and their keys/values are computed by each
        layer instead, so this is ``None``.
    :param text_index: Positions (in the text stream) of the tokens that belong to a window.
    :param cu_seqlens_q: Cumulative number of text tokens per window, for flash attention.
    :param cu_seqlens_k: Cumulative number of image tokens per window.
    :param tokens_per_window: Number of image tokens of each window (of all its frames).
    :param decoding: Whether these are the windows of decoded tokens, which read the last window.
    """

    embeds: torch.Tensor | None
    text_index: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int
    tokens_per_window: list[int]
    decoding: bool = False

    @classmethod
    def from_positions(
        cls,
        seq_len: int,
        frame_positions: list[int],
        tokens_per_frame: list[int],
        embeds: torch.Tensor | None,
        device: torch.device,
        opens_window: list[bool] | None = None,
    ) -> "Frames":
        """Build the windows of a text stream of ``seq_len`` tokens.

        :param frame_positions: Index of the token after each frame's ``<|vision_start|>``.
        :param opens_window: For each frame, whether it opens a window; the others read in the
            window of the frame before. ``None`` if every frame opens its own.
        """
        starts = window_starts(frame_positions, opens_window)
        return cls.from_windows(
            starts,
            starts[1:] + [seq_len],
            window_tokens(tokens_per_frame, opens_window),
            embeds,
            device,
        )

    @classmethod
    def from_segments(
        cls,
        segments: Segments,
        frame_positions: list[int],
        tokens_per_frame: list[int],
        embeds: torch.Tensor | None,
        device: torch.device,
        opens_window: list[bool] | None = None,
    ) -> "Frames":
        """Build the windows of several streams packed in a row: a window ends at the next window
        of its stream, or at the end of the stream, and the tokens of a stream before its first
        frame are in no window.

        :param frame_positions: Index in the row of the token after each frame's
            ``<|vision_start|>``.
        :param opens_window: See :meth:`from_positions`. The first frame of a stream opens one.
        """
        stream_ends = list(accumulate(segments.lengths))
        starts = window_starts(frame_positions, opens_window)
        ends = []
        for i, start in enumerate(starts):
            stream_end = stream_ends[bisect_right(stream_ends, start)]
            next_start = starts[i + 1] if i + 1 < len(starts) else stream_end
            ends.append(min(next_start, stream_end))
        return cls.from_windows(
            starts, ends, window_tokens(tokens_per_frame, opens_window), embeds, device
        )

    @classmethod
    def from_windows(
        cls,
        starts: list[int],
        ends: list[int],
        tokens_per_window: list[int],
        embeds: torch.Tensor | None,
        device: torch.device,
    ) -> "Frames":
        """The window ``[start, end)`` of every group of frames, in increasing order and not
        overlapping."""
        lengths = [end - start for start, end in zip(starts, ends)]
        assert starts and min(lengths) > 0, "every window needs its own tokens"

        def cumulative(values: list[int]) -> torch.Tensor:
            return torch.tensor(
                list(accumulate(values, initial=0)), dtype=torch.int32, device=device
            )

        # The positions of the windows, one after the other
        lengths_t = torch.tensor(lengths, device=device)
        shifts = torch.tensor(starts, device=device) - (lengths_t.cumsum(0) - lengths_t)
        text_index = torch.arange(sum(lengths), device=device) + shifts.repeat_interleave(lengths_t)
        return cls(
            embeds=embeds,
            text_index=text_index,
            cu_seqlens_q=cumulative(lengths),
            cu_seqlens_k=cumulative(tokens_per_window),
            max_seqlen_q=max(lengths),
            max_seqlen_k=max(tokens_per_window),
            tokens_per_window=tokens_per_window,
        )

    def last_window(self, num_queries: int) -> "Frames":
        """The windows seen while decoding: ``num_queries`` new tokens reading the last window."""
        device = self.cu_seqlens_q.device
        num_tokens = self.tokens_per_window[-1]
        return Frames(
            embeds=None if self.embeds is None else self.embeds[-num_tokens:],
            text_index=torch.arange(num_queries, device=device),
            cu_seqlens_q=torch.tensor([0, num_queries], dtype=torch.int32, device=device),
            cu_seqlens_k=torch.tensor([0, num_tokens], dtype=torch.int32, device=device),
            max_seqlen_q=num_queries,
            max_seqlen_k=num_tokens,
            tokens_per_window=[num_tokens],
            decoding=True,
        )


class CrossAttention(torch.nn.Module):
    """Text queries attend to the image tokens of their window; no position encoding.

    Initialized from the host self-attention layer, and mirrors its structure:

    :param hidden_size: Model dimension.
    :param num_heads: Number of query heads.
    :param num_kv_heads: Number of key/value heads.
    :param head_dim: Dimension of each head.
    :param bias: Whether the q/k/v projections have a bias.
    :param norm: Norm applied to both the queries and the image tokens (a copy of the host's input
        norm), or ``None``.
    :param head_norm: Per-head norm constructor for queries and keys (LFM), or ``None``.
    :param head_gate: Whether each head's output is gated by a sigmoid of the queries (LFM).
    :param post_norm: Norm on the output (a copy of the host's post norm, LFM3), or ``None``.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        bias: bool,
        norm: torch.nn.Module | None = None,
        head_norm: type[torch.nn.Module] | None = None,
        head_gate: bool = False,
        post_norm: torch.nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.q_proj = torch.nn.Linear(hidden_size, num_heads * head_dim, bias=bias)
        self.k_proj = torch.nn.Linear(hidden_size, num_kv_heads * head_dim, bias=bias)
        self.v_proj = torch.nn.Linear(hidden_size, num_kv_heads * head_dim, bias=bias)
        self.o_proj = torch.nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.norm = norm
        self.q_norm = head_norm(head_dim) if head_norm is not None else None
        self.k_norm = head_norm(head_dim) if head_norm is not None else None
        self.gate_proj = torch.nn.Linear(hidden_size, num_heads, bias=False) if head_gate else None
        self.post_norm = post_norm
        # Keys and values of the last frame, kept while decoding
        self.cache: tuple[torch.Tensor, torch.Tensor] | None = None

    def project_kv(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys and values of image tokens ``(n, dim)``."""
        if self.norm is not None:
            images = self.norm(images)
        keys = self.k_proj(images).view(images.shape[0], -1, self.head_dim)
        if self.k_norm is not None:
            keys = self.k_norm(keys)
        return keys, self.v_proj(images).view(images.shape[0], -1, self.head_dim)

    def forward(
        self, x: torch.Tensor, frames: Frames, kv: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        """Cross-attend the window tokens ``x`` ``(n, dim)`` to the keys/values of their frame."""
        inputs = self.norm(x) if self.norm is not None else x
        queries = self.q_proj(inputs).view(x.shape[0], -1, self.head_dim)
        if self.q_norm is not None:
            queries = self.q_norm(queries)
        keys, values = kv
        out = flash_attn_varlen_func(
            queries.to(torch.bfloat16),
            keys.to(torch.bfloat16),
            values.to(torch.bfloat16),
            frames.cu_seqlens_q,
            frames.cu_seqlens_k,
            frames.max_seqlen_q,
            frames.max_seqlen_k,
            dropout_p=0.0,
            causal=False,
        ).to(x.dtype)
        if self.gate_proj is not None:
            out = out * torch.sigmoid(self.gate_proj(inputs))[..., None]
        out = self.o_proj(out.flatten(1))
        return self.post_norm(out) if self.post_norm is not None else out

    def attend(self, hidden_states: torch.Tensor, frames: Frames) -> torch.Tensor:
        """Cross-attention update of a ``(1, seq, dim)`` stream, zero outside the windows.

        While decoding, the keys and values of the last frame are projected once and kept.
        """
        if frames.decoding:
            if self.cache is None:
                self.cache = self.project_kv(frames.embeds)
            kv = self.cache
        else:
            kv = self.project_kv(frames.embeds)
        out = self(hidden_states[0, frames.text_index], frames, kv)
        return torch.zeros_like(hidden_states[0]).index_copy_(0, frames.text_index, out)[None]


class WithCrossAttention:
    """Mixin adding a parallel cross-attention to an HF self-attention module.

    The self-attention keeps its parameter names; the new ones live under ``cross_attn``. The
    frames come in through the ``frames`` keyword, which the HF decoder layers pass along.
    """

    cross_attn: CrossAttention

    def forward(  # pyright: ignore
        self, hidden_states: torch.Tensor, *args, frames: Frames | None = None, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        out, weights = super().forward(hidden_states, *args, **kwargs)  # pyright: ignore
        if frames is not None:
            out = out + self.cross_attn.attend(hidden_states, frames)
        return out, weights


def add_cross_attention(attention: torch.nn.Module, cross_attn: CrossAttention) -> None:
    """Turn an HF attention module into one with a parallel cross-attention, in place."""
    base = type(attention)
    attention.__class__ = type(f"{base.__name__}WithCrossAttention", (WithCrossAttention, base), {})
    attention.cross_attn = cross_attn  # pyright: ignore
