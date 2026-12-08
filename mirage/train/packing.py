"""Rows of packed streams, and the sampler that mixes the datasets of a phase.

Several streams share one row of tokens, so that short streams do not leave the GPU idle. The
streams of a row do not see each other (see :meth:`mirage.model.Mirage.forward_train`); ``segments``
gives the stream of each token. A pack holds streams up to a budget of frames, or a fixed number:

* Phase 0 packs 20 image samples per row, of which the row keeps those that fit its budget;
* Phase 1 packs the videos of the packed datasets (up to 315 frames);
* Phase 2 does not pack: a row is one stream (:class:`Singles`).

Whatever the pack, a row stays within a :class:`Budget` of text and image tokens.
"""

import random
from bisect import bisect_left
from dataclasses import dataclass, replace
from typing import Callable, Sequence

import torch
from torch.utils.data import Dataset, Sampler

from mirage.losses import IGNORE
from mirage.stream import StreamFormat
from mirage.train.render import Rendered, Stream
from mirage.vision import VisionEncoder

#: Side of the black frame shown where a frame has no picture
BLANK_SIDE = 56


@dataclass(frozen=True)
class Budget:
    """What a row may hold.

    :param length: Tokens of the text of the row, which is cut there.
    :param image_tokens: Tokens of the images of the row (see :meth:`VisionEncoder.num_tokens`).
    """

    length: int
    image_tokens: int


@dataclass
class Row:
    """Streams packed one after the other.

    :param input_ids: ``(n,)`` token ids.
    :param labels: ``(n,)`` next-token targets, :data:`mirage.losses.IGNORE` where not supervised.
    :param segments: ``(n,)`` int32 index of the stream of each token.
    :param frames: Images of all the frames, ``(3, H, W)`` uint8.
    :param frame_positions: Position of each frame in the row.
    :param opens_window: Whether each frame opens a cross-attention window, see
        :class:`mirage.train.render.Rendered`.
    """

    input_ids: torch.Tensor
    labels: torch.Tensor
    segments: torch.Tensor
    frames: list[torch.Tensor]
    frame_positions: list[int]
    opens_window: list[bool]

    def truncated(self, length: int) -> "Row":
        """The first ``length`` tokens of the row, with the frames that are read in them. The last
        token has no target any more."""
        n = bisect_left(self.frame_positions, length)
        labels = self.labels[:length].clone()
        labels[-1] = IGNORE
        return Row(
            self.input_ids[:length],
            labels,
            self.segments[:length],
            self.frames[:n],
            self.frame_positions[:n],
            self.opens_window[:n],
        )


def pack_row(streams: list[Rendered]) -> Row:
    """Put rendered streams one after the other."""
    starts, total = [], 0
    for stream in streams:
        starts.append(total)
        total += len(stream.input_ids)
    return Row(
        input_ids=torch.tensor([i for s in streams for i in s.input_ids]),
        labels=torch.tensor([i for s in streams for i in s.labels]),
        segments=torch.cat(
            [torch.full((len(s.input_ids),), k, dtype=torch.int32) for k, s in enumerate(streams)]
        ),
        frames=[f for s in streams for f in s.frames],
        frame_positions=[p + start for s, start in zip(streams, starts) for p in s.frame_positions],
        opens_window=[opens for s in streams for opens in s.opens_window],
    )


def collate(rows: list[Row], preprocess: Callable[[torch.Tensor], torch.Tensor]) -> dict:
    """The batch of one row, as the trainer reads it.

    :param preprocess: Turns the image of a frame into the patches the vision encoder reads (see
        :meth:`mirage.vision.VisionEncoder.preprocess`).
    """
    (row,) = rows
    frames, positions, opens = row.frames, row.frame_positions, row.opens_window
    if not frames:
        # A row without a frame (cut before its first one) reads a blank frame from its start:
        # the vision encoder fails on no frame, and every rank must run it and the cross-attention
        # so that DeepSpeed gets the gradients it reduces across ranks. A frame is read from the
        # token after its ``<|vision_start|>``, so the first token stands in for that marker.
        frames, positions = [torch.zeros(3, BLANK_SIDE, BLANK_SIDE, dtype=torch.uint8)], [1]
        opens = [True]
    return dict(
        input_ids=row.input_ids[None],
        labels=row.labels[None],
        segments=row.segments[None],
        frames=[preprocess(frame) for frame in frames],
        frame_positions=positions,
        opens_window=opens,
    )


class PackedDataset(Dataset):
    """Greedy packing of a dataset of streams, fixed by ``seed``: a pack takes streams in a random
    order until the next one would exceed the frame budget or the maximum number of streams.

    :param max_items: Streams per pack.
    :param frames_of: Number of frames of stream ``i``, known without loading it (for the videos,
        from the cache of their durations). Needed with ``budget``.
    :param budget: Frames per pack, or ``None`` for packs of ``max_items`` streams.
    """

    def __init__(
        self,
        dataset: Dataset,
        max_items: int,
        seed: int = 0,
        frames_of: Callable[[int], int] | None = None,
        budget: int | None = None,
    ) -> None:
        self.dataset = dataset
        order = list(range(len(dataset)))  # pyright: ignore
        random.Random(seed).shuffle(order)
        self.packs: list[list[int]] = []
        current: list[int] = []
        frames = 0
        for index in order:
            n = frames_of(index) if frames_of else 0
            assert budget is None or n <= budget, (
                f"stream {index} has {n} frames, above the budget of {budget}"
            )
            if current and (
                (budget is not None and frames + n > budget) or len(current) == max_items
            ):
                self.packs.append(current)
                current, frames = [], 0
            current.append(index)
            frames += n
        self.packs.append(current)

    def __len__(self) -> int:
        return len(self.packs)

    def __getitem__(self, index: int) -> list[Stream]:
        return [self.dataset[i] for i in self.packs[index]]

    def set_epoch(self, epoch: int) -> None:
        """Draw the streams anew; the packs stay the same."""
        self.dataset.set_epoch(epoch)  # pyright: ignore


class Singles(Dataset):
    """A dataset of streams, as packs of one stream."""

    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)  # pyright: ignore

    def __getitem__(self, index: int) -> list[Stream]:
        return [self.dataset[index]]

    def set_epoch(self, epoch: int) -> None:
        self.dataset.set_epoch(epoch)  # pyright: ignore


def first_fit(lengths: list[int], images: list[int], budget: Budget) -> list[int]:
    """The streams that a row keeps, in order: each one that fits what is left of the budget. The
    last stream is kept whatever its size if none was, so that a row is never empty.

    :param lengths: Tokens of each stream.
    :param images: Image tokens of each stream.
    """
    kept, length, image = [], 0, 0
    for i, (n, m) in enumerate(zip(lengths, images)):
        fits = length + n <= budget.length and image + m <= budget.image_tokens
        if fits or (i == len(lengths) - 1 and not kept):
            kept.append(i)
            length, image = length + n, image + m
    return kept


class Rows(Dataset):
    """The rows of a dataset of packs, within a budget.

    A row of one stream keeps the frames of the stream that fit the image budget (the text is cut
    before the first one that does not). Of a pack of several streams, the streams above the image
    budget are dropped, then the others are kept in order as far as they fit the budget (see
    :func:`first_fit`). The text of the row is cut at the budget in both cases.

    :param vision: Counts the image tokens of a frame.
    :param render: :func:`mirage.train.render.render_stream` or ``render_chat``.
    :param shared_system_prompt: Whether the streams of a pack share one system prompt, that of
        the first stream left after the image budget: the pack is one chat.
    """

    def __init__(
        self,
        packs: Dataset,
        fmt: StreamFormat,
        render: Callable[[Stream, StreamFormat], Rendered],
        vision: VisionEncoder,
        budget: Budget,
        shared_system_prompt: bool = False,
    ) -> None:
        self.packs = packs
        self.fmt = fmt
        self.render = render
        self.vision = vision
        self.budget = budget
        self.shared_system_prompt = shared_system_prompt

    def __len__(self) -> int:
        return len(self.packs)  # pyright: ignore

    def set_epoch(self, epoch: int) -> None:
        self.packs.set_epoch(epoch)  # pyright: ignore

    def image_tokens(self, stream: Stream) -> list[int]:
        """Image tokens of each frame of a stream."""
        return [self.vision.num_tokens(*frame.image.shape[-2:]) for frame in stream.frames]

    def __getitem__(self, index: int) -> Row:
        streams = self.packs[index]
        if len(streams) == 1:
            row = pack_row([self.render(streams[0], self.fmt)])
            total = 0
            for position, n in zip(row.frame_positions, self.image_tokens(streams[0])):
                total += n
                if total > self.budget.image_tokens:
                    return row.truncated(min(self.budget.length, position - 1))
            return row.truncated(self.budget.length)
        images = [sum(self.image_tokens(stream)) for stream in streams]
        fitting = [i for i, n in enumerate(images) if n <= self.budget.image_tokens]
        rendered = [
            self.render(
                replace(streams[i], system_prompt=None)
                if self.shared_system_prompt and k > 0
                else streams[i],
                self.fmt,
            )
            for k, i in enumerate(fitting)
        ]
        kept = first_fit(
            [len(r.input_ids) for r in rendered], [images[i] for i in fitting], self.budget
        )
        return pack_row([rendered[k] for k in kept]).truncated(self.budget.length)


class MixtureSampler(Sampler[int]):
    """Indices of a concatenation of datasets, in the proportions ``ratios``.

    The reference dataset, the one that is the smallest relative to its ratio, is seen once per
    epoch; the others are sampled without replacement, in proportion, and continue where they
    stopped at the next epoch. The order within an epoch is random.

    :param sizes: Length of each dataset.
    :param ratios: Share of each dataset in the samples, summing to 1.
    """

    def __init__(self, sizes: Sequence[int], ratios: Sequence[float], seed: int = 0) -> None:
        assert len(sizes) == len(ratios) and abs(sum(ratios) - 1) < 1e-5
        reference = min(range(len(sizes)), key=lambda i: sizes[i] / ratios[i])
        self.sizes = list(sizes)
        self.counts = [int(sizes[reference] * r / ratios[reference]) for r in ratios]
        assert all(c <= s for c, s in zip(self.counts, sizes)), "no oversampling"
        self.starts = [sum(sizes[:i]) for i in range(len(sizes))]
        self.seed = seed
        self.seen = [0] * len(sizes)
        self.epoch = 0

    def __len__(self) -> int:
        return sum(self.counts)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _take(self, dataset: int) -> list[int]:
        """The next samples of a dataset, going through it in a new random order each pass."""
        indices, missing = [], self.counts[dataset]
        while missing:
            current_pass, offset = divmod(self.seen[dataset], self.sizes[dataset])
            order = torch.randperm(
                self.sizes[dataset],
                generator=torch.Generator().manual_seed(
                    self.seed + 1_000_003 * dataset + 10_007 * current_pass
                ),
            )
            n = min(missing, self.sizes[dataset] - offset)
            indices += (self.starts[dataset] + order[offset : offset + n]).tolist()
            self.seen[dataset] += n
            missing -= n
        return indices

    def __iter__(self):
        indices = [i for dataset in range(len(self.sizes)) for i in self._take(dataset)]
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        for i in torch.randperm(len(indices), generator=generator).tolist():
            yield indices[i]
