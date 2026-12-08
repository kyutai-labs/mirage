"""Frame preprocessing and vision encoders.

Every frame is resized to a budget of at most 448² pixels (``MAX_AREA``), keeping its aspect ratio,
cut into patches and encoded on its own by the backbone's vision tower, which returns one
``(tokens, dim)`` tensor per frame, as a grid of tokens. The towers are the backbones' own, except
for the patch embedding: MIRAGE encodes one frame at a time, so the temporal patch of Qwen and LFM3
(two frames) is folded into one.
"""

from functools import lru_cache
from math import ceil, floor

import torch
import torchvision.transforms.v2.functional as TF
from einops import rearrange

MAX_AREA = 448 * 448


def resize_max_area(
    frame: torch.Tensor, multiple: int, max_area: int = MAX_AREA, max_ratio: int = 10
) -> torch.Tensor:
    """Resize a ``(3, H, W)`` uint8 frame to at most ``max_area`` pixels, keeping its aspect
    ratio, with both sides rounded down to a multiple of ``multiple``."""
    height, width = frame.shape[-2:]
    w, h = max(width, height // max_ratio), max(height, width // max_ratio)
    if w * h > max_area:
        scale = (max_area / (w * h)) ** 0.5
        w, h = int(w * scale), int(h * scale)
    min_size = ceil(56 / multiple) * multiple
    w = max(min_size, floor(w / multiple) * multiple)
    h = max(min_size, floor(h / multiple) * multiple)
    if (h, w) == (height, width):
        return frame
    return TF.resize(frame[None], [h, w], interpolation=TF.InterpolationMode.BICUBIC)[0]


class PatchEmbedLinear(torch.nn.Linear):
    """The Conv3d patch embedding of a Qwen vision tower, for one frame and as a matmul."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.flatten(1)).view(x.shape[0], -1, 1, 1, 1)


class VisionEncoder(torch.nn.Module):
    """Interface: ``preprocess`` one frame, then encode a batch of frames.

    ``max_area`` is the largest frame area in pixels; the first training phase uses larger frames
    than the later phases and the evaluation.
    """

    max_area = MAX_AREA
    #: Side of the group of patches that the encoder merges into one token
    merge_size = 2

    def preprocess(self, frame: torch.Tensor) -> torch.Tensor:
        """Turn a ``(3, H, W)`` uint8 frame into its ``(grid_h, grid_w, patch_dim)`` patches."""
        raise NotImplementedError

    @lru_cache(maxsize=None)
    def num_tokens(self, height: int, width: int) -> int:
        """Tokens that the encoder gives for a frame of ``height`` x ``width`` pixels."""
        grid_h, grid_w = self.preprocess(torch.zeros(3, height, width, dtype=torch.uint8)).shape[:2]
        return grid_h * grid_w // self.merge_size**2

    def forward(self, frames: list[torch.Tensor]) -> list[torch.Tensor]:
        """Encode preprocessed frames into one ``(height, width, dim)`` grid of tokens each."""
        raise NotImplementedError


def _split_grids(
    tokens: torch.Tensor, frames: list[torch.Tensor], merge: int
) -> list[torch.Tensor]:
    """Split the tokens of a batch of frames into one ``(height, width, dim)`` grid per frame."""
    sizes = [(f.shape[0] // merge, f.shape[1] // merge) for f in frames]
    chunks = tokens.split([h * w for h, w in sizes])
    return [chunk.view(h, w, -1) for chunk, (h, w) in zip(chunks, sizes)]


def _grid(frames: list[torch.Tensor]) -> torch.Tensor:
    return torch.tensor([[1, f.shape[0], f.shape[1]] for f in frames], dtype=torch.int)


class QwenVision(VisionEncoder):
    """Vision tower of Qwen2.5-VL and Qwen3.5, including their patch merger.

    :param tower: The HF vision model, with its patch embedding replaced by
        :class:`PatchEmbedLinear`.
    :param mean: Per-channel normalization mean.
    :param std: Per-channel normalization std.
    """

    chunk_frames = 64

    def __init__(self, tower: torch.nn.Module, mean: list[float], std: list[float]) -> None:
        super().__init__()
        self.tower = tower
        self.patch_size = tower.config.patch_size
        self.merge_size = tower.config.spatial_merge_size
        self.mean, self.std = mean, std

    def preprocess(self, frame: torch.Tensor) -> torch.Tensor:
        frame = resize_max_area(frame, self.patch_size * self.merge_size, self.max_area)
        # Normalized in bfloat16, as in training
        pixels = (frame.float() / 255).to(torch.bfloat16)
        mean = torch.tensor(self.mean, dtype=torch.bfloat16)[:, None, None]
        std = torch.tensor(self.std, dtype=torch.bfloat16)[:, None, None]
        pixels = (pixels - mean) / std
        patches = rearrange(
            pixels,
            "c (h m1 p1) (w m2 p2) -> (h w m1 m2) (c p1 p2)",
            m1=self.merge_size,
            m2=self.merge_size,
            p1=self.patch_size,
            p2=self.patch_size,
        )
        grid_h, grid_w = frame.shape[1] // self.patch_size, frame.shape[2] // self.patch_size
        return patches.view(grid_h, grid_w, -1)

    def forward(self, frames: list[torch.Tensor]) -> list[torch.Tensor]:
        # Chunked over frames to bound the memory of long videos; frames never attend to each other
        embeds = []
        for start in range(0, len(frames), self.chunk_frames):
            chunk = frames[start : start + self.chunk_frames]
            pixels = torch.cat([f.flatten(0, 1) for f in chunk]).to(torch.bfloat16)
            embeds.append(self.tower(pixels, grid_thw=_grid(chunk).to(pixels.device)).pooler_output)
        return _split_grids(torch.cat(embeds), frames, self.merge_size)


class Lfm3Vision(VisionEncoder):
    """Vision tower and projector of LFM3-VL."""

    def __init__(self, tower: torch.nn.Module, projector: torch.nn.Module) -> None:
        super().__init__()
        from mirage.models.lfm3.image_processing_lfm3_vl import Lfm3VlImageProcessor

        self.tower = tower
        self.projector = projector
        self.processor = Lfm3VlImageProcessor(temporal_patch_size=1)
        self.merge_size = tower.spatial_merge_size

    def preprocess(self, frame: torch.Tensor) -> torch.Tensor:
        frame = resize_max_area(frame, 2 * self.tower.config.patch_size, self.max_area)
        out = self.processor(images=[frame], return_tensors="pt")
        _, grid_h, grid_w = out["image_grid_thw"][0].tolist()
        return out["pixel_values"].view(grid_h, grid_w, -1).to(torch.bfloat16)

    def forward(self, frames: list[torch.Tensor]) -> list[torch.Tensor]:
        from transformers.vision_utils import get_vision_cu_seqlens, get_vision_position_ids

        grid = _grid(frames)
        pixels = torch.cat([f.flatten(0, 1) for f in frames])
        cu_seqlens = get_vision_cu_seqlens(grid)
        features = self.tower(
            pixels,
            grid_thw=grid,
            position_ids=get_vision_position_ids(grid, self.merge_size).to(pixels.device),
            cu_seqlens=cu_seqlens.to(pixels.device),
            max_seqlen=int((cu_seqlens[1:] - cu_seqlens[:-1]).max()),
        ).last_hidden_state
        return _split_grids(self.projector(features), frames, self.merge_size)


class Lfm2Vision(VisionEncoder):
    """SigLIP2 vision tower and projector of LFM2.5-VL.

    :param processor: The backbone's HF image processor, without tiling.
    """

    def __init__(
        self, tower: torch.nn.Module, projector: torch.nn.Module, processor: object
    ) -> None:
        super().__init__()
        self.tower = tower
        self.projector = projector
        self.processor = processor

    def preprocess(self, frame: torch.Tensor) -> torch.Tensor:
        # The processor snaps the 28-multiple resize to multiples of 32
        frame = resize_max_area(frame, 28, self.max_area)
        out = self.processor(images=[frame], return_tensors="pt")  # pyright: ignore
        grid_h, grid_w = out["spatial_shapes"][0].tolist()
        return out["pixel_values"][0, : grid_h * grid_w].view(grid_h, grid_w, -1).to(torch.bfloat16)

    def forward(self, frames: list[torch.Tensor]) -> list[torch.Tensor]:
        # The frames of a stream share one size; those of the streams packed in a training row
        # may not, and are then padded and masked
        shapes = [tuple(f.shape[:2]) for f in frames]
        pixels = torch.nn.utils.rnn.pad_sequence(
            [f.flatten(0, 1) for f in frames], batch_first=True
        )
        mask = None
        if len(set(shapes)) > 1:
            sizes = torch.tensor([h * w for h, w in shapes], device=pixels.device)
            mask = (torch.arange(pixels.shape[1], device=pixels.device) < sizes[:, None]).long()
        features = self.tower(
            pixel_values=pixels,
            spatial_shapes=torch.tensor(shapes),
            pixel_attention_mask=mask,
        ).last_hidden_state
        return [
            self.projector(f[: h * w].view(1, h, w, -1))[0] for f, (h, w) in zip(features, shapes)
        ]
