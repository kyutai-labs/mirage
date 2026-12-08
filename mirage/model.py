"""MIRAGE model: a vision-language backbone that reads video frames through cross-attention.

A model is made of the backbone's vision encoder and language model, plus

* a windowed cross-attention block in (some of) the attention layers of the language model,
  in parallel with self-attention (see :mod:`mirage.attention`);
* two structural tokens appended to the vocabulary, ``<|silence|>`` and ``<|start_speaking|>``,
  with their own embeddings and output rows (:class:`StructuralTokens`).

The backbone-specific parts (building the HF modules, inserting the cross-attention, position
ids) are in :mod:`mirage.models`.
"""

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import safetensors.torch
import torch
from huggingface_hub import snapshot_download
from transformers import PretrainedConfig, PreTrainedTokenizerFast

from mirage.attention import Frames, Segments
from mirage.stream import StreamFormat
from mirage.vision import VisionEncoder

BACKBONES = ("qwen2_5_vl", "qwen3_5", "lfm2_vl", "lfm3_vl")


@dataclass
class MirageConfig:
    """What a released checkpoint stores next to its weights.

    :param backbone: One of :data:`BACKBONES`.
    :param hf_config: Config of the backbone's original HF model.
    :param system_prompt: The model's default system prompt, used on every stream.
    """

    backbone: str
    hf_config: dict[str, Any]
    system_prompt: str

    @classmethod
    def load(cls, path: str | Path) -> "MirageConfig":
        return cls(**json.loads(Path(path).read_text()))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))


class StructuralTokens(torch.nn.Module):
    """Embeddings and output rows of the two tokens appended to the vocabulary.

    The ids of ``<|silence|>`` and ``<|start_speaking|>`` are ``vocab_size`` and ``vocab_size + 1``.
    Each output row has a learned bias, which sets the threshold between speaking and staying silent.
    """

    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = torch.nn.Parameter(torch.empty(2, hidden_size))
        self.head = torch.nn.Parameter(torch.empty(2, hidden_size))
        self.bias = torch.nn.Parameter(torch.zeros(2))

    def embed_tokens(self, input_ids: torch.Tensor, embed: torch.nn.Embedding) -> torch.Tensor:
        """Embed ids of the extended vocabulary."""
        is_new = input_ids >= self.vocab_size
        embeds = embed(input_ids.masked_fill(is_new, 0))
        new = self.embed[(input_ids - self.vocab_size).masked_fill(~is_new, 0)]
        return torch.where(is_new[..., None], new, embeds)

    def logits(self, hidden: torch.Tensor, base_logits: torch.Tensor) -> torch.Tensor:
        """Append the logits of the two tokens to the backbone's logits."""
        return torch.cat([base_logits, hidden @ self.head.T + self.bias], dim=-1)


class Mirage(torch.nn.Module):
    """Base class of the MIRAGE models; see :mod:`mirage.models` for the backbones.

    A forward pass takes a chunk of the text stream with the frames it contains and returns the
    logits of its last token. The state of the stream (the KV cache of the text tokens, and the
    state of the convolution and linear-attention layers) is kept in a ``cache`` object, see
    :meth:`new_cache`; past frames are never kept.
    """

    config: MirageConfig
    hf_config: PretrainedConfig
    vision: VisionEncoder
    language_model: torch.nn.Module
    lm_head: torch.nn.Linear
    structural: StructuralTokens
    format: StreamFormat
    #: Whether the stream starts with the tokenizer's BOS token
    add_bos: bool = False
    #: Tokens around each frame in the stream
    frame_delimiters: tuple[str, str] = ("<|vision_start|>", "<|vision_end|>")

    def __init__(self, config: MirageConfig) -> None:
        super().__init__()
        self.config = config
        # Windows of the last chunk with frames, read again by the tokens decoded after it
        self.frames: Frames | None = None

    # Backbone-specific
    @classmethod
    def build(cls, config: MirageConfig, path: Path) -> "Mirage":
        """Build the modules, with random weights.

        :param path: Checkpoint directory, which also holds the tokenizer and processor files.
        """
        raise NotImplementedError

    def new_cache(self) -> Any:
        """An empty cache for a new stream."""
        raise NotImplementedError

    def run_language_model(
        self, input_ids: torch.Tensor, frames: Frames | None, cache: Any, position: int
    ) -> tuple[torch.Tensor, int]:
        """Run the language model on ``input_ids`` ``(1, n)``, starting at position id ``position``.

        :return: The last hidden states ``(1, n, dim)`` and the position id of the next token.
        """
        raise NotImplementedError

    def train_language_model(
        self,
        input_ids: torch.Tensor,
        frame_embeds: list[torch.Tensor],
        frame_positions: list[int],
        opens_window: list[bool],
        segments: Segments,
    ) -> torch.Tensor:
        """Run the language model on a packed row ``(n,)`` of streams, without cache.

        Each stream is isolated from the others: causal self-attention, windows of the
        cross-attention, state of the convolution and linear-attention layers, and positions.

        :return: The last hidden states ``(n, dim)``.
        """
        raise NotImplementedError

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Any,
        position: int,
        frame_embeds: list[torch.Tensor] | None = None,
        frame_positions: list[int] | None = None,
        opens_window: list[bool] | None = None,
    ) -> tuple[torch.Tensor, int]:
        """Feed a chunk of the stream, and return the logits of its last token.

        :param input_ids: ``(1, n)`` token ids.
        :param cache: The stream's cache, updated in place.
        :param position: Position id of the first token.
        :param frame_embeds: The ``(height, width, dim)`` image tokens of the frames of the chunk
            (see :meth:`encode_frames`).
            Without frames, the tokens read the last frame of the previous chunk, as when
            decoding a reply.
        :param frame_positions: Position of each frame in ``input_ids``.
        :param opens_window: Whether each frame opens a window, or ``None`` if all do.
        :return: Logits ``(1, vocab)`` and the position id of the next token.
        """
        if frame_embeds:
            assert frame_positions is not None and len(frame_positions) == len(frame_embeds)
            self.frames = Frames.from_positions(
                seq_len=input_ids.shape[1],
                frame_positions=frame_positions,
                tokens_per_frame=[e.shape[0] * e.shape[1] for e in frame_embeds],
                embeds=torch.cat([e.flatten(0, 1) for e in frame_embeds]),
                device=input_ids.device,
                opens_window=opens_window,
            )
            frames = self.frames
        else:
            frames = self.frames.last_window(input_ids.shape[1]) if self.frames else None
        hidden, position = self.run_language_model(input_ids, frames, cache, position)
        return self.logits(hidden[:, -1]), position

    def forward_train(
        self,
        input_ids: torch.Tensor,
        frame_embeds: list[torch.Tensor],
        frame_positions: list[int],
        opens_window: list[bool],
        segments: torch.Tensor,
    ) -> torch.Tensor:
        """Hidden states of a row of several streams packed one after the other.

        :param input_ids: ``(n,)`` token ids of the row.
        :param frame_embeds: The ``(height, width, dim)`` image tokens of every frame of the row
            (see :meth:`encode_frames`).
        :param frame_positions: Index in the row of the token after each frame's
            ``<|vision_start|>``, as in :class:`mirage.stream.Chunk`.
        :param opens_window: Whether each frame opens a window (the first frame of a stream does),
            or reads in the window of the frame before.
        :param segments: ``(n,)`` index of the stream of each token, non-decreasing.
        :return: ``(n, dim)`` last hidden states.
        """
        assert len(frame_positions) == len(frame_embeds) == len(opens_window)
        return self.train_language_model(
            input_ids, frame_embeds, frame_positions, opens_window, Segments.from_index(segments)
        )

    def frames_of_row(
        self,
        frame_embeds: list[torch.Tensor],
        frame_positions: list[int],
        opens_window: list[bool],
        segments: Segments,
        with_embeds: bool = True,
    ) -> Frames:
        """The cross-attention windows of a packed row."""
        return Frames.from_segments(
            segments,
            frame_positions,
            tokens_per_frame=[e.shape[0] * e.shape[1] for e in frame_embeds],
            embeds=torch.cat([e.flatten(0, 1) for e in frame_embeds]) if with_embeds else None,
            device=segments.index.device,
            opens_window=opens_window,
        )

    # Common
    @property
    def device(self) -> torch.device:
        return self.lm_head.weight.device

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Logits over the extended vocabulary."""
        return self.structural.logits(hidden, self.lm_head(hidden))

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.structural.embed_tokens(input_ids, self.language_model.embed_tokens)

    def encode_frames(self, frames: list[torch.Tensor]) -> list[torch.Tensor]:
        """Image tokens of preprocessed frames (see ``self.vision.preprocess``)."""
        return self.vision([f.to(self.device) for f in frames])

    def end_turn(self) -> None:
        """Forget the frame of the last window, once the model has answered it."""
        self.frames = None
        for module in self.modules():
            if hasattr(module, "cross_attn"):
                module.cross_attn.cache = None


def default_mode(path: str | Path) -> None:
    """Give ``path`` the permissions of a new file under the current umask.

    safetensors writes its file readable by its owner only, whatever the umask, so a checkpoint
    shared with a group would have every file readable but its weights.
    """
    umask = os.umask(0)
    os.umask(umask)
    Path(path).chmod(0o666 & ~umask)


def load_model(path: str | Path, device: str | torch.device = "cuda") -> Mirage:
    """Load a released MIRAGE checkpoint: ``mirage.json``, ``model.safetensors`` and the
    tokenizer files.

    :param path: A local checkpoint directory, or a Hugging Face repo id such as
        ``kyutai/mirage-Qwen3.5-4B``, which is downloaded to the Hugging Face cache on first use
        (a local directory of the same relative name takes precedence).
    """
    from mirage.models import MODELS

    if not Path(path).is_dir():
        if str(path).startswith(("/", ".", "~")) or str(path).count("/") != 1:
            raise FileNotFoundError(f"{path} is neither a checkpoint directory nor a repo id")
        path = snapshot_download(str(path), allow_patterns=["*.json", "*.jinja", "*.safetensors"])
    path = Path(path)
    config = MirageConfig.load(path / "mirage.json")
    with torch.device(device):
        model = MODELS[config.backbone].build(config, path)
    safetensors.torch.load_model(model, path / "model.safetensors", device=str(device))
    tokenizer = PreTrainedTokenizerFast.from_pretrained(path)
    model.format = StreamFormat(
        tokenizer, model.structural.vocab_size, model.add_bos, model.frame_delimiters
    )
    return model.eval()
