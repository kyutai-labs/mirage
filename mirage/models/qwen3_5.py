"""MIRAGE on Qwen3.5 (0.8B, 4B, 9B).

Qwen3.5 alternates Gated DeltaNet (GDN) layers with full-attention layers. The image tokens of each
frame are inserted in the stream, so that the GDN layers read them into their (constant-size)
state; but in the full-attention layers, text tokens only self-attend to text tokens, and read
the frame of their window through cross-attention, whose keys and values are the image tokens'
hidden states in that layer. Image tokens get no attention update, and never enter the KV cache.
"""

from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from typing import Any

import torch
from transformers import DynamicCache, Qwen3_5Config, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention, Qwen3_5GatedDeltaNet

from mirage.attention import CrossAttention, Frames, Segments
from mirage.model import Mirage, MirageConfig, StructuralTokens
from mirage.vision import PatchEmbedLinear, QwenVision


@dataclass
class InterleavedFrames(Frames):
    """Frames whose image tokens are part of the stream.

    :param text_positions: Positions of the text tokens in the interleaved stream; the windows
        (``text_index``, ``cu_seqlens_q``) index the text tokens alone.
    :param image_positions: Positions of the image tokens in the interleaved stream.
    :param text_segments: The streams of a packed training row, in text coordinates.
    """

    text_positions: torch.Tensor | None = None
    image_positions: torch.Tensor | None = None
    text_segments: Segments | None = None


def _cu_seqlens(lengths: list[int], device: torch.device) -> torch.Tensor:
    return torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32, device=device)


class HybridAttention(Qwen3_5Attention):
    """Full-attention layer: self-attention over text tokens, plus windowed cross-attention."""

    cross_attn: CrossAttention

    def forward(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        frames: Frames | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None]:
        if frames is None:
            return super().forward(
                hidden_states, position_embeddings, attention_mask, past_key_values
            )
        if frames.decoding:
            out = self._self_attention(hidden_states, position_embeddings, past_key_values)
            out = out + self.cross_attn(hidden_states[0], frames, self.cross_attn.cache)[None]
            return out, None

        assert isinstance(frames, InterleavedFrames)
        text = hidden_states[:, frames.text_positions]
        cos, sin = position_embeddings
        rope = (cos[:, frames.text_positions], sin[:, frames.text_positions])
        out = self._self_attention(text, rope, past_key_values, frames.text_segments)

        keys, values = self.cross_attn.project_kv(hidden_states[0, frames.image_positions])
        if past_key_values is not None:
            num_last = frames.tokens_per_window[-1]
            self.cross_attn.cache = (keys[-num_last:], values[-num_last:])
        cross = self.cross_attn(text[0, frames.text_index], frames, (keys, values))
        out = out[0].index_add(0, frames.text_index, cross)
        out = torch.zeros_like(hidden_states[0]).index_copy_(0, frames.text_positions, out)
        return out[None], None

    def _self_attention(
        self,
        text: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        cache: Any,
        segments: Segments | None = None,
    ) -> torch.Tensor:
        """The pretrained causal self-attention of new text tokens over all past text tokens, or,
        when training on a row of packed ``segments``, over the text tokens of their own stream."""
        if segments is not None:
            kwargs = segments.flash_kwargs()
        else:
            num_new = text.shape[1]
            num_keys = cache.get_seq_length(self.layer_idx) + num_new
            kwargs = dict(
                cu_seq_lens_q=_cu_seqlens([num_new], text.device),
                cu_seq_lens_k=_cu_seqlens([num_keys], text.device),
                max_length_q=num_new,
                max_length_k=num_keys,
            )
        out, _ = super().forward(text, rope, None, cache, **kwargs)
        return out


class PackedGatedDeltaNet(Qwen3_5GatedDeltaNet):
    """Gated DeltaNet layer that can run on a row of packed streams (``packed_segments``), each
    one starting from an empty state. Without them it is the stock layer."""

    def forward(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        hidden_states: torch.Tensor,
        cache_params: Any = None,
        attention_mask: torch.Tensor | None = None,
        packed_segments: Segments | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if packed_segments is None:
            return super().forward(hidden_states, cache_params, attention_mask, **kwargs)
        assert cache_params is None and hidden_states.shape[0] == 1
        seq_len = hidden_states.shape[1]
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        mixed_qkv = self.causal_conv1d_fn(
            x=mixed_qkv,
            weight=self.conv1d.weight.squeeze(1),
            bias=self.conv1d.bias,
            activation=self.activation,
            seq_idx=packed_segments.index[None],
        ).transpose(1, 2)
        query, key, value = torch.split(
            mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        query = query.reshape(1, seq_len, -1, self.head_k_dim)
        key = key.reshape(1, seq_len, -1, self.head_k_dim)
        value = value.reshape(1, seq_len, -1, self.head_v_dim)
        # fla's backward needs as many query and key heads as value heads
        repeats = self.num_v_heads // self.num_k_heads
        query, key = query.repeat_interleave(repeats, dim=2), key.repeat_interleave(repeats, dim=2)
        out, _ = self.chunk_gated_delta_rule(
            query,
            key,
            value,
            g=self.in_proj_a(hidden_states),
            beta=self.in_proj_b(hidden_states).sigmoid(),
            use_gate_in_kernel=True,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=packed_segments.cu_seqlens_cpu.to(hidden_states.device),
            cu_seqlens_cpu=packed_segments.cu_seqlens_cpu,
        )
        z = self.in_proj_z(hidden_states).reshape(-1, self.head_v_dim)
        out = self.norm(out.reshape(-1, self.head_v_dim), z)
        return self.out_proj(out.reshape(1, seq_len, -1))


class MirageQwen3_5(Mirage):
    @classmethod
    def build(cls, config: MirageConfig, path: Path) -> "MirageQwen3_5":
        hf_config = Qwen3_5Config.from_dict(config.hf_config)
        hf_model = Qwen3_5ForConditionalGeneration._from_config(
            hf_config, attn_implementation="flash_attention_2", dtype=torch.bfloat16
        )
        model = cls(config)
        model.hf_config = hf_config
        model.vision = QwenVision(hf_model.model.visual, mean=[0.5] * 3, std=[0.5] * 3)
        model.language_model = hf_model.model.language_model
        model.lm_head = hf_model.lm_head
        text_config = hf_config.text_config
        model.structural = StructuralTokens(text_config.vocab_size, text_config.hidden_size)

        # One frame at a time: the temporal patch (two frames) becomes a single-frame matmul
        patch_embed = model.vision.tower.patch_embed
        patch_embed.temporal_patch_size = 1
        patch_embed.proj = PatchEmbedLinear(
            3 * patch_embed.patch_size**2, patch_embed.embed_dim, bias=True
        )

        for layer in model.language_model.layers:
            if layer.layer_type == "linear_attention":
                layer.linear_attn.__class__ = PackedGatedDeltaNet
            if layer.layer_type == "full_attention":
                layer.self_attn.__class__ = HybridAttention
                layer.self_attn.cross_attn = CrossAttention(
                    text_config.hidden_size,
                    text_config.num_attention_heads,
                    text_config.num_key_value_heads,
                    text_config.head_dim,
                    bias=False,
                )
        return model.to(torch.bfloat16)

    def new_cache(self) -> DynamicCache:
        return DynamicCache(config=self.hf_config.text_config)

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Any,
        position: int,
        frame_embeds: list[torch.Tensor] | None = None,
        frame_positions: list[int] | None = None,
        opens_window: list[bool] | None = None,
    ) -> tuple[torch.Tensor, int]:
        text_embeds = self.embed_tokens(input_ids)
        if not frame_embeds:
            frames = self.frames.last_window(input_ids.shape[1]) if self.frames else None
            num_tokens = input_ids.shape[1]
            position_ids = torch.arange(position, position + num_tokens, device=input_ids.device)
            hidden = self.language_model(
                inputs_embeds=text_embeds,
                position_ids=position_ids.view(1, 1, -1).expand(3, 1, -1),
                past_key_values=cache,
                use_cache=True,
                frames=frames,
            ).last_hidden_state
            return self.logits(hidden[:, -1]), position + num_tokens

        assert frame_positions is not None and len(frame_positions) == len(frame_embeds)
        embeds, position_ids, text_positions, image_positions = self._interleave(
            text_embeds[0], frame_embeds, frame_positions, position
        )
        self.frames = InterleavedFrames(
            **vars(
                Frames.from_positions(
                    seq_len=input_ids.shape[1],
                    frame_positions=frame_positions,
                    tokens_per_frame=[e.shape[0] * e.shape[1] for e in frame_embeds],
                    embeds=None,
                    device=input_ids.device,
                    opens_window=opens_window,
                )
            ),
            text_positions=text_positions,
            image_positions=image_positions,
        )
        hidden = self.language_model(
            inputs_embeds=embeds[None],
            position_ids=position_ids[:, None],
            past_key_values=cache,
            use_cache=True,
            frames=self.frames,
        ).last_hidden_state
        return self.logits(hidden[:, -1]), int(position_ids.max()) + 1

    @staticmethod
    def _interleave(
        text_embeds: torch.Tensor,
        frame_embeds: list[torch.Tensor],
        frame_positions: list[int],
        position: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Insert the image tokens of each frame in the text stream, with their 3D (mRoPE) positions.

        Text tokens get the same position on the three axes. The image tokens of a ``(h, w)`` grid
        get ``(p, p + row, p + col)``, and the next token is at ``p + max(h, w)``.

        :return: The interleaved embeddings, their ``(3, n)`` position ids, and the positions of
            the text and image tokens in the interleaved stream.
        """
        device = text_embeds.device
        pieces, positions, is_text = [], [], []
        start = 0
        for embeds, end in zip(frame_embeds + [None], frame_positions + [len(text_embeds)]):
            num_text = end - start
            pieces.append(text_embeds[start:end])
            positions.append(torch.arange(position, position + num_text).expand(3, -1))
            is_text.append(torch.ones(num_text, dtype=torch.bool))
            position += num_text
            start = end
            if embeds is None:
                break
            height, width = embeds.shape[:2]
            rows = torch.arange(height).repeat_interleave(width)
            cols = torch.arange(width).repeat(height)
            pieces.append(embeds.flatten(0, 1))
            positions.append(torch.stack([torch.zeros_like(rows), rows, cols]) + position)
            is_text.append(torch.zeros(height * width, dtype=torch.bool))
            position += max(height, width)
        is_text = torch.cat(is_text)
        return (
            torch.cat(pieces),
            torch.cat(positions, dim=1).to(device),
            is_text.nonzero()[:, 0].to(device),
            (~is_text).nonzero()[:, 0].to(device),
        )

    def train_language_model(
        self,
        input_ids: torch.Tensor,
        frame_embeds: list[torch.Tensor],
        frame_positions: list[int],
        opens_window: list[bool],
        segments: Segments,
    ) -> torch.Tensor:
        """Every stream is interleaved with its own frames and gets its own positions, from 0."""
        text_embeds = self.embed_tokens(input_ids)
        pieces, positions, text_index, image_index, lengths = [], [], [], [], []
        offset = 0
        frame = 0
        start = 0
        for length in segments.lengths:
            end = start + length
            first = frame
            while frame < len(frame_positions) and frame_positions[frame] < end:
                frame += 1
            embeds, position_ids, text_positions, image_positions = self._interleave(
                text_embeds[start:end],
                frame_embeds[first:frame],
                [p - start for p in frame_positions[first:frame]],
                position=0,
            )
            pieces.append(embeds)
            positions.append(position_ids)
            text_index.append(text_positions + offset)
            image_index.append(image_positions + offset)
            lengths.append(len(embeds))
            offset += len(embeds)
            start = end
        device = input_ids.device
        stream = torch.repeat_interleave(
            torch.arange(len(lengths), dtype=torch.int32, device=device),
            torch.tensor(lengths, device=device),
        )
        text_index = torch.cat(text_index)
        frames = InterleavedFrames(
            **vars(
                self.frames_of_row(
                    frame_embeds, frame_positions, opens_window, segments, with_embeds=False
                )
            ),
            text_positions=text_index,
            image_positions=torch.cat(image_index),
            text_segments=segments,
        )
        hidden = self.language_model(
            inputs_embeds=torch.cat(pieces)[None],
            position_ids=torch.cat(positions, dim=1)[:, None],
            use_cache=False,
            frames=frames,
            packed_segments=Segments.from_index(stream),
        ).last_hidden_state[0]
        return hidden[text_index]
