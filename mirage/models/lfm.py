"""MIRAGE on LFM2.5-VL (1.6B) and LFM3-VL (2B): cross-attention in parallel with every attention
layer. The short-convolution layers are left as they are, except for a fix to continue a stream
by several tokens at once (LFM2.5)."""

from functools import partial
from pathlib import Path
from typing import Any

import torch
from transformers import (
    DynamicCache,
    Lfm2VlConfig,
    Lfm2VlForConditionalGeneration,
    Lfm2VlImageProcessor,
)
from transformers.models.lfm2.modeling_lfm2 import Lfm2DecoderLayer, Lfm2RMSNorm, Lfm2ShortConv

from mirage.attention import CrossAttention, Frames, Segments, add_cross_attention
from mirage.model import Mirage, MirageConfig, StructuralTokens
from mirage.models.lfm3._compat import Lfm3HybridCache
from mirage.models.lfm3.configuration_lfm3_vl import Lfm3VlConfig
from mirage.models.lfm3.modeling_lfm3 import Lfm3DecoderLayer, Lfm3RMSNorm
from mirage.models.lfm3.modeling_lfm3_vl import Lfm3VlForConditionalGeneration
from mirage.vision import Lfm2Vision, Lfm3Vision


class MirageLfm(Mirage):
    """Shared by both LFM generations: one position id per text token."""

    add_bos = True

    def run_language_model(
        self, input_ids: torch.Tensor, frames: Frames | None, cache: Any, position: int
    ) -> tuple[torch.Tensor, int]:
        num_tokens = input_ids.shape[1]
        position_ids = torch.arange(position, position + num_tokens, device=input_ids.device)
        hidden = self.language_model(
            inputs_embeds=self.embed_tokens(input_ids),
            position_ids=position_ids[None],
            past_key_values=cache,
            use_cache=True,
            frames=frames,
        ).last_hidden_state
        return hidden, position + num_tokens

    def train_language_model(
        self,
        input_ids: torch.Tensor,
        frame_embeds: list[torch.Tensor],
        frame_positions: list[int],
        opens_window: list[bool],
        segments: Segments,
    ) -> torch.Tensor:
        return self.language_model(
            inputs_embeds=self.embed_tokens(input_ids)[None],
            position_ids=segments.positions()[None],
            use_cache=False,
            frames=self.frames_of_row(frame_embeds, frame_positions, opens_window, segments),
            segments=segments,
            **segments.flash_kwargs(),
        ).last_hidden_state[0]


class Lfm2ShortConvContinued(Lfm2ShortConv):
    """LFM2 short convolution that can extend a cached stream by several tokens at once.

    The HF layer assumes that a warm cache is only ever extended by one token at a time: given
    several, it convolves the cached state for the last one only. A stream extended chunk by chunk
    needs the general case: the cached inputs are prepended to the new ones.
    """

    def forward(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, hidden_states: torch.Tensor, past_key_values: Any = None, **kwargs: Any
    ) -> torch.Tensor:
        num_new = hidden_states.shape[1]
        if (
            past_key_values is None
            or num_new == 1
            or not past_key_values.has_previous_state(self.layer_idx)
        ):
            return super().forward(hidden_states, past_key_values, **kwargs)
        B, C, x = self.in_proj(hidden_states).transpose(-1, -2).chunk(3, dim=-2)
        Bx = B * x
        cached = past_key_values.layers[self.layer_idx].conv_states
        history = torch.cat([cached.to(Bx.dtype), Bx], dim=-1)
        conv_out = self.conv(history)[..., self.L_cache : self.L_cache + num_new]
        past_key_values.update_conv_state(Bx, self.layer_idx)
        return self.out_proj((C * conv_out).transpose(-1, -2).contiguous())

    def packed_forward(self, hidden_states: torch.Tensor, segments: Segments) -> torch.Tensor:
        """Convolve a row of packed streams, each one starting from an empty history.

        The streams are laid out one after the other, each preceded by ``L_cache - 1`` zeros, so
        that one convolution over the whole row reads nothing across a boundary.
        """
        B, C, x = self.in_proj(hidden_states).transpose(-1, -2).chunk(3, dim=-2)
        Bx = B * x
        gap = self.L_cache - 1
        positions = torch.arange(Bx.shape[-1], device=Bx.device) + gap * (segments.index.long() + 1)
        spaced = Bx.new_zeros(*Bx.shape[:-1], Bx.shape[-1] + gap * len(segments.lengths))
        spaced = spaced.index_copy(-1, positions, Bx)
        conv_out = self.conv(spaced)[..., : spaced.shape[-1]][..., positions]
        return self.out_proj((C * conv_out).transpose(-1, -2).contiguous())


class Lfm2DecoderLayerPacked(Lfm2DecoderLayer):
    """LFM2 layer whose short convolution can run on a row of packed streams (``segments``)."""

    def forward(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any = None,
        segments: Segments | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if self.is_attention_layer or segments is None:
            return super().forward(
                hidden_states,
                position_embeddings,
                attention_mask,
                position_ids,
                past_key_values,
                **kwargs,
            )
        hidden_states = hidden_states + self.conv.packed_forward(
            self.operator_norm(hidden_states), segments
        )
        return hidden_states + self.feed_forward(self.ffn_norm(hidden_states))


class MirageLfm2Vl(MirageLfm):
    """LFM2.5-VL: the cross-attention sits inside the attention module, like the self-attention."""

    frame_delimiters = ("<|image_start|>", "<|image_end|>")

    @classmethod
    def build(cls, config: MirageConfig, path: Path) -> "MirageLfm2Vl":
        hf_config = Lfm2VlConfig.from_dict(config.hf_config)
        hf_model = Lfm2VlForConditionalGeneration._from_config(
            hf_config, attn_implementation="sdpa", dtype=torch.bfloat16
        )
        model = cls(config)
        model.hf_config = hf_config
        processor = Lfm2VlImageProcessor.from_pretrained(path, do_image_splitting=False)
        model.vision = Lfm2Vision(
            hf_model.model.vision_tower, hf_model.model.multi_modal_projector, processor
        )
        model.language_model = hf_model.model.language_model
        model.lm_head = hf_model.lm_head
        text_config = hf_config.text_config
        model.structural = StructuralTokens(text_config.vocab_size, text_config.hidden_size)

        head_dim = text_config.hidden_size // text_config.num_attention_heads
        norm = partial(Lfm2RMSNorm, eps=text_config.norm_eps)
        for layer in model.language_model.layers:
            layer.__class__ = Lfm2DecoderLayerPacked
            if not layer.is_attention_layer:
                layer.conv.__class__ = Lfm2ShortConvContinued
            else:
                add_cross_attention(
                    layer.self_attn,
                    CrossAttention(
                        text_config.hidden_size,
                        text_config.num_attention_heads,
                        text_config.num_key_value_heads,
                        head_dim,
                        bias=False,
                        norm=norm(text_config.hidden_size),
                        head_norm=norm,
                    ),
                )
        return model.to(torch.bfloat16)

    def new_cache(self) -> DynamicCache:
        return DynamicCache(config=self.hf_config)


class Lfm3DecoderLayerWithCrossAttention(Lfm3DecoderLayer):
    """LFM3 attention layer with a cross-attention block parallel to the self-attention.

    ``h = (h + post_norm(attn(norm(h)))) + cross_attn(h)``: the cross-attention carries its own
    copies of the layer's input and output norms, so that it does not rescale the self-attention.
    """

    cross_attn: CrossAttention

    def forward(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any = None,
        frames: Frames | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        kwargs.pop("seq_idx", None)
        kwargs.pop("segments", None)
        attn_output, _ = self.self_attn(
            hidden_states=self.operator_norm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            **kwargs,
        )
        if self.use_sandwich_norm:
            attn_output = self.post_operator_norm(attn_output)
        out = attn_output + hidden_states
        if frames is not None:
            out = out + self.cross_attn.attend(hidden_states, frames)

        ffn_out = self.feed_forward(self.ffn_norm(out))
        if self.use_sandwich_norm:
            ffn_out = self.post_ffn_norm(ffn_out)
        return out + ffn_out


class MirageLfm3Vl(MirageLfm):
    """LFM3-VL: the cross-attention sits in the decoder layer, next to the attention block.

    Its language model keeps packed streams apart from their restarting position ids.
    """

    @classmethod
    def build(cls, config: MirageConfig, path: Path) -> "MirageLfm3Vl":
        hf_config = Lfm3VlConfig.from_dict(config.hf_config)
        # One frame at a time: the patchifier reads a single temporal patch
        hf_config.vision_config.temporal_patch_size = 1
        hf_model = Lfm3VlForConditionalGeneration._from_config(
            hf_config, attn_implementation="sdpa", dtype=torch.bfloat16
        )
        model = cls(config)
        model.hf_config = hf_config
        model.vision = Lfm3Vision(hf_model.model.vision_tower, hf_model.model.multi_modal_projector)
        model.language_model = hf_model.model.language_model
        model.lm_head = hf_model.lm_head
        text_config = hf_config.text_config
        model.structural = StructuralTokens(text_config.vocab_size, text_config.hidden_size)

        norm = partial(Lfm3RMSNorm, eps=text_config.norm_eps)
        for layer in model.language_model.layers:
            if not layer.is_attention_layer:
                continue
            layer.__class__ = Lfm3DecoderLayerWithCrossAttention
            layer.cross_attn = CrossAttention(
                text_config.hidden_size,
                text_config.num_attention_heads,
                text_config.num_key_value_heads,
                layer.self_attn.head_dim,
                bias=False,
                norm=norm(text_config.hidden_size),
                head_norm=norm,
                head_gate=True,
                post_norm=norm(text_config.hidden_size) if layer.use_sandwich_norm else None,
            )
        return model.to(torch.bfloat16)

    def new_cache(self) -> Lfm3HybridCache:
        return Lfm3HybridCache(config=self.hf_config.text_config)
