"""MIRAGE on Qwen2.5-VL (3B, 7B): cross-attention in parallel with every self-attention layer."""

from functools import partial
from pathlib import Path
from typing import Any

import torch
from transformers import DynamicCache, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLRMSNorm

from mirage.attention import CrossAttention, Frames, Segments, add_cross_attention
from mirage.model import Mirage, MirageConfig, StructuralTokens
from mirage.vision import PatchEmbedLinear, QwenVision

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


class MirageQwen2_5VL(Mirage):
    @classmethod
    def build(cls, config: MirageConfig, path: Path) -> "MirageQwen2_5VL":
        hf_config = Qwen2_5_VLConfig.from_dict(config.hf_config)
        hf_model = Qwen2_5_VLForConditionalGeneration._from_config(
            hf_config, attn_implementation="flash_attention_2", dtype=torch.bfloat16
        )
        model = cls(config)
        model.hf_config = hf_config
        model.vision = QwenVision(hf_model.model.visual, CLIP_MEAN, CLIP_STD)
        model.language_model = hf_model.model.language_model
        model.lm_head = hf_model.lm_head
        text_config = hf_config.text_config
        model.structural = StructuralTokens(text_config.vocab_size, text_config.hidden_size)

        # One frame at a time: the temporal patch (two frames) becomes a single-frame matmul
        patch_embed = model.vision.tower.patch_embed
        patch_embed.temporal_patch_size = 1
        patch_embed.proj = PatchEmbedLinear(
            3 * patch_embed.patch_size**2, patch_embed.embed_dim, bias=False
        )

        head_dim = text_config.hidden_size // text_config.num_attention_heads
        norm = partial(Qwen2_5_VLRMSNorm, text_config.hidden_size, eps=text_config.rms_norm_eps)
        for layer in model.language_model.layers:
            add_cross_attention(
                layer.self_attn,
                CrossAttention(
                    text_config.hidden_size,
                    text_config.num_attention_heads,
                    text_config.num_key_value_heads,
                    head_dim,
                    bias=True,
                    norm=norm(),
                ),
            )
        return model.to(torch.bfloat16)

    def new_cache(self) -> DynamicCache:
        return DynamicCache(config=self.hf_config.text_config)

    def run_language_model(
        self, input_ids: torch.Tensor, frames: Frames | None, cache: Any, position: int
    ) -> tuple[torch.Tensor, int]:
        # Frames are not in the text stream: positions only count text tokens
        num_tokens = input_ids.shape[1]
        position_ids = torch.arange(position, position + num_tokens, device=input_ids.device)
        hidden = self.language_model(
            inputs_embeds=self.embed_tokens(input_ids),
            position_ids=position_ids.view(1, 1, -1).expand(3, 1, -1),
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
        position_ids = segments.positions().view(1, 1, -1).expand(3, 1, -1)
        return self.language_model(
            inputs_embeds=self.embed_tokens(input_ids)[None],
            position_ids=position_ids,
            use_cache=False,
            frames=self.frames_of_row(frame_embeds, frame_positions, opens_window, segments),
            **segments.flash_kwargs(),
        ).last_hidden_state[0]
