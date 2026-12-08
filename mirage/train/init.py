"""The checkpoint Phase 0 starts from: a backbone's HF weights with the MIRAGE additions.

The vision tower, the language model and its output head are the backbone's own. The
cross-attention of every attention layer starts as a copy of the layer's self-attention (and of
its norms), and the two structural tokens start from the embeddings of ``<|im_end|>`` (silence) and
``<|im_start|>`` (speak), with a bias that starts the model at staying silent::

    python -m mirage.train.init qwen3_5_4b <out_dir> --system_prompt "..."
"""

from pathlib import Path

import fire
import safetensors.torch
import torch
from transformers import (
    AutoConfig,
    AutoProcessor,
    Lfm2VlForConditionalGeneration,
    PreTrainedTokenizerFast,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3_5ForConditionalGeneration,
)

from mirage.model import Mirage, MirageConfig, default_mode
from mirage.models import MODELS
from mirage.models.lfm3.configuration_lfm3_vl import Lfm3VlConfig
from mirage.models.lfm3.modeling_lfm3_vl import Lfm3VlForConditionalGeneration
from mirage.stream import StreamFormat
from mirage.train.recipes import BACKBONES

HF_MODELS = {
    "qwen3_5": Qwen3_5ForConditionalGeneration,
    "qwen2_5_vl": Qwen2_5_VLForConditionalGeneration,
    "lfm2_vl": Lfm2VlForConditionalGeneration,
    "lfm3_vl": Lfm3VlForConditionalGeneration,
}
#: Where the vision tower and the projector are in the HF model
VISION = {
    "qwen3_5": "visual",
    "qwen2_5_vl": "visual",
    "lfm2_vl": "vision_tower",
    "lfm3_vl": "vision_tower",
}
#: Initial bias of the silence token
SILENCE_BIAS = 1.0


def load(module: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load weights; the cross-attention has none yet."""
    missing, unexpected = module.load_state_dict(state, strict=False)
    assert not unexpected and all("cross_attn" in k for k in missing), (missing, unexpected)


def fold_patch_embedding(weight: torch.Tensor) -> torch.Tensor:
    """The weight of a patch embedding over two temporal patches (and 3 channels), for one frame,
    which the models see twice."""
    return weight.reshape(weight.shape[0], 3, 2, -1).sum(dim=2).flatten(1)


def init_cross_attention(backbone: str, layer: torch.nn.Module) -> None:
    """Copy the self-attention of a layer into its cross-attention, as far as they match."""
    host = layer.self_attn
    cross = layer.cross_attn if backbone == "lfm3_vl" else host.cross_attn
    with torch.no_grad():
        if backbone == "qwen3_5":
            # The host packs the output gate with the queries of each head
            heads = host.config.num_attention_heads
            queries = host.q_proj.weight.view(heads, 2 * host.head_dim, -1)[:, : host.head_dim]
            cross.q_proj.weight.copy_(queries.reshape(heads * host.head_dim, -1))
        else:
            cross.q_proj.load_state_dict(host.q_proj.state_dict())
        cross.k_proj.load_state_dict(host.k_proj.state_dict())
        cross.v_proj.load_state_dict(host.v_proj.state_dict())
        cross.o_proj.load_state_dict(
            (host.out_proj if backbone == "lfm2_vl" else host.o_proj).state_dict()
        )
        if backbone == "qwen2_5_vl":
            cross.norm.load_state_dict(layer.input_layernorm.state_dict())
        if backbone in ("lfm2_vl", "lfm3_vl"):
            cross.norm.load_state_dict(layer.operator_norm.state_dict())
            q_norm, k_norm = (
                (host.q_layernorm, host.k_layernorm)
                if backbone == "lfm2_vl"
                else (host.q_norm, host.k_norm)
            )
            cross.q_norm.load_state_dict(q_norm.state_dict())
            cross.k_norm.load_state_dict(k_norm.state_dict())
        if backbone == "lfm3_vl":
            cross.gate_proj.load_state_dict(host.gate_proj.state_dict())
            if cross.post_norm is not None:
                cross.post_norm.load_state_dict(layer.post_operator_norm.state_dict())


def init_structural_tokens(model: Mirage, fmt: StreamFormat) -> None:
    """Embeddings of ``<|silence|>`` and ``<|start_speaking|>``, output rows and bias."""
    tokens = model.structural
    with torch.no_grad():
        embeddings = model.language_model.embed_tokens.weight
        tokens.embed.copy_(embeddings[[fmt.im_end, fmt.im_start]])
        tokens.head.normal_(std=tokens.head.shape[-1] ** -0.5)
        tokens.bias.copy_(torch.tensor([SILENCE_BIAS, 0.0]))


def main(model: str, out_dir: str, system_prompt: str, device: str = "cuda") -> None:
    """Write the Phase 0 starting checkpoint of ``model`` from its HF weights.

    :param model: A key of :data:`mirage.train.recipes.BACKBONES`, e.g. ``qwen3_5_4b``.
    :param system_prompt: The system prompt the model will be used with (see ``MirageConfig``).
    """
    spec = BACKBONES[model]
    backbone, repo, revision = spec.family, spec.repo, spec.revision
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hf_config = (Lfm3VlConfig if backbone == "lfm3_vl" else AutoConfig).from_pretrained(
        repo, revision=revision
    )
    config = MirageConfig(backbone, hf_config.to_dict(), system_prompt)
    config.save(out / "mirage.json")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(repo, revision=revision)
    tokenizer.save_pretrained(out)
    if backbone == "lfm2_vl":
        AutoProcessor.from_pretrained(repo).image_processor.save_pretrained(out)

    hf = HF_MODELS[backbone].from_pretrained(repo, revision=revision, dtype=torch.bfloat16)
    with torch.device(device):
        model = MODELS[backbone].build(config, out)
    load(model.language_model, hf.model.language_model.state_dict())
    model.lm_head.load_state_dict(hf.lm_head.state_dict())
    tower_state = getattr(hf.model, VISION[backbone]).state_dict()
    for name in [k for k in tower_state if "patch_embed.proj.weight" in k or "patchifier" in k]:
        tower_state[name] = fold_patch_embedding(tower_state[name])
    load(model.vision.tower, tower_state)
    if backbone in ("lfm2_vl", "lfm3_vl"):
        load(model.vision.projector, hf.model.multi_modal_projector.state_dict())
    for layer in model.language_model.layers:
        if hasattr(layer, "cross_attn") or hasattr(getattr(layer, "self_attn", None), "cross_attn"):
            init_cross_attention(backbone, layer)
    fmt = StreamFormat(
        tokenizer, model.structural.vocab_size, model.add_bos, model.frame_delimiters
    )
    init_structural_tokens(model, fmt)
    safetensors.torch.save_model(model, str(out / "model.safetensors"))
    default_mode(out / "model.safetensors")


if __name__ == "__main__":
    fire.Fire(main)
