"""The three training phases of the paper, for every backbone.

* Phase 0 teaches the cross-attention to read images: FineVision and LLaVA-OneVision-1.5 samples
  (an image, a question and its answer), packed per row (``images_per_row``: 20 for most
  backbones, 10 for Qwen3.5-9B, 80 for the LFM backbones), with only the cross-attention and the
  top of the vision tower trained. Plain cross-entropy over the answers.
* Phase 1 trains streams: FineVision-based synthetic image streams (MIRAPIX) and annotated videos
  (MIRAVID), with the language model unfrozen at a tenth of the learning rate (but not its word
  embeddings and head) and the structural tokens learned. Hard mining of the silence tokens, and
  the speak token weighted up.
* Phase 2 trains on video streams, one per row, the cross-attention and the vision tower frozen,
  with a weight on each silence that decays with the time since the last reply.

Phase 1 starts from the checkpoint of Phase 0, and Phase 2 from the checkpoint of Phase 1.

A row stays within a :class:`Budget` of text and image tokens. The image budget is a number of
images or frames times the tokens of the largest one, ``(size // token_side) ** 2``.

The learning rate of a group of parameters is ``recipe.lr`` times its scale; a scale of 0 freezes
it. A parameter belongs to the group whose pattern matches the longest start of its name.
"""

from dataclasses import dataclass
from functools import partial
from typing import Callable

from mirage.losses import AlphaWeightedSilence, HardSilenceMining, NoCorrection, TokenWeighting
from mirage.train.packing import Budget
from mirage.train.render import render_chat, render_stream

#: Parameter groups, by name pattern, for every backbone but the top of the vision tower
PATTERNS = {
    "structural": r"structural[.]",
    "cross_attn": r".*cross_attn",
    "self_attn": r".*language_model[.]layers[.][0-9]+[.]self_attn",
    "mlp": r".*language_model[.]layers[.][0-9]+[.](mlp|feed_forward)",
    "gated_delta_net": r".*language_model[.]layers[.][0-9]+[.]linear_attn",
    "vision": r"vision[.]tower[.]",
    "projector": r"vision[.]projector[.]",
    "embeddings": r"language_model[.]embed_tokens[.]|lm_head[.]",
    "rest": r"[a-zA-Z0-9_.]",
}


@dataclass(frozen=True)
class Backbone:
    """What changes from one backbone to the other.

    :param family: The MIRAGE model family (a key of :data:`mirage.models.MODELS`).
    :param repo: The HF model it starts from (Phase 0), with its ``revision`` if pinned.
    :param vision_top: Pattern of the last blocks of the vision tower (and its merger).
    :param image_size: Side of the largest image of Phase 0, in pixels.
    :param images_per_row: Images packed in a row in Phase 0 (a smaller row for a larger model).
    :param row_length: Text tokens of a row in Phase 0, which grows with ``images_per_row``.
    :param projector: Whether the vision encoder has a projector outside its tower (LFM).
    :param linear_attention: Whether the language model has Gated DeltaNet layers (Qwen3.5).
    :param token_side: Side in pixels of the area of an image token at most.
    :param chat_system_prompt: System prompt of the chats of Phase 0, or ``None`` for none.
    :param chat_think: Whether an assistant turn of Phase 0 opens with an empty ``<think></think>``
        block, which is context and not supervised.
    :param stream_row_length: Text tokens of a row in Phase 1.
    """

    family: str
    repo: str
    vision_top: str
    image_size: int
    images_per_row: int
    row_length: int
    projector: bool = False
    linear_attention: bool = False
    token_side: int = 32
    revision: str | None = None
    chat_system_prompt: str | None = "You are a helpful assistant."
    chat_think: bool = False
    stream_row_length: int = 86_016


def _qwen_blocks(blocks: str) -> str:
    return rf"vision[.]tower[.](blocks[.]({blocks})|merger)"


BACKBONES = {
    "qwen3_5_0_8b": Backbone(
        "qwen3_5",
        "Qwen/Qwen3.5-0.8B",
        _qwen_blocks("9|10|11"),
        896,
        20,
        2048,
        linear_attention=True,
    ),
    "qwen3_5_4b": Backbone(
        "qwen3_5",
        "Qwen/Qwen3.5-4B",
        _qwen_blocks("21|22|23"),
        896,
        20,
        2048,
        linear_attention=True,
    ),
    "qwen3_5_9b": Backbone(
        "qwen3_5",
        "Qwen/Qwen3.5-9B",
        _qwen_blocks("24|25|26"),
        896,
        10,
        1024,
        linear_attention=True,
    ),
    "qwen2_5_vl_3b": Backbone(
        "qwen2_5_vl",
        "Qwen/Qwen2.5-VL-3B-Instruct",
        _qwen_blocks("29|30|31"),
        896,
        20,
        2048,
        token_side=28,
    ),
    "qwen2_5_vl_7b": Backbone(
        "qwen2_5_vl",
        "Qwen/Qwen2.5-VL-7B-Instruct",
        _qwen_blocks("29|30|31"),
        896,
        20,
        2048,
        token_side=28,
    ),
    "lfm2_5_vl_1_6b": Backbone(
        "lfm2_vl",
        "LiquidAI/LFM2.5-VL-1.6B",
        r"vision[.]tower[.](encoder[.]layers[.](24|25|26)|post_layernorm)",
        512,
        80,
        8192,
        projector=True,
        chat_system_prompt=None,
        stream_row_length=65_536,
    ),
    "lfm3_vl_2b": Backbone(
        "lfm3_vl",
        "LiquidAI/LFM3-VL-2B",
        r"vision[.]tower[.]layers[.](11|12|13)",
        512,
        80,
        8192,
        projector=True,
        revision="f83d2b0a2296aaa277f394990a9b8b949ddf9691",
        chat_system_prompt=None,
        chat_think=True,
        stream_row_length=65_536,
    ),
}


@dataclass
class Recipe:
    """One phase.

    :param steps: Optimizer steps.
    :param lr: Base learning rate.
    :param warmup: Steps of linear warmup if at least 1, else the fraction of ``steps``.
    :param decay: Fraction of ``steps`` of the final cosine decay (the rest is constant).
    :param seed: Seed of the sampler.
    :param rows_per_update: Rows (packed or not) of one optimizer step, over all the devices.
    :param image_size: Side of the largest frame, in pixels.
    :param render: Turns a stream into tokens: :func:`render_chat` or :func:`render_stream`.
    :param structural: Whether the model predicts the structural tokens (``<|silence|>`` and
        ``<|start_speaking|>``): the output vocabulary of Phase 0 does not have them.
    :param loss: Builds the :class:`TokenWeighting` from the id of the silence token.
    :param groups: Learning-rate scale of each group of :data:`PATTERNS` (and ``vision_top``).
    :param mixture: Share of each dataset in the samples.
    :param budget: What a row may hold.
    :param packing: ``(frames, streams)`` per row for the datasets in ``packed``: a pack takes
        streams up to that many frames (or without a limit if ``None``) and streams. Other datasets
        give a row of one stream.
    :param shared_system_prompt: Whether the streams of a pack share one system prompt.
    :param packed: The datasets that are packed.
    :param max_frames: Frames of a video stream, the pack budget (or the frames of a stream that is
        not packed).
    :param fps: Frame rates of the video datasets, from which a stream draws its own.
    :param save_steps: Checkpoint interval.
    :param system_prompt: System prompt of the chats of the image datasets (Phase 0).
    """

    steps: int
    lr: float
    warmup: float
    decay: float
    seed: int
    rows_per_update: int
    image_size: int
    render: Callable
    structural: bool
    loss: Callable[[int], TokenWeighting]
    groups: dict[str, float]
    mixture: dict[str, float]
    budget: Budget
    packing: tuple[int | None, int] | None
    shared_system_prompt: bool
    packed: tuple[str, ...]
    max_frames: int
    fps: dict[str, tuple[float, ...]]
    save_steps: int
    system_prompt: str | None = None


def phase0(backbone: str) -> Recipe:
    """Images: the cross-attention (and the projector) learn to read them, the model is frozen."""
    config = BACKBONES[backbone]
    return Recipe(
        steps=12_000,
        lr=1e-4,
        warmup=0.1,
        decay=0.1,
        seed=42,
        rows_per_update=2560 // config.images_per_row,
        image_size=config.image_size,
        render=partial(render_chat, think=config.chat_think),
        structural=False,
        loss=NoCorrection,
        groups=dict(cross_attn=1.0, vision_top=0.1, projector=1.0, vision=0.0),
        mixture={"finevision": 1.0},
        budget=Budget(
            config.row_length,
            config.images_per_row * (config.image_size // config.token_side) ** 2,
        ),
        packing=(None, config.images_per_row),
        shared_system_prompt=True,
        packed=("finevision",),
        max_frames=0,
        fps={},
        save_steps=1_000,
        system_prompt=config.chat_system_prompt,
    )


def phase1(backbone: str) -> Recipe:
    """Streams: the language model learns to follow them, the structural tokens are learned."""
    config = BACKBONES[backbone]
    token_side = config.token_side
    return Recipe(
        steps=24_000,
        lr=1e-4,
        warmup=0.05,
        decay=0.1,
        seed=42,
        rows_per_update=16,
        image_size=448,
        render=render_stream,
        structural=True,
        loss=partial(HardSilenceMining, ratio=2.0, speak_weight=8.0),
        groups=dict(
            cross_attn=1.0,
            self_attn=0.1,
            rest=0.1,
            embeddings=0.0,
            vision=0.0,
            vision_top=0.0,
            projector=1.0,
            structural=1.0,
        ),
        mixture={
            "mirapix": 0.55,
            "miravid_dialogues": 0.30,
            "miravid_narration": 0.15,
        },
        budget=Budget(config.stream_row_length, 315 * (448 // token_side) ** 2),
        packing=(315, 8),
        shared_system_prompt=False,
        packed=("miravid_dialogues", "miravid_narration"),
        max_frames=315,
        fps={"miravid_dialogues": (1.0, 2.0, 4.0), "miravid_narration": (2.0, 4.0)},
        save_steps=2_000,
    )


def phase2(backbone: str) -> Recipe:
    """Videos: the language model learns to time its replies, the cross-attention is frozen."""
    groups = dict(
        cross_attn=0.0,
        self_attn=1.0,
        mlp=1.0,
        vision=0.0,
        vision_top=0.0,
        projector=1.0,
        structural=1.0,
        rest=0.0,
        embeddings=0.0,
    )
    if BACKBONES[backbone].linear_attention:
        groups["gated_delta_net"] = 1.0
    return Recipe(
        steps=3_000,
        lr=1.4e-5,
        warmup=150,
        decay=0.2,
        seed=1337,
        rows_per_update=128,
        image_size=448,
        render=render_stream,
        structural=True,
        loss=partial(AlphaWeightedSilence, floor=0.1, decay=0.5),
        groups=groups,
        mixture={
            "miravid_dialogues": 0.25,
            "llava_video_178k_streaming": 0.1375,
            "llava_video_178k_streaming_pt": 0.0125,
            "clevrer": 0.05,
            "timelens2": 0.05,
            "onestreamer": 0.5,
        },
        budget=Budget(10_600, 400 * (448 // BACKBONES[backbone].token_side) ** 2),
        packing=None,
        shared_system_prompt=False,
        packed=(),
        max_frames=400,
        fps={
            "miravid_dialogues": (1.0,),
            "llava_video_178k_streaming": (1.0,),
            "llava_video_178k_streaming_pt": (1.0,),
            "clevrer": (1.0, 2.0),
            "timelens2": (1.0,),
            "onestreamer": (1.0,),
        },
        save_steps=500,
    )


RECIPES = {"phase0": phase0, "phase1": phase1, "phase2": phase2}


def group_patterns(backbone: str) -> dict[str, str]:
    """The pattern of every group of ``backbone``."""
    return PATTERNS | {"vision_top": BACKBONES[backbone].vision_top}
