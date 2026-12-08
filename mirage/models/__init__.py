"""The MIRAGE backbones."""

from mirage.models.lfm import MirageLfm2Vl, MirageLfm3Vl
from mirage.models.qwen2_5_vl import MirageQwen2_5VL
from mirage.models.qwen3_5 import MirageQwen3_5

MODELS = {
    "qwen2_5_vl": MirageQwen2_5VL,
    "qwen3_5": MirageQwen3_5,
    "lfm2_vl": MirageLfm2Vl,
    "lfm3_vl": MirageLfm3Vl,
}
