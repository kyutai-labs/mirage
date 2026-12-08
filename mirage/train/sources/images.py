"""Pictures as the ``(3, H, W)`` uint8 tensors of a :class:`~mirage.train.render.Frame`."""

import numpy as np
import torch
from PIL import Image


def to_tensor(image: Image.Image) -> torch.Tensor:
    """An RGB tensor of the picture (a palette picture goes through RGBA, for its transparency)."""
    if image.mode == "P":
        image = image.convert("RGBA")
    if image.mode != "RGB":
        image = image.convert("RGB")
    return torch.from_numpy(np.array(image)).permute(2, 0, 1)
