"""Blending of two pictures, shared by the cross-fades of camera pans, image differences and scene
transitions."""

from PIL import Image

# Weight of the incoming image from which a blended frame's silence is left out of the loss: below
# it the frame is still mostly the old view and silence is a fair demand, from it on whether the new
# one "is there yet" has no honest answer.
UNSUPERVISED_FROM = 0.3


def blend(a: Image.Image, b: Image.Image, alpha: float) -> Image.Image:
    """``a`` mixed with ``b``, which weighs ``alpha``. ``b`` is brought to the size and mode of ``a``."""
    if b.size != a.size:
        b = b.resize(a.size, Image.Resampling.LANCZOS)
    if b.mode != a.mode:
        b = b.convert(a.mode)
    return Image.blend(a, b, alpha)
