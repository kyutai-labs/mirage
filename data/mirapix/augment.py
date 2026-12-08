"""Image transformations and the four panel grid the families build their events from."""

import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

# Transforms that leave the picture recognisable, so a recurrence may use them.
IDENTITY_PRESERVING = ("brightness", "contrast", "color_jitter", "hue_shift", "zoom_crop", "blur")
# Transforms an instruction can name ("a darker version of the image").
DESCRIBABLE = (
    "brightness",
    "contrast",
    "grayscale",
    "hue_shift",
    "zoom_crop",
    "horizontal_flip",
    "vertical_flip",
    "rotation",
    "blur",
)
# Transforms that change the colours, which break a caption naming one ("a red car").
COLOR_ALTERING_TRANSFORMS = ("color_jitter", "hue_shift", "grayscale")
# Transforms that change how a frame looks and not what it shows. Greyscale changes what a caption
# naming a colour says, and zooming, flipping or rotating can remove the very thing it names.
APPEARANCE_ONLY = ("brightness", "contrast", "blur")
COLOR_WORDS = frozenset(
    """
    red orange yellow green blue purple pink brown black white gray grey violet teal cyan magenta
    maroon navy beige tan gold silver turquoise lavender crimson scarlet olive indigo colorful
    multicolored colored
    """.split()
)

GRID_POSITIONS = {
    "upper-left": (0, 0),
    "upper-right": (1, 0),
    "lower-left": (0, 1),
    "lower-right": (1, 1),
}


def mentions_color(text: str) -> bool:
    """Whether a caption names a colour, so that colour-altering transforms are to be avoided."""
    return any(word in COLOR_WORDS for word in re.findall(r"[a-z]+", text.lower()))


def is_colourless(image: Image.Image, threshold: float = 8.0) -> bool:
    """Whether removing the colour of ``image`` would not be visible.

    :param image: the image.
    :param threshold: mean saturation, 0 to 255, at or below which the image counts as colourless.
    """
    saturation = image.convert("HSV").getchannel("S")
    total = sum(level * pixels for level, pixels in enumerate(saturation.histogram()))
    return total / (image.width * image.height) <= threshold


@dataclass(frozen=True)
class Transform:
    """A named image transform and its parameters."""

    key: str
    params: Mapping[str, float]


def sample_transform(
    rng: random.Random, allowed: Sequence[str] = DESCRIBABLE, exclude: Sequence[str] = ()
) -> Transform:
    """Draw a mild transform.

    :param rng: generator of the draw.
    :param allowed: the transforms to draw from.
    :param exclude: transforms to leave out of ``allowed``.
    """
    key = rng.choice([key for key in allowed if key not in exclude])
    if key in ("brightness", "contrast"):
        low, high = rng.choice(((0.55, 0.8), (1.25, 1.6)))
        return Transform(key, {"factor": rng.uniform(low, high)})
    if key == "color_jitter":
        return Transform(
            key,
            {
                "brightness_factor": rng.uniform(0.85, 1.15),
                "color_factor": rng.uniform(0.85, 1.15),
            },
        )
    if key == "hue_shift":
        direction = rng.choice((-1.0, 1.0))
        return Transform(key, {"degrees": rng.uniform(25.0, 90.0), "direction": direction})
    if key == "zoom_crop":
        return Transform(key, {"scale": rng.uniform(1.2, 1.5)})
    if key == "rotation":
        return Transform(key, {"degrees": float(rng.choice((90, 180, 270)))})
    if key == "blur":
        return Transform(key, {"radius": rng.uniform(1.5, 3.0)})
    return Transform(key, {})


def apply_transform(image: Image.Image, transform: Transform) -> Image.Image:
    """Apply a transform to an image."""
    source = image.convert("RGB")
    params = transform.params
    if transform.key == "brightness":
        result = ImageEnhance.Brightness(source).enhance(params["factor"])
    elif transform.key == "contrast":
        result = ImageEnhance.Contrast(source).enhance(params["factor"])
    elif transform.key == "color_jitter":
        result = ImageEnhance.Brightness(source).enhance(params["brightness_factor"])
        result = ImageEnhance.Color(result).enhance(params["color_factor"])
    elif transform.key == "hue_shift":
        hue, saturation, value = source.convert("HSV").split()
        offset = round(params["degrees"] * params["direction"] / 360.0 * 255.0)
        hue = hue.point([(level + offset) % 256 for level in range(256)])
        result = Image.merge("HSV", (hue, saturation, value)).convert("RGB")
    elif transform.key == "grayscale":
        result = ImageOps.grayscale(source).convert("RGB")
    elif transform.key == "zoom_crop":
        width, height = source.size
        crop_width = max(1, round(width / params["scale"]))
        crop_height = max(1, round(height / params["scale"]))
        left = (width - crop_width) // 2
        top = (height - crop_height) // 2
        result = source.crop((left, top, left + crop_width, top + crop_height)).resize(
            source.size, Image.Resampling.BICUBIC
        )
    elif transform.key == "horizontal_flip":
        result = ImageOps.mirror(source)
    elif transform.key == "vertical_flip":
        result = ImageOps.flip(source)
    elif transform.key == "rotation":
        result = source.rotate(-params["degrees"], expand=False)
    else:
        result = source.filter(ImageFilter.GaussianBlur(params["radius"]))
    return result.convert("RGB")


def describe_transform(transform: Transform) -> str:
    """Describe a transform as an adjective, as an instruction names it."""
    if transform.key == "brightness":
        return "darker" if transform.params["factor"] < 1.0 else "brighter"
    if transform.key == "contrast":
        return "lower-contrast" if transform.params["factor"] < 1.0 else "higher-contrast"
    if transform.key == "rotation":
        return f"rotated {transform.params['degrees']:g} degrees clockwise"
    return {
        "color_jitter": "color-jittered",
        "hue_shift": "hue-shifted",
        "grayscale": "grayscale",
        "zoom_crop": "zoomed-in",
        "horizontal_flip": "horizontally mirrored",
        "vertical_flip": "vertically flipped",
        "blur": "blurred",
    }[transform.key]


def render_grid(occupants: Mapping[str, Image.Image], cell_size: tuple[int, int]) -> Image.Image:
    """Render a 2x2 grid from a mapping of every cell name to the image that fills it."""
    grid = Image.new("RGB", (cell_size[0] * 2, cell_size[1] * 2))
    for name, (column, row) in GRID_POSITIONS.items():
        resized = occupants[name].convert("RGB").resize(cell_size, Image.Resampling.BICUBIC)
        grid.paste(resized, (column * cell_size[0], row * cell_size[1]))
    return grid


def render_caption_grid(
    target: Image.Image,
    distractors: list[Image.Image],
    position: str,
    cell_size: tuple[int, int],
) -> Image.Image:
    """Render the target and three distractors as a 2x2 grid, the target in ``position``."""
    others = iter(distractors)
    return render_grid(
        {name: target if name == position else next(others) for name in GRID_POSITIONS}, cell_size
    )
