"""Photographs with several described regions, read from a bank built by a script.

Sherlock stores one region per row: an image, a phrase and the box that phrase points at. The bank
(``scripts/build_sherlock_regions.py``) groups the rows of one photograph, so that two regions of
the same image can serve as two stages of a condition.
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Region:
    """One described part of a photograph, with its box as shares of the width and height."""

    phrase: str
    box: Box


@dataclass(frozen=True)
class RegionScene:
    """One photograph and every distinct region that is described in it."""

    image_file: str
    regions: tuple[Region, ...]


class SherlockRegions:
    """The bank of region scenes.

    :param root: directory written by the build script, holding ``scenes.json`` and ``images/``.
    """

    name = None
    kind = "regions"

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        entries = json.loads((self.root / "scenes.json").read_text())
        self.scenes = [
            RegionScene(
                entry["image"],
                tuple(Region(phrase, tuple(box)) for phrase, box in entry["regions"]),
            )
            for entry in entries
        ]
        self.multi = [scene for scene in self.scenes if len(scene.regions) >= 2]

    def __len__(self) -> int:
        return len(self.scenes)

    def draw(self, rng: random.Random, regions: int) -> tuple[Image.Image, list[Region]] | None:
        """A photograph and ``regions`` distinct described regions of it.

        :param rng: generator of the stream.
        :param regions: one or two. Two are drawn from the scenes that describe at least two.
        :return: None when the bank holds no such scene.
        """
        pool = self.multi if regions >= 2 else self.scenes
        if not pool:
            return None
        scene = rng.choice(pool)
        image = Image.open(self.root / "images" / scene.image_file).convert("RGB")
        return image, rng.sample(list(scene.regions), regions)
