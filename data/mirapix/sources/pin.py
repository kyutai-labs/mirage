"""The PIN synthetic objects, RGBA cut-outs of LVIS classes, for the moving object clips."""

import json
import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass(frozen=True)
class Cutout:
    """An RGBA object and the phrase that names it."""

    phrase: str
    image: Image.Image


class PinCutouts:
    """The cut-outs listed by an index built by ``scripts/build_pin_index.py``.

    :param root: directory of the objects, one subdirectory per class.
    :param index_file: the index, ``index.json`` in ``root`` unless given.
    """

    name = None
    kind = "cutouts"

    def __init__(self, root: str | Path, index_file: str | Path | None = None) -> None:
        self.root = Path(root)
        index = json.loads(Path(index_file or self.root / "index.json").read_text())
        self.paths = {phrase: [self.root / n for n in names] for phrase, names in index.items()}
        self.phrases = tuple(sorted(self.paths))

    def __len__(self) -> int:
        return sum(len(paths) for paths in self.paths.values())

    def sample(self, rng: random.Random, *, exclude: frozenset[str] = frozenset()) -> Cutout:
        """Draw one cut-out, its phrase first so that a populated class is not over-represented.

        :param rng: generator of the stream.
        :param exclude: phrases already spoken for in this stream.
        """
        phrase = rng.choice([phrase for phrase in self.phrases if phrase not in exclude])
        path = rng.choice(self.paths[phrase])
        return Cutout(phrase, Image.open(path).convert("RGBA"))
