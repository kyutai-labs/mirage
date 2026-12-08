"""FineVision (and the LLaVA-OneVision-1.5 subsets that extend it) as chats about a picture.

A row gives one of its questions with the answer to it, drawn at random. The pictures of the row
come first, then the question and the answer, which is what the model is trained to say.
"""

import random
import re
from pathlib import Path
from typing import Literal

from datasets import Dataset as HFDataset
from datasets import concatenate_datasets

from data.hf_cache import cached_split
from mirage.train.render import Frame, Stream, Turn
from mirage.train.sources.images import to_tensor
from mirage.train.sources.video import Retrying

Dialogue = list[tuple[Literal["user", "assistant"], str]]
#: Subsets of the extension that are mathematics competition text, which is not about a picture
EXCLUDED_EXTENSIONS = frozenset({"amc_aime", "aops_forum", "olympiads"})
#: The documents of DoclingMatix are drawn this many times as often
DOCLING_WEIGHT = 6
_REVISED = re.compile(r"^(\s+)?Revised answer:(\s+)?", re.IGNORECASE)


def finevision_subsets(cache_dir: str | Path) -> list[str]:
    """The subsets of FineVision in the cache, without the text-only ones."""
    folder = Path(cache_dir) / "HuggingFaceM4___fine_vision"
    return sorted(p.name for p in folder.iterdir() if not p.name.startswith("text_"))


def label_images(turns: Dialogue) -> Dialogue:
    """The ``<image>`` of a question as ``[Image 1]``, ``[Image 2]``, and so on in the order they
    come in the dialogue: the pictures themselves are all shown before it."""
    count = 0

    def label(_: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return f"[Image {count}]"

    return [
        (role, re.sub("<image>", label, text) if role == "user" else text) for role, text in turns
    ]


class Subset:
    """One subset: a Hugging Face dataset, and which of its columns holds what."""

    def __init__(self, name: str, rows: HFDataset, extension: bool) -> None:
        self.name = name
        self.rows = rows
        self.extension = extension
        self.weight = DOCLING_WEIGHT if "docling" in name.lower() else 1

    def __len__(self) -> int:
        return len(self.rows) * self.weight

    def draw(self, index: int, rng: random.Random) -> tuple[list, Dialogue]:
        """The pictures of a row and one of its (question, answer) pairs, as a dialogue."""
        row = self.rows[index % len(self.rows)]
        if self.extension:
            return self._extension(row, rng)
        texts = row["texts"]
        if self.name.lower() == "doclingmatix":
            texts = [t for t in texts if "docling" not in t["user"].lower()]
        if len(texts) > 1:
            texts = rng.sample(texts, 1)
        turns: Dialogue = [
            turn for t in texts for turn in (("user", t["user"]), ("assistant", t["assistant"]))
        ]
        return row["images"], label_images(turns)

    def _extension(self, row: dict, rng: random.Random) -> tuple[list, Dialogue]:
        texts = row["conversations"]
        value_key = "value" if texts[0].get("from") is not None else "content"
        if len(texts) // 2 > 1:
            pairs = rng.sample(range(len(texts) // 2), 1)
            texts = [texts[2 * i + k] for i in sorted(pairs) for k in (0, 1)]
        turns: Dialogue = [
            ("assistant" if i % 2 else "user", _REVISED.sub("", t[value_key]))
            for i, t in enumerate(texts)
        ]
        image = row["image"]
        return ([] if image is None else [image]), label_images(turns)


class FineVision(Retrying):
    """Every row of every subset, one chat each.

    :param cache_dir: The Hugging Face cache with ``HuggingFaceM4/FineVision``.
    :param extension: Folder with a subfolder of Arrow files for each subset of
        ``mvp-lab/LLaVA-OneVision-1.5-Instruct-Data``, or ``None`` to leave them out.
    :param system_prompt: System prompt of every chat, or ``None`` for none.
    :param seed: Seed of the draw of the question of a row.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        extension: str | Path | None,
        system_prompt: str | None,
        seed: int = 0,
    ) -> None:
        self.system_prompt = system_prompt
        self.seed = seed
        self.subsets = [
            Subset(
                name,
                cached_split(Path(cache_dir) / "HuggingFaceM4___fine_vision" / name),
                False,
            )
            for name in finevision_subsets(cache_dir)
        ]
        if extension is not None:
            for folder in sorted(Path(extension).iterdir()):
                files = sorted(folder.glob("data-*.arrow"))
                if files and folder.name not in EXCLUDED_EXTENSIONS:
                    rows = concatenate_datasets([HFDataset.from_file(str(f)) for f in files])
                    self.subsets.append(Subset(folder.name, rows, True))
        self.starts = [0]
        for subset in self.subsets:
            self.starts.append(self.starts[-1] + len(subset))

    def __len__(self) -> int:
        return self.starts[-1]

    def locate(self, index: int) -> tuple[Subset, int]:
        """The subset of an index and the index in it."""
        position = max(i for i, start in enumerate(self.starts[:-1]) if start <= index)
        return self.subsets[position], index - self.starts[position]

    def build(self, index: int, rng: random.Random) -> Stream:
        subset, local = self.locate(index)
        images, dialogue = subset.draw(local, rng)
        assert images, f"row {local} of {subset.name} has no picture"
        turns = [Turn(role, text) for role, text in dialogue]
        frames = [Frame(to_tensor(image), 0.0) for image in images]
        frames[0].turns = turns
        return Stream(self.system_prompt, frames)
