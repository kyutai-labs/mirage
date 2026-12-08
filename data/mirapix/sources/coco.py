"""COCO captions, one row per (image, caption) pair."""

from pathlib import Path

from data.hf_cache import cached_split

from . import Row


class CocoCaptions:
    """The 2014 captions of COCO, served as caption rows.

    :param cache_dir: Hugging Face cache directory holding ``HuggingFaceM4/COCO``.
    """

    name = None
    kind = "caption"

    def __init__(self, cache_dir: str) -> None:
        self.rows = cached_split(Path(cache_dir) / "HuggingFaceM4___coco" / "2014")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Row:
        row = self.rows[index]
        caption = row["sentences"]["raw"].strip().lower()
        if len(caption) > 1:
            caption = caption[0].upper() + caption[1:]
        return Row([row["image"]], [(caption, "")], "caption", row["cocoid"])
