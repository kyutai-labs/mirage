"""Build the bank of region scenes the region alert family draws from.

Sherlock stores one region per row, and two regions of the same photograph are two independent rows
with the same image bytes. The rows are therefore grouped by those bytes, which only pays off across
shards: one shard yields 4 multi-region photographs out of 411, eight yield 242 out of 3,060.

Each kept photograph is written once, re-encoded as a JPEG bounded at ``--min-side``. Multi-region
scenes are all kept and single-region ones are cut down to ``--max-scenes`` in total, since the
multi-region ones are the scarce material. The bank is a directory with ``scenes.json`` and
``images/``, read by :class:`data.mirapix.sources.sherlock.SherlockRegions`.

    python -m data.mirapix.scripts.build_sherlock_regions SHERLOCK_DIR OUTPUT_DIR
"""

import argparse
import io
import json
import re
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from data.mirapix.sources.sherlock import Box, Region

_PHRASE = re.compile(r"'([^']+)'")
_BOX = re.compile(r"\[([0-9.]+),\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+)\]")
# The phrase is spoken as a description of what is on screen, so it has to read as a noun phrase.
# Some of Sherlock's are whole sentences ("there is metal railings").
_NOT_A_NOUN_PHRASE = ("there ", "it ", "this ", "these ", "they ", "he ", "she ", "you ")
# Two regions are only two stages of a move if they are apart. Boxes that overlap by more than this
# are the same part of the picture described twice.
MAX_REGION_OVERLAP = 0.2


def speakable(phrase: str) -> bool:
    """Whether a region phrase can be quoted as a description of what is on screen."""
    lowered = phrase.lower().strip()
    return len(lowered.split()) >= 2 and not lowered.startswith(_NOT_A_NOUN_PHRASE)


def overlap(left: Box, right: Box) -> float:
    """Intersection of two boxes over the smaller one.

    Over the smaller and not over the union: a small region inside a large one is the same part of
    the picture, which an IoU would score as barely overlapping.
    """
    intersection = max(0.0, min(left[2], right[2]) - max(left[0], right[0])) * max(
        0.0, min(left[3], right[3]) - max(left[1], right[1])
    )
    smaller = min(
        (left[2] - left[0]) * (left[3] - left[1]), (right[2] - right[0]) * (right[3] - right[1])
    )
    return intersection / smaller if smaller > 0 else 1.0


def is_distinct_from(region: Region, held: list[Region]) -> bool:
    """Whether ``region`` describes a part of the picture none of ``held`` already describes."""
    return not any(
        region.phrase == other.phrase or overlap(region.box, other.box) > MAX_REGION_OVERLAP
        for other in held
    )


def parse_row(row: dict) -> Region | None:
    """The region one Sherlock row states, or None when the row states no usable one."""
    turns = row["conversations"]
    if len(turns) < 2:
        return None
    phrase = _PHRASE.search(turns[0]["content"])
    box = _BOX.search(turns[1]["content"])
    if not phrase or not box:
        return None
    left, top, right, bottom = (float(value) for value in box.groups())
    if right <= left or bottom <= top:
        return None
    text = phrase.group(1).strip(" .")
    return Region(text, (left, top, right, bottom)) if speakable(text) else None


def recode(image_bytes: bytes, min_side: int, quality: int) -> bytes | None:
    """The image as a JPEG bounded at ``min_side``, or None when it cannot be decoded."""
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except (OSError, ValueError):
        return None
    shorter = min(image.size)
    if shorter > min_side:
        scale = min_side / shorter
        image = image.resize(
            (round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS
        )
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory of the train-*.parquet shards")
    parser.add_argument("output", type=Path)
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--max-scenes", type=int, default=1200)
    parser.add_argument("--min-side", type=int, default=800)
    parser.add_argument("--quality", type=int, default=85)
    args = parser.parse_args()

    collected: dict[bytes, tuple[bytes, list[Region]]] = {}
    for path in sorted(args.source.glob("train-*.parquet"))[: args.shards]:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=100):
            for row in batch.to_pylist():
                region = parse_row(row)
                if region is None:
                    continue
                # The source bytes identify the photograph, the re-encoded image is what is kept.
                key = row["image"]["bytes"]
                if key not in collected:
                    recoded = recode(key, args.min_side, args.quality)
                    if recoded is None:
                        continue
                    collected[key] = (recoded, [])
                regions = collected[key][1]
                if is_distinct_from(region, regions):
                    regions.append(region)
    scenes = [(image, regions) for image, regions in collected.values() if regions]
    multi = [scene for scene in scenes if len(scene[1]) >= 2]
    singles = [scene for scene in scenes if len(scene[1]) == 1]
    kept = multi + singles[: max(0, args.max_scenes - len(multi))]

    (args.output / "images").mkdir(parents=True, exist_ok=True)
    entries = []
    for number, (image, regions) in enumerate(kept):
        image_file = f"{number:05d}.jpg"
        (args.output / "images" / image_file).write_bytes(image)
        entries.append({"image": image_file, "regions": [[r.phrase, list(r.box)] for r in regions]})
    (args.output / "scenes.json").write_text(json.dumps(entries, separators=(",", ":")))
    print(f"kept {len(kept)} scenes, {len(multi)} with several regions, from {len(scenes)}")


if __name__ == "__main__":
    main()
