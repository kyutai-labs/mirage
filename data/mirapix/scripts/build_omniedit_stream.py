"""Condense OmniEdit shards into the pairs the image difference clips can use.

A raw shard is about 5 GB in 22 row groups of 100 rows, so reading one pair costs a 210 MB row
group decode. The whole shard set is 2.7 TB, and two thirds of the object-task rows are discarded
by the fit rule anyway. This pass runs the task filter, the fit rule and the change box once,
re-encodes the surviving pair as JPEG and writes small row groups, so the source reads about 15 MB
per item instead.

One shard is condensed per call, which makes the job an array of independent tasks::

    python -m data.mirapix.scripts.build_omniedit_stream --source_dir RAW --dest_dir STREAM \\
        --shard $SLURM_ARRAY_TASK_ID

A shard that already exists in ``dest_dir`` is skipped.
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageFilter

from ..sources.omniedit import OMNIEDIT_OBJECT_TASKS, OMNIEDIT_STREAM_SCHEMA, ROW_GROUP_ROWS


def change_region(before: Image.Image, after: Image.Image) -> np.ndarray | None:
    """The coordinates of every pixel that meaningfully differs between the two pictures.

    The threshold is absolute and not a percentile of the pair's own difference, which would fix
    the count of changed pixels by construction and wrap only the core of a large change.

    :param before: the picture before the edit.
    :param after: the aligned picture after the edit.
    :return: the (x, y) of the changed pixels, or None when there are too few.
    """
    a = np.asarray(before.convert("L"), dtype=np.int16)
    b = np.asarray(after.convert("L"), dtype=np.int16)
    delta = np.abs(a - b).astype(np.uint8)
    blurred = np.asarray(Image.fromarray(delta).filter(ImageFilter.BoxBlur(3)), dtype=np.float32)
    ys, xs = np.nonzero(blurred >= 18.0)
    if len(xs) < 40:
        return None
    return np.stack((xs, ys), axis=1)


def change_box(
    before: Image.Image, after: Image.Image, max_box_short_ratio: float
) -> tuple[int, int, int, int] | None:
    """The box of the meaningful change, when it fits inside the camera crop.

    :param before: the picture before the edit.
    :param after: the edited picture, at the same size.
    :param max_box_short_ratio: largest side of the box, relative to the shorter edge.
    """
    region = change_region(before, after)
    if region is None:
        return None
    box = (
        int(region[:, 0].min()),
        int(region[:, 1].min()),
        int(region[:, 0].max()) + 1,
        int(region[:, 1].max()) + 1,
    )
    if max(box[2] - box[0], box[3] - box[1]) > max_box_short_ratio * min(before.size):
        return None
    return box


def encoded(image: Image.Image, quality: int) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


def build(
    source: Path,
    destination: Path,
    max_box_short_ratio: float,
    quality: int,
    max_row_groups: int | None = None,
) -> dict:
    """Condense one raw shard.

    :param source: raw shard.
    :param destination: condensed shard to write.
    :param max_box_short_ratio: largest side of the change box, relative to the shorter edge.
    :param quality: JPEG quality of the re-encoded pictures.
    :param max_row_groups: only read this many row groups, to try the script on a shard.
    :return: how many object-task rows the shard had and how many were kept.
    """
    parquet_file = pq.ParquetFile(source)
    kept, seen = [], 0
    groups = parquet_file.num_row_groups
    if max_row_groups is not None:
        groups = min(max_row_groups, groups)
    for row_group in range(groups):
        for row in parquet_file.read_row_group(row_group).to_pylist():
            if row["task"] not in OMNIEDIT_OBJECT_TASKS or not row["edited_prompt_list"]:
                continue
            seen += 1
            src = Image.open(io.BytesIO(row["src_img"]["bytes"])).convert("RGB")
            edited = Image.open(io.BytesIO(row["edited_img"]["bytes"])).convert("RGB")
            if edited.size != src.size:
                edited = edited.resize(src.size)
            box = change_box(src, edited, max_box_short_ratio)
            if box is None:
                continue
            kept.append(
                {
                    "omni_edit_id": row["omni_edit_id"],
                    "task": row["task"],
                    "edited_prompt": row["edited_prompt_list"][0],
                    "src_jpeg": encoded(src, quality),
                    "edited_jpeg": encoded(edited, quality),
                    "change_box": list(box),
                    "width": src.size[0],
                    "height": src.size[1],
                }
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp.parquet")
    pq.write_table(
        pa.Table.from_pylist(kept, schema=OMNIEDIT_STREAM_SCHEMA),
        temporary,
        row_group_size=ROW_GROUP_ROWS,
        compression="zstd",
    )
    temporary.rename(destination)
    return {"source": source.name, "object_rows": seen, "kept": len(kept)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_dir", type=Path, required=True)
    parser.add_argument("--dest_dir", type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True, help="index into the sorted shard list")
    parser.add_argument("--max_box_short_ratio", type=float, default=0.95)
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument("--max_row_groups", type=int, default=None)
    args = parser.parse_args()

    source = sorted(args.source_dir.glob("train-*.parquet"))[args.shard]
    destination = args.dest_dir / source.name
    if destination.exists():
        print(json.dumps({"source": source.name, "skipped": "already built"}))
        return
    result = build(source, destination, args.max_box_short_ratio, args.quality, args.max_row_groups)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
