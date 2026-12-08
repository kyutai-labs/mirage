"""Build the index of the OpenImages pictures a camera pan can be made from.

Reads the box annotations and the archives of OpenImages once, and writes a single ``.npz`` that
``sources/openimages.py`` reads. A picture qualifies when it has a box that is

- at least ``min_object_frac`` and at most ``max_object_frac`` of the picture,
- at least ``border_tolerance`` away from every border, and not truncated,
- the only box of its class in the picture, counting the boxes the source leaves out,
- small enough for the window the camera pan uses (``window_object_scale``, ``min_window_frac``
  and ``max_window_frac`` are the values of the camera pan family), and with room on one side for
  that window to start without the object.

Boxes of groups and of depictions (drawings, statues) are left out of the index, and so are the
classes that are not in the list of boxable classes. The defaults are the values of the paper::

    python -m data.mirapix.scripts.build_openimages_candidates --openimages_dir DIR --output FILE

``DIR`` holds ``oidv6-train-annotations-bbox.csv``, ``oidv7-class-descriptions-boxable.csv`` and the
uncompressed archives ``train_0.tar`` to ``train_f.tar``.
"""

import argparse
import tarfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv

BOX_FILE = "oidv6-train-annotations-bbox.csv"
CLASS_FILE = "oidv7-class-descriptions-boxable.csv"


def read_class_names(directory: Path) -> dict[bytes, str]:
    """Map the label codes of the boxable classes (``/m/01g317``) to their names (``Person``)."""
    table = pyarrow.csv.read_csv(directory / CLASS_FILE)
    codes = table.column("LabelName").to_pylist()
    names = table.column("DisplayName").to_pylist()
    return {code.encode(): name for code, name in zip(codes, names, strict=True)}


def read_boxes(directory: Path) -> dict[str, np.ndarray]:
    """Per-box arrays of the annotation file, sorted by picture, and normalized to [0, 1]."""
    columns = ("XMin", "YMin", "XMax", "YMax")
    table = pyarrow.csv.read_csv(
        directory / BOX_FILE,
        convert_options=pyarrow.csv.ConvertOptions(
            include_columns=["ImageID", "LabelName", *columns]
            + ["IsTruncated", "IsGroupOf", "IsDepiction"],
            column_types={"ImageID": pa.string(), "LabelName": pa.string()},
        ),
    )
    image_id = table.column("ImageID").to_numpy(zero_copy_only=False).astype("S16")
    order = np.argsort(image_id, kind="stable")
    return {
        "image_id": image_id[order],
        "label": table.column("LabelName").to_numpy(zero_copy_only=False).astype("S32")[order],
        "xyxy": np.stack(
            [np.asarray(table.column(name), dtype=np.float32)[order] for name in columns], axis=1
        ),
        "truncated": np.asarray(table.column("IsTruncated"), dtype=bool)[order],
        "group_of": np.asarray(table.column("IsGroupOf"), dtype=bool)[order],
        "depiction": np.asarray(table.column("IsDepiction"), dtype=bool)[order],
    }


def candidate_mask(
    boxes: dict[str, np.ndarray],
    min_object_frac: float,
    max_object_frac: float,
    border_tolerance: float,
    window_object_scale: float,
    min_window_frac: float,
    max_window_frac: float,
) -> np.ndarray:
    """Which boxes a camera pan can reveal, by the criteria in the module docstring."""
    xyxy, label = boxes["xyxy"], boxes["label"]
    widths = xyxy[:, 2] - xyxy[:, 0]
    heights = xyxy[:, 3] - xyxy[:, 1]
    areas = widths * heights
    order = np.lexsort((label, boxes["image_id"]))
    same = (boxes["image_id"][order[1:]] == boxes["image_id"][order[:-1]]) & (
        label[order[1:]] == label[order[:-1]]
    )
    duplicate = np.zeros(len(order), dtype=bool)
    duplicate[order[1:][same]] = True
    duplicate[order[:-1][same]] = True
    inside = (
        (xyxy[:, 0] > border_tolerance)
        & (xyxy[:, 1] > border_tolerance)
        & (xyxy[:, 2] < 1 - border_tolerance)
        & (xyxy[:, 3] < 1 - border_tolerance)
    )
    scaled_window = window_object_scale * np.maximum(widths, heights)
    window = np.minimum(max_window_frac, np.maximum(min_window_frac, scaled_window))
    window_fits = scaled_window <= max_window_frac
    room = (
        (xyxy[:, 0] >= window)
        | (xyxy[:, 2] <= 1 - window)
        | (xyxy[:, 1] >= window)
        | (xyxy[:, 3] <= 1 - window)
    )
    return (
        (areas >= min_object_frac)
        & (areas <= max_object_frac)
        & ~duplicate
        & inside
        & ~boxes["truncated"]
        & window_fits
        & room
    )


def archive_members(archive: Path) -> dict[str, tuple[int, int]]:
    """Map every picture in an uncompressed tar to the offset and size of its bytes."""
    members = {}
    with tarfile.open(archive) as tar:
        while (member := tar.next()) is not None:
            if member.isfile():
                members[Path(member.name).stem] = (member.offset_data, member.size)
    return members


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--openimages_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min_object_frac", type=float, default=0.03)
    parser.add_argument("--max_object_frac", type=float, default=0.25)
    parser.add_argument("--border_tolerance", type=float, default=0.01)
    parser.add_argument("--window_object_scale", type=float, default=1.8)
    parser.add_argument("--min_window_frac", type=float, default=0.25)
    parser.add_argument("--max_window_frac", type=float, default=0.7)
    args = parser.parse_args()

    class_names = read_class_names(args.openimages_dir)
    boxes = read_boxes(args.openimages_dir)
    kept = ~boxes["group_of"] & ~boxes["depiction"]
    kept &= np.isin(boxes["label"], np.asarray(list(class_names), dtype=boxes["label"].dtype))
    candidate = kept & candidate_mask(
        boxes,
        args.min_object_frac,
        args.max_object_frac,
        args.border_tolerance,
        args.window_object_scale,
        args.min_window_frac,
        args.max_window_frac,
    )
    rows = np.flatnonzero(
        kept & np.isin(boxes["image_id"], np.unique(boxes["image_id"][candidate]))
    )
    image_ids, starts, counts = np.unique(
        boxes["image_id"][rows], return_index=True, return_counts=True
    )

    offsets = np.full(len(image_ids), -1, dtype=np.int64)
    sizes = np.full(len(image_ids), -1, dtype=np.int64)
    for digit in "0123456789abcdef":
        members = archive_members(args.openimages_dir / f"train_{digit}.tar")
        for index, image_id in enumerate(image_ids):
            if image_id.decode()[0] == digit and image_id.decode() in members:
                offsets[index], sizes[index] = members[image_id.decode()]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        image_id=image_ids,
        offset=offsets,
        size=sizes,
        box_start=starts,
        box_count=counts,
        xyxy=boxes["xyxy"][rows],
        category=np.asarray([class_names[bytes(label)] for label in boxes["label"][rows]]),
        candidate=candidate[rows],
    )
    print(f"{len(image_ids)} pictures, {int((offsets < 0).sum())} missing from the archives")


if __name__ == "__main__":
    main()
