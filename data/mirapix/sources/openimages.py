"""OpenImages stills with the boxes of their objects, the source of the camera pan moves.

A camera pan needs a picture holding an object it can reveal: a box that is large enough to see
and small enough that the camera can start without it, lies away from the border, is not
truncated, and is the only box of its class in the picture. Which pictures qualify is decided once
by ``scripts/build_openimages_candidates.py``, which writes the index this source reads. The index
holds, for every qualifying picture, where its bytes lie in the OpenImages archives and its boxes,
the qualifying ones marked as candidates.

OpenImages is used and not COCO for breadth: 106k eligible pictures against 10.9k, and 600 classes
against 80. A known limitation is that a reveal is built by checking that no box of the announced
class is in the crop until the object appears, while the instruction names the class. Those agree
only where every instance was annotated, and OpenImages misses instances of classes it did box.
"""

import io
from pathlib import Path

import numpy as np
from PIL import Image

from ..noun_phrases import describe_objects
from . import Row

# A box thinner than this many pixels is not an object a camera can reveal.
MIN_BOX_PIXELS = 4


class OpenImagesDetections:
    """The pictures of the candidate index, as detection rows.

    A row holds the picture, its boxes as annotations (``bbox`` in pixels, ``category``,
    ``candidate``) and, as its text, the list of the objects present. That text is not a caption,
    it only names what the picture holds, so the row is not describable.

    :param index_path: the index written by ``scripts/build_openimages_candidates.py``.
    :param openimages_dir: directory of the OpenImages archives ``train_*.tar``.
    """

    name = None
    kind = "detection"

    def __init__(self, index_path: Path, openimages_dir: Path) -> None:
        self.openimages_dir = Path(openimages_dir)
        with np.load(index_path) as index:
            self.index = {key: index[key] for key in index.files}

    def __len__(self) -> int:
        return len(self.index["image_id"])

    def _read_image(self, index: int) -> Image.Image | None:
        """The picture, or None when its archive has no member of that name."""
        offset, size = self.index["offset"][index], self.index["size"][index]
        if offset < 0:
            return None
        archive = self.openimages_dir / f"train_{self.index['image_id'][index].decode()[0]}.tar"
        # Opened per read on purpose: a cached handle would be inherited by forked data loader
        # workers, which then share its file offset.
        with archive.open("rb") as handle:
            handle.seek(offset)
            data = handle.read(size)
        return Image.open(io.BytesIO(data))

    def __getitem__(self, index: int) -> Row | None:
        image = self._read_image(index)
        if image is None:
            return None
        start, count = self.index["box_start"][index], self.index["box_count"][index]
        boxes = self.index["xyxy"][start : start + count]
        categories = self.index["category"][start : start + count]
        candidates = self.index["candidate"][start : start + count]
        width, height = image.size
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        annotations = []
        for i in np.argsort(-areas):
            x_min, y_min, x_max, y_max = boxes[i] * (width, height, width, height)
            if x_max - x_min < MIN_BOX_PIXELS or y_max - y_min < MIN_BOX_PIXELS:
                continue
            annotations.append(
                {
                    "bbox": (float(x_min), float(y_min), float(x_max), float(y_max)),
                    "category": str(categories[i]),
                    "candidate": bool(candidates[i]),
                }
            )
        if not annotations:
            return None
        objects = sorted({annotation["category"] for annotation in annotations})[:3]
        return Row(
            [image.convert("RGB")],
            [(describe_objects(objects), "")],
            "detection",
            self.index["image_id"][index].decode(),
            annotations,
            describable=False,
        )
