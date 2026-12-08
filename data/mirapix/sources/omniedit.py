"""OmniEdit before and after pairs, the source of the image difference clips.

OmniEdit (``TIGER-Lab/OmniEdit-Filtered-1.2M``) holds a picture, an editing command and the edited
picture. This source reads the condensed shards that ``scripts/build_omniedit_stream.py`` writes
from the raw download, not the raw download itself. The raw shards hold 100 rows per row group at
210 to 270 MB, so fetching one pair decodes the whole group, and two thirds of the rows are then
discarded because their change does not fit a camera crop. The condensing pass applies the task
filter, the fit rule and the change box once, keeps what survives, and writes row groups of 32.

A floor on the size of the change box is applied here and not there. It is the one filter worth
tuning without rebuilding the shards, and the box is a stored column, so applying it decodes no
image. The box's longest side over the shorter edge runs from 0.14 (10th percentile) to 0.47
(median); a floor of 0.15 drops the changes too small to resolve once the camera has cropped and
the frame has been resized.
"""

import random
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from ..omniedit_phrasing import change_phrases
from . import Row

OMNIEDIT_OBJECT_TASKS = ("addition", "removal", "swap", "attribute_modification")

# What a condensed shard holds. It is the contract between this reader and the condensing script.
OMNIEDIT_STREAM_SCHEMA = pa.schema(
    [
        ("omni_edit_id", pa.string()),
        ("task", pa.string()),
        ("edited_prompt", pa.string()),
        ("src_jpeg", pa.binary()),
        ("edited_jpeg", pa.binary()),
        ("change_box", pa.list_(pa.int32(), 4)),
        ("width", pa.int32()),
        ("height", pa.int32()),
    ]
)

# Rows per row group of the condensed shards. Random access reads a whole group, so this is the
# read amplification: 32 rows is about 19 MB, against 210 MB for the raw shards.
ROW_GROUP_ROWS = 32

# Draws allowed to find a decoy prompt the phrasing can use. One in five cannot be used, so a run of
# eight failures is a one-in-a-million row.
DECOY_ATTEMPTS = 8


class OmniEditPairs:
    """Condensed OmniEdit pairs, one usable before and after per row.

    The index reads the box and the task but no image data, so a row that is never served costs
    nothing to skip. It filters here and not at ``__getitem__``, which keeps the draw uniform over
    the usable rows instead of handing a rejected row's turn to its neighbour.

    :param stream_dir: directory of the condensed shards ``train-*.parquet``.
    :param reversed_fraction: share of the pairs served edited first, so the change is a departure.
    :param min_box_short_ratio: smallest side of the change box, relative to the shorter edge.
    :param tasks: OmniEdit task categories to draw from.
    :param shards: condensed shards to read, instead of every one in ``stream_dir``.
    """

    name = None
    kind = "image_diff"

    def __init__(
        self,
        stream_dir: Path,
        reversed_fraction: float = 0.5,
        min_box_short_ratio: float = 0.15,
        tasks: Sequence[str] = OMNIEDIT_OBJECT_TASKS,
        shards: Sequence[Path] | None = None,
    ) -> None:
        self.reversed_fraction = reversed_fraction
        self.shards = list(shards or sorted(Path(stream_dir).glob("train-*.parquet")))
        if not self.shards:
            raise FileNotFoundError(
                f"no condensed OmniEdit shards under {stream_dir}, "
                "run scripts/build_omniedit_stream.py over the raw download first"
            )
        self._files = [pq.ParquetFile(path) for path in self.shards]
        self._rows: list[tuple[int, int, int]] = []
        self._prompts: list[str] = []
        for file_index, parquet_file in enumerate(self._files):
            for row_group in range(parquet_file.num_row_groups):
                index_columns = parquet_file.read_row_group(
                    row_group, columns=["task", "edited_prompt", "change_box", "width", "height"]
                ).to_pylist()
                for offset, row in enumerate(index_columns):
                    if row["task"] not in tasks:
                        continue
                    box = row["change_box"]
                    longest = max(box[2] - box[0], box[3] - box[1])
                    if longest < min_box_short_ratio * min(row["width"], row["height"]):
                        continue
                    self._rows.append((file_index, row_group, offset))
                    self._prompts.append(row["edited_prompt"])

    def __len__(self) -> int:
        return len(self._rows)

    def _decoy_prompt(self, index: int) -> str:
        """Another row's edit prompt, as a change that plausibly could have happened.

        The prompts are carried by the index, so a decoy costs no second row group read. The draw
        is a fixed hash and not the generator of the stream, so a clip is reproducible from its
        index alone. An offset of at least one keeps a row from decoying itself.

        It is redrawn until the phrasing can turn the prompt into an event, which 80.9% of the
        552,045 indexed rows allow. A prompt the phrasing cannot take never becomes a clip of its
        own either, so the decoys are the same population as the changes that really happen.

        :param index: row index across the condensed shards.
        """
        rng = random.Random(f"omniedit-decoy:{index}")
        for _ in range(DECOY_ATTEMPTS):
            if len(self._prompts) < 2:
                break
            prompt = self._prompts[
                (index + rng.randrange(1, len(self._prompts))) % len(self._prompts)
            ]
            if change_phrases(prompt, False, rng) is not None:
                return prompt
        return ""

    def __getitem__(self, index: int) -> Row:
        """The pair in the order the clip should show it: edited first when reversed."""
        file_index, row_group, offset = self._rows[index]
        row = self._files[file_index].read_row_group(row_group).slice(offset, 1).to_pylist()[0]
        # A fixed hash and not the generator of the stream, so which pairs run backwards does not
        # change with the sampling order.
        reversed_direction = (index * 0x9E3779B97F4A7C15 % (1 << 64)) / (
            1 << 64
        ) < self.reversed_fraction
        annotation = {
            "edited_prompt": row["edited_prompt"],
            "reversed_direction": reversed_direction,
            "change_box": tuple(row["change_box"]),
            "decoy_difference": self._decoy_prompt(index),
        }
        src = Image.open(BytesIO(row["src_jpeg"])).convert("RGB")
        edited = Image.open(BytesIO(row["edited_jpeg"])).convert("RGB")
        images = [edited, src] if reversed_direction else [src, edited]
        return Row(
            images,
            [(row["edited_prompt"], "")],
            "image_diff",
            row["omni_edit_id"],
            [annotation],
        )
