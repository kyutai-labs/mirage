"""MIRAPIX streams as training streams."""

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from data.mirapix.dataset import MirapixDataset
from data.mirapix.sample import StreamSample
from mirage.train.packing import BLANK_SIDE
from mirage.train.render import Frame, Stream, Turn
from mirage.train.sources.finevision import finevision_subsets
from mirage.train.sources.images import to_tensor


def frame_tensor(image: Image.Image | None) -> torch.Tensor:
    """The picture of a frame, or a black screen for a frame without one."""
    if image is None:
        return torch.zeros(3, BLANK_SIDE, BLANK_SIDE, dtype=torch.uint8)
    return to_tensor(image)


def to_stream(sample: StreamSample) -> Stream:
    """The same stream, with tensors for pictures. The supervision of every turn is kept."""
    frames = [
        Frame(
            frame_tensor(frame.image),
            frame.time,
            [Turn(turn.role, turn.text, turn.supervised) for turn in frame.turns],
            frame.piece,
        )
        for frame in sample.frames
    ]
    preamble = [Turn("user", sample.preamble)] if sample.preamble is not None else []
    return Stream(sample.system_prompt, frames, preamble)


class Mirapix(Dataset):
    """The streams of a :class:`~data.mirapix.dataset.MirapixDataset`, which each epoch draws anew."""

    def __init__(self, dataset: MirapixDataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def set_epoch(self, epoch: int) -> None:
        self.dataset.set_epoch(epoch)

    def __getitem__(self, index: int) -> Stream:
        return to_stream(self.dataset[index])


def build_mirapix(root: Path, seed: int) -> Mirapix:
    """The MIRAPIX streams of the paper, with every source of its families."""
    from data.mirapix.config import MirapixConfig
    from data.mirapix.sources.coco import CocoCaptions
    from data.mirapix.sources.docci import DocciPhotos
    from data.mirapix.sources.finevision import open_finevision
    from data.mirapix.sources.omniedit import OmniEditPairs
    from data.mirapix.sources.openimages import OpenImagesDetections
    from data.mirapix.sources.pin import PinCutouts
    from data.mirapix.sources.sherlock import SherlockRegions

    cache = str(root / "finevision")
    sources = [
        *open_finevision(finevision_subsets(cache), cache),
        CocoCaptions(cache),
        OpenImagesDetections(root / "openimages" / "candidates.npz", root / "openimages"),
        OmniEditPairs(root / "omniedit"),
        DocciPhotos(root / "docci"),
        SherlockRegions(root / "sherlock"),
        PinCutouts(root / "pin"),
    ]
    return Mirapix(MirapixDataset(sources, MirapixConfig(), seed))
