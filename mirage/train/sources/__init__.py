"""The datasets of the three phases, as streams (:class:`mirage.train.render.Stream`).

``build(name, recipe)`` gives the dataset called ``name`` in ``recipe.mixture``, with the data
read from the folder ``$MIRAGE_DATA``::

    finevision/         Hugging Face cache with HuggingFaceM4/FineVision (and COCO)    P0, P1
    llava_onevision_1_5/    Arrow files of each subset of mvp-lab/LLaVA-OneVision-1.5-Instruct-Data   P0
    openimages/         candidates.npz (data/mirapix/scripts) and the train_*.tar     P1
    omniedit/           train-*.parquet (data/mirapix/scripts)                         P1
    docci/ sherlock/ pin/   the banks of the MIRAPIX scene families                    P1
    miravid/export.jsonl    the MIRAVID export (data/miravid)                          P1, P2
    onestreamer/        the converted index of OneStreamer-1M                          P2
    llava_video_178k/   LLaVA-Video-178K                                              P2
    clevrer/            train.json and videos_train/                                   P2
    timelens/           TimeLens2-93K annotations.jsonl and videos/                    P2
"""

import os
from pathlib import Path

from torch.utils.data import Dataset

from mirage.train.recipes import Recipe


def build(name: str, recipe: Recipe) -> Dataset:
    """The dataset ``name`` of ``recipe``."""
    root = Path(os.environ["MIRAGE_DATA"])
    fps = recipe.fps.get(name, ())
    seed = recipe.seed
    if name == "finevision":
        from mirage.train.sources.finevision import FineVision

        return FineVision(
            root / "finevision", root / "llava_onevision_1_5", recipe.system_prompt, seed
        )
    if name == "mirapix":
        from mirage.train.sources.mirapix import build_mirapix

        return build_mirapix(root, seed)
    if name in ("miravid_dialogues", "miravid_narration"):
        from mirage.train.sources.miravid import MiraVid

        export = root / "miravid" / "export.jsonl"
        return MiraVid(export, name == "miravid_narration", fps, recipe.max_frames, seed)
    if name == "onestreamer":
        from mirage.train.sources.onestreamer import OneStreamer

        return OneStreamer(root / "onestreamer", fps[0], recipe.max_frames, seed=seed)
    if name.startswith("llava_video_178k_streaming"):
        from mirage.train.sources.llava_video import SOURCES, LlavaVideo

        sources = ("perceptiontest",) if name.endswith("_pt") else SOURCES
        return LlavaVideo(root / "llava_video_178k", sources, fps[0], recipe.max_frames, seed)
    if name == "clevrer":
        from mirage.train.sources.clevrer import Clevrer

        folder = root / "clevrer"
        return Clevrer(folder / "train.json", folder / "videos_train", fps, seed)
    if name == "timelens2":
        from mirage.train.sources.timelens import TimeLens2

        folder = root / "timelens"
        return TimeLens2(
            folder / "annotations.jsonl", folder / "videos", fps[0], recipe.max_frames, seed=seed
        )
    raise KeyError(f"no dataset called {name}")
