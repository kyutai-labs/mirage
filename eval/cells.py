"""The cells of the evaluation: a query file, the benchmark of its videos and the length of a
reply."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

#: Where the videos of each benchmark are (see ``eval/queries/README.md``)
VIDEOS = Path(__file__).parent / "videos.toml"


@dataclass(frozen=True)
class Cell:
    """:param queries: Query file in the query directory (``None``: StreamingBench proactive, built
        from the benchmark's own annotations).
    :param benchmark: The entry of the videos config that holds the videos of the cell.
    :param max_new_tokens: Longest reply, in tokens.
    :param images: ``(HuggingFace dataset, split)`` of an image benchmark, whose queries name the
        row (``image``) shown as a one-frame stream; such a cell has no videos.
    :param seek_mode: How torchcodec finds the frame shown at a time. ``approximate`` trusts the
        container's frame rate and can pick a neighbouring frame on some videos. Every cell uses
        it, except temporal grounding, which needs ``exact``.
    """

    queries: str | None
    benchmark: str
    max_new_tokens: int
    seek_mode: str = "approximate"
    images: tuple[str, str] | None = None


MCQ = 16
SPAN = 50
IMAGE = 256

CELLS = {
    # Proactive
    "sb_proactive": Cell(None, "streamingbench", 20),
    "river_instant_short": Cell("river_instant_short.jsonl", "river", 32),
    "river_instant_medium": Cell("river_instant_medium.jsonl", "river", 32),
    "river_live": Cell("river_live.jsonl", "river", MCQ),
    "river_retro": Cell("river_retro.jsonl", "river", MCQ),
    "omnimmi_pa": Cell("omnimmi_pa.jsonl", "omnimmi", 20),
    **{
        f"pvqa_{split}": Cell(f"pvqa_{split}_protocol.jsonl", "proactivevideoqa", 64)
        for split in ("web", "ego", "tv", "vad")
    },
    # Video understanding
    "nextqa_mc": Cell("nextqa_mc.jsonl", "nextqa", MCQ),
    "perceptiontest": Cell("perceptiontest.jsonl", "perceptiontest", MCQ),
    "mvbench": Cell("mvbench.jsonl", "mvbench", MCQ),
    "videomme_short": Cell("videomme_short.jsonl", "videomme", MCQ),
    "videomme_medium": Cell("videomme_medium.jsonl", "videomme", MCQ),
    "videomme_long": Cell("videomme_long.jsonl", "videomme", MCQ),
    "longvideobench": Cell("longvideobench.jsonl", "longvideobench", MCQ),
    "mlvu": Cell("mlvu.jsonl", "mlvu", MCQ),
    "sb_real": Cell("sb_real.jsonl", "streamingbench", MCQ),
    "sb_sqa": Cell("sb_sqa.jsonl", "streamingbench", MCQ),
    # Temporal grounding
    "charades": Cell("charades_timelens_official.jsonl", "charades", SPAN, "exact"),
    "activitynet": Cell("activitynet_timelens_official.jsonl", "activitynet", SPAN, "exact"),
    "qvhighlights": Cell("qvhighlights_timelens_official.jsonl", "qvhighlights", SPAN, "exact"),
    # Image understanding: one image per stream
    "countbenchqa": Cell("countbenchqa.jsonl", "", IMAGE, images=("vikhyatk/CountBenchQA", "test")),
    "ai2d": Cell("ai2d.jsonl", "", IMAGE, images=("lmms-lab/ai2d", "test")),
    "chartqa": Cell("chartqa.jsonl", "", IMAGE, images=("lmms-lab/ChartQA", "test")),
    "ocrbench": Cell("ocrbench.jsonl", "", IMAGE, images=("echo840/OCRBench", "test")),
    "realworldqa": Cell("realworldqa.jsonl", "", IMAGE, images=("lmms-lab/RealWorldQA", "test")),
    "textvqa": Cell("textvqa.jsonl", "", IMAGE, images=("lmms-lab/textvqa", "validation")),
}


def video_root(benchmark: str, videos: str | Path = VIDEOS) -> Path:
    """The folder of the videos of a benchmark, as set in the videos config.

    :param benchmark: An entry of the config (the ``benchmark`` of a :class:`Cell`).
    :param videos: The videos config, a TOML file mapping each benchmark to a folder.
    """
    root = tomllib.loads(Path(videos).read_text()).get(benchmark, "")
    if not root or root.startswith("<"):
        raise ValueError(f"set the folder of the {benchmark!r} videos in {videos}")
    if not Path(root).is_dir():
        raise FileNotFoundError(f"{videos}: the {benchmark!r} videos folder {root} does not exist")
    return Path(root)
