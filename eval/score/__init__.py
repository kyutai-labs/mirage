"""Scoring of the generated replies into the numbers of the paper.

Every cell of :mod:`eval.cells` is scored from its prediction rows (see
:mod:`eval.score.predictions`) and the gold annotations of its benchmark. The annotations are read
from ``data_dir``, laid out as::

    RIVER/annotations/{Pro-Response-Instant,Live-Perception,Retro-Memory}.json
    OmniMMI/proactive_alerting.json
    streaming_bench/StreamingBench/src/data/questions_{proactive,real,sqa_stream}.json
    timelens/{charades,activitynet,qvhighlights}-timelens.json
    ProactiveVideoQA/{WEB,EGO,TV,VAD}/anno.json

The gold of the video question answering and image benchmarks comes from the HuggingFace
datasets. The
ProactiveVideoQA cells are judged by a language model, which needs ``OPENROUTER_API_KEY`` unless
its verdicts are already in the cell's judge cache (see :mod:`eval.score.judge`). The cells
are scored from complete predictions: a missing row is refused rather than counted as wrong.
"""

from functools import partial
from pathlib import Path
from typing import Callable

from eval.score import grounding, images, omnimmi, pvqa, qa, river, river_memory, streamingbench
from eval.score.judge import MODEL, Judge
from eval.score.predictions import Predictions

Scorer = Callable[[Predictions, Path], float]

#: The paper's judge verdicts, one file per ProactiveVideoQA cell
REPLAY_DIR = Path(__file__).parents[1] / "judge_cache"

PVQA_CELLS = [f"pvqa_{split}" for split in ("web", "ego", "tv", "vad")]

#: The metric each cell is scored by, between 0 and 1
METRICS = {
    "sb_proactive": "late@2",
    "river_instant_short": "strict localisation",
    "river_instant_medium": "strict localisation",
    "river_live": "accuracy",
    "river_retro": "accuracy",
    "omnimmi_pa": "accuracy",
    **dict.fromkeys(PVQA_CELLS, "PAUC"),
    **dict.fromkeys(qa.CELLS, "accuracy"),
    "sb_real": "accuracy",
    "sb_sqa": "accuracy",
    **dict.fromkeys(images.ROWS, "accuracy"),
    "charades": "R@0.5",
    "activitynet": "R@0.5",
    "qvhighlights": "R@0.5",
}

#: The proactive cells on full-video streams, whose replies are scored on the nominal grid.
#: StreamingBench proactive is a clip stream stamped on the nominal grid already, so it has none.
TIMED_CELLS = {"river_instant_short", "river_instant_medium", "omnimmi_pa", *PVQA_CELLS}

#: The scorer of every cell but the ProactiveVideoQA ones, which also need a judge
SCORERS: dict[str, Scorer] = {
    "sb_proactive": streamingbench.score_proactive,
    "river_instant_short": partial(river.score_river_instant, "short"),
    "river_instant_medium": partial(river.score_river_instant, "medium"),
    "river_live": partial(river_memory.score_river_memory, "Live-Perception"),
    "river_retro": partial(river_memory.score_river_memory, "Retro-Memory"),
    "omnimmi_pa": omnimmi.score_omnimmi_pa,
    **{cell: partial(qa.score_qa, cell) for cell in qa.CELLS},
    **{cell: partial(images.score_images, cell) for cell in images.ROWS},
    "sb_real": streamingbench.score_real,
    "sb_sqa": streamingbench.score_sequential,
    **{cell: partial(grounding.score_grounding, cell) for cell in grounding.SHA256},
}


def score_cell(
    cell: str,
    predictions: Predictions,
    data_dir: str | Path,
    judge_cache: str | Path,
    judge_model: str = MODEL,
) -> float:
    """The score of a cell, between 0 and 1, with the metric named in :data:`METRICS`.

    :param judge_cache: The file the judge of the ProactiveVideoQA cells keeps its verdicts in.
    :param judge_model: The model id of the judge. With ``Qwen/Qwen3-32B``, the verdicts of the
        paper in ``eval/judge_cache/`` are replayed.
    """
    if cell in PVQA_CELLS:
        split = cell.removeprefix("pvqa_")
        judge = Judge(judge_cache, judge_model, replay_cache=REPLAY_DIR / f"{cell}.jsonl")
        return pvqa.score_pvqa(split, predictions, Path(data_dir), judge)
    return SCORERS[cell](predictions, Path(data_dir))
