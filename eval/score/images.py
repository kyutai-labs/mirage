"""Image understanding: CountBenchQA, AI2D, ChartQA, OCRBench, RealWorldQA and TextVQA.

The stream is one image with the question on it, and the model must reply (silence is not
allowed). The score is the share of questions answered correctly, every question of the benchmark
counting, with the parser of the benchmark (:mod:`eval.score.image_parsers`): the first number of
the reply for CountBenchQA, the option letter for AI2D, relaxed correctness for ChartQA, an
accepted answer contained in the reply for OCRBench, lmms-eval's matching for RealWorldQA and the
soft accuracy of the ten annotators for TextVQA (so a TextVQA question can count 0.3).

The questions and their answers are read from the HuggingFace datasets of :data:`eval.cells.CELLS`,
which must be in the local cache (``HF_HOME``) or downloadable. The row of a question is its
``sample_id``.
"""

from pathlib import Path
from typing import Any, Callable

from datasets import load_dataset

from eval.cells import CELLS
from eval.score import image_parsers as parsers
from eval.score.predictions import Predictions, refuse_mismatch, reply

#: Questions in each cell, to notice a different version of a dataset
ROWS = {
    "countbenchqa": 491,
    "ai2d": 3088,
    "chartqa": 2500,
    "ocrbench": 1000,
    "realworldqa": 765,
    "textvqa": 5000,
}

#: For each cell, the columns of its dataset that hold the gold, and how a reply is scored by them
GOLD: dict[str, tuple[list[str], Callable[[str, dict[str, Any]], float]]] = {
    "countbenchqa": (["number"], lambda text, g: parsers.count_hit(text, str(g["number"]))),
    "ai2d": (
        ["answer"],
        lambda text, g: parsers.option_letter_hit(text, chr(65 + int(g["answer"]))),
    ),
    "chartqa": (
        ["answer"],
        lambda text, g: parsers.relaxed_hit(
            text, [g["answer"]] if isinstance(g["answer"], str) else list(g["answer"])
        ),
    ),
    "ocrbench": (
        ["answer", "dataset"],
        lambda text, g: parsers.ocrbench_hit(
            text, g["answer"] if isinstance(g["answer"], list) else [g["answer"]], g["dataset"]
        ),
    ),
    "realworldqa": (
        ["answer", "question"],
        lambda text, g: parsers.realworldqa_hit(text, str(g["answer"]), str(g["question"])),
    ),
    "textvqa": (
        ["answers"],
        lambda text, g: parsers.textvqa_hit(text, [str(a) for a in g["answers"]]),
    ),
}


def score_images(cell: str, predictions: Predictions, data_dir: Path) -> float:
    """The accuracy of an image cell.

    :param data_dir: Not used, the gold is read from the HuggingFace datasets.
    :raises ValueError: if the predictions are not exactly the questions of the cell
    """
    columns, hit = GOLD[cell]
    repo, split = CELLS[cell].images  # type: ignore[misc]
    data = load_dataset(repo, split=split).select_columns(columns)
    if len(data) != ROWS[cell]:
        raise ValueError(f"{cell}: {len(data)} questions, expected {ROWS[cell]}")
    refuse_mismatch(predictions, [str(i) for i in range(len(data))])
    hits = [hit(reply(str(i), predictions[str(i)]), row) for i, row in enumerate(data)]
    return sum(hits) / len(hits)
