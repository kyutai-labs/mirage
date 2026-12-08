"""Video question answering: NExT-QA, PerceptionTest, MVBench, Video-MME, LongVideoBench, MLVU.

The question comes with the last frame of the video and the model must reply with one option. The
score is the share of questions answered correctly, every question of the benchmark counting, with
the parser of the benchmark's own evaluation (:mod:`eval.score.lmms_parsers`):

* NExT-QA, Video-MME and LongVideoBench read the reply the way their official code does; a reply
  in which NExT-QA or LongVideoBench find no option is credited ``1 / number of options``.
* PerceptionTest takes the first standalone letter A to D of the reply.
* MVBench normalises the reply and the answer, and compares them (this accepts the text of the
  option as well as its letter). The score is the mean over its 4000 questions.
* MLVU reads the character before the first ``)`` and averages its seven task types equally. The
  43 questions on videos longer than an hour are left out.

Replies are first cleaned: a leading ``Answer:`` is removed, and a reply made only of a letter
(``A.``, ``(A)``) becomes that letter, since the official parsers read a bare letter.

The questions and their answers are read from the HuggingFace datasets, which must be in the local
cache (``HF_HOME``) or downloadable.
"""

import re
import unicodedata
from pathlib import Path
from typing import Any, Callable

from datasets import load_dataset

from eval.score.lmms_parsers import (
    extract_mlvu,
    extract_videomme,
    mcq_acc_mvbench,
    parse_longvideobench,
    parse_nextqa,
)
from eval.score.predictions import Predictions, refuse_mismatch, reply

#: MLVU questions whose video is longer than an hour
MLVU_OVER_AN_HOUR = {
    "5", "61", "72", "100", "107", "110", "120", "128", "140", "147", "157", "174", "249", "271",
    "290", "300", "346", "350", "364", "404", "462", "517", "601", "616", "622", "670", "718",
    "748", "760", "1916", "1925", "1951", "1960", "1981", "1988", "1994", "2001", "2005", "2007",
    "2008", "2011", "2017", "2031",
}  # fmt: skip

MVBENCH_TASKS = (
    "action_sequence", "moving_count", "action_prediction", "episodic_reasoning",
    "action_antonym", "action_count", "scene_transition", "object_shuffle",
    "object_existence", "fine_grained_pose", "unexpected_action", "moving_direction",
    "state_change", "object_interaction", "character_order", "action_localization",
    "counterfactual_inference", "fine_grained_action", "moving_attribute",
    "egocentric_navigation",
)  # fmt: skip

ANSWER_PREFIX = re.compile(r"^\s*answer\s*[:.\-]+\s*", re.IGNORECASE)
BARE_OPTION = re.compile(r"^\s*\(?([A-Z])\)?[.:]?\s*$")
#: A reply that opens with its option in parentheses, ``(B) Normal.``, is rewritten ``B)`` for MLVU
PAREN_OPTION = re.compile(r"^\s*\(([A-Z])\)")

Gold = dict[str, dict[str, Any]]

#: Questions in each cell, to notice a different version of a dataset
ROWS = {
    "nextqa_mc": 8564,
    "perceptiontest": 19140,
    "mvbench": 4000,
    "videomme_short": 900,
    "videomme_medium": 900,
    "videomme_long": 900,
    "longvideobench": 1337,
    "mlvu": 2131,
}


def clean(text: str) -> str:
    text = ANSWER_PREFIX.sub("", text, count=1)
    text = BARE_OPTION.sub(r"\1", text, count=1)
    return PAREN_OPTION.sub(r"\1)", text, count=1)


def rows(repo: str, config: str | None, split: str, columns: list[str]) -> list[dict[str, Any]]:
    """The ``columns`` of every row of a split; the videos are not read."""
    return list(load_dataset(repo, config, split=split).select_columns(columns))


def nextqa_gold() -> Gold:
    data = rows("lmms-lab/NExTQA", "MC", "test", ["answer", "a0", "a1", "a2", "a3", "a4"])
    return {
        str(i): {
            "letter": "ABCDE"[int(row["answer"])],
            "options": {letter: str(row[f"a{j}"]).strip() for j, letter in enumerate("ABCDE")},
        }
        for i, row in enumerate(data)
    }


def nextqa_hit(text: str, gold: dict[str, Any]) -> float:
    letter = parse_nextqa(text, list("ABCDE"), gold["options"])
    return 1 / 5 if letter is None else float(letter == gold["letter"])


def perceptiontest_gold() -> Gold:
    data = rows("lmms-lab/perceptiontest", "mc_question_val", "validation", ["answer_id"])
    return {str(i): {"index": int(row["answer_id"])} for i, row in enumerate(data)}


def perceptiontest_hit(text: str, gold: dict[str, Any]) -> float:
    match = re.search(r"\b([A-D])\b", text.strip())
    return float(match is not None and "ABCD".index(match.group(1)) == gold["index"])


def mvbench_gold() -> Gold:
    """The gold letter is the option equal to the answer, as in the MVBench loader of lmms-eval."""

    def normalise(text: str) -> str:
        return unicodedata.normalize("NFC", text).strip().casefold()

    gold = {}
    for task in MVBENCH_TASKS:
        for i, row in enumerate(rows("OpenGVLab/MVBench", task, "train", ["candidates", "answer"])):
            (index,) = [
                j
                for j, c in enumerate(row["candidates"])
                if normalise(c) == normalise(row["answer"])
            ]
            gold[f"{task}/{i}"] = {"letter": chr(65 + index)}
    return gold


def mvbench_hit(text: str, gold: dict[str, Any]) -> float:
    return float(mcq_acc_mvbench(gold["letter"], text))


def videomme_gold(duration: str) -> Gold:
    data = rows("lmms-lab/Video-MME", "videomme", "test", ["duration", "answer"])
    return {
        str(i): {"answer": row["answer"]}
        for i, row in enumerate(data)
        if row["duration"] == duration
    }


def videomme_hit(text: str, gold: dict[str, Any]) -> float:
    return float(extract_videomme(text).lower() == gold["answer"].strip().lower())


def longvideobench_gold() -> Gold:
    columns = ["correct_choice"] + [f"option{i}" for i in range(5)]
    gold = {}
    for i, row in enumerate(rows("longvideobench/LongVideoBench", None, "validation", columns)):
        # The options of a question with fewer than five end with "N/A"
        options = [row[f"option{j}"] for j in range(5)]
        count = options.index("N/A") if "N/A" in options else 5
        gold[str(i)] = {"letter": chr(65 + int(row["correct_choice"])), "count": count}
    return gold


def longvideobench_hit(text: str, gold: dict[str, Any]) -> float:
    letter = parse_longvideobench(text)
    return 1 / gold["count"] if letter is None else float(letter == gold["letter"])


def mlvu_gold() -> Gold:
    data = rows("sy1998/MLVU_dev", None, "test", ["answer", "task_type"])
    return {
        str(i): {"answer": str(row["answer"]), "task": row["task_type"]}
        for i, row in enumerate(data)
        if str(i) not in MLVU_OVER_AN_HOUR
    }


def mlvu_hit(text: str, gold: dict[str, Any]) -> float:
    return float(extract_mlvu(text) == gold["answer"].strip())


CELLS: dict[str, tuple[Callable[[], Gold], Callable[[str, dict[str, Any]], float]]] = {
    "nextqa_mc": (nextqa_gold, nextqa_hit),
    "perceptiontest": (perceptiontest_gold, perceptiontest_hit),
    "mvbench": (mvbench_gold, mvbench_hit),
    "videomme_short": (lambda: videomme_gold("short"), videomme_hit),
    "videomme_medium": (lambda: videomme_gold("medium"), videomme_hit),
    "videomme_long": (lambda: videomme_gold("long"), videomme_hit),
    "longvideobench": (longvideobench_gold, longvideobench_hit),
    "mlvu": (mlvu_gold, mlvu_hit),
}


def score_qa(cell: str, predictions: Predictions, data_dir: Path) -> float:
    """The accuracy of a video question answering cell (the macro mean over task types for MLVU).

    :param data_dir: Not used, the gold is read from the HuggingFace datasets.
    :raises ValueError: if the predictions are not exactly the questions of the cell
    """
    load_gold, hit = CELLS[cell]
    gold = load_gold()
    if len(gold) != ROWS[cell]:
        raise ValueError(f"{cell}: {len(gold)} questions, expected {ROWS[cell]}")
    refuse_mismatch(predictions, gold)
    hits = {id: hit(clean(reply(id, predictions[id])), g) for id, g in gold.items()}
    if cell != "mlvu":
        return sum(hits.values()) / len(hits)
    per_task: dict[str, list[float]] = {}
    for id, g in gold.items():
        per_task.setdefault(g["task"], []).append(hits[id])
    return sum(sum(v) / len(v) for v in per_task.values()) / len(per_task)
