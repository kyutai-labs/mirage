"""Table 1 of the paper from the scores of the cells, and its appendix breakdowns.

Each cell is rounded half up to one decimal. The RIVER, PVQA and VMME columns are the means of
their rounded cells, and each Avg column is the mean of the rounded columns of its group, rounded
half up again, as in the paper. A column with a missing part is ``None``, never a partial mean.

    python -m eval.table --runs <dir> [--table table1|full_proactive|full_video|full_splits]
        [--paper]
"""

import csv
import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import fire

NAMES = {
    "moss_vl_rt": "MOSS-VL-RT 11B",
    "aura": "AURA 8B",
    "mmduet2": "MMDuet2 3B",
    "onestreamer": "OneStreamer 4B",
    "onestreamer_captions": "+ captions",
    "qwen3_5_0_8b": "Qwen3.5-0.8B",
    "lfm2_5_vl_1_6b": "LFM2.5-1.6B",
    "lfm3_vl_2b": "LFM3-2B",
    "qwen2_5_vl_3b": "Qwen2.5-VL-3B",
    "qwen2_5_vl_7b": "Qwen2.5-VL-7B",
    "qwen3_5_4b": "Qwen3.5-4B",
    "qwen3_5_9b": "Qwen3.5-9B",
}

#: Each column with the cells (or earlier columns) it is the mean of; a cell is its own column
COLUMNS = {
    "SB-PA": ["sb_proactive"],
    "RIVER": ["river_instant_short", "river_instant_medium"],
    "PA": ["omnimmi_pa"],
    "PVQA": ["pvqa_web", "pvqa_ego", "pvqa_tv", "pvqa_vad"],
    "Avg proactive": ["SB-PA", "RIVER", "PA", "PVQA"],
    "NQA": ["nextqa_mc"],
    "PT": ["perceptiontest"],
    "MVB": ["mvbench"],
    "VMME": ["videomme_short", "videomme_medium", "videomme_long"],
    "LVB": ["longvideobench"],
    "MLVU": ["mlvu"],
    "SB-RT": ["sb_real"],
    "SB-SQA": ["sb_sqa"],
    "Avg understanding": ["NQA", "PT", "MVB", "VMME", "LVB", "MLVU", "SB-RT", "SB-SQA"],
    "CSTA": ["charades"],
    "ANet": ["activitynet"],
    "QVH": ["qvhighlights"],
    "Avg grounding": ["CSTA", "ANet", "QVH"],
}

#: The columns of each table: a column of :data:`COLUMNS`, or a cell split out of its column
TABLES = {
    "table1": list(COLUMNS),
    "full_proactive": [
        "SB-PA",
        "river_instant_short",
        "river_instant_medium",
        "RIVER",
        "PA",
        "pvqa_web",
        "pvqa_ego",
        "pvqa_tv",
        "pvqa_vad",
        "PVQA",
        "Avg proactive",
    ],
    "full_video": [
        "NQA",
        "PT",
        "MVB",
        "videomme_short",
        "videomme_medium",
        "videomme_long",
        "VMME",
        "LVB",
        "MLVU",
        "SB-RT",
        "SB-SQA",
        "Avg understanding",
    ],
    "full_splits": ["CSTA", "ANet", "QVH", "Avg grounding"],
}

#: The header of each split cell in :data:`TABLES`
SPLIT_HEADS = {
    "river_instant_short": "RIVER S",
    "river_instant_medium": "RIVER M",
    "pvqa_web": "PVQA web",
    "pvqa_ego": "PVQA ego",
    "pvqa_tv": "PVQA TV",
    "pvqa_vad": "PVQA VAD",
    "videomme_short": "VMME S",
    "videomme_medium": "VMME M",
    "videomme_long": "VMME L",
}

RUN_DIR = re.compile(r"mirage_eval_cell=(.+?)_model=(.+)")


def round_half_up(value: float | Decimal) -> Decimal:
    """``value`` to one decimal, halves up. The value is first written with 9 decimals, which drops
    the float noise of ``100 * metric`` (``100 * 0.0045`` is ``0.44999999999999996``)."""
    return Decimal(f"{float(value):.9f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)


def columns(scores: dict[str, float]) -> dict[str, Decimal | None]:
    """The columns of Table 1 of one model.

    :param scores: Score of each cell in percent (unrounded); cells that were not run are absent.
    """
    values: dict[str, Decimal | None] = {}
    for column, parts in COLUMNS.items():
        parts_values = [
            values[part]
            if part in values
            else round_half_up(scores[part])
            if part in scores
            else None
            for part in parts
        ]
        if None in parts_values:
            values[column] = None
        else:
            values[column] = round_half_up(sum(parts_values) / len(parts_values))  # type: ignore
    return values


def markdown(rows: dict[str, dict[str, float]], paper: bool = False, table: str = "table1") -> str:
    """A table of the paper in its layout; ``-`` is a column with a missing cell.

    :param rows: Cell scores in percent, by model name.
    :param paper: Add the paper's row under each model that has one.
    :param table: The table to print, a key of :data:`TABLES`.
    """
    keys = TABLES[table]
    head = [SPLIT_HEADS.get(k, "Avg" if k.startswith("Avg") else k) for k in keys]
    lines = ["| Model | | " + " | ".join(head) + " |", "|" + "---|" * (len(head) + 2)]
    reference = paper_cells() if paper else {}
    for model, scores in rows.items():
        lines.append(f"| {NAMES.get(model, model)} | this code | " + _cells(keys, scores) + " |")
        if model in reference:
            lines.append("| | paper | " + _cells(keys, reference[model]) + " |")
    return "\n".join(lines)


def _cells(keys: list[str], scores: dict[str, float]) -> str:
    ours = columns(scores)
    values = [
        ours[key] if key in COLUMNS else None if key not in scores else round_half_up(scores[key])
        for key in keys
    ]
    return " | ".join("-" if v is None else f"{v:.1f}" for v in values)


def read_runs(runs: Path) -> dict[str, dict[str, float]]:
    """The score of each cell in percent, by model, from the ``*.metrics.json`` of a run dir.

    :param runs: A dir of runs laid out as ``mirage_eval_cell=<cell>_model=<model>/``.
    """
    from eval.score import METRICS  # eval.score imports the judge, which needs openai: --group eval

    scores: dict[str, dict[str, float]] = {}
    for path in sorted(runs.glob("mirage_eval_cell=*_model=*/*.metrics.json")):
        match = RUN_DIR.fullmatch(path.parent.name)
        if match is None:
            raise ValueError(f"not a run dir: {path.parent}")
        cell, model = match.groups()
        metrics = json.loads(path.read_text())
        scores.setdefault(model, {})[cell] = 100 * metrics[METRICS[cell]]
    return scores


def paper_cells() -> dict[str, dict[str, float]]:
    """The score of each cell in the paper, in percent, by model (``paper_cells.csv``)."""
    cells: dict[str, dict[str, float]] = {}
    for row in csv.DictReader((Path(__file__).parent / "paper_cells.csv").open()):
        cells.setdefault(row["model"], {})[row["cell"]] = float(row["value"])
    return cells


def paper_table1() -> dict[str, dict[str, float | None]]:
    """Table 1 of the paper, in percent, by model (``paper_table1.csv``)."""
    table = {}
    for row in csv.DictReader((Path(__file__).parent / "paper_table1.csv").open()):
        model = row.pop("model")
        table[model] = dict(zip(COLUMNS, (float(v) if v else None for v in row.values())))
    return table


def main(runs: str, table: str = "table1", paper: bool = False) -> None:
    """Print a table of the paper from the runs of a run dir.

    :param runs: A dir of runs laid out as ``mirage_eval_cell=<cell>_model=<model>/``.
    :param table: The table to print, one of ``table1``, ``full_proactive``, ``full_video``
        and ``full_splits``.
    :param paper: Add the paper's row under each model.
    """
    print(markdown(read_runs(Path(runs)), paper=paper, table=table))


if __name__ == "__main__":
    fire.Fire(main)
