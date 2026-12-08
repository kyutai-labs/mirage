"""StreamingBench: proactive output, real-time visual understanding and sequential questions.

The annotations are the ``questions_*.json`` files of the StreamingBench repository, in
``<data_dir>/streaming_bench/StreamingBench/src/data/``.

* **Proactive output**: the model is asked to output a given string when an event happens. The
  reply is the first emission that is that string, ignoring case, quotes and punctuation around it
  (a sentence that contains it does not count). It scores when it comes 0 to 2 seconds after the
  event: an earlier reply is a timer, not a detection (late@2). A question without such a reply is
  a miss.
* **Real-time**: a multiple-choice question asked at a time of the video, answered with the first
  letter A to D of the reply.
* **Sequential**: five questions in a row on one video. Each of them is asked in its own query,
  with the earlier ones answered with their gold answers, so that the replies are independent. The
  query of a question is named ``<session>_t<question>``. The score is the share of the questions
  answered correctly.
"""

import json
import re
from pathlib import Path

from eval.score.predictions import Predictions, refuse_mismatch

ANNOTATIONS = "streaming_bench/StreamingBench/src/data"
LATE_WINDOW = 2.0
EDGE_MARKS = " \t\n\"“”'‘’.,!?;:"
CORRUPTED_VIDEO = "sample_332_real.mp4"
LETTER = re.compile(r"\b([A-D])\b")


def annotations(data_dir: Path, name: str) -> list[dict]:
    return json.loads((data_dir / ANNOTATIONS / f"questions_{name}.json").read_text())


def seconds(timestamp: str) -> int:
    """``H:MM:SS`` in seconds."""
    return sum(int(x) * 60**i for i, x in enumerate(reversed(timestamp.split(":"))))


def trim(text: str) -> str:
    """Lower case, without the whitespace, quotes and punctuation around the text (unless there
    is nothing else)."""
    text = text.strip().lower()
    return text.strip(EDGE_MARKS) or text


def first_match(emissions: list[dict], output: str) -> dict | None:
    """The first emission that is ``output``. An exact match is preferred to one that needs the
    marks around it removed, so that a quoted early reply never displaces an exact later one."""
    # An exact match ignores every period of the reply (but not of the output)
    exact = next(
        (
            e
            for e in emissions
            if output.strip().lower() == e["text"].strip().lower().replace(".", "")
        ),
        None,
    )
    if exact is not None:
        return exact
    return next((e for e in emissions if trim(e["text"]) == trim(output)), None)


def proactive_deltas(predictions: Predictions, data_dir: Path) -> list[float | None]:
    """Seconds from the event to the reply that is the output, one per query, ``None`` for a miss.
    A query is named ``<video>/<time of the instruction>/<time of the event>``; its emissions are
    timed in seconds of the video."""
    gold = {}
    for item in annotations(data_dir, "proactive"):
        for q in item["questions"]:
            sample_id = (
                f"{Path(item['video_path']).stem}/{q['time_stamp']}/{q['ground_truth_time_stamp']}"
            )
            gold[sample_id] = (q["ground_truth_output"], seconds(q["ground_truth_time_stamp"]))
    refuse_mismatch(predictions, gold)
    deltas = []
    for sample_id, (output, event) in gold.items():
        match = first_match(predictions[sample_id], output)
        deltas.append(None if match is None else match["t"] - event)
    return deltas


def centered_at(deltas: list[float | None], k: float) -> float:
    """Share of the queries whose reply comes within ``k`` seconds of the event, before or after.

    :param deltas: seconds from the event to the reply of each query, ``None`` for a miss
    :param k: half-width of the window, in seconds
    """
    return sum(d is not None and abs(d) <= k for d in deltas) / len(deltas)


def late_at(deltas: list[float | None], k: float) -> float:
    """Share of the queries whose reply comes 0 to ``k`` seconds after the event.

    :param deltas: seconds from the event to the reply of each query, ``None`` for a miss
    :param k: width of the window after the event, in seconds
    """
    return sum(d is not None and 0 <= d <= k for d in deltas) / len(deltas)


def score_windows(
    predictions: Predictions, data_dir: Path, ks: list[float]
) -> dict[str, list[float]]:
    """centered@k and late@k of the proactive queries, for each ``k`` of ``ks``.

    :param predictions: emissions of the proactive queries, keyed by sample id
    :param data_dir: root of the benchmark annotations
    :param ks: window sizes, in seconds
    :returns: ``{"centered": [...], "late": [...]}``, each list in the order of ``ks``
    """
    deltas = proactive_deltas(predictions, data_dir)
    return {
        "centered": [centered_at(deltas, k) for k in ks],
        "late": [late_at(deltas, k) for k in ks],
    }


def score_proactive(predictions: Predictions, data_dir: Path) -> float:
    """late@2."""
    return late_at(proactive_deltas(predictions, data_dir), LATE_WINDOW)


def answers(times: list[float], emissions: list[dict]) -> list[str]:
    """The earliest emission from the time of each question to the time of the next,
    ``""`` if none."""
    bounds = times[1:] + [float("inf")]
    texts = []
    for start, end in zip(times, bounds):
        window = [e for e in emissions if start <= e["t"] < end]
        texts.append(min(window, key=lambda e: e["t"])["text"] if window else "")
    return texts


def first_letter(text: str) -> str:
    match = LETTER.search(text.strip())
    return match.group(1) if match else ""


def score_real(predictions: Predictions, data_dir: Path) -> float:
    """Accuracy over the 2495 questions of the real-time subset. A query is named
    ``<video>_q<question>``."""
    gold = {}
    counts: dict[str, int] = {}
    for item in annotations(data_dir, "real"):
        if Path(item["video_path"]).name == CORRUPTED_VIDEO:
            continue
        stem = Path(item["video_path"]).stem
        for q in item["questions"]:
            counts[stem] = counts.get(stem, 0) + 1
            gold[f"{stem}_q{counts[stem] - 1}"] = (seconds(q["time_stamp"]), q["answer"])
    refuse_mismatch(predictions, gold)
    hits = 0
    for sample_id, (asked, letter) in gold.items():
        (text,) = answers([asked], predictions[sample_id])
        hits += first_letter(text) == letter
    return hits / len(gold)


def score_sequential(predictions: Predictions, data_dir: Path) -> float:
    """Accuracy over the 250 questions of the 50 sequential sessions."""
    sessions = {}
    for s, item in enumerate(annotations(data_dir, "sqa_stream")):
        questions = sorted(item["questions"], key=lambda q: seconds(q["time_stamp"]))
        sessions[f"{Path(item['video_path']).stem}_s{s}"] = (
            [seconds(q["time_stamp"]) for q in questions],
            [q["answer"] for q in questions],
        )
    refuse_mismatch(
        predictions, [f"{s}_t{j}" for s, (_, a) in sessions.items() for j in range(len(a))]
    )
    hits = total = 0
    for session, (times, letters) in sessions.items():
        emissions = [e for j in range(len(letters)) for e in predictions[f"{session}_t{j}"]]
        for text, letter in zip(answers([float(t) for t in times], emissions), letters):
            hits += first_letter(text) == letter
            total += 1
    return hits / total
