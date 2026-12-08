"""ProactiveVideoQA: the model answers a question about a video as the answer unfolds.

Each question has several gold replies (turns), each to be given within its own time span. A reply
is judged against the gold turn it falls in. All the non-empty emissions of a question are read, in
time order (their number is not capped), and an emission belongs to every turn whose span
contains its time, bounds included. Inside a turn the k-th distinct sentence is judged together with
the distinct sentences before it, joined by spaces, so that the judge sees everything said so far.
The judge rates it from 1 (wrong) to 3 (right) and the score of the sentence is that rating minus 1.

The score of a turn is the area under the curve of the scores over the span, divided by the best
possible area. The curve starts at 0.5 when the span opens, since silence is better than a wrong
answer, and steps to the score of each sentence at its time. A sentence that comes after the part
of the video the turn is about, and scores lower than the last sentence inside it, answers the
next turn and is dropped. The weight ``OMEGA`` shrinks the times towards the start of the span:
at 0 an answer is worth less the later it comes, at 1 only the last score counts. A turn without
a sentence scores 0.25, the area of the starting 0.5. The cell score is the mean over the turns
of all questions.

The questions and gold replies are the benchmark's ``<SPLIT>/anno.json``, in
``<data_dir>/ProactiveVideoQA/``, one split per cell: ``web``, ``ego``, ``tv`` and ``vad``.
"""

import json
from pathlib import Path
from typing import Any

from eval.score.judge import Judge
from eval.score.predictions import Predictions, refuse_mismatch

OMEGA = 0.5
START_SCORE = 0.5
BEST_SCORE = 2

#: The judge's instructions, as in the benchmark's own scoring (including the missing line break
#: before the last sentence)
JUDGE_PROMPT = (
    "You are an evaluator for a video question answering system. Your task is to rate "
    "whether the predicted answer covers the key points of the ground truth answer. Use the "
    "following scale to assign a score:\n"
    "- 3: Mostly covered; the predicted answer covers all key information in the ground truth "
    "answer, though it may have minor inaccuracies or rephrases.\n"
    "- 2: Partially covered; the predicted answer has some correct information, but also "
    "contains significant inaccuracies or missing key points.\n"
    "- 1: Incorrect; the predicted answer may be related to the ground truth answer, but most "
    "of the information is missing, or the predicted answer is not relevant to the question or "
    "in very poor quality.Output the score only, do not add more explanations."
)


def area_under_curve(points: list[tuple[float, int]], length: float) -> float:
    """The area of the curve that starts at :data:`START_SCORE` and steps to each ``(time, score)``
    point, held until ``length``, shrunk in time by :data:`OMEGA`, over the best possible area.
    """
    points = sorted(points, key=lambda point: point[0])
    steps = [(time * (1 - OMEGA), score) for time, score in points] + [(length, points[-1][1])]
    area, time, score = 0.0, 0.0, START_SCORE
    for next_time, next_score in steps:
        area += (next_time - time) * score
        time, score = next_time, next_score
    return area / (length * BEST_SCORE)


def judge_sentence(judge: Judge, question: str, gold: str, said: str) -> int | None:
    """The judge's rating of what was said, from 1 to 3, or ``None`` if its reply does not start
    with a digit.
    """
    messages = [
        {"role": "system", "content": JUDGE_PROMPT},
        {
            "role": "user",
            "content": (
                f"Question: {question}\nGround Truth Answer: {gold}\nPredicted Answer: {said}"
            ),
        },
    ]
    reply = judge(messages).strip()
    return int(reply[0]) if reply and reply[0] in "012345" else None


def score_turn(
    judge: Judge, question: str, turn: dict[str, Any], emissions: list[dict[str, Any]]
) -> float:
    """The score of one gold turn, from the emissions of its question."""
    start, end = turn["reply_timespan"]
    related_end = turn.get("related_timespan", [start, end])[1]
    points: list[tuple[float, float, int]] = []
    sentences: list[str] = []
    for emission in emissions:
        sentence = emission["text"].strip()
        if not start <= emission["t"] <= end or not sentence or sentence in sentences:
            continue
        sentences.append(sentence)
        rating = judge_sentence(judge, question, turn["content"], " ".join(sentences))
        if rating is not None:
            points.append((emission["t"], emission["t"] - start, rating - 1))
    last_related = [score for time, _, score in points if time <= related_end][-1:]
    if last_related:
        points = [p for p in points if p[0] <= related_end or p[2] >= last_related[0]]
    if not points or end <= start:
        return START_SCORE / BEST_SCORE
    return area_under_curve([(since_start, score) for _, since_start, score in points], end - start)


def score_pvqa(split: str, predictions: Predictions, data_dir: Path, judge: Judge) -> float:
    """The mean turn score of the questions of a split, judged by ``judge``."""
    annotations = json.loads(
        (data_dir / "ProactiveVideoQA" / split.upper() / "anno.json").read_text()
    )
    refuse_mismatch(predictions, {item["question_id"] for item in annotations})
    scores = []
    for item in annotations:
        emissions = sorted(
            (e for e in predictions[item["question_id"]] if e["text"].strip()),
            key=lambda e: e["t"],
        )
        question = item["conversation"][0]["content"]
        scores += [score_turn(judge, question, turn, emissions) for turn in item["answer"]]
    return sum(scores) / len(scores)
