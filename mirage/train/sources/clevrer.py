"""CLEVRER training questions as streams: the clip is watched, then one question is asked about it.

Only the train scenes are used (MVBench evaluates on the validation ones). The answers follow the
clip and the timing is not the task, so the decisions are not supervised.
"""

import json
import random
import re
from pathlib import Path
from typing import Any

from mirage.train.render import Stream
from mirage.train.sources.prompts import dialogue_prompt
from mirage.train.sources.video import Retrying, decode_at, frame_stream, last_window_qa, open_video

FAMILY_WEIGHTS = {
    "count": 0.25,
    "exist": 0.15,
    "attribute": 0.25,
    "counterfactual": 0.25,
    "explanatory": 0.05,
    "predictive": 0.05,
}
INSTRUCTIONS = (
    "Reply with the letter and the option text.",
    "Give the letter of the right option and its text.",
    "Choose one option and answer with its letter and wording.",
    "Pick the correct option; state its letter and text.",
)
VOCABULARIES = {
    "query_color": ("gray", "red", "blue", "green", "brown", "cyan", "purple", "yellow"),
    "query_shape": ("cube", "sphere", "cylinder"),
    "query_material": ("metal", "rubber"),
}

_REWRITES = (
    (
        r"^Which of the following is not responsible for (.+)\?$",
        (r"Which of these is not a cause of \1?", r"Which option did not contribute to \1?"),
    ),
    (
        r"^Which of the following is responsible for (.+)\?$",
        (r"Which of these is a cause of \1?", r"Which option contributed to \1?"),
    ),
    (
        r"^What will happen next\?$",
        ("What happens after the clip ends?", "What is going to happen next?"),
    ),
    (
        r"^Which event will happen next\?$",
        (
            "Which event comes next, after the end of the clip?",
            "Which event is going to happen next?",
        ),
    ),
    (r"^Without (.+),", (r"With \1 absent,", r"Imagine the scene without \1;")),
    (r"^If (.+) is removed,", (r"Suppose \1 were removed;", r"With \1 taken out of the scene,")),
    (
        r"^(Which|What)(.+) without (.+)\?$",
        (r"\1\2 if \3 were absent?", r"\1\2 with \3 taken out?"),
    ),
    (
        r"^(Which|What)(.+) if (.+) is removed\?$",
        (r"\1\2 if \3 were absent?", r"\1\2 with \3 taken out?"),
    ),
    (r"\bwill not happen\b", ("would not happen", "would not occur")),
    (r"\bwill happen\b", ("would happen", "would occur")),
    (r"^What is the color of (.+)\?$", (r"Name the colour of \1.", r"Which colour does \1 have?")),
    (r"^What color is (.+)\?$", (r"Which colour is \1?", r"What colour does \1 have?")),
    (r"^What is the shape of (.+)\?$", (r"Name the shape of \1.", r"Which shape does \1 have?")),
    (r"^What shape is (.+)\?$", (r"Which shape does \1 have?", r"Name the shape of \1.")),
    (r"^What is the material of (.+)\?$", (r"Name the material of \1.", r"What is \1 made of?")),
    (r"^What material is (.+)\?$", (r"What is \1 made of?", r"Name the material of \1.")),
    (r"^How many ", ("Can you count how many ", "Could you tell me how many ")),
    (r"how many (.+) are there\b", (r"how many \1 there are",)),
    (r"^Are there any ", ("Do you see any ", "Can you spot any ")),
    (r"^Are there collisions", ("Do any collisions occur", "Can any collisions be seen")),
    (r"collisions happen", ("collisions occur", "collisions take place")),
    (r"to collide with", ("that collides with", "to come into contact with")),
    (r"enters the scene", ("comes into view", "appears")),
    (r"enter the scene", ("come into view", "appear")),
    (r"entering the scene", ("coming into view", "appearing")),
    (r"exits the scene", ("leaves the scene", "goes out of view")),
    (r"exit the scene", ("leave the scene", "go out of view")),
    (r"exiting the scene", ("leaving the scene", "going out of view")),
    (r"when the video begins", ("at the start of the video", "at the very beginning")),
    (r"when the video ends", ("at the end of the video", "in the last frames")),
)
_ATTRIBUTE_PATTERNS = {
    pattern
    for pattern, _ in _REWRITES
    if pattern.startswith(("^What is the color", "^What is the shape", "^What is the material"))
    or pattern.startswith(("^What color is", "^What shape is", "^What material is"))
}


def paraphrase(question: str, rng: random.Random) -> str | None:
    """The question reworded, or ``None`` if no rule applies to it."""
    result = question
    for pattern, variants in _REWRITES:
        match = re.search(pattern, result)
        if match:
            if " when " in question and pattern in _ATTRIBUTE_PATTERNS:
                variants = tuple(
                    variant
                    for variant in variants
                    if " does " not in variant and " made of" not in variant
                )
            result = (
                result[: match.start()] + match.expand(rng.choice(variants)) + result[match.end() :]
            )
    return result if result != question else None


def _multiple_choice(
    question: str, correct: str, distractors: list[str], rng: random.Random
) -> tuple[str, str]:
    options = [correct, *distractors]
    rng.shuffle(options)
    lines = [f"{chr(65 + i)}. {option}" for i, option in enumerate(options)]
    prompt = f"{question}\n" + "\n".join(lines) + f"\n{rng.choice(INSTRUCTIONS)}"
    return prompt, lines[options.index(correct)]


def _family(question: dict[str, Any]) -> str:
    if question["question_type"] == "descriptive":
        subtype = question["question_subtype"]
        return subtype if subtype in {"count", "exist"} else "attribute"
    return question["question_type"]


_Question = tuple[int, str, str, str, str | None, tuple[tuple[str, bool], ...]]


class Clevrer(Retrying):
    """One video per index, with a question drawn at random from those of its scene.

    :param annotations: ``train.json`` of the questions.
    :param videos: The ``videos_train`` folder.
    :param fps: Frame rates to draw from, per stream.
    :param seed: Seed of the random choices.
    """

    def __init__(
        self,
        annotations: str | Path,
        videos: str | Path,
        fps: tuple[float, ...] = (1.0, 2.0),
        seed: int = 0,
    ) -> None:
        self.videos = Path(videos)
        self.fps = fps
        self.seed = seed
        self.entries: list[tuple[int, str, dict[str, list[_Question]]]] = []
        rng = random.Random(0)
        for row in json.loads(Path(annotations).read_text()):
            scene = row["scene_index"]
            assert scene < 10000, f"CLEVRER train scenes are below 10000: {scene}"
            grouped: dict[str, list[_Question]] = {}
            for source in row["questions"]:
                if paraphrase(source["question"], rng) is None:
                    continue
                family = _family(source)
                choices = tuple(
                    (choice["choice"], choice["answer"] == "correct")
                    for choice in source.get("choices", ())
                )
                if source["question_type"] != "descriptive" and (
                    not any(correct for _, correct in choices)
                    or all(correct for _, correct in choices)
                ):
                    continue
                kind = source.get("question_subtype", source["question_type"])
                question = (
                    source["question_id"],
                    source["question"],
                    family,
                    kind,
                    source.get("answer"),
                    choices,
                )
                grouped.setdefault(family, []).append(question)
            if grouped:
                self.entries.append((scene, row["video_filename"], grouped))

    def __len__(self) -> int:
        return len(self.entries)

    def build(self, index: int, rng: random.Random) -> Stream:
        scene, filename, grouped = self.entries[index]
        families = list(grouped)
        family = rng.choices(families, [FAMILY_WEIGHTS[name] for name in families], k=1)[0]
        question = rng.choice(grouped[family])
        fps = rng.choice(self.fps)
        block = scene // 1000 * 1000
        video = open_video(self.videos / f"video_{block:05d}-{block + 1000:05d}" / filename)
        duration = video.metadata.end_stream_seconds
        assert duration is not None
        times = [i / fps for i in range(int((duration - 0.5) * fps) + 1)]
        prompt, answer = self._qa(question, family, rng)
        said = last_window_qa(prompt, answer, len(times), fps)
        frames = decode_at(video, times)
        return frame_stream(frames, fps, said, dialogue_prompt(), timing_loss=False)

    def _qa(self, question: _Question, family: str, rng: random.Random) -> tuple[str, str]:
        _, text, _, kind, answer, choices = question
        text = paraphrase(text, rng)
        assert text is not None
        descriptive = family in {"count", "exist", "attribute"}
        if descriptive and rng.random() < 0.5:
            assert answer is not None
            return text, answer[:1].upper() + answer[1:]
        if descriptive:
            assert answer is not None
            correct = answer.lower()
            if family == "attribute":
                distractors = rng.sample(
                    [value for value in VOCABULARIES[kind] if value != correct],
                    min(3, len(VOCABULARIES[kind]) - 1),
                )
            elif family == "count":
                value = int(correct)
                candidates = [i for i in range(7) if i != value and abs(i - value) <= 3]
                distractors = [str(i) for i in rng.sample(candidates, min(3, len(candidates)))]
            else:
                distractors = ["no" if correct == "yes" else "yes"]
        else:
            correct_choices = [choice for choice, is_correct in choices if is_correct]
            wrong = [choice for choice, is_correct in choices if not is_correct]
            correct = rng.choice(correct_choices)
            distractors = wrong if family == "predictive" else rng.sample(wrong, min(3, len(wrong)))
        return _multiple_choice(text, correct, distractors, rng)
