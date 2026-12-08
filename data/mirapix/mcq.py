"""Multiple choice questions, rewritten in the layouts of the evaluation benchmarks.

FineVision phrases its multiple choice questions in many ways. A share of the ones that parse are
re-laid out in the format of OVO-Bench, StreamingBench, RIVER or the MIRAGE look-backs, with the
answer turned into the option letter, so the model meets those formats in training.
"""

import random
import re
from dataclasses import dataclass

# One option per line, lettered or numbered, with or without brackets. `tqa` uses lowercase
# `a.`-`d.` and `arxivqa` puts its options inline, so this is a lower bound on the MCQ share by
# construction -- a row it does not recognise is treated as a direct-answer row, which is a form
# the family can also build. It is never treated as MCQ by mistake, which is the direction that
# would matter.
_OPTION_LINE = re.compile(r"^\s*[\(\[]?([A-Za-z])[\)\].:]\s+(\S.*)$")
# "A", "Answer: A", "(A)": answer forms that name a letter rather than state the option text.
_LETTER_ANSWER = re.compile(r"^\s*(?:answer\s*[:\-]?\s*)?[\(\[]?([A-Za-z])[\)\].]?\s*$", re.I)
# The line a row puts above its option list, which belongs to the list rather than to the stem.
_OPTION_HEADER = re.compile(r"^\s*(?:answer\s+)?(?:choices|options)\s*:?\s*$", re.I)
# The line a row puts *below* its option list, telling the model what form to answer in. Exact
# strings rather than a pattern: a pattern loose enough to cover these also covers lines that
# change what the row asks ("Let's think step by step."), so dropping those would be a silent
# rewrite.
_TRAILING_INSTRUCTIONS = frozenset(
    {
        "answer with the letter.",
        "answer the question by selecting only one option from the given options.",
        "answer with the option's letter from the given choices directly.",
    }
)

_STEM_INSTRUCTIONS = frozenset(
    {
        "according to the question shown in the image, please first perform reasoning, then finally "
        "select the right answer from the choices, e.g., answer: xxx.",
        "hint: please answer the question and provide the correct option letter, e.g., a, b, c, d, "
        "at the end.",
        *_TRAILING_INSTRUCTIONS,
    }
)
_UNRECOGNISED_ANSWER_INSTRUCTION = re.compile(
    r"(?i)^(?:hint:\s*)?(?:please\s+)?(?:first\s+)?(?:perform\s+)?reasoning\b|"
    r"^(?:hint:\s*)?(?:please\s+)?answer\b.*\b(?:letter|option)\b"
)

_LENIENT_OPTION = re.compile(r"(?:(?<=^)|(?<=\s))(?:\(([A-Za-z])\)|([A-Za-z])[.)])\s+")
_UNLETTERED_HEADER = re.compile(r"(?im)^\s*(?:choices|options(?:\s+are)?)\s*:\s*")
_COLON_OPTION = re.compile(r"^([A-Za-z]):\s*(.*)$")
_EXPLICIT_ANSWER = re.compile(
    r"(?i:(?:the\s+)?(?:correct\s+)?answer\s*(?:is\s*)?[:\-]?\s*)"
    r"(?:\(([A-Za-z])\)|\[([A-Za-z])\]|([A-Z])(?![A-Za-z])|([a-z])(?=[.)]))"
)
_LEADING_ANSWER = re.compile(r"^\s*(?:\(([A-Za-z])\)|([A-Za-z])(?![A-Za-z])[.)])(?:\s|$)")


@dataclass(frozen=True)
class MultipleChoice:
    """A multiple choice question split into the parts needed to rebuild it."""

    stem: str
    options: tuple[str, ...]
    gold: int


def _strict_parts(question: str, answer: str) -> tuple[str, tuple[str, ...]] | None:
    """Stem and options of a question with one lettered option per line, if the answer fits it."""
    lines = question.splitlines()
    options: list[str] = []
    letters: list[str] = []
    stem_lines: list[str] = []
    tail: list[str] = []
    for line in lines:
        match = _OPTION_LINE.match(line)
        if match is None:
            if options:
                if line.strip():
                    tail.append(line.strip())
                continue
            stem_lines.append(line)
            continue
        if tail:
            return None
        letters.append(match.group(1).upper())
        options.append(match.group(2).strip())
    if len(tail) > 1 or (tail and tail[0].lower() not in _TRAILING_INSTRUCTIONS):
        return None
    if len(options) < 2 or letters != [chr(ord("A") + index) for index in range(len(options))]:
        return None
    letter = _LETTER_ANSWER.match(answer)
    if letter is not None:
        gold = ord(letter.group(1).upper()) - ord("A")
        if not 0 <= gold < len(options):
            return None
        return "\n".join(stem_lines).strip(), tuple(options)
    matches = [
        index for index, option in enumerate(options) if option.lower() == answer.strip().lower()
    ]
    if len(matches) != 1:
        return None
    return "\n".join(stem_lines).strip(), tuple(options)


def _lenient_parts(question: str) -> tuple[str, tuple[str, ...]] | None:
    matches = list(_LENIENT_OPTION.finditer(question))
    if len(matches) >= 2:
        letters = [(match.group(1) or match.group(2)).upper() for match in matches]
        if letters != [chr(ord("A") + index) for index in range(len(matches))]:
            return None
        options = []
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(question)
            option = question[match.end() : end].strip().rstrip(";")
            options.append(option)
        if options[-1].lower() in _TRAILING_INSTRUCTIONS:
            return None
        stem = question[: matches[0].start()].strip()
        return stem, tuple(options)

    header = _UNLETTERED_HEADER.search(question)
    if header is None:
        return None
    option_text = question[header.end() :].strip()
    options = [part.strip() for part in option_text.splitlines() if part.strip()]
    if len(options) < 2:
        options = [part.strip() for part in option_text.split(",") if part.strip()]
    else:
        while options and (
            options[-1].lower() in _TRAILING_INSTRUCTIONS
            or options[-1].lower() == "please answer the question."
            or options[-1].endswith("?")
            or len(options[-1]) > 200
        ):
            options.pop()
        if any(option.endswith("?") for option in options):
            return None
    colon_options = [_COLON_OPTION.match(option) for option in options]
    if all(colon_options) and [
        match.group(1).upper() for match in colon_options if match is not None
    ] == [chr(ord("A") + index) for index in range(len(options))]:
        options = [match.group(2) for match in colon_options if match is not None]
    return question[: header.start()].strip(), tuple(options)


def _normalise_option(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.casefold())


def _clean_stem(stem: str) -> str | None:
    lines: list[str] = []
    for line in stem.splitlines():
        stripped = line.strip()
        if not stripped or stripped == "<image>" or _OPTION_HEADER.match(stripped):
            continue
        if stripped.lower() in _STEM_INSTRUCTIONS:
            continue
        if _UNRECOGNISED_ANSWER_INSTRUCTION.search(stripped):
            return None
        lines.append(re.sub(r"(?i)^question\s*:\s*", "", stripped))
    cleaned = "\n".join(lines).strip()
    return cleaned or None


def parse_multiple_choice(question: str, answer: str) -> MultipleChoice | None:
    """Split a multiple choice row into its stem, options and gold index.

    :param question: question text including its option list.
    :param answer: answer as a letter or as the option text.
    :return: the parsed question, or None when the row is not multiple choice.
    """
    parts = _strict_parts(question, answer) or _lenient_parts(question)
    if parts is None:
        return None
    stem, options = parts
    stem = _clean_stem(stem)
    if stem is None:
        return None
    if not 2 <= len(options) <= 26 or any(not option for option in options):
        return None

    explicit = list(_EXPLICIT_ANSWER.finditer(answer))
    leading = _LEADING_ANSWER.match(answer)
    bare = _LETTER_ANSWER.match(answer)
    letter = next((group for group in explicit[-1].groups() if group), None) if explicit else None
    if letter is None and leading is not None:
        letter = leading.group(1) or leading.group(2)
    if letter is None and bare is not None:
        letter = bare.group(1)
    if letter is not None:
        gold = ord(letter.upper()) - ord("A")
        return MultipleChoice(stem, options, gold) if 0 <= gold < len(options) else None

    normalised_answer = _normalise_option(answer)
    matches = [
        index
        for index, option in enumerate(options)
        if _normalise_option(option) == normalised_answer
    ]
    return MultipleChoice(stem, options, matches[0]) if len(matches) == 1 else None


OVO_ENDINGS = (
    "Respond only with the letter corresponding to your chosen option (e.g., A, B, C).\n"
    "Do not include any additional text or explanation in your response.",
    "Reply only with the letter for the best option (for example, A, B, or C).",
    "Give just the letter corresponding to your selected option.",
    "Return the chosen option's letter and no explanation.",
)
STREAMINGBENCH_ENDINGS = (
    "The best option is:",
    "The correct option is:",
    "The answer is:",
    "The best answer is:",
)
STREAMINGBENCH_PREAMBLE = (
    "You are an advanced video question-answering AI assistant. You have been provided with "
    "some frames from the video and a multiple-choice question related to the video. Your task "
    "is to carefully analyze the video and provide the best answer to question, choosing from "
    "the four options provided. Respond with only the letter (A, B, C, or D) of the correct "
    "option."
)
RIVER_ENDINGS = (
    "Only give the best option.",
    "Give only the best option.",
    "Respond with only the best option.",
    "Choose and give only the best option.",
)
RETROSPECTIVE_ENDINGS = (
    "Answer with the letter.",
    "Respond with the option letter.",
    "Give only the letter.",
    "Reply with the letter of the best choice.",
)


def render_ovo_layout(question: MultipleChoice, ending: str = OVO_ENDINGS[0]) -> str:
    options = (
        "; ".join(
            f"{chr(ord('A') + index)}. {option}" for index, option in enumerate(question.options)
        )
        + ";"
    )
    return f"\nQuestion: {question.stem}\nOptions:\n{options}\n\n{ending}\n"


def render_streamingbench_layout(
    question: MultipleChoice, ending: str = STREAMINGBENCH_ENDINGS[0]
) -> str:
    options = "\n".join(
        f"{chr(ord('A') + index)}. {option}" for index, option in enumerate(question.options)
    )
    prompt = f"Question: {question.stem}\n\nOptions:\n{options}\n\n{ending}"
    if len(question.options) != 4:
        return prompt
    return f"{STREAMINGBENCH_PREAMBLE}\n\n{prompt}"


def render_river_layout(question: MultipleChoice, ending: str = RIVER_ENDINGS[0]) -> str:
    options = "\n".join(
        f"({chr(ord('A') + index)}) {option}" for index, option in enumerate(question.options)
    )
    return f"Question: {question.stem}\nOptions:\n{options}\n{ending}"


def render_retrospective_layout(
    question: MultipleChoice, ending: str = RETROSPECTIVE_ENDINGS[0]
) -> str:
    options = "\n".join(
        f"{chr(ord('A') + index)}. {option}" for index, option in enumerate(question.options)
    )
    return f"Question: {question.stem}\nChoices:\n{options}\n{ending}"


MCQ_LAYOUTS = (
    (render_ovo_layout, OVO_ENDINGS),
    (render_streamingbench_layout, STREAMINGBENCH_ENDINGS),
    (render_river_layout, RIVER_ENDINGS),
    (render_retrospective_layout, RETROSPECTIVE_ENDINGS),
)


def render_mcq_layout(question: MultipleChoice, rng: random.Random) -> str:
    """Render the question in one uniformly drawn layout, with its exact ending half the time."""
    renderer, endings = rng.choice(MCQ_LAYOUTS)
    ending = endings[0] if rng.random() < 0.5 else rng.choice(endings[1:])
    return renderer(question, ending)
