"""Wordings of a MIRAPIX stream: look-back questions, standing instructions, replies and prompts.

Every phrasing is written once and expanded over interchangeable words, so the model learns the
task and not one sentence. The large pools (system prompts, codewords) live in ``pools/``.
"""

import random
import re
from itertools import product
from pathlib import Path

import yaml

from mirage.stream import format_timestamp

from .stream import Frame

_POOLS = Path(__file__).parent / "pools"
SYSTEM_PROMPTS: tuple[str, ...] = tuple(
    prompt.strip() for prompt in yaml.safe_load((_POOLS / "system_prompts.yaml").read_text())
)
CODEWORDS: tuple[str, ...] = tuple((_POOLS / "codewords.txt").read_text().split())

# What a question says about the moment it was written for. A look-back is asked later, when the
# look-back wording names the moment itself, so the clause is removed first.
FRAME_REFERENCE = "the current frame"


def expand_wordings(templates: tuple[str, ...], **pools: tuple[str, ...]) -> tuple[str, ...]:
    """Expand templates over interchangeable words, so one phrasing yields many.

    :param templates: templates containing placeholders named after the pools.
    :param pools: interchangeable words per placeholder, e.g. ``clip=("clip", "snippet")``.
    """
    names = sorted(pools)
    expanded = []
    for template in templates:
        used = [name for name in names if "{" + name + "}" in template]
        for choice in product(*(pools[name] for name in used)):
            filled = template
            for name, word in zip(used, choice, strict=True):
                filled = filled.replace("{" + name + "}", word)
            expanded.append(filled)
    return tuple(dict.fromkeys(expanded))


def sample_template(rng: random.Random, templates: tuple[str, ...], **values: object) -> str:
    """Pick a template and fill its fields.

    :param rng: generator used for the pick.
    :param templates: templates to choose from.
    :param values: named values of the template's fields.
    """
    return rng.choice(templates).format(**values)


def normalize_condition_text(text: str) -> str:
    """Canonical form of a condition, to decide whether two frames state the same one."""
    return re.sub(r"[\W_]+$", "", " ".join(text.casefold().split()))


def caption_as_clause(text: str) -> str:
    """A caption reshaped to sit inside a sentence: no final full stop, first letter lowered."""
    clause = text.rstrip(".")
    return clause[:1].lower() + clause[1:]


def format_minutes(t: float) -> str:
    """Render a time as ``MM:SS``, or ``MM:SS.cc`` when it falls between seconds."""
    stamp = format_timestamp(max(0.0, t))
    return stamp[:-3] if stamp.endswith(".00") else stamp


def format_seconds(t: float) -> str:
    """Render a time as a compact seconds string, e.g. ``3s``."""
    return f"{t:g}s"


# Look-backs. One phrasing per reference would teach the phrasing, so each is written once and
# expanded over interchangeable words.
_LOOK_BACK = ("Looking back at", "Thinking back to", "Casting your mind back to")
_FRAME_WORD = ("image", "frame", "shot", "picture")
CLIP_WORD = ("clip", "snippet", "stretch", "segment", "passage")

# A look-back that names its subject by clock time, tag or position in the stream.
LOOK_BACK_BY_TIME = expand_wordings(
    (
        "About the {image_word} at the {seconds} mark — {question}",
        "Regarding the {image_word} shown at {timestamp} — {question}",
        "{look_back} {timestamp}, in {that_word} {image_word} — {question}",
        "In the {image_word} from {seconds} — {question}",
        "In the {image_word} tagged {tag} — {question}",
        "{look_back} the {image_word} at {tag} — {question}",
    ),
    look_back=_LOOK_BACK,
)

# A look-back that names its subject by what came right before it, which asks the model to have
# followed what it saw. Only usable when the preceding frame describes itself in a way no other
# frame of the stream does.
LOOK_BACK_BY_ANCHOR = expand_wordings(
    (
        'In the {image_word} after "{anchor}" — {question}',
        'The {image_word} that came after "{anchor}": {question}',
        '{look_back} what followed "{anchor}" — {question}',
        'Just after "{anchor}" appeared — {question}',
        'In the {image_word} straight after "{anchor}" — {question}',
        'Once "{anchor}" had been shown, the next {image_word} — {question}',
    ),
    look_back=_LOOK_BACK,
)


# A look-back over a stretch of frames names both ends, or the landmark it follows, and never a
# single frame of it.
LOOK_BACK_BY_LANDMARK = (
    "{reference} — {question}",
    "{reference}: {question}",
)

LOOK_BACK_OVER_STRETCH = expand_wordings(
    (
        "About the {clip} from {seconds} to {end_seconds} — {question}",
        "The {clip} from {seconds} to {end_seconds} — {question}",
        "The {clip} starting at {seconds} — {question}",
        "In the {clip} that begins at {timestamp} — {question}",
        "{look_back} the {clip} between {timestamp} and {end_timestamp} — {question}",
        "{look_back} the {clip} running from {timestamp} to {end_timestamp} — {question}",
        "{look_back} what happened between {timestamp} and {end_timestamp} — {question}",
        "Over the {clip} from {timestamp} through {end_timestamp} — {question}",
        "Considering everything from {seconds} to {end_seconds} — {question}",
        "{look_back} the {clip} from {tag} to {end_tag} — {question}",
        "Between {tag} and {end_tag} — {question}",
    ),
    look_back=_LOOK_BACK,
    clip=CLIP_WORD,
)


# A stretch named against the landmarks of the stream instead of the clock.
CLOSED_SPAN_TEMPLATES = expand_wordings(
    (
        "About the {clip} from {start} to {end}",
        "The {clip} from {start} to {end}",
        "{look_back} the {clip} between {start} and {end}",
        "{look_back} the {clip} running from {start} to {end}",
        "Over the {clip} from {start} through {end}",
        "Considering everything between {start} and {end}",
    ),
    look_back=_LOOK_BACK,
    clip=CLIP_WORD,
)
OPEN_SPAN_TEMPLATES = expand_wordings(
    (
        "The {clip} starting at {start}",
        "In the {clip} that begins at {start}",
        "{look_back} the {clip} from {start} on",
        "From {start} onwards",
    ),
    look_back=_LOOK_BACK,
    clip=CLIP_WORD,
)
AFTER_SPAN_TEMPLATES = expand_wordings(
    (
        "The {clip} just after {anchor}",
        "In the {clip} that follows {anchor}",
        "{look_back} the {clip} right after {anchor}",
        "Once {anchor} was over",
    ),
    look_back=_LOOK_BACK,
    clip=CLIP_WORD,
)
BEFORE_SPAN_TEMPLATES = expand_wordings(
    (
        "The {clip} that comes before {anchor}",
        "In the {clip} leading up to {anchor}",
        "{look_back} the {clip} just before {anchor}",
    ),
    look_back=_LOOK_BACK,
    clip=CLIP_WORD,
)
BETWEEN_TEMPLATES = expand_wordings(
    (
        "The {clip} between {anchor} and {other}",
        "{look_back} the {clip} between {anchor} and {other}",
    ),
    look_back=_LOOK_BACK,
    clip=CLIP_WORD,
)


def frame_word(rng: random.Random, count: int) -> str:
    """Name a group of ``count`` images, varying the noun rather than always saying "image"."""
    word = rng.choice(_FRAME_WORD)
    return word if count == 1 else word + "s"


_NUMBER_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
_ORDINAL_WORDS = (
    "zeroth first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
    "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth"
).split()


def cardinal_word(n: int) -> str:
    """A count in words below twenty, in digits above."""
    return _NUMBER_WORDS[n] if 0 <= n < len(_NUMBER_WORDS) else str(n)


def ordinal_word(n: int) -> str:
    """A position in words below twenty, as ``21st`` above."""
    if 0 <= n < len(_ORDINAL_WORDS):
        return _ORDINAL_WORDS[n]
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def strip_frame_reference(text: str) -> str:
    """Drop the leading "In the current frame" clause of a question asked as a look-back."""
    clause = f"In {FRAME_REFERENCE}: "
    return text[len(clause) :] if text.startswith(clause) else text


def look_back_turn(
    frame: Frame,
    pair_index: int,
    rng: random.Random,
    times: dict[Frame, float],
    anchor: str | None,
    span_end: Frame | None = None,
    self_naming: bool = False,
    span_reference: str | None = None,
) -> tuple[str, str]:
    """Word a look-back at ``frame`` so that it names what it asks about, with its answer.

    :param frame: the frame the question is about, or the first frame of the stretch it covers.
    :param pair_index: index in ``frame.pairs`` of the look-back's question and answer.
    :param rng: generator used to pick the wording.
    :param times: arrival time of every frame of the stream.
    :param anchor: description of the frame before, when it can be quoted unambiguously.
    :param span_end: last frame of the stretch the question covers, if it covers one.
    :param self_naming: whether the question already says what it is about.
    :param span_reference: the stretch named against a landmark of the stream instead of the clock.
    :return: the question put to the model and the answer owed.
    """
    text, answer = frame.pairs[pair_index]
    if self_naming:
        return text, answer
    # A run of pieces of one item shares a tick and is a moment, not a stretch.
    stretch = span_end if span_end is not None and times[span_end] > times[frame] else None
    if stretch is not None and span_reference is not None:
        templates = LOOK_BACK_BY_LANDMARK
    elif stretch is not None:
        templates = LOOK_BACK_OVER_STRETCH
    elif anchor is not None:
        templates = LOOK_BACK_BY_ANCHOR
    else:
        templates = LOOK_BACK_BY_TIME
    start = times[frame]
    end = times[stretch] if stretch is not None else start
    image_word = rng.choice(_FRAME_WORD)
    reference = rng.choice(templates).format(
        question=strip_frame_reference(text),
        anchor=anchor or "",
        reference=span_reference or "",
        seconds=format_seconds(start),
        timestamp=format_minutes(start),
        tag=format_timestamp(start),
        end_seconds=format_seconds(end),
        end_timestamp=format_minutes(end),
        end_tag=format_timestamp(end),
        image_word=image_word,
        that_word="that",
    )
    return reference, answer


# Standing instructions that state the event but never say what to emit, modelled on the
# proactive alerting requests of OmniMMI: Notify, Identify, Show, Alert and so on. Some quote the
# condition and some do not. The draw is uniform over the expanded wordings.
UNNAMED_CONDITION_TEMPLATES = expand_wordings(
    (
        '{tell} me when the {stream} shows "{event}".',
        '{tell} me when you see "{event}".',
        '{point} the moment the {stream} shows "{event}".',
        "{tell} me when the {stream} shows {event}.",
        "{point} the moment {event}.",
        "The moment in the {stream} where {event}.",
        "{watch} for {event}. Let me know the moment it happens.",
        '{tell} me as soon as you see "{event}".',
        'Let me know when the {stream} shows "{event}".',
        "{find} the {part} where {event}.",
        '{find} the part of the {stream} that shows "{event}".',
        'The part of the {stream} showing "{event}".',
        '{cond} you notice "{event}", {notify}.',
        'If "{event}" happens, {notify}.',
        'Please {notify} if you {see} "{event}".',
        'Please {notify} when the {stream} shows "{event}".',
    ),
    tell=(
        "Signal",
        "Notify",
        "Alert",
        "Ping",
        "Cue",
        "Tell",
        "Prompt",
        "Inform",
        "Update",
        "Message",
    ),
    point=("Identify", "Highlight", "Point out", "Spotlight", "Flag", "Indicate"),
    watch=("Watch", "Look out", "Keep an eye out"),
    stream=("stream", "video"),
    find=("Find", "Show", "Show me", "Locate"),
    part=("part", "scene", "segment"),
    cond=("If", "Whenever", "As soon as", "Should"),
    see=("see", "notice"),
    notify=("let me know", "notify me", "alert me"),
)

# Words that carry no scene content, or that name the medium rather than anything in it. An
# emission built from them would say nothing.
_EMPTY_WORDS = frozenset(
    """
    a an the this that these those there here
    is are was were be being been am
    of in on at to from by with without into onto over under near beside behind between
    and or but so as if then than
    it its his her their our your my mine
    some any each every both few many much more most other another
    while during after before around about
    one two three four five six seven eight nine ten
    image images picture pictures photo photos scene scenes
    """.split()
)
_PUNCTUATION = ".,;:!?\"'()"


def _is_content_word(word: str) -> bool:
    """Whether ``word`` says something about the scene. Four letters is the floor, which keeps
    out the function words of other languages ("que", "les")."""
    return word.isalpha() and len(word) >= 4 and word not in _EMPTY_WORDS


def sayable_words(description: str) -> list[str]:
    """The content words of a description, in order of appearance."""
    words = [word.strip(_PUNCTUATION).lower() for word in description.split()]
    return [word for word in words if _is_content_word(word)]


def sayable_pairs(description: str) -> list[str]:
    """Every two content words that are adjacent in the text, in order of appearance.

    Adjacent in the text and not in the content-word sequence, so the pair never reads through a
    full stop or a dropped word.
    """
    pairs = []
    previous = None
    for token in description.split():
        word = token.strip(_PUNCTUATION).lower()
        if not _is_content_word(word):
            previous = None
            continue
        if previous is not None and token.lstrip(_PUNCTUATION) == token:
            pairs.append(f"{previous} {word}")
        previous = word if token.rstrip(_PUNCTUATION) == token else None
    return pairs


def emission_phrase(rng: random.Random, description: str) -> str | None:
    """One content word of ``description``, or two of its neighbouring words, or None if it has
    none. This is what the model says instead of a codeword when the condition is met."""
    words = sayable_words(description)
    if not words:
        return None
    pairs = sayable_pairs(description)
    if not pairs or rng.random() < 0.5:
        return rng.choice(words)
    return rng.choice(pairs)


def echo_emission(description: str, max_words: int) -> str | None:
    """The condition stated back verbatim, or None if it has no content word or is longer than
    ``max_words``. Fully determined by the instruction, so the reply is learnable."""
    echoed = " ".join(description.split())
    if not sayable_words(echoed) or len(echoed.split()) > max_words:
        return None
    return echoed
