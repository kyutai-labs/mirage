"""The pools the dialogue draws from: user voices, assistant personas, standing instructions, the
behaviours a user can show, and the dimensions the assistant's style can be bound to.

They are data files in ``pools/``; edit them to change what the dialogues contain.
"""

import json
from dataclasses import dataclass

import yaml

from .assets import POOLS


@dataclass(frozen=True)
class Voice:
    """How the user of a video writes."""

    label: str
    description: str
    weight: float


@dataclass(frozen=True)
class Starter:
    """A standing instruction a video may start with; ``cadence_seconds`` makes it recurring."""

    headline: str
    body: str
    cadence_seconds: float | None
    trigger_text: str
    cycle_phases: list[str]


@dataclass(frozen=True)
class Behaviour:
    """One thing a user can do in a window.

    :param weight: Relative probability of being offered.
    :param menu_label: What the user model reads about the behaviour.
    :param is_distractor: The user asks about something that is not in the video.
    :param answer_evolves: The answer to the question is still resolving on screen.
    :param issues_new_instruction: The user gives a new standing instruction.
    :param mutates_instruction: The user changes or cancels a standing instruction.
    :param requires: Conditions of the dialogue under which the behaviour is offered, named like
        the ``requires_*`` flags of ``pools/behaviours.yaml``.
    """

    key: str
    weight: float
    menu_label: str
    temporal_frame: str
    is_distractor: bool
    answer_evolves: bool
    issues_new_instruction: bool
    mutates_instruction: bool
    requires: frozenset[str]


@dataclass(frozen=True)
class DimensionValue:
    key: str
    label: str
    instruction: str


@dataclass(frozen=True)
class Dimension:
    """An axis of the assistant's style; ``modulation_behaviours`` are the behaviours through which
    a user changes it, and ``cycle_instruction`` asks for its values to rotate in ``{phases}``."""

    key: str
    modulation_behaviours: tuple[str, ...]
    cycle_instruction: str
    values: tuple[DimensionValue, ...]


def load_personas() -> tuple[list[Voice], list[str], list[Starter]]:
    """User voices, static assistant personas, and starter instructions."""
    raw = json.loads((POOLS / "personas.json").read_text())
    voices = [Voice(v["label"], v["description"], v.get("weight", 1.0)) for v in raw["voices"]]
    starters = [
        Starter(
            s["headline"],
            s["body"],
            s.get("cadence_seconds"),
            s.get("trigger_text", ""),
            s.get("cycle_phases", []),
        )
        for s in raw["starter_instructions"]
    ]
    return voices, raw["assistant_system_prompts_static"], starters


def load_behaviours() -> dict[str, Behaviour]:
    """The behaviours the user model can be offered, by key."""
    raw = yaml.safe_load((POOLS / "behaviours.yaml").read_text())["behaviours"]
    behaviours = {}
    for entry in raw:
        if entry.get("pass", "B_user") != "B_user":
            continue
        pre = entry["preconditions"]
        behaviours[entry["key"]] = Behaviour(
            key=entry["key"],
            weight=float(entry["default_weight"]),
            menu_label=entry["menu_label"],
            temporal_frame=entry["tags"]["temporal_frame"],
            is_distractor=pre["is_distractor"],
            answer_evolves=pre.get("answer_evolves", False),
            issues_new_instruction=pre["issues_new_instruction"],
            mutates_instruction=pre["mutates_instruction"],
            requires=frozenset(k for k, v in pre.items() if k.startswith("requires_") and v),
        )
    return behaviours


def load_dimensions() -> list[Dimension]:
    """The dimensions the assistant's style can be bound to."""
    raw = yaml.safe_load((POOLS / "dimensions.yaml").read_text())["dimensions"]
    return [
        Dimension(
            key=d["key"],
            modulation_behaviours=tuple(d["modulation_behaviours"]),
            cycle_instruction=d["cycle_instruction"],
            values=tuple(
                DimensionValue(v["key"], v["label"], v["instruction"]) for v in d["values"]
            ),
        )
        for d in raw
    ]


VOICES, ASSISTANT_PERSONAS, STARTERS = load_personas()
BEHAVIOURS = load_behaviours()
DIMENSIONS = load_dimensions()
# For each behaviour through which a user changes a dimension, the dimensions it can change
MODULATIONS: dict[str, tuple[str, ...]] = {
    key: tuple(d.key for d in DIMENSIONS if key in d.modulation_behaviours)
    for key in {b for d in DIMENSIONS for b in d.modulation_behaviours}
}
