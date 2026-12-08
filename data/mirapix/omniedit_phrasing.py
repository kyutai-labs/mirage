"""Turning an OmniEdit editing command into a claim about a change in a stream.

The prompt of a row is addressed to an image editor ("Add red jacket"), and the image difference
family needs the same fact as an event a viewer can wait for and then report: "a red jacket
appears" before, "a red jacket appeared" after. The source and the family both use it.
"""

import random
import re
from dataclasses import dataclass

from .noun_phrases import is_plural, with_article


@dataclass(frozen=True)
class ChangePhrases:
    """A change as a clause for the instruction and as a clause for the answer.

    :param condition: the change as it is about to happen, "a red jacket appears".
    :param outcome: the change as it has happened, "a red jacket appeared".
    """

    condition: str
    outcome: str


_APPEAR = (
    ("appears", "appear", "appeared", "appeared"),
    ("comes into view", "come into view", "came into view", "came into view"),
    ("shows up", "show up", "showed up", "showed up"),
)
_DISAPPEAR = (
    ("disappears", "disappear", "disappeared", "disappeared"),
    ("is gone", "are gone", "was gone", "were gone"),
    ("vanishes", "vanish", "vanished", "vanished"),
)


def _bare(noun: str) -> str:
    return re.sub(r"^(?:the|a|an)\s+", "", noun.strip(), count=1, flags=re.IGNORECASE)


def _event(noun: str, appears: bool, rng: random.Random) -> ChangePhrases:
    noun = _bare(noun)
    subject = with_article(noun) if appears else (noun if is_plural(noun) else f"the {noun}")
    singular, plural, singular_past, plural_past = rng.choice(_APPEAR if appears else _DISAPPEAR)
    plural_noun = is_plural(noun)
    return ChangePhrases(
        f"{subject} {plural if plural_noun else singular}",
        f"{subject} {plural_past if plural_noun else singular_past}",
    )


def change_phrases(
    prompt: str, reversed_direction: bool, rng: random.Random
) -> ChangePhrases | None:
    """Turn an OmniEdit editor command into present- and past-tense change clauses.

    :param prompt: the editing command of the row.
    :param reversed_direction: whether the pair is shown edited first, so the change is undone.
    :param rng: generator choosing the wording.
    :return: the clauses, or None when the command is not one the phrasing handles.
    """
    if prompt.startswith("Add "):
        return _event(prompt[4:], not reversed_direction, rng)
    if prompt.startswith("Remove "):
        return _event(prompt[7:], reversed_direction, rng)
    if prompt.startswith("Replace "):
        remainder = prompt[8:]
        if remainder.count(" with ") != 1:
            return None
        before, after = (_bare(part) for part in remainder.split(" with ", 1))
        if reversed_direction:
            before, after = after, before
        subject = before if is_plural(before) else f"the {before}"
        target = with_article(after)
        verb = "turn" if is_plural(before) else "turns"
        return ChangePhrases(f"{subject} {verb} into {target}", f"{subject} turned into {target}")
    colour = re.fullmatch(r"turn the color of (.+?) to (?:be )?(.+)", prompt)
    if colour is None:
        colour = re.fullmatch(r"make (.+?) to be (.+)", prompt)
    if colour is None:
        return None
    noun, value = (_bare(part) for part in colour.groups())
    subject = noun if is_plural(noun) else f"the {noun}"
    if reversed_direction:
        present = "are" if is_plural(noun) else "is"
        past = "were" if is_plural(noun) else "was"
        return ChangePhrases(
            f"{subject} {present} no longer {value}", f"{subject} {past} no longer {value}"
        )
    verb = "turn" if is_plural(noun) else "turns"
    return ChangePhrases(f"{subject} {verb} {value}", f"{subject} turned {value}")
