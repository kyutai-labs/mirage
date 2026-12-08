"""The history shown to the model: the narration and the turns of the previous windows.

It is trimmed, oldest first, so that every call fits the context of the served model.
"""

from dataclasses import dataclass

from .clock import format_time
from .narrate import Frame


@dataclass
class Turn:
    """A turn: ``frame`` is the index in its window of the frame it is spoken at, and ``no_loss``
    marks a turn that is kept as context but not to be trained on."""

    role: str
    frame: int
    t_offset: float
    text: str
    no_loss: bool = False


@dataclass
class Window:
    """What was said in the window starting at ``t_start``, and the behaviour that the user picked."""

    index: int
    t_start: float
    t_end: float
    behaviour: str
    turns: list[Turn]


def estimate_tokens(text: str) -> int:
    """Upper estimate of the number of tokens of a text: 1 per CJK character, 1 per 4 others."""
    cjk = sum(1 for ch in text if "　" <= ch <= "鿿" or "가" <= ch <= "힣")
    return cjk + (len(text) - cjk + 3) // 4


def format_entry(entry: Frame) -> str:
    return f"[{format_time(entry.t)}][{entry.change}] {entry.description}"


def format_log(entries: list[Frame]) -> str:
    """The narration entries, one per line."""
    return "\n".join(format_entry(e) for e in entries) if entries else "(none yet)"


def fit_history(
    log: list[list[Frame]], windows: list[Window], budget: int, turn_weight: int
) -> tuple[str, str]:
    """The most recent narration and turns of previous windows that fit in ``budget`` tokens.

    :param log: The narration entries of each window of ``windows``.
    :param turn_weight: How many times a turn is counted; the assistant sees them twice.
    :return: The narration and the turns, as text.
    """
    # (time, line, the entry if the line is narration, None if it is a turn)
    items: list[tuple[float, str, Frame | None]] = [
        (e.t, format_entry(e), e) for entries in log for e in entries
    ]
    for w in windows:
        for turn in w.turns:
            t = w.t_start + turn.t_offset
            items.append((t, f"{format_time(t)}  {turn.role}: {turn.text}", None))
    items.sort(key=lambda item: item[0])
    kept, used = [], 0
    for item in reversed(items):
        cost = estimate_tokens(item[1] + "\n") * (1 if item[2] else turn_weight)
        if used + cost > budget:
            break
        used += cost
        kept.append(item)
    kept.reverse()
    entries = [entry for _, _, entry in kept if entry is not None]
    turns = [line for _, line, entry in kept if entry is None]
    return format_log(entries), "\n".join(turns) or "(none)"
