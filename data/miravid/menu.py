"""What the user can do in a window.

In each window the user model is shown a short menu of behaviours (ask about the present, ask
about the past, give or change a standing instruction, ...) and either picks one, writing the turn
in its own voice, or stays silent. The menu is drawn here, by weight, from the behaviours whose
conditions hold: this is where the mix of the user turns of the dataset is decided.
"""

import random
from dataclasses import dataclass

from .config import DialogueConfig
from .pools import BEHAVIOURS, MODULATIONS, Behaviour
from .schemas import MENU_FOOTER

MAX_ACTIVE_INSTRUCTIONS = 3
RECENT_PICKS = 3
REPEAT_PENALTY = 0.3
STOP_CYCLE = "future.cancellation"
OVERRIDE_LOCKED = "future.attempt_override_locked"


@dataclass(frozen=True)
class MenuEntry:
    """An offered behaviour, with the dimension of the assistant's style it would change if it is
    a modulation. ``stop_cycle`` and ``stop_alert`` mark the cancellations forced on the user when
    a cycle is running or a recurring proactive request has ended."""

    behaviour: Behaviour
    dimension: str = ""
    stop_cycle: bool = False
    stop_alert: bool = False


@dataclass(frozen=True)
class State:
    """What the menu of a window depends on."""

    window_index: int
    active_instructions: int
    has_assistant_turn: bool
    n_picked: int
    n_distractors: int
    windows_since_issue: int
    recent_picks: tuple[str, ...]
    cycling_dimensions: tuple[str, ...]
    bound_dimensions: tuple[str, ...]
    locked: bool
    scene_change: bool
    video_start: bool
    long_assistant_silence: bool
    alert_active: bool
    count_active: bool


def is_eligible(b: Behaviour, state: State, config: DialogueConfig) -> bool:
    """Whether the conditions of a behaviour hold."""
    met = {
        "requires_active_instruction": state.active_instructions > 0,
        "requires_assistant_history": state.has_assistant_turn,
        "requires_active_count_instruction": state.count_active,
        "requires_no_active_count_instruction": not state.count_active,
        "requires_locked_setting_active": state.locked,
        "requires_scene_change": state.scene_change,
        "requires_video_start": state.video_start,
        "requires_long_assistant_silence": state.long_assistant_silence,
        "requires_active_alert": state.alert_active,
    }
    if not all(met[flag] for flag in b.requires):
        return False
    if b.issues_new_instruction and state.active_instructions >= MAX_ACTIVE_INSTRUCTIONS:
        return False
    in_cooldown = state.windows_since_issue < config.instruction_cooldown_windows
    if b.mutates_instruction and in_cooldown:
        return False
    return not (b.temporal_frame == "past" and state.window_index < config.past_warmup_windows)


def weighted_pick(pool: list[Behaviour], weights: dict[str, float]) -> Behaviour | None:
    """A behaviour of the pool, with probability proportional to its weight."""
    total = sum(weights[b.key] for b in pool)
    if total <= 0:
        return None
    r, acc = random.random() * total, 0.0
    for b in pool:
        acc += weights[b.key]
        if r <= acc:
            return b
    return pool[-1]


def sample_menu(state: State, config: DialogueConfig) -> list[MenuEntry]:
    """The behaviours offered to the user in a window.

    Behaviours changing a dimension that already cycles or is fixed by an instruction are left
    out. When many instructions are active, changing them is more likely. Behaviours picked
    recently are less likely. A distractor takes at most one slot, and only some of the time.
    """
    cycling = bool(state.cycling_dimensions)
    governed = set(state.cycling_dimensions) | set(state.bound_dimensions)
    eligible = [b for b in BEHAVIOURS.values() if is_eligible(b, state, config)]
    eligible = [
        b
        for b in eligible
        if b.key not in MODULATIONS or any(d not in governed for d in MODULATIONS[b.key])
    ]
    weights = {b.key: b.weight for b in BEHAVIOURS.values()}
    if state.active_instructions >= MAX_ACTIVE_INSTRUCTIONS:
        for b in BEHAVIOURS.values():
            if b.mutates_instruction:
                weights[b.key] *= 2.0
    for key in state.recent_picks[:RECENT_PICKS]:
        weights[key] *= REPEAT_PENALTY

    menu: list[MenuEntry] = []
    if cycling:
        menu.append(MenuEntry(BEHAVIOURS[STOP_CYCLE], stop_cycle=True))
    distractors = [b for b in eligible if b.is_distractor]
    share_ok = (
        state.n_picked == 0 or state.n_distractors / state.n_picked < config.max_distractor_ratio
    )
    if distractors and share_ok and random.random() < config.distractor_offer_rate:
        picked = weighted_pick(distractors, weights)
        if picked is not None:
            menu.append(MenuEntry(picked))
    pool = [b for b in eligible if not b.is_distractor and not (cycling and b.key == STOP_CYCLE)]
    while pool and len(menu) < config.menu_size:
        picked = weighted_pick(pool, weights)
        if picked is None:
            break
        pool.remove(picked)
        dimensions = [d for d in MODULATIONS.get(picked.key, ()) if d not in governed]
        if picked.key in MODULATIONS and not dimensions:
            continue
        dimension = random.choice(sorted(dimensions)) if dimensions else ""
        menu.append(MenuEntry(picked, dimension))
    return menu


def render_menu(
    menu: list[MenuEntry], picks: dict[str, int], locked_instruction: str | None
) -> str:
    """The menu as the user model reads it, with how often each behaviour was already picked.

    :param locked_instruction: Text of a locked instruction, which the behaviour attempting to
        override a lock is pointed at.
    """
    lines = []
    for i, entry in enumerate(menu):
        b = entry.behaviour
        tag = ""
        if entry.dimension:
            tag = f" [{entry.dimension}]"
        elif entry.stop_cycle:
            tag = " (stop the cycle)"
        elif entry.stop_alert:
            tag = " (stop the alert)"
        label = b.menu_label
        if b.key == OVERRIDE_LOCKED and locked_instruction:
            label += f' → push back specifically on this one: "{locked_instruction}"'
        lines.append(f"  {chr(ord('A') + i)}) {b.key}{tag} — {label} (used {picks.get(b.key, 0)}×)")
    lines.append(f"  S) {MENU_FOOTER}")
    return "\n".join(lines)
