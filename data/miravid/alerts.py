"""Proactive requests: the user asks the assistant to watch for something that is coming up.

This is the one place where the dialogue reads the future, and only to author the request. A
separate text-only call is given the narration of the next seconds to minutes and writes both the
request ("tell me when someone scores") and the events that will indeed happen, with their times. The
assistant never sees them; the events are only used to tell it, in the window they happen in, that
the moment has come. A request that repeats ("every time") is cancelled by the user when its
horizon ends.
"""

import random
from dataclasses import dataclass, field

from .assets import prompt
from .config import DialogueConfig
from .history import estimate_tokens
from .narrate import Frame, Narration
from .schemas import AlertAuthoring
from .vlm import VLM

SYSTEM = prompt("alert_system.md")
USER = prompt("alert_user.md")


@dataclass
class Event:
    """Something the assistant is to call out at time ``t``."""

    t: float
    description: str


@dataclass
class Alert:
    """A proactive request: its events lie in ``(request time, horizon_end_t]``. ``fired`` holds the
    indices of the events that were already announced to the assistant."""

    recurring: bool
    horizon_end_t: float
    events: list[Event]
    fired: set[int] = field(default_factory=set)


def format_relative(entries: list[Frame], now: float) -> str:
    """Narration entries with their time relative to ``now``, as ``[t=-12s]`` or ``[t=+45s]``."""
    if not entries:
        return "(no activity logged)"
    return "\n".join(f"[t={e.t - now:+.0f}s][{e.change}] {e.description}" for e in entries)


def fit_future(entries: list[Frame], now: float, budget: int) -> str:
    """The earliest entries that fit in ``budget`` tokens, relative to ``now``."""
    kept, used = [], 0
    for e in entries:
        used += estimate_tokens(format_relative([e], now) + "\n")
        if used > budget:
            break
        kept.append(e)
    return format_relative(kept, now)


def author_alert(
    vlm: VLM,
    config: DialogueConfig,
    narration: Narration,
    now: float,
    user_voice: str,
    last_t: float,
) -> tuple[str, Alert] | None:
    """Author a proactive request for a user at ``now``, the start of the window.

    The horizon is drawn from a pool and cut at ``last_t``, the end of the last window, so that the
    window in which the horizon ends exists.

    :return: The request and its alert; ``None`` if there is nothing to read, the model declines, or
        no event is left.
    """
    start = now + config.window_seconds
    horizon_end = min(start + random.choice(config.alert_horizon_pool_seconds), last_t)
    horizon_end = min(horizon_end, narration.duration)
    future = narration.log(start, horizon_end)
    if not future:
        return None
    past = narration.log(max(0.0, now - config.alert_past_context_seconds), now)
    user = USER.format(
        user_voice=user_voice,
        phrasing=random.choice(config.alert_phrasing_pool),
        horizon=horizon_end - now,
        recent_past=format_relative(past, now),
        future_log=fit_future(future, now, config.context_limit - config.context_headroom_tokens),
    )
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    authored = vlm.chat_json(
        messages, AlertAuthoring, config.alert_max_tokens, config.user_temperature
    )
    if authored is None or authored.decline:
        return None
    events = [
        Event(now + e.t, e.description.strip())
        for e in authored.events
        if start <= now + e.t <= horizon_end and e.description.strip()
    ]
    if not events:
        return None
    events.sort(key=lambda e: e.t)
    keep = config.alert_max_events if authored.recurring else 1
    return authored.user_request.strip(), Alert(authored.recurring, horizon_end, events[:keep])
