"""JSON schemas the VLM is asked to answer under.

The descriptions of the fields are kept as written for the annotator.
"""

from typing import Literal

from pydantic import BaseModel, Field, create_model, model_validator

from .assets import prompt

MENU_FOOTER = prompt("menu_footer.txt")


class TimeSpan(BaseModel):
    """A moment or a stretch of the video a question refers to."""

    start: str | float = Field(
        description=(
            "Start time of the referenced moment, written in the SAME timestamp "
            "format shown on the frames / perception log (read it straight off "
            "those marks — e.g. an MM:SS.mmm mark like '00:13.230', or plain "
            "seconds like '13.0' when the marks are decimal seconds)."
        )
    )
    end: str | float | None = Field(
        default=None,
        description=(
            "End time for a span (same mark form as start); None for a single-instant reference."
        ),
    )


class TurnDraft(BaseModel):
    """A turn written by the assistant."""

    t: str = Field(
        description=(
            "Time at which this turn is spoken, written in the SAME timestamp "
            "format shown on the frames and in the perception log (read it "
            "straight off those marks — e.g. an MM:SS.mmm mark like '00:13.230', "
            "or plain seconds like '5.3' when the marks are decimal seconds). "
            "Must be inside the current window's [t_start, t_end] interval. "
            "Pick the SPECIFIC moment the speaker is reacting to."
        )
    )
    text: str = Field(description="natural spoken dialogue")
    early: bool = Field(
        default=False,
        description=(
            "Marks the EARLY turn of an early→late answer pair — a deliberately "
            "premature/uncertain assistant answer given before enough is "
            "observed. Kept for realism but mapped to RollingTurn.no_loss at turn "
            "construction so it's excluded from the training loss (see the "
            "dialogue stage's Pass C wiring)."
        ),
    )
    grounded_times: list[float] = Field(
        default_factory=list,
        description=(
            "Absolute timestamps (in seconds) the turn explicitly grounds "
            "its claims in — i.e. moments in the perception log the answer "
            "references. Populate ONLY when the turn answers a time-grounding "
            "question (e.g. 'when did X happen?', 'what happened from 10s to "
            "20s?'). Empty for all other turns."
        ),
    )


class AssistantDraft(BaseModel):
    """The assistant's turns in a window, possibly none."""

    turns: list[TurnDraft] = Field(
        default_factory=list,
        description="empty = the assistant stays silent this window",
    )


class AnticipatedEvent(BaseModel):
    """An event of the upcoming video as written by the call authoring a proactive request."""

    t: float = Field(
        description=(
            "Seconds from NOW at which the event occurs — a positive number copied "
            "from the lookahead line's [t=+Xs] label (e.g. an event at [t=+45s] → t: 45)."
        )
    )
    description: str = Field(description="What the assistant should call out at that moment.")


class AlertAuthoring(BaseModel):
    """A proactive request, written with the narration of the upcoming video in view."""

    decline: bool = Field(
        default=False,
        description=(
            "True when the horizon holds nothing worth alerting on. When True, "
            "`events` is forced empty and the alert leaf is suppressed."
        ),
    )
    user_request: str = Field(
        default="",
        description=(
            "The user-side utterance to emit (e.g. 'let me know each time someone "
            "scores'). Written in the user's voice. Required when not declining."
        ),
    )
    recurring: bool = Field(
        default=False,
        description=(
            "True for an 'every time X' alert (fires on each matching event and "
            "needs an explicit stop); False for a one-shot 'next time X' alert."
        ),
    )
    events: list[AnticipatedEvent] = Field(
        default_factory=list,
        description="Concrete anticipated events, each grounded in the future narration.",
    )

    @model_validator(mode="after")
    def _events_unless_declined(self) -> "AlertAuthoring":
        if self.decline:
            self.events = []
        elif not self.user_request.strip():
            raise ValueError("user_request is required when not declining")
        elif not self.events:
            raise ValueError("at least one event is required when not declining")
        return self


class InstructionOp(BaseModel):
    """One change to the standing instructions, written by the tracker.

    ``add`` creates an instruction (the system names it), ``update`` rewrites the one with the given
    key, ``remove`` drops it.
    """

    op: Literal["add", "update", "remove"] = Field(description="Which mutation to apply.")
    key: str = Field(
        default="",
        description="Target key for update / remove. Leave empty for add (the system mints one).",
    )
    text: str = Field(default="", description="New / updated imperative (add and update).")
    hint: str = Field(
        default="",
        description="Optional short semantic slug hint for add; the system owns the final key.",
    )
    cadence_seconds: float | None = Field(
        default=None,
        description=(
            "Set when the instruction recurs ('every 30s'); builds/edits a ScheduledAction."
        ),
    )
    trigger_text: str = Field(
        default="",
        description='Imperative "NOW: ..." text fired when a recurring instruction is due.',
    )


class InstructionOps(BaseModel):
    """The changes the tracker makes to the standing instructions, possibly none."""

    ops: list[InstructionOp] = Field(
        default_factory=list,
        description="Ops applied in order; empty = the user turn changed nothing.",
    )


class UserChoice(BaseModel):
    """The answer of the user model: a pick from the menu, and what the user says for it."""

    choice: str = Field(description="Menu letter to pick, or the silent letter.")
    t: str = Field(
        default="",
        description=(
            "Time at which the user speaks, written in the SAME timestamp "
            "format shown on the frames / perception log (read it straight "
            "off those marks — e.g. an MM:SS.mmm mark like '00:13.230', or "
            "plain seconds like '5.3' when the marks are decimal seconds). "
            "Must lie inside the current window. Ignored when silent."
        ),
    )
    text: str = Field(default="", description="User-side utterance. Empty when silent.")
    grounded_spans: list[TimeSpan] = Field(
        default_factory=list,
        description=(
            "Perception-log moment(s) this turn references — fill ONLY "
            "when asking a PAST / time-grounding question (when did X "
            "happen, what happened from A to B). Each item is a point "
            "(set only `start`) or a span (`start` + `end`), in absolute "
            "video seconds. Empty for every other turn."
        ),
    )


def user_choice_schema(letters: list[str]) -> type[UserChoice]:
    """The schema of the user's answer, where ``choice`` is one of the ``letters`` of the menu."""
    return create_model(
        "UserChoice",
        __base__=UserChoice,
        choice=(
            Literal[tuple(letters)],  # type: ignore[valid-type]
            Field(description="Menu letter to pick, or the silent letter."),
        ),
    )
