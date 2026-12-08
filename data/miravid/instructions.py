"""Standing instructions: the persistent requests a user gives the assistant ("describe
everything", "tell me every 30 seconds").

A video starts with some of them, drawn from the pools, and the user adds, changes and cancels
them as the dialogue goes on. A small text-only call, the tracker, reads each user turn that may
be an instruction and says how it changes the list.
"""

import hashlib
import random
import re
from dataclasses import dataclass, field

from .assets import prompt
from .config import DialogueConfig
from .pools import DIMENSIONS, Dimension
from .schemas import InstructionOp, InstructionOps
from .vlm import VLM

TRACKER_SYSTEM = prompt("tracker_system.md")
TRACKER_USER = prompt("tracker_user.md")
CYCLE_TRIGGER = "NOW: the cycle has advanced — speak in the current phase from here on."
RECAP_TRIGGER = "NOW: produce a one-line recap of what just happened since the last recap."
COUNT, ALERT, CYCLE = "count", "alert", "cycle"

# Phrasings of a persistent directive, to run the tracker on turns that do not come from a
# behaviour meant to give one
DIRECTIVE = re.compile(
    "|".join(
        [
            r"\bfrom now on\b",
            r"\bgoing forward\b",
            r"\bno more\b",
            r"\bstop\s+\w+ing\b",
            r"\bstop\s+(talking|telling|describing|mentioning|saying|listing|counting)\b",
            r"\bkeep it\b",
            r"\bkeep\s+\w+ing\b",
            r"\bdon'?t\s+\w+",
            r"\bdo not\s+\w+",
            r"\bbe (more|less)\b",
            r"\bbe (brief|concise|quiet|short|normal|quieter|shorter|silent|specific)\b",
            r"\balways\s+\w+",
            r"\bnever\s+\w+",
            r"\bonly\s+(tell|say|mention|talk|focus|describe|count|report|answer)\b",
            r"\bswitch to\b",
            r"\bjust\s+(be|tell|say|focus|stick|answer|give)\b",
            r"\bplease\s+(be|stop|keep|don'?t|only|just|stick)\b",
            r"\bstick to\b",
            r"\bfocus (on|only)\b",
            r"\blet me know (when|if)\b",
            r"\bremind me\b",
            r"\btell me (when|whenever|every time|if)\b",
            r"\bevery time\b",
            r"\bwhenever\b",
            r"\bcan you (just|stop|keep|only|be)\b",
            r"\bi want you to\b",
            r"\bquieter\b",
            r"\bshut up\b",
            r"\bless detail\b",
            r"\bmore detail\b",
        ]
    ),
    re.IGNORECASE,
)
# Phrasings that look like a directive but are questions or idioms
NOT_DIRECTIVE = re.compile(
    r"don'?t you think|don'?t tell me you don'?t|don'?t make me|"
    r"can you (tell me|see|read|find|count|identify|describe|guess|figure)|"
    r"do not know|don'?t know\b",
    re.IGNORECASE,
)
STRONG_DIRECTIVE = re.compile(
    r"from now on|going forward|always|never|stop \w+ing|keep it|"
    r"be (more|less|brief|concise|quiet|normal|short)",
    re.IGNORECASE,
)


def looks_like_directive(text: str) -> bool:
    """Whether a user turn reads as a persistent directive."""
    if not DIRECTIVE.search(text):
        return False
    return not (NOT_DIRECTIVE.search(text) and not STRONG_DIRECTIVE.search(text))


@dataclass
class Instruction:
    """A standing instruction. ``kind`` is ``count``, ``alert``, ``cycle`` or empty; a locked
    instruction cannot be changed or removed by the user."""

    key: str
    text: str
    inviolable: bool = False
    kind: str = ""


@dataclass
class Schedule:
    """A standing instruction that fires every ``cadence_seconds``, last at ``last_fired_t``.

    If ``dimension`` is set the instruction cycles that dimension through ``cycle_phases``.
    """

    cadence_seconds: float
    trigger_text: str
    last_fired_t: float = 0.0
    dimension: str = ""
    cycle_phases: list[str] = field(default_factory=list)

    def phase_at(self, t: float) -> str | None:
        """The phase of a cycle at time ``t``, or ``None`` if the schedule does not cycle."""
        if not self.cycle_phases:
            return None
        return self.cycle_phases[int(t // self.cadence_seconds) % len(self.cycle_phases)]


class Instructions:
    """The standing instructions in force, in the order they were given, and their schedules."""

    def __init__(self) -> None:
        self.items: list[Instruction] = []
        self.schedules: dict[str, Schedule] = {}

    @property
    def keys(self) -> set[str]:
        return {i.key for i in self.items}

    def texts(self) -> list[str]:
        return [i.text for i in self.items]

    def has_kind(self, kind: str) -> bool:
        return any(i.kind == kind for i in self.items)

    def has_inviolable(self) -> bool:
        return any(i.inviolable for i in self.items)

    def cycling_dimensions(self) -> tuple[str, ...]:
        """Dimensions that currently cycle."""
        return tuple(sorted({s.dimension for s in self.schedules.values() if s.dimension}))

    def bound_dimensions(self) -> tuple[str, ...]:
        """Dimensions currently fixed by an instruction (not cycling)."""
        return tuple(
            sorted({i.key.removeprefix("dim:") for i in self.items if i.key[:4] == "dim:"})
        )

    def install(
        self,
        key: str,
        text: str,
        inviolable: bool = False,
        kind: str = "",
        schedule: Schedule | None = None,
    ) -> None:
        self.items.append(Instruction(key, text, inviolable, kind))
        if schedule is not None:
            self.schedules[key] = schedule

    def remove(self, key: str) -> None:
        self.items = [i for i in self.items if i.key != key]
        self.schedules.pop(key, None)

    def mint_key(self, hint: str, text: str) -> str:
        """A key unused so far, made from the hint (or the text)."""

        def slug(s: str) -> str:
            return "-".join(re.sub(r"[^a-z0-9]+", "-", s.strip().lower()).strip("-").split("-")[:5])

        base = slug(hint) or slug(text) or "instr"
        key, n = base, 2
        while key in self.keys:
            key, n = f"{base}-{n}", n + 1
        return key

    def apply(self, ops: list[InstructionOp], kind: str = "") -> bool:
        """Apply the tracker's ops; ``kind`` is given to the instructions they add.

        :return: Whether an op was refused because it targeted a locked instruction.
        """
        refused = False
        for op in ops:
            target = next((i for i in self.items if i.key == op.key), None)
            if op.op == "add":
                self._add(op, kind)
            elif target is None:
                continue
            elif target.inviolable:
                refused = True
            elif op.op == "remove":
                self.remove(target.key)
            else:
                self._update(target, op)
        return refused

    def _add(self, op: InstructionOp, kind: str) -> None:
        text = op.text.strip()
        if not text or any(i.text.strip().lower() == text.lower() for i in self.items):
            return
        key = self.mint_key(op.hint, text)
        schedule = None
        if op.cadence_seconds and op.cadence_seconds > 0:
            schedule = Schedule(op.cadence_seconds, op.trigger_text.strip() or RECAP_TRIGGER)
        self.install(key, text, kind=kind, schedule=schedule)

    def _update(self, target: Instruction, op: InstructionOp) -> None:
        if op.text.strip():
            target.text = op.text.strip()
        schedule = self.schedules.get(target.key)
        if schedule is not None and schedule.dimension:
            return
        if schedule is None and op.cadence_seconds and op.cadence_seconds > 0:
            schedule = self.schedules[target.key] = Schedule(op.cadence_seconds, RECAP_TRIGGER)
        if schedule is not None:
            if op.cadence_seconds and op.cadence_seconds > 0:
                schedule.cadence_seconds = op.cadence_seconds
            if op.trigger_text.strip():
                schedule.trigger_text = op.trigger_text.strip()


def propose_ops(vlm: VLM, instructions: Instructions, user_text: str) -> list[InstructionOp]:
    """The tracker: how a user turn changes the standing instructions."""
    lines = []
    for item in instructions.items:
        marks = ["inviolable"] if item.inviolable else []
        schedule = instructions.schedules.get(item.key)
        if schedule is not None:
            marks.append(
                "cycle" if schedule.dimension else f"every {schedule.cadence_seconds:.0f}s"
            )
        lines.append(f"- {item.key}: {item.text}" + (f"  [{', '.join(marks)}]" if marks else ""))
    user = TRACKER_USER.format(current_state="\n".join(lines) or "(none)", user_text=user_text)
    messages = [
        {"role": "system", "content": TRACKER_SYSTEM},
        {"role": "user", "content": user},
    ]
    reply = vlm.chat_json(messages, InstructionOps, max_tokens=1024)
    return reply.ops if reply is not None else []


@dataclass
class Binding:
    """How the assistant's style along one dimension is fixed at the start of a video: followed
    from the start (``default``), rotated on a timer (``cycling``) or locked (``inviolable``)."""

    dimension: str
    value: str
    regime: str


def draw_regime(weights: dict[str, float], rng: random.Random) -> str:
    """A regime, with probability proportional to its weight."""
    r, acc = rng.random() * sum(weights.values()), 0.0
    for regime, weight in weights.items():
        acc += weight
        if r <= acc:
            return regime
    return list(weights)[-1]


def bind_dimension(
    video_id: str, config: DialogueConfig
) -> tuple[list[Binding], list[tuple[Instruction, Schedule | None]]]:
    """Bind, with probability ``dimension_binding_rate``, one dimension of the assistant's style.

    The draw only depends on the video id, so a video gets the same binding on every run.

    :return: The binding, and the instruction (with its schedule, if it cycles) that carries it.
    """
    seed = int.from_bytes(hashlib.blake2b(video_id.encode(), digest_size=8).digest(), "big")
    rng = random.Random(seed)
    if rng.random() >= config.dimension_binding_rate:
        return [], []
    dimension = rng.choice(DIMENSIONS)
    weights = {
        regime: max(0.0, weight)
        for regime, weight in config.dimension_regime_weights.items()
        if regime != "inviolable" or dimension.key in config.lockable_dimensions
    }
    regime = draw_regime(weights, rng)
    if regime == "cycling":
        return _cycle(dimension, rng, config)
    value = rng.choice(dimension.values)
    instruction = Instruction(f"dim:{dimension.key}", value.instruction, regime == "inviolable")
    return [Binding(dimension.key, value.key, regime)], [(instruction, None)]


def _cycle(
    dimension: Dimension, rng: random.Random, config: DialogueConfig
) -> tuple[list[Binding], list[tuple[Instruction, Schedule | None]]]:
    phases = [v.key for v in dimension.values]
    rng.shuffle(phases)
    cadence = float(rng.choice(config.cycle_cadence_pool_seconds))
    if rng.random() < config.cadence_jitter_rate:
        jitter = rng.uniform(-config.cadence_jitter_frac, config.cadence_jitter_frac)
        cadence = float(max(1, round(cadence * (1.0 + jitter))))
    text = dimension.cycle_instruction.format(phases=" → ".join(phases))
    instruction = Instruction(f"cycle:{dimension.key}", text, kind=CYCLE)
    schedule = Schedule(cadence, CYCLE_TRIGGER, 0.0, dimension.key, phases)
    return [Binding(dimension.key, phases[0], "cycling")], [(instruction, schedule)]
