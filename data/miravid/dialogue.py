"""Stage 2 of MIRAVID: a multi-turn dialogue about the whole video.

Two roles, a user and an assistant, hold the conversation window by window (4 s, at 8 FPS), with the
narration of the previous windows as context. In each window:

1. The user model is offered a menu of behaviours (see :mod:`.menu`), picks one or stays silent, and
   writes the turn in the voice of the video's user. A turn that gives a standing instruction is
   read by a tracker (see :mod:`.instructions`).
2. The assistant model sees the frames and the narration of the window, the instructions in force
   and the turn of the user, and writes its turns, with their times, or stays silent.

Neither model knows the future of its turn: a turn at time ``t`` only refers to what is visible at
or before ``t``. The one exception is a proactive request (see :mod:`.alerts`).

Every video gets its own user voice, an assistant persona and, sometimes, a standing instruction
or a fixed style of the assistant, all drawn from the pools of ``pools/``.
"""

import math
import random
import tempfile
from collections import Counter, deque
from dataclasses import asdict, dataclass
from pathlib import Path

from .alerts import Alert, author_alert
from .assets import prompt, prompt_yaml
from .clock import format_time, frame_prefix, parse_time
from .config import DialogueConfig
from .frames import extract_frames, image_part, video_duration, width_scale
from .history import Turn, Window, estimate_tokens, fit_history, format_log
from .instructions import (
    ALERT,
    COUNT,
    Instructions,
    Schedule,
    bind_dimension,
    looks_like_directive,
    propose_ops,
)
from .menu import OVERRIDE_LOCKED, MenuEntry, State, render_menu, sample_menu
from .narrate import Frame, Narration
from .pools import ASSISTANT_PERSONAS, BEHAVIOURS, STARTERS, VOICES, Behaviour
from .schemas import AssistantDraft, user_choice_schema
from .vlm import VLM

SYSTEM = prompt("dialogue_shared.md")
USER = prompt("user.md")
ASSISTANT = prompt("assistant.md")
PERSONA_SAMPLER = prompt("persona_sampler.md")
HINTS = prompt_yaml("assistant_hints.yaml")
SCHEDULE = prompt_yaml("schedule_directives.yaml")
COUNT_GUIDANCE = prompt("count_report.txt")
DECLINE_GUIDANCE = prompt("decline_inviolable.txt")
USER_DIRECT_GUIDANCE = prompt("user_direct_interaction.txt")
ASSISTANT_DIRECT_GUIDANCE = prompt("assistant_direct_interaction.txt")
PERSONA_SYSTEM = (
    "You write short, genre-appropriate persona prompts for an AI streaming-video assistant. "
    "Output plain text only."
)
LOG_HEADER = (
    "### Perception log for THIS window\n"
    "Timestamped entries for the CURRENT window [{range}] "
    "(format `[MM:SS.mmm][tag] desc`). Anchor each turn at the "
    "EXACT moment its event first appears. The WHOLE window is shown, including "
    "moments AFTER your turn — but a turn at time `t` may only reference events at "
    "or before `t` (anchor at/after first-visible, never before). Later entries are "
    "look-ahead only, usable solely for the early hedge of an evolving-answer pair. "
    "The frames remain your visual ground truth; this log is a textual aid and is "
    "still bound by the visual-grounding rule (assert nothing it doesn't support)."
)
DIVERSITY_NOTE = (
    "\n**Heads up — you have asked a lot of questions this video and "
    "issued almost no instructions or other kinds of turn.** If any "
    "non-question option above (issue or adjust a standing instruction, "
    "ask the assistant to watch for an upcoming event, etc.) is even "
    "slightly natural here, prefer it this window.\n"
)
COUNT_INSTRUCTION = "future.count_instruction"
DIRECT_INTERACTION = "future.direct_interaction"
SILENT_RECHECK = "future.silent_recheck"
ALERT_BEHAVIOUR = "future.alert"
STOP_ALERT = "future.stop_alert"
FACTUAL_QUESTION = "present.factual_qa"
NEVER = 1_000_000


@dataclass
class View:
    """The frames of a window, their times, and the narration entries in it."""

    t: float
    images: list[dict]
    times: list[float]
    log: list[Frame]


@dataclass
class UserTurn:
    """What the user did in a window: the behaviour picked, the turn written (if any), and the
    proactive request authored for it (if it is one)."""

    behaviour: Behaviour | None = None
    turn: Turn | None = None
    alert: Alert | None = None


def messages(
    system: str, text: str, view: View | None, images: list[dict] | None = None
) -> list[dict]:
    """A conversation of a system prompt and one user message: the text, then the frames, each one
    preceded by its time if ``view`` is given."""
    content: list[dict] = [{"type": "text", "text": text}]
    if view is None:
        content += images or []
    else:
        for i, (t, image) in enumerate(zip(view.times, view.images)):
            content += [{"type": "text", "text": frame_prefix(format_time(t), i == 0)}, image]
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def log_block(view: View, end: float) -> str:
    """The narration of the window as a block of the assistant's prompt, empty if there is none."""
    if not view.log:
        return ""
    header = LOG_HEADER.format(range=f"{format_time(view.t)}-{format_time(end)}")
    return f"\n{header}\n{format_log(view.log)}\n"


def just_issued(request_t: float) -> str:
    """Tells the assistant that an instruction was only given at ``request_t``."""
    mark = format_time(request_t)
    return (
        f"[just issued at {mark} — the user has only NOW asked for this; "
        f"briefly ACKNOWLEDGE or begin complying, and do NOT treat it as "
        f"long-standing context. Place any acknowledgement at {mark} or "
        f"later, never before it was asked]"
    )


def assistant_hint(b: Behaviour) -> str:
    """The hint shown to the assistant next to a user turn of the behaviour ``b``."""
    if b.is_distractor:
        return HINTS["distractor"]
    if b.answer_evolves:
        return HINTS["answer_evolves"]
    if b.key == SILENT_RECHECK:
        return HINTS["silent_recheck"]
    if b.key.startswith("present."):
        return HINTS["present"]
    if b.key.startswith("past."):
        return HINTS["past"]
    return ""


def affects_instructions(b: Behaviour) -> bool:
    return b.issues_new_instruction or b.mutates_instruction or b.key == "future.resume"


def nearest_frame(times: list[float], t: float, not_before: bool = False) -> int:
    """Index of the frame closest to ``t``; with ``not_before``, a tie goes to the later frame."""
    return min(range(len(times)), key=lambda i: (abs(times[i] - t), not_before and times[i] < t))


def user_turn_frame(
    times: list[float], t: float, previous_t: float | None, min_gap: float
) -> int | None:
    """Frame of a user turn requested at ``t``: the closest one at least ``min_gap`` after the
    previous user turn, or ``None`` if there is none in the window."""
    allowed = [
        i for i in range(len(times)) if previous_t is None or times[i] >= previous_t + min_gap
    ]
    return min(allowed, key=lambda i: abs(times[i] - t)) if allowed else None


def spread_turns(turns: list[Turn], times: list[float], t_start: float) -> list[Turn]:
    """Move turns on the same frame to the next frames, as far as the window allows."""
    for i in range(1, len(turns)):
        if turns[i].frame <= turns[i - 1].frame:
            frame = min(turns[i - 1].frame + 1, len(times) - 1)
            turns[i].frame, turns[i].t_offset = frame, times[frame] - t_start
    return turns


class VideoDialogue:
    """The dialogue of one video, produced by :meth:`run`.

    :param vlm: The annotator.
    :param config: Settings of the stage.
    :param video: Path of the video.
    :param narration: Its narration, from stage 1.
    :param frames: Its frames, at ``config.fps``, from :func:`extract_frames`.
    :param duration: Its duration in seconds.
    """

    def __init__(
        self,
        vlm: VLM,
        config: DialogueConfig,
        video: Path,
        narration: Narration,
        frames: list[Path],
        duration: float,
    ) -> None:
        self.vlm, self.config, self.video = vlm, config, video
        self.narration, self.frames, self.duration = narration, frames, duration
        window_seconds = config.window_seconds
        self.starts = [k * window_seconds for k in range(math.ceil(duration / window_seconds))]
        self.last_t = self.starts[-1] + window_seconds
        self.windows: list[Window] = []
        self.logs: list[list[Frame]] = []
        self.alerts: dict[str, Alert] = {}
        self.picks: Counter[str] = Counter()
        self.recent_picks: deque[str] = deque(maxlen=3)
        self.n_picked = self.n_distractors = 0
        self.last_issue_window: int | None = None
        self.vlog_active = False
        self.skippable_streak = 0
        self.last_turn_role: str | None = None

        voice = random.choices(VOICES, weights=[max(0.0, v.weight) for v in VOICES])[0]
        self.voice = voice
        self.user_voice = f"{voice.label} — {voice.description}"
        self.persona = self._draw_persona()
        self.system = f"{self.persona}\n\n{SYSTEM}" if self.persona else SYSTEM
        self._install_starting_instructions()
        self.previous_user_t: float | None = 0.0 if self.instructions.items else None

    # Per-video draws

    def _draw_persona(self) -> str:
        """The persona of the assistant: none, one of the pool, or one written from the first frames."""
        weights = self.config.assistant_prompt_mode_weights
        mode = random.choices(list(weights), weights=[max(0.0, w) for w in weights.values()])[0]
        if mode == "empty":
            return ""
        if mode == "static":
            return random.choice(ASSISTANT_PERSONAS)
        first = self.frames[: self.config.frames_per_window]
        images = [image_part(p) for p in first]
        reply = self.vlm.chat(
            messages(PERSONA_SYSTEM, PERSONA_SAMPLER, None, images), max_tokens=512
        )
        return reply.strip()

    def _install_starting_instructions(self) -> None:
        """Draw the instruction the video starts with, and the style of the assistant if bound."""
        self.instructions = Instructions()
        bindings, bound = bind_dimension(self.video.stem, self.config)
        self.bindings = bindings
        locked = any(instruction.inviolable for instruction, _ in bound)
        pool = [s for s in STARTERS if not (locked and s.cycle_phases)]
        self.starter = None
        if random.random() < self.config.starter_instruction_rate:
            self.starter = random.choice(pool)
            schedule = None
            if self.starter.cadence_seconds:
                schedule = Schedule(
                    self.starter.cadence_seconds,
                    self.starter.trigger_text,
                    cycle_phases=list(self.starter.cycle_phases),
                )
            self.instructions.install("starter", self.starter.headline, schedule=schedule)
        for instruction, schedule in bound:
            self.instructions.install(
                instruction.key,
                instruction.text,
                instruction.inviolable,
                instruction.kind,
                schedule,
            )
        self.starting_instructions = self.instructions.texts()

    # Windows

    def run(self) -> dict:
        """The dialogue, as a JSON-ready dict."""
        window_seconds = self.config.window_seconds
        for index, t in enumerate(self.starts):
            first = round(t * self.config.fps)
            paths = self.frames[first : first + self.config.frames_per_window]
            if not paths:
                break
            view = View(
                t,
                [image_part(p) for p in paths],
                [t + i / self.config.fps for i in range(len(paths))],
                self.narration.log(t, t + window_seconds),
            )
            self._run_window(index, view, is_last=index == len(self.starts) - 1)
        return {
            "video": str(self.video),
            "model": self.vlm.model,
            "window_seconds": window_seconds,
            "frames_per_window": self.config.frames_per_window,
            "system_prompt": self._initial_system_prompt(),
            "persona": self.persona,
            "user_voice": {"label": self.voice.label, "description": self.voice.description},
            "starter": asdict(self.starter) if self.starter else None,
            "bindings": [asdict(b) for b in self.bindings],
            "windows": [asdict(w) for w in self.windows],
        }

    def _initial_system_prompt(self) -> str:
        """The system prompt of the assistant with everything it is conditioned on at the start."""
        if not self.starting_instructions:
            return self.system
        lines = "\n".join(f"- {text}" for text in self.starting_instructions)
        return (
            f"{self.system}\n\n## Initial standing instruction (seeded at video start)\n{lines}"
            "\n\nWhen one of your active instructions is flagged to act on now "
            "(a `NOW:` / `DUE NOW` cue), adopt it from that point on — immediately "
            "and without announcing or commenting on the switch."
        )

    def _run_window(self, index: int, view: View, is_last: bool) -> None:
        config = self.config
        t, end = view.t, view.t + config.window_seconds
        due_stops = [k for k, a in self.alerts.items() if a.recurring and a.horizon_end_t <= end]
        force_user = is_last and not any(w.turns for w in self.windows)
        menu = self._menu(index, view, due_stops, force_user)
        if force_user and not menu:
            menu = [MenuEntry(BEHAVIOURS[FACTUAL_QUESTION])]
        user = self._ask_user(index, view, menu, forced=bool(due_stops) or force_user)
        chosen = user.behaviour
        if chosen is not None:
            self.n_picked += 1
            self.n_distractors += chosen.is_distractor
            if chosen.issues_new_instruction:
                self.last_issue_window = index
            self.recent_picks.appendleft(chosen.key)
            self.picks[chosen.key] += 1
            if chosen.key == DIRECT_INTERACTION:
                self.vlog_active = True

        keys_before = self.instructions.keys
        proactive_before = self.instructions.has_kind(COUNT) or self.instructions.has_kind(ALERT)
        declined = self._update_instructions(user)
        self.alerts = {k: a for k, a in self.alerts.items() if k in self.instructions.keys}

        events_block, due_events = self._due_events(view)
        lines, due_schedules = self._instruction_lines(view, user.turn, keys_before)
        proactive = proactive_before or bool(due_events)
        assistant_turns = self._ask_assistant(
            view, user, lines, events_block, declined, bool(due_schedules), proactive
        )

        if due_schedules and assistant_turns:
            for schedule in due_schedules:
                schedule.last_fired_t = t
        for key, i in due_events:
            self.alerts[key].fired.add(i)
            if not self.alerts[key].recurring:
                self.instructions.remove(key)
                del self.alerts[key]
        for key in due_stops:
            self.instructions.remove(key)
            self.alerts.pop(key, None)

        user_turns = [user.turn] if user.turn else []
        turns = sorted(user_turns + assistant_turns, key=lambda turn: turn.frame)
        if turns:
            self.last_turn_role = turns[-1].role
        behaviour = chosen.key if chosen else ""
        self.windows.append(Window(index, t, end, behaviour, turns))
        self.logs.append(view.log)

    # User

    def _menu(
        self, index: int, view: View, due_stops: list[str], force_user: bool
    ) -> list[MenuEntry]:
        """The menu of the window: only a cancellation if a recurring request has ended, nothing
        if the user stays silent, otherwise a draw from the behaviours."""
        config = self.config
        if due_stops:
            return [MenuEntry(BEHAVIOURS[STOP_ALERT], stop_alert=True)]
        if not force_user and random.random() < config.silence_rate:
            return []
        scene_change = any(e.change in config.scene_change_tags for e in view.log)
        if scene_change:
            self.vlog_active = False
        assistant_times = [
            w.t_start + turn.t_offset
            for w in self.windows
            for turn in w.turns
            if turn.role == "assistant"
        ]
        long_silence = bool(assistant_times) and view.t - assistant_times[-1] >= (
            config.silence_check_min_gap_seconds
        )
        issued = NEVER if self.last_issue_window is None else index - self.last_issue_window
        state = State(
            window_index=index,
            active_instructions=len(self.instructions.items),
            has_assistant_turn=bool(assistant_times),
            n_picked=self.n_picked,
            n_distractors=self.n_distractors,
            windows_since_issue=issued,
            recent_picks=tuple(self.recent_picks),
            cycling_dimensions=self.instructions.cycling_dimensions(),
            bound_dimensions=self.instructions.bound_dimensions(),
            locked=self.instructions.has_inviolable(),
            scene_change=scene_change,
            video_start=index < config.opener_window_count,
            long_assistant_silence=long_silence,
            alert_active=self.instructions.has_kind(ALERT),
            count_active=self.instructions.has_kind(COUNT),
        )
        return sample_menu(state, config)

    def _history(self, system: str, fixed: str, n_frames: int, turn_weight: int) -> tuple[str, str]:
        """The history that fits what is left of the context once the rest of the prompt is in."""
        config = self.config
        used = estimate_tokens(system) + estimate_tokens(fixed)
        used += n_frames * config.vision_tokens_per_image
        budget = config.context_limit - config.context_headroom_tokens - used
        return fit_history(self.logs, self.windows, budget, turn_weight)

    def _ask_user(self, index: int, view: View, menu: list[MenuEntry], forced: bool) -> UserTurn:
        """The turn of the user: a pick from the menu and what the user says for it.

        :param forced: The user cannot stay silent.
        """
        if not menu:
            return UserTurn()
        config = self.config
        letters = [chr(ord("A") + i) for i in range(len(menu))] + ([] if forced else ["S"])
        n_questions = sum(
            c for k, c in self.picks.items() if k.split(".")[0] in ("present", "past")
        )
        total = sum(self.picks.values())
        locked = next((i.text for i in self.instructions.items if i.inviolable), None)
        fields = dict(
            user_voice=self.user_voice,
            recent_logs="",
            recent_turns="",
            active_instructions="\n".join(f"- {t}" for t in self.instructions.texts()) or "(none)",
            menu=render_menu(menu, self.picks, locked),
            direct_interaction_block=f"\n{USER_DIRECT_GUIDANCE}\n" if self.vlog_active else "",
            diversity_note=DIVERSITY_NOTE if total >= 6 and total - n_questions <= 1 else "",
            n=len(view.images),
            start=format_time(view.t),
            end=format_time(view.t + config.window_seconds),
            frame_times=", ".join(format_time(t) for t in view.times),
        )
        fields["recent_logs"], fields["recent_turns"] = self._history(
            SYSTEM, USER.format(**fields), len(view.images), turn_weight=1
        )
        reply = self.vlm.chat_json(
            messages(SYSTEM, USER.format(**fields), view),
            user_choice_schema(letters),
            temperature=config.user_temperature,
        )
        if reply is None or reply.choice == "S":
            return UserTurn()
        behaviour = menu[ord(reply.choice) - ord("A")].behaviour
        text = reply.text.strip()
        if behaviour.key == SILENT_RECHECK:
            return UserTurn(behaviour)
        if not text:
            return UserTurn()
        alert = None
        if behaviour.key == ALERT_BEHAVIOUR:
            authored = author_alert(
                self.vlm, config, self.narration, view.t, self.user_voice, self.last_t
            )
            if authored is None:
                return UserTurn()
            text, alert = authored
        return self._place_user_turn(view, behaviour, text, reply.t, alert)

    def _place_user_turn(
        self, view: View, behaviour: Behaviour, text: str, written_t: str, alert: Alert | None
    ) -> UserTurn:
        """Put the turn of the user on a frame of the window, at the time it wrote. A proactive request
        is moved before its first event, with some lead; the turns are spaced by a minimum gap."""
        config = self.config
        t = parse_time(written_t, default=view.t)
        if alert is not None:
            t = min(t, alert.events[0].t - config.alert_min_lead_seconds)
        t = max(view.t, min(view.t + config.window_seconds, t))
        frame = user_turn_frame(
            view.times, t, self.previous_user_t, config.min_user_turn_gap_seconds
        )
        if frame is None:
            return UserTurn()
        self.previous_user_t = view.times[frame]
        return UserTurn(behaviour, Turn("user", frame, view.times[frame] - view.t, text), alert)

    def _update_instructions(self, user: UserTurn) -> bool:
        """Change the standing instructions according to the turn of the user.

        :return: Whether the user tried to override a locked instruction, so that the assistant
            declines.
        """
        if user.turn is None or user.behaviour is None:
            return False
        b, text = user.behaviour, user.turn.text
        if user.alert is not None:
            key = self.instructions.mint_key("alert", text)
            self.instructions.install(key, text, kind=ALERT)
            self.alerts[key] = user.alert
        elif b.key == STOP_ALERT:
            pass
        elif affects_instructions(b):
            if b.key == OVERRIDE_LOCKED:
                return True
            kind = COUNT if b.key == COUNT_INSTRUCTION else ""
            return self.instructions.apply(propose_ops(self.vlm, self.instructions, text), kind)
        elif looks_like_directive(text):
            return self.instructions.apply(propose_ops(self.vlm, self.instructions, text))
        return False

    # Assistant

    def _due_events(self, view: View) -> tuple[str, list[tuple[str, int]]]:
        """The events of proactive requests that happen in the window, as a block of the assistant's
        prompt, and their (key of the request, index)."""
        hints, due = [], []
        for key, alert in self.alerts.items():
            for i, event in enumerate(alert.events):
                if i not in alert.fired and view.t <= event.t < view.t + self.config.window_seconds:
                    frame = nearest_frame(view.times, event.t, not_before=True)
                    hint = HINTS["alert_event_now"].format(
                        frame=frame, t_mark=format_time(event.t), description=event.description
                    )
                    hints.append(hint)
                    due.append((key, i))
        block = "\n### Alert event(s) firing now\n" + "\n".join(hints) + "\n" if hints else ""
        return block, due

    def _instruction_lines(
        self, view: View, turn: Turn | None, keys_before: set[str]
    ) -> tuple[str, list[Schedule]]:
        """The standing instructions as the assistant reads them, and the schedules due in the window.

        New instructions are flagged as just given, and scheduled ones as due or pending.
        """
        config, t = self.config, view.t
        request_t = t + turn.t_offset if turn else t
        lines, due = [], []
        for item in self.instructions.items:
            is_new = item.key not in keys_before
            schedule = self.instructions.schedules.get(item.key)
            if item.kind == ALERT and is_new:
                mark = format_time(request_t)
                lines.append(
                    f"- {item.text} [just issued at {mark} — briefly ACKNOWLEDGE "
                    f"you'll watch for it from now on; you may also note an instance "
                    f"that's already on screen. Place any turn at {mark} or "
                    f"later, never before it was asked]"
                )
            elif schedule is None:
                lines.append(
                    f"- {item.text} {just_issued(request_t)}" if is_new else f"- {item.text}"
                )
            else:
                phase = schedule.phase_at(t)
                due_t = schedule.last_fired_t + schedule.cadence_seconds
                fields = dict(
                    instr=item.text,
                    phase_note=SCHEDULE["phase_note"].format(phase=phase) if phase else "",
                    due_mark=format_time(due_t),
                    trigger_text=schedule.trigger_text,
                )
                if t + config.window_seconds > due_t:
                    lines.append(SCHEDULE["due_now"].format(**fields))
                    due.append(schedule)
                else:
                    lines.append(SCHEDULE["pending"].format(**fields))
        return "\n".join(lines) or "(none)", due

    def _ask_assistant(
        self,
        view: View,
        user: UserTurn,
        instruction_lines: str,
        events_block: str,
        declined: bool,
        schedule_due: bool,
        proactive: bool,
    ) -> list[Turn]:
        """The turns of the assistant in the window.

        The call is skipped every other window in which nothing can make the assistant speak: no
        user turn, no instruction, no schedule due and no question left unanswered.

        :param proactive: The assistant may speak before the user turn, because of a count or
            proactive request, or an event of one in the window.
        """
        config, t = self.config, view.t
        end = t + config.window_seconds
        no_trigger = (
            user.turn is None
            and not self.instructions.items
            and not schedule_due
            and self.last_turn_role != "user"
        )
        self.skippable_streak = self.skippable_streak + 1 if no_trigger else 0
        if no_trigger and self.skippable_streak % 2 == 0:
            return []

        this_window = ""
        if user.turn is not None:
            mark = format_time(t + user.turn.t_offset)
            this_window = (
                f"{mark}  user: {user.turn.text}  "
                f"[the user asked/said this just now, at {mark} — any "
                f"response, answer, or instruction-acknowledgement regarding "
                f"it must come STRICTLY AFTER {mark}; you cannot reply "
                f"before it was said]"
            )
        hint = ""
        if user.behaviour is not None and (user.turn or user.behaviour.key == SILENT_RECHECK):
            hint = assistant_hint(user.behaviour)
        proactive = (
            proactive or self.instructions.has_kind(COUNT) or self.instructions.has_kind(ALERT)
        )
        fields = dict(
            recent_logs="",
            recent_turns="",
            recent_conversation=this_window or "(none)",
            active_instructions=instruction_lines,
            user_turn_hint_block=f"\n### User-turn hint\n{hint}\n" if hint else "",
            count_report_block=f"\n{COUNT_GUIDANCE}\n" if self.instructions.has_kind(COUNT) else "",
            direct_interaction_block=f"\n{ASSISTANT_DIRECT_GUIDANCE}\n" if self.vlog_active else "",
            decline_block=f"\n{DECLINE_GUIDANCE}\n" if declined else "",
            alert_event_block=events_block,
            n=len(view.images),
            start=format_time(t),
            end=format_time(end),
            frame_times=", ".join(format_time(ft) for ft in view.times),
            current_log_block=log_block(view, end),
        )
        logs, turns = self._history(self.system, ASSISTANT.format(**fields), len(view.images), 2)
        fields["recent_logs"], fields["recent_turns"] = logs, turns
        if turns != "(none)":
            fields["recent_conversation"] = turns + (f"\n{this_window}" if this_window else "")
        draft = self.vlm.chat_json(
            messages(self.system, ASSISTANT.format(**fields), view),
            AssistantDraft,
            temperature=config.assistant_temperature,
        )
        if draft is None:
            return []
        reply_floor = t + user.turn.t_offset if user.turn and not proactive else None
        out = []
        for d in draft.turns:
            spoken_t = parse_time(d.t, default=t)
            if reply_floor is not None:
                spoken_t = max(spoken_t, reply_floor)
            frame = nearest_frame(view.times, max(t, min(end, spoken_t)))
            out.append(Turn("assistant", frame, view.times[frame] - t, d.text, no_loss=d.early))
        out.sort(key=lambda turn: turn.frame)
        return spread_turns(out, view.times, t)


def dialogue(
    vlm: VLM, video: Path, narration: Narration, config: DialogueConfig = DialogueConfig()
) -> dict:
    """The dialogue about a video, from its narration."""
    with tempfile.TemporaryDirectory() as tmp:
        frames = extract_frames(video, config.fps, width_scale(config.frame_width_px), Path(tmp))
        run = VideoDialogue(vlm, config, video, narration, frames, video_duration(video))
        return run.run()
