"""Turn a planned stream into a :class:`~data.mirapix.sample.StreamSample`."""

import random

from .anchors import anchor_before
from .landmarks import span_reference
from .plan import StreamPlan, resolve_counts, tick_turns
from .sample import StreamFrame, StreamSample, Turn
from .schedule import ScheduledQuestion, StreamSchedule
from .stream import Frame, Stream
from .wording import caption_as_clause, look_back_turn


def instruction_line(schedule: StreamSchedule, plan: StreamPlan, frame: Frame) -> str:
    """The standing instruction of a proactive frame, a family's own or the plain one."""
    if frame in plan.instructions:
        return plan.instructions[frame]
    pair = schedule.frame_question(frame, "proactive").pair_index
    label = plan.fire_targets.get(frame) or schedule.labels[frame]
    label = f'"{label}"' if frame in plan.quoted_targets else label
    description = caption_as_clause(frame.pairs[pair][0])
    cell = f" in the {plan.grid_cells[frame]}" if frame in plan.grid_cells else ""
    return f'When you see an image that can be described as "{description}"{cell}, output {label}.'


def render_stream(
    stream: Stream,
    schedule: StreamSchedule,
    plan: StreamPlan,
    announce_map: dict[Frame, list[Frame]],
    midstream: set[Frame],
    lookbacks: dict[Frame, Frame],
    system_prompt: str | None,
    rng: random.Random,
) -> StreamSample:
    """Write the dialogue of every frame, in the order it is said.

    A frame carries, in this order: the instructions delivered at it, what the model owes there
    (codewords, then the answers of its inline questions), a look-back asked there, and, when the
    model says nothing, a silence. A question put at an earlier frame than the one that owes its
    answer is asked there, before anything else is answered. The preamble holds the instructions
    that are not delivered midstream. A look-back kept for the tail is asked after the last frame.

    :param announce_map: carrier frame to the proactive frames whose instruction it delivers.
    :param midstream: proactive frames whose instruction is delivered midstream.
    :param lookbacks: frame a look-back is asked at to the frame it asks about.
    :param rng: generator of the stream, which words the look-backs.
    """
    snapshot = stream.positions()
    times = {frame: snapshot.seconds(frame) for frame in snapshot.frames}
    hoisted = set(schedule.preamble_order) - midstream - set(plan.deliver_at)
    preamble = "\n".join(
        instruction_line(schedule, plan, frame)
        for frame in schedule.preamble_order
        if frame in hoisted
    )

    asked_here: dict[Frame, list[ScheduledQuestion]] = {}
    for question in schedule.questions:
        if question.ask_frame is not None:
            asked_here.setdefault(question.ask_frame, []).append(question)

    def look_back(subject: Frame, asked_at: Frame) -> list[Turn]:
        lookback = schedule.frame_question(subject, "retrospective")
        anchor = anchor_before(subject, snapshot, set(plan.instructions))
        reference = (
            None
            if lookback.span_end is None
            else span_reference(subject, lookback.span_end, plan, snapshot, rng)
        )
        question, answer = look_back_turn(
            subject,
            lookback.pair_index,
            rng,
            times,
            anchor,
            lookback.span_end,
            lookback.self_naming,
            reference,
        )
        answer = resolve_counts(answer, plan, snapshot, asked_at)
        return [Turn("user", question), Turn("assistant", answer)]

    frames = []
    for frame in snapshot.frames:
        out = StreamFrame(frame.image, times[frame], piece=frame.piece_index)
        for target in announce_map.get(frame, ()):
            out.turns.append(Turn("user", instruction_line(schedule, plan, target)))
        turns = tick_turns(frame, schedule, plan, lookbacks.get(frame))
        if line := plan.user_lines.get(frame):
            out.turns.append(Turn("user", line))
        if turns.fires:
            out.turns.append(Turn("assistant", " ".join(turns.fires)))
        for question in asked_here.get(frame, ()):
            out.turns.append(Turn("user", question.frame.pairs[question.pair_index][0]))
        for question in (*turns.inline, *turns.polls):
            ask, answer = frame.pairs[question.pair_index]
            if question.mode == "poll":
                answer = resolve_counts(answer, plan, snapshot, frame)
            if question.ask_frame is None:
                out.turns.append(Turn("user", ask))
            out.turns.append(Turn("assistant", answer))
        if turns.lookback is not None:
            out.turns += look_back(turns.lookback, frame)
        if not turns.assistant_turns:
            out.turns.append(Turn("assistant", "", frame not in plan.unsupervised_silence))
        frames.append(out)

    asked_midstream = set(lookbacks.values())
    for subject in schedule.retrospective_order:
        if subject not in asked_midstream:
            frames[-1].turns += look_back(subject, snapshot.frames[-1])
    return StreamSample(system_prompt, preamble or None, frames)
