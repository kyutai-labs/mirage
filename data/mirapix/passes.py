"""The passes every stream goes through once the families have run.

They decide who says what: which proactive rules are given at the start and which in the middle of
the stream, what the model emits when a rule fires, how many questions the stream keeps, and where
the look-backs are asked. All of them draw from the generator of the stream, in the order the
builder calls them, so a stream stays a pure function of its seed.
"""

import math
import random
from collections import Counter

from .config import MirapixConfig
from .plan import (
    StreamContext,
    StreamPlan,
    fire_target,
    target_available,
    tick_turns,
)
from .schedule import StreamSchedule
from .stream import Frame, PositionSnapshot, Stream
from .wording import (
    UNNAMED_CONDITION_TEMPLATES,
    caption_as_clause,
    echo_emission,
    emission_phrase,
    normalize_condition_text,
    sample_template,
)


def assign_midstream(
    schedule: StreamSchedule, stream: Stream, config: MirapixConfig, rng: random.Random
) -> tuple[set[Frame], dict[Frame, list[Frame]]]:
    """Give a share of the standing instructions at an earlier caption frame, not up front.

    :return: the proactive frames whose instruction is given midstream, and for each carrier frame
        the proactive frames whose instruction it delivers.
    """
    if config.midstream_instruction_fraction == 0:
        return set(), {}
    snapshot = stream.positions()
    retrospective = set(schedule.retrospective_order)
    used: set[Frame] = set()
    midstream: set[Frame] = set()
    announce_map: dict[Frame, list[Frame]] = {}
    for target in snapshot.ordered(schedule.preamble_order):
        selected = rng.random() < config.midstream_instruction_fraction
        candidates = [
            frame
            for frame in snapshot.frames
            if frame.kind in ("caption", "detection")
            and snapshot.index(frame) <= snapshot.index(target) - config.schedule_margin
            and frame not in schedule.labels
            and frame not in retrospective
            and frame not in used
        ]
        if selected and candidates:
            carrier = rng.choice(candidates)
            used.add(carrier)
            announce_map.setdefault(carrier, []).append(target)
            midstream.add(target)
    return midstream, announce_map


def withdraw_instruction(
    schedule: StreamSchedule,
    plan: StreamPlan,
    announce_map: dict[Frame, list[Frame]],
    target: Frame,
) -> None:
    """Withdraw one proactive rule and everything the plan holds for it."""
    for fire, label in plan.fires_for.pop(target, []):
        plan.extra_fires[fire].remove(label)
        if not plan.extra_fires[fire]:
            del plan.extra_fires[fire]
    plan.instructions.pop(target, None)
    plan.grid_cells.pop(target, None)
    plan.deliver_at.pop(target, None)
    plan.earliest_event.pop(target, None)
    plan.suppressed.discard(target)
    plan.fire_targets.pop(target, None)
    for carrier in list(announce_map):
        remaining = [frame for frame in announce_map[carrier] if frame is not target]
        if remaining:
            announce_map[carrier] = remaining
        else:
            del announce_map[carrier]
    schedule.preamble_order = [frame for frame in schedule.preamble_order if frame is not target]
    schedule.unschedule(schedule.frame_question(target, "proactive"))
    schedule.labels.pop(target, None)


def settle_unclaimed_pairs(
    stream: Stream, schedule: StreamSchedule, announce_map: dict[Frame, list[Frame]]
) -> None:
    """Reduce an image pair that no family took to an ordinary frame showing its first picture.

    A pair is a source for the image difference family and nothing else. Left as it stands, its
    question would name pictures by position and it would show a before and an after at one instant.
    The frame keeps its position, loses its text and its standing instruction, and, like the clips
    of the family, is not a place for a look-back.
    """
    unclaimed = {
        frame for frame in stream.frames if frame.kind == "image_diff" and frame.owner is None
    }
    for frame in unclaimed:
        frame.edited_image = None
        frame.pairs = []
        frame.describable = False
        for question in list(schedule.by_frame.get(frame, ())):
            schedule.unschedule(question)
        schedule.labels.pop(frame, None)
    schedule.preamble_order = [f for f in schedule.preamble_order if f not in unclaimed]
    schedule.retrospective_order = [f for f in schedule.retrospective_order if f not in unclaimed]
    for carrier, announced in list(announce_map.items()):
        remaining = [frame for frame in announced if frame not in unclaimed]
        if remaining:
            announce_map[carrier] = remaining
        else:
            del announce_map[carrier]


def drop_undescribed_rules(
    plan: StreamPlan,
    schedule: StreamSchedule,
    announce_map: dict[Frame, list[Frame]],
    stream: Stream,
) -> None:
    """Withdraw the proactive rule of a frame that cannot describe itself and no family claimed.

    Such a frame carries text that only names what it holds, which as a condition would match
    thousands of images. The family that claims the frame writes its own instruction.
    """
    for frame in stream.positions().ordered(schedule.labels):
        if not frame.describable and frame not in plan.instructions:
            withdraw_instruction(schedule, plan, announce_map, frame)


def drop_duplicate_rules(
    schedule: StreamSchedule,
    plan: StreamPlan,
    announce_map: dict[Frame, list[Frame]],
    stream: Stream,
) -> None:
    """Withdraw the plain rules whose condition is also the text of another frame of the stream.

    Two frames matching one condition leave the codeword ambiguous.
    """
    frames = stream.frames
    for target in list(schedule.labels):
        if target in plan.instructions or target in plan.grid_cells:
            continue
        pair = schedule.frame_question(target, "proactive").pair_index
        wanted = normalize_condition_text(target.pairs[pair][0])
        if any(
            frame is not target
            and frame.pairs
            and normalize_condition_text(frame.pairs[0][0]) == wanted
            for frame in frames
        ):
            withdraw_instruction(schedule, plan, announce_map, target)


def assign_unnamed_conditions(
    schedule: StreamSchedule, plan: StreamPlan, ctx: StreamContext
) -> None:
    """State a share of the plain conditions as events, without naming what to output.

    Most instructions end in "output CODEWORD", which is the contract of StreamingBench. The
    contract of OmniMMI never names the answer ("Notify me when the video shows ..."), so a share
    of the rules teaches the model to speak without being told what to say. The model then echoes
    the condition, which its instruction fully determines.
    """
    fraction = ctx.config.unnamed_target_fraction
    if not fraction:
        return
    for frame in schedule.labels:
        # A grid cell is half the condition and is appended by the plain wording, so a condition
        # worded here would drop it.
        if frame in plan.instructions or frame in plan.fire_targets or frame in plan.grid_cells:
            continue
        if not frame.pairs or ctx.rng.random() >= fraction:
            continue
        description = frame.pairs[schedule.frame_question(frame, "proactive").pair_index][0]
        emission = echo_emission(description, ctx.config.unnamed_echo_max_words)
        # No fallback to the codeword: a string the instruction never spelled out is one the model
        # cannot know, so a condition that cannot be echoed stays a named one.
        if emission is None or not target_available(emission, plan, schedule):
            continue
        plan.instruction_subjects.add(emission)
        plan.fire_targets[frame] = emission
        plan.instructions[frame] = sample_template(
            ctx.rng, UNNAMED_CONDITION_TEMPLATES, event=caption_as_clause(description)
        )


def assign_quoted_literals(schedule: StreamSchedule, plan: StreamPlan, ctx: StreamContext) -> None:
    """Replace a share of the plain codewords with a quoted phrase of the condition."""
    fraction = ctx.config.quoted_literal_fraction
    if not fraction:
        return
    for frame in schedule.labels:
        if frame in plan.instructions or frame in plan.fire_targets or frame in plan.grid_cells:
            continue
        if not frame.pairs or ctx.rng.random() >= fraction:
            continue
        description = frame.pairs[schedule.frame_question(frame, "proactive").pair_index][0]
        literal = emission_phrase(ctx.rng, description)
        if literal is None or not target_available(literal, plan, schedule):
            continue
        plan.fire_targets[frame] = literal
        plan.quoted_targets.add(frame)


def assign_spoken_emissions(schedule: StreamSchedule, plan: StreamPlan, ctx: StreamContext) -> None:
    """Let a plain condition be answered with words of its description instead of a codeword."""
    if not ctx.config.content_fire_target_fraction:
        return
    for frame in schedule.labels:
        if frame in plan.instructions or frame in plan.fire_targets or not frame.pairs:
            continue
        description = frame.pairs[schedule.frame_question(frame, "proactive").pair_index][0]
        phrase = emission_phrase(ctx.rng, description)
        if phrase is not None:
            fire_target(ctx, plan, frame, phrase)


def drop_fires_before_delivery(
    schedule: StreamSchedule,
    plan: StreamPlan,
    announce_map: dict[Frame, list[Frame]],
    snapshot: PositionSnapshot,
) -> None:
    """Cancel any emission a standing rule owes before its instruction was given.

    The model cannot say a word it has not been told yet, so a fire placed earlier than the frame
    that delivers its rule would be supervision nothing can learn.
    """
    delivered_at = {
        target: carrier for carrier, targets in announce_map.items() for target in targets
    }
    delivered_at.update(plan.deliver_at)
    # A codeword claimed by two rules says nothing about which one a fire belongs to.
    owners = Counter(
        plan.fire_targets.get(target) or label for target, label in schedule.labels.items()
    )
    for target, carrier in delivered_at.items():
        if target not in schedule.labels:
            continue
        label = plan.fire_targets.get(target) or schedule.labels[target]
        if owners[label] > 1:
            continue
        delivery = snapshot.index(carrier)
        recorded = plan.fires_for.get(target)
        for frame, labels in list(plan.extra_fires.items()):
            if snapshot.index(frame) >= delivery:
                continue
            while label in labels:
                labels.remove(label)
                if recorded is not None and (frame, label) in recorded:
                    recorded.remove((frame, label))
            if not labels:
                del plan.extra_fires[frame]


def draw_question_count(natural: int, config: MirapixConfig, rng: random.Random) -> int:
    """Draw how many spoken units a stream keeps out of the ``natural`` number it has.

    A quarter of the streams are sparse (between one and ``thinning_sparse_max`` units, log
    uniform), the others keep most of theirs. Without it, every stream would be dialogue-dominated,
    and the regime of the streaming benchmarks, one instruction and a long silence, would be absent.
    """
    if config.thinning_fraction == 0.0 or natural == 0:
        return natural
    if rng.random() >= config.thinning_fraction:
        return natural
    if rng.random() < config.thinning_sparse_fraction:
        sparse_max = min(config.thinning_sparse_max, natural)
        count = round(math.exp(rng.uniform(0.0, math.log(sparse_max))))
    else:
        count = round(
            natural * rng.betavariate(config.thinning_mild_alpha, config.thinning_mild_beta)
        )
    return min(natural, max(config.thinning_min_questions, count))


def thin_questions(
    schedule: StreamSchedule,
    plan: StreamPlan,
    announce_map: dict[Frame, list[Frame]],
    snapshot: PositionSnapshot,
    config: MirapixConfig,
    rng: random.Random,
) -> None:
    """Remove whole spoken units, of any mode, to reach a sampled number of them.

    Every mode is thinned and not only the proactive one, since thinning the rules alone would make
    a stream more dialogue-dominated. A rule leaves with every fire it planted. A rule is kept when
    another rule's fire lands on its frame, or when a later pass cancelled one of its fires, since
    the plan can then no longer say what it owns. Frames and their pairs stay: a removed unit's text
    stays resident but unscheduled, so that the pair indices of the questions that survive hold. The
    question of a tiled page stays, since the frames spent on the tiles would otherwise be unasked.
    """
    # Inline questions on caption frames are scheduled but never rendered, so they are not units.
    units = [
        question
        for question in schedule.questions
        if not (question.mode == "inline" and question.frame.kind in ("caption", "detection"))
    ]
    target = draw_question_count(len(units), config, rng)
    if target == len(units):
        return
    landmark_frames = {
        frame for landmark in plan.landmarks for frame in (landmark.start, landmark.end)
    }
    referenced_fire_frames = {
        fire_frame
        for owner, fires in plan.fires_for.items()
        for fire_frame, _ in fires
        if fire_frame is not owner
    }

    def withdrawable(frame: Frame) -> bool:
        recorded = Counter(plan.fires_for.get(frame, ()))
        return not any(
            plan.extra_fires.get(fire, []).count(label) < count
            for (fire, label), count in recorded.items()
        )

    eligible = [
        question
        for question in units
        if question.mode != "poll"
        if question.frame.piece_index is None and snapshot.carrier(question.frame) is question.frame
        if question.mode == "proactive" or question.frame not in plan.fires_for
        if question.mode != "proactive"
        or (
            question.frame not in landmark_frames
            and question.frame not in referenced_fire_frames
            and withdrawable(question.frame)
        )
    ]
    for question in rng.sample(eligible, min(len(units) - target, len(eligible))):
        if question.mode == "proactive":
            withdraw_instruction(schedule, plan, announce_map, question.frame)
            continue
        schedule.unschedule(question)
        if question.mode == "retrospective":
            schedule.retrospective_order = [
                frame for frame in schedule.retrospective_order if frame is not question.frame
            ]


def enforce_one_turn_per_tick(
    schedule: StreamSchedule, plan: StreamPlan, snapshot: PositionSnapshot
) -> None:
    """Unschedule what a frame owes beyond one assistant turn.

    Two assistant turns for one image would be the model speaking twice at a single instant. The
    codewords of a frame are said in one turn and are never removed, since the instruction promised
    them. Polls go first, latest first, and then inline questions. Run after thinning, which
    withdraws whole rules, and before the look-backs are placed. A poll put on a piece of a tiled
    page moves to the last piece, which is the one the tick is answered at.
    """
    for frame in snapshot.frames:
        carrier = snapshot.carrier(frame)
        if carrier is frame:
            continue
        for question in [q for q in schedule.by_frame.get(frame, ()) if q.mode == "poll"]:
            carrier.pairs.append(frame.pairs[question.pair_index])
            schedule.move_question(question, carrier, len(carrier.pairs) - 1, None)
    for frame in snapshot.frames:
        turns = tick_turns(frame, schedule, plan)
        surplus = turns.assistant_turns - 1
        for question in (*reversed(turns.polls), *reversed(turns.inline)):
            if surplus <= 0:
                break
            schedule.unschedule(question)
            surplus -= 1


def assign_lookbacks(
    schedule: StreamSchedule,
    plan: StreamPlan,
    snapshot: PositionSnapshot,
    announce_map: dict[Frame, list[Frame]],
    config: MirapixConfig,
    rng: random.Random,
) -> dict[Frame, Frame]:
    """Pick a frame to ask each look-back at, keeping at most one for the end of the stream.

    A look-back asked mid-stream also has to survive everything that comes after it, and the model
    has to keep answering the frames in front of it. Only ``tail_question_fraction`` of the
    streams keep one look-back for the tail. A look-back that finds no free frame is dropped and not
    pushed to the end, which is what a block of questions turns into a cue.

    :return: frame the question is asked at to the subject frame it asks about.
    """
    subjects = snapshot.ordered(schedule.retrospective_order)
    if not subjects:
        return {}
    # Drawn before any placement and uniformly, so which look-back ends up last carries no
    # information.
    tail = rng.choice(subjects) if rng.random() < config.tail_question_fraction else None
    # A frame that already speaks or is told something is left alone, since a second exchange on
    # the same image reads as one answer replacing the other.
    occupied = set(announce_map) | set(plan.extra_fires) | set(plan.user_lines) | plan.protected
    for frame in snapshot.frames:
        turns = tick_turns(frame, schedule, plan)
        # Only the last piece of a tick has been shown by the time the tick is answered. An image
        # pair is never a place for a question, whether or not a family built a clip from it.
        if (
            turns.speaks
            or turns.asks
            or frame.kind == "image_diff"
            or snapshot.carrier(frame) is not frame
        ):
            occupied.add(frame)
    asked_at: dict[Frame, Frame] = {}
    for subject in subjects:
        if subject is tail:
            continue
        # A question about a stretch is in the past once the whole stretch is. Never the final
        # frame: answering there is the tail question by another name.
        question = schedule.frame_question(subject, "retrospective")
        last = subject if question.span_end is None else question.span_end
        earliest = snapshot.index(last) + config.retrospective_min_delay
        candidates = [
            frame
            for frame in snapshot.frames[earliest:-1]
            if frame not in occupied and frame not in asked_at
        ]
        if candidates:
            asked_at[rng.choice(candidates)] = subject
            continue
        schedule.unschedule(question)
        schedule.retrospective_order = [
            frame for frame in schedule.retrospective_order if frame is not subject
        ]
    return asked_at


def exempt_frames_sharing_a_tick(
    schedule: StreamSchedule,
    plan: StreamPlan,
    snapshot: PositionSnapshot,
    lookbacks: dict[Frame, Frame],
) -> None:
    """Take the silences of a tick of several pieces out of the loss, bar the one that decides.

    The pieces of one item arrive as a single rendering, so there is no moment between two of them
    at which the model chooses whether to speak. The frames that carry an assistant turn stay
    supervised, and a tick that says nothing keeps its last frame.
    """
    ticks: dict[int, list[Frame]] = {}
    for frame in snapshot.frames:
        ticks.setdefault(snapshot.tick(frame), []).append(frame)
    for pieces in ticks.values():
        if len(pieces) == 1:
            continue
        speaking = {
            frame
            for frame in pieces
            if tick_turns(frame, schedule, plan, lookbacks.get(frame)).assistant_turns
        }
        supervised = speaking or {pieces[-1]}
        plan.unsupervised_silence.update(frame for frame in pieces if frame not in supervised)
