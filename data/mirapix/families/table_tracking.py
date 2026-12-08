"""Track changing values in a visible table and fire when an invented condition becomes true.

A look-back may still be placed inside the inserted run. That is acceptable, since it asks a
question and does not depend on the pixels.

Onset and overtake questions are frame-local: the frame the answer is due on shows every value
their condition names. A delta-since-ask question is not, because the baseline it measures against
is only in the instruction frame, so it is the one shape ``table_tracking_memory_fraction`` selects.
"""

import random
from dataclasses import dataclass, replace

from PIL import Image

from ..config import MirapixConfig
from ..object_motion import moving_background
from ..plan import (
    StreamContext,
    StreamPlan,
    deliver_instruction_at,
    register_family,
    unnamed_source,
)
from ..stream import Frame
from ..table_render import (
    CANVAS,
    DOMAINS,
    Column,
    Domain,
    Table,
    TableStyle,
    fit_font,
    max_step,
    plan_run_layout,
    render_run_frame,
    sample_style,
)
from .support import composite_source

# How tall the table is when it shares the frame with a moving background, and how many rows it then
# carries. Half the canvas with two or three rows leaves each row the space it has at full height,
# so the table is not made less legible by a background, only shorter.
BAND_HEIGHT = CANVAS // 2
BAND_ROWS = (2, 3)
FULL_ROWS = (4, 7)

# Frames before the instruction is given, and after the last moment the condition may come true.
MIN_LEAD_IN = 3
MIN_TRAIL = 4

CODEWORDS = ("movo", "tavi", "nelo", "pika", "zuno", "kefi", "ruma", "beko", "luma", "vori")
ONSET_WORDINGS = (
    "Say {codeword} as soon as {row}'s {column} reaches at least {value}.",
    "When {row}'s {column} gets to {value} or more, say {codeword}.",
    "Tell me {codeword} the moment {row}'s {column} is at least {value}.",
    "Watch {row}'s {column}; say {codeword} once it reaches {value} or higher.",
    "Respond with {codeword} when {row}'s {column} hits {value} or above.",
)
DELTA_WORDINGS = (
    "Say {codeword} when {row}'s {column} has gone up by at least {delta} from where it is now.",
    "Tell me when {row}'s {column} rises by {delta} or more from its current value — say {codeword}.",
    "Once {row}'s {column} is at least {delta} higher than now, respond {codeword}.",
    "Watch {row}'s {column}; after it gains {delta} or more from now, say {codeword}.",
    "Let me know with {codeword} when {row}'s {column} has increased by at least {delta}.",
)
OVERTAKE_WORDINGS = (
    "Let me know the moment {first} moves ahead of {second} in {column}. Say {codeword}.",
    "Say {codeword} as soon as {first}'s {column} exceeds {second}'s.",
    "When {first} overtakes {second} on {column}, respond with {codeword}.",
    "Watch {first} and {second}; say {codeword} when {first} leads in {column}.",
    "Tell me {codeword} the instant {first} goes ahead of {second} by {column}.",
)


@dataclass(frozen=True)
class TableFrame:
    table: Table
    highlight: tuple[int, int] | None


@dataclass(frozen=True)
class Question:
    """What is asked of a table run.

    :param text: the instruction.
    :param codeword: what the model says when the condition holds.
    :param asked_at: index of the frame the instruction is given at.
    :param onset: index of the first frame the condition holds on, or None when it never does.
    """

    text: str
    codeword: str
    asked_at: int
    onset: int | None


@dataclass(frozen=True)
class TableRun:
    style: TableStyle
    frames: tuple[TableFrame, ...]
    question: Question


def _pick_question(
    rng: random.Random,
    domain: Domain,
    frames: tuple[TableFrame, ...],
    asked_at: int,
    memory_fraction: float,
    fires: bool,
) -> Question:
    """Choose one question against an already realised run, firing or not as asked.

    The caller decides whether this run ever fires, and the condition is chosen to match: a
    threshold the row reaches inside the admissible window, or one just above what it ever reaches.
    An attempt that cannot honour that is refused and not quietly answered the other way.

    :param rng: generator of the stream.
    :param domain: the domain supplying the size of the steps of each column.
    :param frames: the realised run, in order.
    :param asked_at: index of the frame the instruction is given at.
    :param memory_fraction: share of the questions that must require memory.
    :param fires: whether the condition must become true inside the run.
    """
    shape = (
        "delta_since_ask" if rng.random() < memory_fraction else rng.choice(("onset", "overtake"))
    )
    table = frames[asked_at].table
    codeword = rng.choice(CODEWORDS)
    if shape == "overtake":
        steps = rng.randint(1, 2)
        candidates = [
            (first, second, column)
            for column in range(len(table.columns))
            for first in range(len(table.values))
            for second in range(len(table.values))
            if first != second
            and 0
            <= int(table.values[second][column]) - int(table.values[first][column])
            <= steps * max_step(domain, table.columns[column].name)
        ]
        candidates_with_onsets = [
            (
                candidate,
                next(
                    (
                        index
                        for index in range(asked_at + 1, len(frames))
                        if int(frames[index].table.values[candidate[0]][candidate[2]])
                        > int(frames[index].table.values[candidate[1]][candidate[2]])
                    ),
                    None,
                ),
            )
            for candidate in candidates
        ]
        last_onset = len(frames) - 1 - MIN_TRAIL
        matching = [
            (candidate, onset)
            for candidate, onset in candidates_with_onsets
            if ((onset is not None and onset <= last_onset) if fires else (onset is None))
        ]
        if not matching:
            raise ValueError("no eligible overtake pair")
        (first, second, column), onset = rng.choice(matching)
        text = rng.choice(OVERTAKE_WORDINGS).format(
            first=table.row_labels[first],
            second=table.row_labels[second],
            column=table.columns[column].name,
            codeword=codeword,
        )
        return Question(text, codeword, asked_at, onset)
    column = rng.randrange(len(table.columns))
    leader = max(range(len(table.values)), key=lambda index: int(table.values[index][column]))
    eligible = [index for index in range(len(table.values)) if index != leader]
    if not eligible:
        raise ValueError("no non-leading row to track")
    row = rng.choice(eligible)
    series = [int(frames[index].table.values[row][column]) for index in range(len(frames))]
    start = series[asked_at]
    step = max_step(domain, table.columns[column].name)
    if fires:
        peak = max(series[asked_at + 1 : len(frames) - MIN_TRAIL])
        if peak <= start:
            raise ValueError("tracked row does not rise in the admissible window")
        threshold = rng.randint(start + 1, peak)
    else:
        final_peak = max(series[asked_at + 1 :])
        threshold = max(final_peak, start) + rng.randint(1, max(1, step))
    wording = ONSET_WORDINGS if shape == "onset" else DELTA_WORDINGS
    onset = next(
        (
            index
            for index in range(asked_at + 1, len(frames))
            if int(frames[index].table.values[row][column]) >= threshold
        ),
        None,
    )
    text = rng.choice(wording).format(
        row=table.row_labels[row],
        column=table.columns[column].name,
        value=threshold,
        delta=threshold - start,
        codeword=codeword,
    )
    return Question(text, codeword, asked_at, onset)


def _widest_table(frames: tuple[TableFrame, ...]) -> Table:
    """A stand-in table holding, in every cell of a column, the widest value that column reaches."""
    first = frames[0].table
    widest = tuple(
        max(
            (
                frame.table.values[row][column]
                for frame in frames
                for row in range(len(first.values))
            ),
            key=lambda value: len(str(value)),
        )
        for column in range(len(first.columns))
    )
    return replace(first, values=tuple(widest for _ in first.values))


def _sample_run(
    rng: random.Random,
    length: int,
    memory_fraction: float,
    never_fire_fraction: float,
    rows: tuple[int, int],
    height: int,
) -> TableRun | None:
    """Sample a table run and the one question asked against it.

    :param rng: generator of the stream.
    :param length: how many frames the run lasts.
    :param memory_fraction: share of the questions that must require memory.
    :param never_fire_fraction: share of the questions whose condition is never met. Drawn once for
        the whole call, so a rejected attempt is retried with the same decision and the realised
        share matches the asked one.
    :param rows: fewest and most data rows. A table sharing the frame with a moving background gets
        fewer, which keeps its glyphs the size they are at full height.
    :param height: the band the table is drawn into.
    :return: None when no attempt out of twenty gave a run that is not degenerate.
    """
    fires = rng.random() >= never_fire_fraction
    for _ in range(20):
        n_rows = rng.randint(*rows)
        domain = rng.choice(DOMAINS)
        row_labels = tuple(rng.sample(domain.row_labels, n_rows))
        order = list(range(len(domain.columns)))
        rng.shuffle(order)
        columns = tuple(
            Column(domain.columns[index][0], True, domain.columns[index][1]) for index in order
        )
        blank = Table(
            domain.title, columns, row_labels, tuple((0,) * len(columns) for _ in row_labels)
        )
        style = sample_style(rng, blank, height=height)
        values = [
            [rng.randint(domain.columns[index][2], domain.columns[index][3]) for index in order]
            for _ in range(n_rows)
        ]
        p = rng.uniform(0.15, 0.45)
        plateau_probability = rng.uniform(0.05, 0.14)
        plateau_left = 0
        highlight_rng = random.Random(rng.getrandbits(64))
        frames: list[TableFrame] = []
        for frame_index in range(length):
            if frame_index and not plateau_left and rng.random() < plateau_probability:
                plateau_left = rng.randint(2, 6)
            if frame_index and plateau_left:
                plateau_left -= 1
            elif frame_index:
                for row in range(n_rows):
                    for column, spec_index in enumerate(order):
                        if rng.random() < p:
                            values[row][column] += rng.choice(domain.columns[spec_index][4])
            highlight_cells = [
                None,
                *[(row, column) for row in range(n_rows) for column in range(len(columns))],
            ]
            highlight = highlight_rng.choice(highlight_cells)
            table = Table(domain.title, columns, row_labels, tuple(tuple(row) for row in values))
            frames.append(TableFrame(table, highlight))
        asked_at = rng.randint(MIN_LEAD_IN, MIN_LEAD_IN + length // 4)
        run = tuple(frames)
        try:
            # Rejected here and not at render time: values grow over a run, so a style that fits
            # frame 0 can fail to fit frame 30 once a column gains a digit.
            fit_font(_widest_table(run), style, CANVAS)
            question = _pick_question(rng, domain, run, asked_at, memory_fraction, fires)
        except ValueError:
            continue
        if question.onset is not None and question.onset > length - 1 - MIN_TRAIL:
            continue
        return TableRun(style, run, question)
    return None


@register_family
class TableTracking:
    ORDER = 95

    def is_active(self, config: MirapixConfig) -> bool:
        return bool(config.table_tracking_fraction)

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        """Insert a run of table frames and hang one tracked instruction on it.

        The run is inserted and not claimed from existing frames. A contiguous stretch of frames
        that may be repainted is rare this late in the order: over 30 streams, 22 of 1200 frames
        were free and the longest run was 3. Inserting contends with nothing.
        """
        config = ctx.config
        if ctx.rng.random() >= config.table_tracking_fraction:
            return
        frames = ctx.stream.frames
        length = ctx.rng.randint(config.table_tracking_min_run, config.table_tracking_max_run)
        # A scene to pan behind the table, taken from a frame that already has a picture, so that the
        # table is not the only thing in the clip that moves.
        scenes: list[Image.Image] | None = None
        behind: Frame | None = None
        if config.table_tracking_moving_background_fraction and (
            ctx.rng.random() < config.table_tracking_moving_background_fraction
        ):
            sources = [frame for frame in frames if frame.image is not None]
            if not sources:
                return
            # The frame and not only its pixels: the run is a drawing laid over this scene and has
            # to say which scene that was.
            behind = ctx.rng.choice(sources)
            assert behind.image is not None
            moved = moving_background(
                ctx.rng, behind.image.convert("RGB"), length, (CANVAS, CANVAS)
            )
            # No fallback to a still: a run drawn without the background it asked for would make the
            # configured share overstate what the corpus holds.
            if moved is None:
                return
            scenes = moved[0]
        band = BAND_HEIGHT if scenes is not None else CANVAS
        run = _sample_run(
            ctx.rng,
            length,
            config.table_tracking_memory_fraction,
            config.table_tracking_never_fire_fraction,
            BAND_ROWS if scenes is not None else FULL_ROWS,
            band,
        )
        if run is None:
            return
        boundaries = [frame for frame in frames if ctx.stream.can_insert_after(frame)]
        if not boundaries:
            return
        name = type(self).__name__
        anchor = ctx.rng.choice(boundaries)
        inserted = ctx.stream.insert_after(anchor, length, kind="caption", owner=name)
        layout = plan_run_layout(_widest_table(run.frames), run.style, CANVAS)
        # One drawn table over the whole run, over a scene where there is one.
        drawn_table = unnamed_source(name, run)
        table = drawn_table if behind is None else composite_source(behind.img_id, drawn_table)
        # The run is one table read over a stretch of time, so no other family may splice into it.
        span = object()
        for index, (frame, table_frame) in enumerate(zip(inserted, run.frames, strict=True)):
            style = replace(run.style, highlight=table_frame.highlight)
            drawn = render_run_frame(table_frame.table, style, layout, height=band)
            if scenes is not None:
                composed = scenes[index].copy()
                composed.paste(drawn, (0, CANVAS - band))
                drawn = composed
            frame.show(drawn, table)
            frame.span = span
            plan.image_dependencies.add(frame)
        question = run.question
        carrier = inserted[question.asked_at]
        plan.instructions[carrier] = question.text
        deliver_instruction_at(plan, carrier, carrier)
        if question.onset is not None:
            onset_frame = inserted[question.onset]
            plan.extra_fires.setdefault(onset_frame, []).append(question.codeword)
            plan.fires_for.setdefault(carrier, []).append((onset_frame, question.codeword))
