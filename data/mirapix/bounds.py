"""Bounding a standing instruction to the stretch of the clip it covers.

An instruction that names something specific, a whole caption or a numbered row of a table, is met
by one frame of the stream. Where the stretch is not stated, the obligation runs to the end of the
stream and claims every frame in it. The families that wait for a condition therefore say up front
which stretch their run covers, the waiting frames included, since staying silent through them is
what they teach.

The times are stand-ins until every pass has run, because a later insertion moves the frames they
name, and they are rounded outwards so that the stated stretch contains the frame the answer is due
on.
"""

from collections.abc import Iterable, Sequence

from .plan import StreamContext, StreamPlan
from .stream import Frame
from .wording import expand_wordings, sample_template

# ``{instruction}`` is the family's own instruction, a finished sentence, so every wording either
# ends its own clause with a full stop or hands over on a colon.
CLOSED_WINDOW_TEMPLATES = expand_wordings(
    (
        "{only} the {stretch} of the {clip} from around {start} to around {end} counts here. "
        "{instruction}",
        "The {window} for this is around {start} to around {end}. {instruction}",
        "{watch} the {clip} between around {start} and around {end}. {instruction}",
        "This {holds} from around {start} to around {end}, and not outside it. {instruction}",
        "Ignore anything before around {start} or after around {end}. {instruction}",
        "For the {stretch} of the {clip} running from around {start} to around {end}: {instruction}",
    ),
    only=("Only", "Just"),
    stretch=("stretch", "part", "span"),
    clip=("clip", "stream", "video"),
    window=("window", "span"),
    watch=("Watch", "Follow", "Keep an eye on"),
    holds=("applies", "holds", "is in force"),
)

# For a stretch that runs to the end of the stream, where naming a close would state a boundary the
# stream never reaches. The obligation is still bounded on the left.
OPEN_WINDOW_TEMPLATES = expand_wordings(
    (
        "This {holds} from around {start} {onward}. {instruction}",
        "{watch} the {clip} from around {start} {onward}. {instruction}",
        "Nothing before around {start} counts. {instruction}",
        "From around {start} to the end of the {clip}: {instruction}",
        "The {window} opens around {start} and runs to the end. {instruction}",
    ),
    holds=("applies", "holds", "is in force"),
    watch=("Watch", "Follow", "Keep an eye on"),
    clip=("clip", "stream", "video"),
    window=("window", "span"),
    onward=("onward", "on"),
)


def bound_to_window(
    ctx: StreamContext,
    plan: StreamPlan,
    instruction: str,
    window: Sequence[Frame],
    satisfied_by: Iterable[Frame],
) -> str:
    """State the stretch ``instruction`` applies to, and free the frames outside it.

    :param ctx: context supplying the stream and the generator the wording is drawn with.
    :param plan: plan receiving the time stand-ins and the freed frames.
    :param instruction: the family's own instruction, a finished sentence.
    :param window: the frames the obligation covers, in stream order, first and last included. It
        has to contain every frame the answer is due on.
    :param satisfied_by: every frame of the stream that satisfies the stated condition. Those
        outside ``window`` have their silence left out of the loss, since the instruction no longer
        claims them and demanding silence there would be wrong.
    """
    plan.unsupervised_silence.update(frame for frame in satisfied_by if frame not in set(window))
    start = plan.frame_time(window[0], "down")
    if window[-1] is ctx.stream.frames[-1]:
        return sample_template(ctx.rng, OPEN_WINDOW_TEMPLATES, start=start, instruction=instruction)
    end = plan.frame_time(window[-1], "up")
    return sample_template(
        ctx.rng, CLOSED_WINDOW_TEMPLATES, start=start, end=end, instruction=instruction
    )
