"""Ask whether the stream has shown enough to say what followed an image, in the benchmarks' words.

OVO-Bench asks whether the video yet answers a question and takes "Yes" or "No" and nothing else.
The ground truth needs no annotation, because it is a property of the stream: "has enough been
shown to say what happened after X" is "has the frame answering to X been shown, and has anything
followed it", decidable from positions alone.

Two things make it a task and not a clock. The probe position is drawn first, then the label, then
an anchor that realises it. Drawing anchor and probe independently makes "Yes" exactly when the
anchor precedes the probe, so that "Yes iff late" would score 75%. So the probe comes first, among
the positions where both labels can be realised, and on that support the label is a fair coin and
the chance of "Yes" is one half at every position. And the anchor has to name one moment: its
description occurs once in the stream and no family repainted the frame.

The model is never asked what actually followed, so nothing teaches a wrong continuation.
"""

from collections.abc import Sequence

from ..anchors import Anchor, frame_anchors
from ..config import MirapixConfig
from ..plan import StreamContext, StreamPlan, is_announcement_carrier, register_family, tick_turns
from ..stream import PositionSnapshot
from ..wording import expand_wordings

YES = "Yes"
NO = "No"

# One wording is OVO-Bench's own, near verbatim, so that the exact form a benchmark uses is in the
# corpus. The rest is ordinary English, since a bank of benchmark boilerplate would teach the
# boilerplate: the model would answer Yes or No on recognising a paragraph and not on being asked
# whether it has seen enough.
CRR_VERBATIM = (
    "You're responsible of answering questions based on the video content. Decide whether what you "
    'have seen so far provides enough information to say what happened after "{anchor}". Answer '
    'only with "Yes" or "No". Do not include any additional text or explanation in your response.',
)

SUFFICIENCY_TEMPLATES = CRR_VERBATIM + expand_wordings(
    (
        'Do you {have} enough to {say} what {followed} "{anchor}"? {cue}',
        'Can you {say} what {followed} "{anchor}" yet? {cue}',
        'Is there enough so far to {say} what {followed} "{anchor}"? {cue}',
        'Have you seen what you need in order to {say} what {followed} "{anchor}"? {cue}',
        'Is the stream far enough along to {say} what {followed} "{anchor}"? {cue}',
        'Would you be able to {say} what {followed} "{anchor}"? {cue}',
        '{cue} Do you {have} enough to {say} what {followed} "{anchor}"?',
        '{cue} Can you {say} what {followed} "{anchor}" yet?',
        'Thinking about "{anchor}" -- do you {have} enough to {say} what {followed} it? {cue}',
        'About "{anchor}": can you {say} what {followed} it yet? {cue}',
        # No cue at all: the question has to carry the format.
        'Do you {have} enough to {say} what {followed} "{anchor}"?',
        'Is there enough on screen so far to {say} what {followed} "{anchor}"?',
    ),
    have=("have", "have", "yet have"),
    say=("say", "tell me", "describe", "report"),
    followed=("happened after", "came after", "followed", "came next after"),
    cue=(
        'Answer only with "Yes" or "No".',
        'Answer with "Yes" or "No" and nothing else.',
        'Reply "Yes" or "No" only.',
        "Yes or no?",
        "Just yes or no.",
        "Answer in one word: Yes or No.",
        'Respond with "Yes" or "No".',
    ),
)


def _anchors_for(
    label: str, probe: int, anchors: Sequence[Anchor], snapshot: PositionSnapshot
) -> list[Anchor]:
    """The anchors that make ``label`` true for a probe at position ``probe``.

    "Yes" needs the anchor shown and something after it, and the probe frame itself is that
    something, since the question is put on it. "No" needs the anchor not yet finished, so it sits
    at or after the probe. The two partition every pair.
    """
    if label == YES:
        return [anchor for anchor in anchors if anchor.after(snapshot) <= probe]
    return [anchor for anchor in anchors if snapshot.index(anchor.end) >= probe]


@register_family
class SufficiencyProbe:
    # Late: an anchor is quoted by its own words, so every family that repaints pixels has to have
    # run first, or this would quote a description the frame no longer shows.
    ORDER = 96

    def is_active(self, config: MirapixConfig) -> bool:
        return bool(config.sufficiency_probe_fraction)

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        config = ctx.config
        if ctx.rng.random() >= config.sufficiency_probe_fraction:
            return
        snapshot = ctx.stream.positions()
        anchors = frame_anchors(snapshot.frames, plan.instructions)
        if not anchors:
            return
        wanted = ctx.rng.randint(config.sufficiency_probe_min, config.sufficiency_probe_max)
        # The positions where both labels can be realised, and whose frame owes no assistant turn:
        # a probe on a frame that fires or answers its own question would render a second turn at
        # one instant, and every wording demands a bare Yes or No. Filtered before the coin and not
        # after, so that the coin stays fair given the position. An interior piece of a tick is
        # dropped for the same reason, since only the last piece has been shown by the moment the
        # tick is answered.
        eligible = [
            probe
            for probe in range(len(snapshot.frames))
            if _anchors_for(YES, probe, anchors, snapshot)
            and _anchors_for(NO, probe, anchors, snapshot)
            and tick_turns(snapshot.frames[probe], ctx.schedule, plan).assistant_turns == 0
            and not is_announcement_carrier(snapshot.frames[probe], ctx, plan)
            and snapshot.carrier(snapshot.frames[probe]) is snapshot.frames[probe]
        ]
        used: set[int] = set()
        for _ in range(wanted):
            remaining = [probe for probe in eligible if probe not in used]
            if not remaining:
                return
            probe = ctx.rng.choice(remaining)
            label = YES if ctx.rng.random() < 0.5 else NO
            anchor = ctx.rng.choice(_anchors_for(label, probe, anchors, snapshot))
            question = ctx.rng.choice(SUFFICIENCY_TEMPLATES).format(anchor=anchor.phrase)
            ctx.schedule.add_poll(snapshot.frames[probe], question, label)
            used.add(probe)
            # The anchor's pixels are what make the answer true, so nothing may repaint them.
            plan.image_dependencies.update((anchor.start, anchor.end))
