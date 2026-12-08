"""Ask which of two captions the stream showed first, and plant the repeat that makes it hard.

The question is worth asking for one case: when one of the two captions appeared more than once.
The answer then turns on first appearances, so a model answering from the most recent sighting gets
it wrong. The corpus supplies almost none of these, so the family plants its own: one appearance is
added after the other caption's last sighting, which makes the item inverted by construction. A at
5, B at 20, A again at 40, asked after 40: the first order says A and recency says B.

Two shortcuts are closed by drawing rather than by hoping. Whether the repeated caption wins is a
fair coin, so "answer whichever you saw twice" fails, and which caption is named first in the
question is drawn separately. A third arm plants nothing and names two captions seen once, the plain
lookup, so that the task is not always about a repeat.
"""

import random
from dataclasses import dataclass
from itertools import combinations

from ..anchors import caption_sightings, is_self_describing
from ..augment import (
    COLOR_ALTERING_TRANSFORMS,
    IDENTITY_PRESERVING,
    apply_transform,
    mentions_color,
    sample_transform,
)
from ..config import MirapixConfig
from ..plan import (
    StreamContext,
    StreamPlan,
    is_announcement_carrier,
    is_replaceable,
    register_family,
)
from ..stream import Frame, PositionSnapshot
from ..wording import CLIP_WORD, caption_as_clause, expand_wordings, sample_template

# Two captions are two stills, so the referents are named as pictures or not at all, and a
# stretch of the stream that has gone by is a clip.
ORDER_QUESTIONS = expand_wordings(
    (
        'Which did you see first -- "{left}" or "{right}"?',
        'Which of these came first: "{left}" or "{right}"?',
        'Which was shown earlier, "{left}" or "{right}"?',
        'Of "{left}" and "{right}", which appeared first?',
        'Which of "{left}" and "{right}" did you see earlier?',
        'Thinking back over the {clip}, was "{left}" or "{right}" first?',
        'Earlier in the {clip}, which came first -- "{left}" or "{right}"?',
        'What came first in the {clip}, "{left}" or "{right}"?',
        'In the {clip} so far, which of "{left}" and "{right}" came first?',
    ),
    clip=CLIP_WORD,
)


@dataclass(frozen=True)
class _Item:
    """One question and everything its answer rests on.

    :param probe: frame the question is put at.
    :param winner: the caption seen first, as its own frame states it, which is the answer.
    :param loser: the other caption, as its own frame states it.
    :param depends: every frame whose pixels the answer rests on.
    """

    probe: Frame
    winner: str
    loser: str
    depends: tuple[Frame, ...]


def _plant(rng: random.Random, frame: Frame, source: Frame) -> None:
    """Fill an inserted frame so that it is another sighting of ``source``'s caption.

    An identity preserving transform rather than the same pixels, so the two sightings cannot be
    matched by byte equality. Colour altering transforms are left out when the caption names one.
    """
    exclude = COLOR_ALTERING_TRANSFORMS if mentions_color(source.pairs[0][0]) else ()
    transform = sample_transform(rng, allowed=IDENTITY_PRESERVING, exclude=exclude)
    frame.show(apply_transform(source.image, transform), source.img_id)
    frame.pairs = [source.pairs[0]]


@register_family
class CaptionOrder:
    """Which of two captions came first, asked where a repeat makes recency the wrong answer.

    Late in the order, when more of the stream has settled and more captions are nameable. Nothing a
    later family does can break the answer, since every sighting named becomes an image dependency.
    """

    ORDER = 96

    def is_active(self, config: MirapixConfig) -> bool:
        return bool(config.caption_order_fraction)

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        config = ctx.config
        if ctx.rng.random() >= config.caption_order_fraction:
            return
        wanted = ctx.rng.randint(config.caption_order_min_probes, config.caption_order_max_probes)
        used: set[Frame] = set()
        for _ in range(wanted):
            # Rebuilt per question, since the previous one repainted a frame.
            snapshot = ctx.stream.positions()
            item = self._draw(ctx, plan, snapshot, used)
            if item is None:
                return
            self._commit(ctx, plan, item)
            used.add(item.probe)

    def _candidates(
        self, ctx: StreamContext, plan: StreamPlan, snapshot: PositionSnapshot
    ) -> dict[str, list[Frame]]:
        """The descriptions this family may name, with every frame that showed them.

        A caption may be named, and a second frame carrying it planted, when every sighting of it
        shows what it says, is free to repaint, and has an image. Planting another sighting would
        otherwise falsify a construction that counts appearances or completes an order.
        """
        return {
            text: seen
            for text, seen in caption_sightings(snapshot.frames).items()
            if all(
                is_self_describing(frame)
                and is_replaceable(frame, ctx, plan)
                and frame.image is not None
                for frame in seen
            )
        }

    def _draw(
        self, ctx: StreamContext, plan: StreamPlan, snapshot: PositionSnapshot, used: set[Frame]
    ) -> _Item | None:
        """One question, or None when the stream cannot realise the arm that was drawn.

        The arm and the coin on which side wins are drawn before the captions, so neither depends
        on what the stream happened to offer. Declining rather than falling back to the other arm
        keeps the coin fair.
        """
        candidates = self._candidates(ctx, plan, snapshot)
        if len(candidates) < 2:
            return None
        plant_repeat = ctx.rng.random() < ctx.config.caption_order_repeat_fraction
        repeat_wins = ctx.rng.random() < 0.5
        pairs = list(combinations(sorted(candidates), 2))
        ctx.rng.shuffle(pairs)
        for left, right in pairs:
            first, second = (
                (left, right)
                if snapshot.index(candidates[left][0]) < snapshot.index(candidates[right][0])
                else (right, left)
            )
            latest = max(
                snapshot.index(candidates[first][-1]), snapshot.index(candidates[second][-1])
            )
            if plant_repeat:
                item = self._repeated(
                    ctx, plan, candidates, snapshot, used, first, second, latest, repeat_wins
                )
            else:
                probe = self._probe(ctx.rng, ctx, plan, snapshot, latest, used)
                item = None if probe is None else self._item(candidates, probe, first, second)
            if item is not None:
                return item
        return None

    @staticmethod
    def _item(
        candidates: dict[str, list[Frame]],
        probe: Frame,
        first: str,
        second: str,
        planted: Frame | None = None,
    ) -> _Item:
        depends: tuple[Frame, ...] = (*candidates[first], *candidates[second])
        if planted is not None:
            depends += (planted,)
        return _Item(
            probe, candidates[first][0].pairs[0][0], candidates[second][0].pairs[0][0], depends
        )

    def _repeated(
        self,
        ctx: StreamContext,
        plan: StreamPlan,
        candidates: dict[str, list[Frame]],
        snapshot: PositionSnapshot,
        used: set[Frame],
        first: str,
        second: str,
        latest: int,
        repeat_wins: bool,
    ) -> _Item | None:
        """The planting arm: one caption shown again, after the last sighting of both.

        A repeat cannot move a first sighting, so the answer stays the caption seen first, while
        the most recent reading now names the other one. With ``repeat_wins`` the repeated caption
        is also the answer and the two readings disagree. Without it the repeated caption loses and
        they agree, which stops "answer whichever you saw twice" from working.

        The sighting is a frame inserted after an existing one. Repainting a free caption frame
        would delete whatever caption it carried, possibly a sighting the answer rests on.
        """
        repeated = first if repeat_wins else second
        # The last frame is out: the question is put at a frame after the new sighting.
        anchors = [
            frame
            for frame in snapshot.frames[latest + 1 : -1]
            if ctx.stream.can_insert_after(frame)
        ]
        if not anchors:
            return None
        anchor = ctx.rng.choice(anchors)
        # Checked before inserting, since an insertion cannot be taken back. The stream's last
        # tick is out for the reason given in :meth:`_probe`.
        last_tick = snapshot.tick(snapshot.frames[-1])
        room = [
            frame
            for frame in snapshot.after(anchor)
            if frame not in used
            and not is_announcement_carrier(frame, ctx, plan)
            and snapshot.tick(frame) < last_tick
        ]
        if not room:
            return None
        (planted,) = ctx.stream.insert_after(anchor, 1, kind="caption", owner=CaptionOrder.__name__)
        _plant(ctx.rng, planted, candidates[repeated][0])
        return self._item(candidates, ctx.rng.choice(room), first, second, planted)

    def _probe(
        self,
        rng: random.Random,
        ctx: StreamContext,
        plan: StreamPlan,
        snapshot: PositionSnapshot,
        after: int,
        used: set[Frame],
    ) -> Frame | None:
        """A frame to put the question at, strictly past every sighting the answer rests on.

        Drawn uniformly over the rest of the stream. An interior piece of a tick is left out, since
        only the last piece has been shown when the tick is answered, and so is the final frame: a
        question there is the tail question by another name.
        """
        room = [
            frame
            for frame in snapshot.frames[after + 1 : -1]
            if frame not in used
            and not is_announcement_carrier(frame, ctx, plan)
            and snapshot.carrier(frame) is frame
        ]
        return rng.choice(room) if room else None

    def _commit(self, ctx: StreamContext, plan: StreamPlan, item: _Item) -> None:
        """Put the question, and hold every frame the answer rests on."""
        winner = caption_as_clause(item.winner)
        loser = caption_as_clause(item.loser)
        # Which caption is named first is drawn here and nowhere else: with the answer always on
        # one side, "answer the one named first" would settle every item.
        left, right = (winner, loser) if ctx.rng.random() < 0.5 else (loser, winner)
        question = sample_template(ctx.rng, ORDER_QUESTIONS, left=left, right=right)
        ctx.schedule.add_poll(item.probe, question, winner[:1].upper() + winner[1:] + ".")
        plan.image_dependencies.update(item.depends)
