"""The stream builder: image-text datasets in, synthetic image streams with dialogues out."""

import random
from collections.abc import Sequence

from .blocks import run_families
from .config import MirapixConfig
from .landmarks import publish_caption_landmarks
from .mcq import parse_multiple_choice, render_mcq_layout
from .passes import (
    assign_lookbacks,
    assign_midstream,
    assign_quoted_literals,
    assign_spoken_emissions,
    assign_unnamed_conditions,
    drop_duplicate_rules,
    drop_fires_before_delivery,
    drop_undescribed_rules,
    enforce_one_turn_per_tick,
    exempt_frames_sharing_a_tick,
    settle_unclaimed_pairs,
    thin_questions,
)
from .plan import StreamContext, StreamPlan, active_families, resolve_frame_times
from .render import render_stream
from .sample import StreamSample
from .schedule import assign_schedule
from .sources import Source
from .sources.finevision import DOCUMENT_SUBSETS
from .stream import Frame, Stream
from .wording import SYSTEM_PROMPTS

#: The kinds of the sources that only a family reads, with their own interface instead of rows
BANK_KINDS = ("regions", "cutouts")


class MirapixDataset:
    """Stitch rows of image-text datasets into synthetic image streams with dialogues.

    A stream is a pure function of ``(seed, epoch, index)``: reproducible, and an index revisited
    in a later epoch gives a different stream.

    :param sources: the datasets the frames are drawn from, question answering and caption ones.
    :param config: the stream configuration.
    :param seed: base seed of the dataset.
    """

    def __init__(
        self, sources: Sequence[Source], config: MirapixConfig | None = None, seed: int = 0
    ) -> None:
        self.sources = list(sources)
        self.config = config or MirapixConfig()
        self.seed = seed
        self.epoch = 0
        self.families = active_families(self.config)
        self._lengths = [len(source) for source in self.sources]
        # The draw is weighted by size. Documents and the like are drawn less, and a down-weighted
        # source still gives each of its rows a chance, see `_draw_from`.
        self._weighted_lengths = [
            int(length * self._weight(source))
            for source, length in zip(self.sources, self._lengths)
        ]
        self._captions = [i for i, source in enumerate(self.sources) if source.kind == "caption"]
        self._questions = [i for i, source in enumerate(self.sources) if source.kind == "qa"]
        self._detections = [
            i for i, source in enumerate(self.sources) if source.kind == "detection"
        ]
        self._image_pairs = [
            i for i, source in enumerate(self.sources) if source.kind == "image_diff"
        ]

    def _weight(self, source: Source) -> float:
        document = self.config.document_subset_weight if source.name in DOCUMENT_SUBSETS else 1.0
        return document * self.config.subset_weights.get(source.name or "", 1.0)

    def __len__(self) -> int:
        # The banks that only a family reads (Sherlock regions, PIN cut-outs) are not counted.
        rows = sum(
            length
            for source, length in zip(self.sources, self._lengths)
            if source.kind not in BANK_KINDS
        )
        return max(1, rows // self.config.frames_per_stream)

    def set_epoch(self, epoch: int) -> None:
        """Draw every stream anew for a new pass over the data."""
        self.epoch = epoch

    def _draw_from(self, children: list[int], rng: random.Random) -> tuple[int, int]:
        """Draw one row from a category, weighted by the size of each source."""
        offset = rng.randrange(sum(self._weighted_lengths[index] for index in children))
        for index in children:
            weighted = self._weighted_lengths[index]
            if offset < weighted:
                length = self._lengths[index]
                # A down-weighted source is visited less often, but all of its rows stay reachable.
                return index, offset if weighted == length else rng.randrange(length)
            offset -= weighted
        raise AssertionError("failed to draw a row")

    def _draw_frame(self, rng: random.Random) -> Frame:
        if self._image_pairs and rng.random() < self.config.image_diff_source_fraction:
            # A pair is one moment shown twice, so it is taken as it is and not walked past.
            index, row_index = self._draw_from(self._image_pairs, rng)
            row = self.sources[index][row_index]
        else:
            if self._detections and rng.random() < self.config.detection_fraction:
                children = self._detections
            else:
                use_caption = bool(self._captions) and rng.random() < self.config.caption_fraction
                children = self._captions if use_caption else self._questions
            index, row_index = self._draw_from(children, rng)
            source = self.sources[index]
            # Walk on from the drawn row to the first one that can be a frame: it shows one moment,
            # so a row of several images (unanswerable by position) is skipped, not truncated.
            for step in range(len(source)):
                row = source[(row_index + step) % len(source)]
                if row is not None and len(row.images) <= 1:
                    break
            else:
                raise ValueError(f"source {source.name} has no row that can be a frame")
        pairs = list(row.pairs)
        if row.kind == "qa":
            for position, (question, answer) in enumerate(pairs):
                choice = parse_multiple_choice(question, answer)
                if choice is None or rng.random() >= self.config.mcq_layout_fraction:
                    continue
                pairs[position] = (render_mcq_layout(choice, rng), chr(ord("A") + choice.gold))
        image = row.images[0] if row.images else None
        edited = row.images[1] if len(row.images) > 1 else None
        return Frame(
            image, pairs, row.kind, row.img_id, None, row.describable, row.annotations, edited
        )

    def __getitem__(self, index: int) -> StreamSample:
        """Build one stream."""
        seed = f"{self.seed}:{self.epoch}:{index}"
        config = self.config
        rng = random.Random(seed)
        frames = [self._draw_frame(rng) for _ in range(config.frames_per_stream)]
        # One stream plays at one speed, drawn once.
        seconds_per_frame = config.seconds_per_frame / rng.choice(config.speed_choices)
        stream = Stream(frames, seconds_per_frame)

        schedule = assign_schedule(
            stream,
            rng,
            config.proactive_fraction,
            config.retrospective_fraction,
            config.schedule_margin,
            config.max_answer_chars,
        )
        midstream, announce_map = assign_midstream(schedule, stream, config, rng)
        plan = StreamPlan()
        ctx = StreamContext(
            stream, schedule, config, rng, self.sources, announce_map, self._draw_from
        )
        run_families(ctx, plan, self.families)
        settle_unclaimed_pairs(stream, schedule, announce_map)
        drop_undescribed_rules(plan, schedule, announce_map, stream)
        drop_duplicate_rules(schedule, plan, announce_map, stream)
        assign_unnamed_conditions(schedule, plan, ctx)
        assign_quoted_literals(schedule, plan, ctx)
        assign_spoken_emissions(schedule, plan, ctx)
        publish_caption_landmarks(stream, schedule, plan)
        # Only now are the positions of the frames final, so text naming a time is filled in here.
        resolve_frame_times(plan, stream)
        # A family can insist its instruction is given at a particular frame, which takes it out of
        # the preamble and out of every other carrier.
        for target, carrier in plan.deliver_at.items():
            for other, announced in list(announce_map.items()):
                if other is not carrier and target in announced:
                    remaining = [frame for frame in announced if frame is not target]
                    if remaining:
                        announce_map[other] = remaining
                    else:
                        del announce_map[other]
            if target not in announce_map.get(carrier, ()):
                announce_map.setdefault(carrier, []).append(target)
        snapshot = stream.positions()
        drop_fires_before_delivery(schedule, plan, announce_map, snapshot)
        thin_questions(schedule, plan, announce_map, snapshot, config, rng)
        enforce_one_turn_per_tick(schedule, plan, snapshot)
        lookbacks = assign_lookbacks(schedule, plan, snapshot, announce_map, config, rng)
        exempt_frames_sharing_a_tick(schedule, plan, snapshot, lookbacks)
        return render_stream(
            stream,
            schedule,
            plan,
            announce_map,
            midstream,
            lookbacks,
            self._system_prompt(seed),
            rng,
        )

    def _system_prompt(self, seed: str) -> str | None:
        """The system prompt of a stream, drawn from the pool with its own generator."""
        rng = random.Random(f"{seed}:system_prompt")
        if rng.random() < self.config.no_system_prompt_fraction:
            return None
        return rng.choice(SYSTEM_PROMPTS)
