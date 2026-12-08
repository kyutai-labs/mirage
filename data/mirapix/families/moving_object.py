"""Splice a clip of inserted objects moving over one scene, and ask about the named one.

Every other family presents an event as an unrelated still swapped into the stream, so "the moment
something happens" is only a frame index. This family renders a continuous clip: a cut-out object
travels over the frame that was already there, and the question is about its path.

Two shapes, both grounded in the geometry that was measured and not in what the sampler intended:

* ARRIVAL, proactive: a region is outlined on the first frame of the clip and the instruction names
  it. The codeword is owed on the first frame where the object is wholly inside. The object is on
  screen throughout, so the event is arrival at a place and not the appearance of a paste, and
  every earlier frame of the clip is one the model must stay silent through.
* CROSSING, retrospective: how many times the named object passed through view, asked after the
  clip. The answer is a count resolved where the question lands, so it is right whether it is put
  mid-stream or at the end.

Distractor objects travel alongside the named one with different numbers of passes. They stop "the
thing that does not belong" from answering a question about a named object.
"""

from enum import Enum, auto

from PIL import Image, ImageDraw

from ..config import MirapixConfig
from ..object_motion import (
    ARRIVAL_SCALE,
    ObjectTrack,
    max_crossings_for,
    moving_background,
    object_size,
    render_trajectory,
    sample_arrival_trajectory,
    sample_crossing_trajectory,
    sample_target_region,
    tells_apart,
)
from ..plan import (
    StreamContext,
    StreamPlan,
    deliver_instruction_at,
    fire_at,
    is_replaceable,
    register_family,
)
from ..sources.pin import Cutout, PinCutouts
from ..stream import Frame
from ..wording import sample_template
from .support import weighted_choice

ARRIVAL_TEMPLATES = (
    "A box is outlined on the frame at {time}. Tell me when the {phrase} is completely inside that "
    "box; output {label}.",
    "Watch the {phrase}. The moment it sits entirely within the outlined box from {time}, output "
    "{label}.",
    "The frame at {time} has a box drawn on it. Output {label} once the {phrase} has moved fully "
    "into it.",
    "Keep an eye on the {phrase} and the box marked at {time}; when the {phrase} is wholly inside "
    "the box, respond with {label}.",
    "Output {label} at the moment the {phrase} lies completely within the box outlined at {time}.",
)

CROSSING_QUESTIONS = (
    "How many times did the {phrase} pass through the view?",
    "How many separate times did you see the {phrase} cross the frame?",
    "Count the passes the {phrase} made through the view -- how many were there?",
    "Over that clip, how many times did the {phrase} come into view?",
)

# The outline is drawn thick enough to survive the downscaling of a frame.
REGION_OUTLINE = (255, 210, 0)
REGION_WIDTH = 5


class Variant(Enum):
    ARRIVAL = auto()
    CROSSING = auto()


@register_family
class MovingObject:
    ORDER = 80

    def fraction(self, config: MirapixConfig) -> float:
        return config.moving_object_fraction

    def is_active(self, config: MirapixConfig) -> bool:
        return bool(self.fraction(config))

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None:
        config = ctx.config
        bank = ctx.source(PinCutouts)
        # A clip owns a contiguous stretch, so it starts from a frame nothing else depends on. One
        # pool serves both arms and the arm decides what it needs.
        anchors = [
            frame
            for frame in ctx.stream.frames
            if frame.kind == "caption"
            and frame.image is not None
            and (frame in ctx.schedule.labels or is_replaceable(frame, ctx, plan))
        ]
        built = 0
        for anchor in anchors:
            # A clip is a dozen frames or more, so an unbounded count would decide how long a stream
            # is. The cap is on built clips, not on attempts.
            if built >= config.moving_object_max_clips:
                return
            if anchor.owner is not None:
                continue
            variant = weighted_choice(
                ctx.rng,
                (
                    (Variant.ARRIVAL, config.moving_object_arrival_fraction),
                    (Variant.CROSSING, 1 - config.moving_object_arrival_fraction),
                ),
            )
            # Arrival owes a codeword, so it needs a frame the schedule already made proactive.
            if (variant is Variant.ARRIVAL) != (anchor in ctx.schedule.labels):
                continue
            assert anchor.image is not None
            background = anchor.image.convert("RGB")
            length = ctx.rng.randint(
                config.moving_object_min_frames, config.moving_object_max_frames
            )
            never = ctx.rng.random() < config.moving_object_never_fraction
            if self._build(ctx, plan, bank, anchor, background, length, variant, never):
                built += 1

    def _build(
        self,
        ctx: StreamContext,
        plan: StreamPlan,
        bank: PinCutouts,
        anchor: Frame,
        background: Image.Image,
        length: int,
        variant: Variant,
        never: bool,
    ) -> bool:
        """Render one clip and attach its question, or leave the stream untouched.

        :param anchor: frame the clip starts at, which becomes its first frame.
        :param background: scene the clip plays over.
        :param length: number of frames of the clip.
        :param never: whether this is the arm where the event never happens.
        :return: whether a clip was built.
        """
        config = ctx.config
        size = background.size
        scenes: list[Image.Image] | None = None
        target = bank.sample(ctx.rng)
        spoken = frozenset({target.phrase})

        if variant is Variant.ARRIVAL:
            # The region is sized around the object at the largest scale of its path.
            box = sample_target_region(
                ctx.rng, size, object_size(target.image, size, ARRIVAL_SCALE[1])
            )
            # Resample until the path does what the arm asks: a near miss can still end up inside,
            # and an approach can fail to arrive. A clip dropped for that would be a negative the
            # corpus never sees.
            for _ in range(8):
                path = sample_arrival_trajectory(
                    ctx.rng, target.image, size, length, box=box, reaches=not never
                )
                arrival = path.arrival(box)
                # Frame 0 delivers the instruction, so an object already inside would owe a
                # codeword before the model was told to say it.
                if (never and arrival is None) or (not never and arrival):
                    break
            else:
                return False
        else:
            box = None
            arrival = None
            # Only this arm. The arrival arm outlines a box on the first frame, which has to read as
            # part of the scene, and a scene panning under a fixed box would make the answer depend on
            # where the camera pointed. The crossing arm names no place.
            windows = None
            if config.moving_object_moving_background_fraction and (
                ctx.rng.random() < config.moving_object_moving_background_fraction
            ):
                moved = moving_background(ctx.rng, background, length, size)
                if moved is None:
                    return False
                scenes, windows = moved
            # A pass needs four frames of clip, so what a short clip can hold bounds the request.
            allowed = min(config.moving_object_max_crossings, max_crossings_for(length))
            if not allowed:
                return False
            requested = 0 if never else ctx.rng.randint(1, allowed)
            path = sample_crossing_trajectory(
                ctx.rng, target.image, size, length, crossings=requested, windows=windows
            )
            if path.crossings != requested:
                return False

        extras = self._distractors(ctx, bank, size, length, target.image, path, spoken)
        if not ctx.stream.can_insert_after(anchor):
            return False
        # Claimed only now: everything above can still bail out, and a frame left owned by a clip
        # that was never built would be excluded from every other family for nothing.
        name = type(self).__name__
        anchor.owner = name
        frames = ctx.stream.run(anchor, length, kind="caption", owner=name)
        rendered = render_trajectory(
            background if scenes is None else scenes,
            target.image,
            path,
            ctx.rng,
            [(cutout.image, track) for cutout, track in extras],
        )
        if box is not None:
            rendered[0] = self._outline(rendered[0], box)
        # The clip is one stretch of time, so no other family may splice into it.
        span = object()
        for frame, image in zip(frames, rendered):
            # Objects crossing a photograph are contents of that scene, not scenes of their own.
            frame.show(image, anchor.img_id)
            frame.owner = name
            frame.span = span
            # The anchor keeps its pairs, since a question the schedule already put on it indexes
            # into them. The frames inserted after it have none, and none may be described: their
            # pixels are the clip's, not the caption's.
            if frame is not anchor:
                frame.describable = False

        if variant is Variant.ARRIVAL:
            assert box is not None
            self._attach_arrival(ctx, plan, anchor, frames, target.phrase, arrival, path, box)
        else:
            self._attach_crossing(ctx, plan, frames, path, target.phrase)
        plan.earliest_event[anchor] = frames[0]
        plan.image_dependencies.update(frames)
        return True

    @staticmethod
    def _outline(frame: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
        marked = frame.copy()
        ImageDraw.Draw(marked).rectangle(box, outline=REGION_OUTLINE, width=REGION_WIDTH)
        return marked

    def _distractors(
        self,
        ctx: StreamContext,
        bank: PinCutouts,
        size: tuple[int, int],
        length: int,
        target: Image.Image,
        target_path: ObjectTrack,
        spoken: frozenset[str],
    ) -> list[tuple[Cutout, ObjectTrack]]:
        """Unnamed objects travelling alongside, each with a different number of passes.

        A distractor that crosses as often as the named object makes the right answer available
        from the wrong object. It must also look different: different names are not enough when two
        objects are the same brown blob at frame scale, so the colours have to differ too.
        """
        taken = {target_path.crossings}
        chosen: list[tuple[Cutout, ObjectTrack]] = []
        names = set(spoken)
        for _ in range(ctx.rng.randint(0, ctx.config.moving_object_max_distractors)):
            cutout = bank.sample(ctx.rng, exclude=frozenset(names))
            if not all(
                tells_apart(cutout.image, other)
                for other in (target, *[one.image for one, _ in chosen])
            ):
                continue
            options = [
                count
                for count in range(
                    0, min(ctx.config.moving_object_max_crossings, max_crossings_for(length)) + 1
                )
                if count not in taken
            ]
            if not options:
                break
            wanted = ctx.rng.choice(options)
            path = sample_crossing_trajectory(ctx.rng, cutout.image, size, length, crossings=wanted)
            if path.crossings in taken:
                continue
            taken.add(path.crossings)
            names.add(cutout.phrase)
            chosen.append((cutout, path))
        return chosen

    def _attach_arrival(
        self,
        ctx: StreamContext,
        plan: StreamPlan,
        anchor: Frame,
        frames: list[Frame],
        phrase: str,
        arrival: int | None,
        path: ObjectTrack,
        box: tuple[int, int, int, int],
    ) -> None:
        """Attach the arrival instruction and its fire.

        :param arrival: index of the first frame the object is wholly inside the region on, or None
            when it never arrives.
        :param path: realised trajectory of the named object.
        :param box: the outlined region, xyxy.
        """
        label = ctx.schedule.labels[anchor]
        plan.instructions[anchor] = sample_template(
            ctx.rng,
            ARRIVAL_TEMPLATES,
            phrase=phrase,
            time=plan.frame_time(frames[0]),
            label=label,
        )
        # The instruction names a box that only exists once the clip starts, so it cannot be hoisted
        # into the preamble. It is given at the frame that shows the box.
        deliver_instruction_at(plan, anchor, frames[0])
        fire_at(plan, anchor, label, [] if arrival is None else [frames[arrival]])
        # The object slides in continuously, so it passes through being all but inside the region.
        # A frame where it is 95% in is one no viewer would call "not there yet", so those frames
        # are left out of the loss. Both arms, or the band would predict the fire.
        plan.unsupervised_silence.update(
            frames[index]
            for index in path.ambiguous_frames(box, ctx.config.moving_object_arrival_band_margin)
            if arrival is None or index < arrival
        )

    def _attach_crossing(
        self,
        ctx: StreamContext,
        plan: StreamPlan,
        frames: list[Frame],
        path: ObjectTrack,
        phrase: str,
    ) -> None:
        # One frame per pass, the frame it began on. The count stand-in counts how many have been
        # shown by the moment the question is put, which is the number of passes so far however
        # late the look-back lands.
        count = plan.appearances_by_now([frames[start] for start, _ in path.episodes])
        ctx.schedule.add_retrospective(
            frames[0],
            sample_template(ctx.rng, CROSSING_QUESTIONS, phrase=phrase),
            f"{count}.",
            span_end=frames[-1],
        )
