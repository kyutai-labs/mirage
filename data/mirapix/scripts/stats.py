"""Statistics of MIRAPIX streams as the paper's phase 1 mixture builds them.

Builds the dataset of ``mirage.train.sources.build("mirapix", RECIPES["phase1"](backbone))`` from
``$MIRAGE_DATA`` and prints, over the first streams, the frames, the events of each family, the
questions by horizon before and after thinning, the standing instructions each family writes, and
the final dialogue of the streams.

    MIRAGE_DATA=DATA python -m data.mirapix.scripts.stats [--streams=300] [--backbone=qwen3_5_0_8b]
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import fire

import data.mirapix.dataset as mirapix_dataset
from mirage.train.recipes import RECIPES
from mirage.train.sources import build


@dataclass
class Trace:
    """What the families and the schedule did in the stream being built.

    :param core: questions by horizon, and frames, after the core schedule and before the families.
    :param family: frames, questions and ``rules`` added by each family, in the stream being built.
        A rule is a frame that gets a new standing instruction from the family (net of the ones it
        drops again), for a proactive question of the core schedule, which is why the families
        that only claim such questions add no question.
    :param final: questions by horizon once thinning and the look-back placement are done.
    :param sources: sources of the rows drawn in the stream being built.
    """

    core: Counter = field(default_factory=Counter)
    family: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    final: Counter = field(default_factory=Counter)
    sources: Counter = field(default_factory=Counter)


HORIZONS = ("current", "look-back", "proactive")
HORIZON = {
    "inline": "current",
    "poll": "current",
    "retrospective": "look-back",
    "proactive": "proactive",
}


def questions_by_horizon(questions) -> Counter:
    """The questions counted by their horizon."""
    return Counter(HORIZON[q.mode] for q in questions)


def rule_frames(plan) -> set:
    """The frames whose standing instruction a family has written."""
    return set(plan.instructions) | set(plan.grid_cells)


def trace_families(dataset: mirapix_dataset.MirapixDataset, trace: Trace) -> None:
    """Record, for every family, the frames, questions and rules it adds to the stream."""
    run_families = mirapix_dataset.run_families

    def traced_run(ctx, plan, families):
        trace.core = questions_by_horizon(ctx.schedule.questions)
        trace.core["frames"] = len(ctx.stream.frames)
        run_families(ctx, plan, families)

    mirapix_dataset.run_families = traced_run
    render_stream = mirapix_dataset.render_stream

    def traced_render(stream, schedule, *args):
        trace.final = questions_by_horizon(schedule.questions)
        return render_stream(stream, schedule, *args)

    mirapix_dataset.render_stream = traced_render
    for family in dataset.families:
        apply = family.apply
        name = type(family).__name__

        def traced_apply(ctx, plan, apply=apply, name=name):
            frames = len(ctx.stream.frames)
            questions = questions_by_horizon(ctx.schedule.questions)
            rules = rule_frames(plan)
            apply(ctx, plan)
            added = questions_by_horizon(ctx.schedule.questions) - questions
            added["frames"] = len(ctx.stream.frames) - frames
            added["rules"] = len(rule_frames(plan) - rules)
            trace.family[name] += added

        family.apply = traced_apply


def trace_sources(dataset: mirapix_dataset.MirapixDataset, trace: Trace) -> None:
    """Record the source of every row drawn."""
    draw = dataset._draw_from

    def traced_draw(children, rng):
        index, row = draw(children, rng)
        trace.sources[dataset.sources[index].name or dataset.sources[index].kind] += 1
        return index, row

    dataset._draw_from = traced_draw


def quantile(values, share: float):
    """The value at a share of the sorted values, without interpolation."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * (len(ordered) - 1)))]


def main(streams: int = 300, backbone: str = "qwen3_5_0_8b") -> None:
    """Print the statistics of the first streams.

    :param streams: how many streams to build, from index 0.
    :param backbone: the backbone whose phase 1 recipe gives the dataset.
    """
    dataset = build("mirapix", RECIPES["phase1"](backbone))
    core_dataset = dataset.dataset
    trace = Trace()
    trace_families(core_dataset, trace)
    trace_sources(core_dataset, trace)

    frames, seconds, cadence = [], [], []
    core, final, family_streams = Counter(), Counter(), Counter()
    family_totals: dict[str, Counter] = defaultdict(Counter)
    source_rows = Counter()
    user_turns, words, silent, speak = 0, [], 0, 0
    preambles = 0
    systems = 0
    per_stream_sources = []
    for index in range(streams):
        trace.family.clear()
        trace.sources.clear()
        sample = core_dataset[index]
        frames.append(len(sample.frames))
        seconds.append(sample.frames[-1].time)
        cadence.append(sample.frames[1].time - sample.frames[0].time)
        core.update(trace.core)
        final.update(trace.final)
        for name, counts in trace.family.items():
            if any(counts[k] for k in ("frames", "rules", *HORIZONS)):
                family_streams[name] += 1
                family_totals[name] += counts
        per_stream_sources.append(len(trace.sources))
        source_rows.update(trace.sources)
        preambles += sample.preamble is not None
        systems += sample.system_prompt is not None
        for frame in sample.frames:
            for turn in frame.turns:
                if turn.role == "user":
                    user_turns += 1
                elif not turn.text:
                    silent += turn.supervised
                else:
                    speak += turn.supervised
                    words.append(len(turn.text.split()))
    total = streams
    print(f"streams {total}, dataset length {len(core_dataset)}")
    print(
        f"frames per stream: mean {sum(frames) / total:.1f}, median {quantile(frames, 0.5)}, "
        f"p10 {quantile(frames, 0.1)}, p90 {quantile(frames, 0.9)}"
    )
    print(f"duration s: mean {sum(seconds) / total:.1f}, median {quantile(seconds, 0.5):.1f}")
    print(f"seconds per frame: median {quantile(cadence, 0.5):.3f}")
    print(f"with system prompt {systems / total:.3f}, with preamble {preambles / total:.3f}")
    print(
        "core questions per stream (before families and thinning): "
        + ", ".join(f"{h} {core[h] / total:.2f}" for h in HORIZONS)
    )
    print(
        "questions per stream after thinning: "
        + ", ".join(f"{h} {final[h] / total:.2f}" for h in HORIZONS)
    )
    print(f"core frames per stream: {core['frames'] / total:.1f}")
    print(
        "family  streams-with  frames  current  look-back  proactive  rules  "
        "(per stream that has it)"
    )
    for name in sorted(family_streams):
        n = family_streams[name]
        t = family_totals[name]
        print(
            f"{name} {n / total:.3f} {t['frames'] / n:.1f} {t['current'] / n:.2f} "
            f"{t['look-back'] / n:.2f} {t['proactive'] / n:.2f} {t['rules'] / n:.2f}"
        )
    print(f"user turns per stream {user_turns / total:.1f}")
    print(
        f"supervised silences share {silent / max(1, silent + speak):.3f} "
        f"(silences {silent}, replies {speak})"
    )
    print(f"words per reply: mean {sum(words) / len(words):.1f}, median {quantile(words, 0.5)}")
    print(f"distinct sources per stream: mean {sum(per_stream_sources) / total:.1f}")
    print(
        f"distinct sources drawn: {len(source_rows)}; rows drawn by source, top 15: "
        + ", ".join(f"{name} {count}" for name, count in source_rows.most_common(15))
    )


if __name__ == "__main__":
    fire.Fire(main)
