"""Statistics of a MIRAVID export, the records the training loader reads.

Usage: ``python -m data.miravid.stats EXPORT_JSONL [--limit=N]``
"""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import fire

from mirage.train.sources.miravid import _is_caption, _is_eval_video
from mirage.train.sources.video import eval_video_keys


@dataclass
class Group:
    """Counts of the records of one group of videos.

    :param records: records of the export.
    :param dialogues: records with at least one turn of text, as the loader counts them.
    :param narrations: records with at least one caption, as the loader counts them.
    :param dialogues_used: dialogues left after the evaluation videos are excluded.
    :param narrations_used: narrations left after the evaluation videos are excluded.
    :param hours: total duration of the dialogues used by training.
    """

    records: int = 0
    dialogues: int = 0
    narrations: int = 0
    dialogues_used: int = 0
    narrations_used: int = 0
    hours: float = 0.0


@dataclass
class Dialogues:
    """Per-dialogue values of the dialogues used by training.

    :param durations: duration of each video in seconds.
    :param turns: number of turns per dialogue.
    :param user_turns: number of user turns over all dialogues.
    :param assistant_turns: number of assistant turns over all dialogues.
    :param assistant_words: words of each assistant reply.
    :param unsupervised: assistant and user turns with loss off.
    :param preambles: dialogues that start with a preamble.
    """

    durations: list[float] = field(default_factory=list)
    turns: list[int] = field(default_factory=list)
    user_turns: int = 0
    assistant_turns: int = 0
    assistant_words: list[int] = field(default_factory=list)
    unsupervised: int = 0
    preambles: int = 0


@dataclass
class Narrations:
    """Per-video values of the narrations used by training.

    :param durations: duration of each video in seconds.
    :param captions: number of single-frame captions per video.
    :param spans: number of spans (captions with an end time) per video.
    """

    durations: list[float] = field(default_factory=list)
    captions: list[int] = field(default_factory=list)
    spans: list[int] = field(default_factory=list)


def source_of(video: str) -> str:
    """The LLaVA-Video subset of a video, or the corpus it comes from."""
    parts = Path(video).parts
    if "llava_video_178k" in parts:
        index = parts.index("llava_video_178k")
        return parts[index + 1]
    return "RepCount" if "repcount" in video.lower() else "other"


def quantile(values: list[float], share: float) -> float:
    """The value at a share of the sorted values, without interpolation."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * (len(ordered) - 1)))]


def table(rows: list[tuple[str, ...]], header: tuple[str, ...]) -> str:
    """A markdown table of the rows."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def main(export: str, limit: int = 0) -> None:
    """Print the statistics of an export.

    :param export: the ``export.jsonl`` written by ``data.miravid.export``.
    :param limit: read only the first records, 0 for all of them.
    """
    eval_videos = eval_video_keys()
    groups: dict[str, Group] = defaultdict(Group)
    dialogues = Dialogues()
    narrations = Narrations()
    speakers = Counter()
    tags = Counter()
    with Path(export).open() as file:
        for number, line in enumerate(file):
            if limit and number >= limit:
                break
            record = json.loads(line)
            source = source_of(record["video"])
            group = groups[source]
            group.records += 1
            used = not _is_eval_video(record["video"], eval_videos)
            captions = [f for f in record["narration"] if _is_caption(f)]
            if captions:
                group.narrations += 1
                group.narrations_used += used
                if used:
                    narrations.durations.append(record["duration"])
                    narrations.captions.append(len(captions))
                    narrations.spans.append(
                        sum(1 for f in record["narration"] if f["t_end"] is not None)
                    )
                    tags.update(f["tag"] for f in captions)
            if any(t["text"].strip() for t in record["turns"]):
                group.dialogues += 1
                group.dialogues_used += used
                if used:
                    group.hours += record["duration"] / 3600
                    dialogues.durations.append(record["duration"])
                    dialogues.turns.append(len(record["turns"]))
                    dialogues.preambles += "preamble" in record
                    for turn in record["turns"]:
                        speakers[turn["role"]] += 1
                        dialogues.unsupervised += not turn["loss"]
                        if turn["role"] == "assistant":
                            dialogues.assistant_words.append(len(turn["text"].split()))
    total = Group()
    for group in groups.values():
        for name in vars(total):
            setattr(total, name, getattr(total, name) + getattr(group, name))
    print(
        f"records {total.records}, dialogues {total.dialogues} ({total.dialogues_used} used), "
        f"narrations {total.narrations} ({total.narrations_used} used)"
    )
    rows = [
        (
            name,
            f"{g.records}",
            f"{g.dialogues}",
            f"{g.dialogues_used}",
            f"{g.narrations}",
            f"{g.narrations_used}",
            f"{g.hours:.1f}",
        )
        for name, g in sorted(groups.items(), key=lambda item: -item[1].records)
    ]
    print(
        "\n"
        + table(rows, ("source", "records", "dialogues", "used", "narrations", "used", "hours"))
    )
    hours = sum(dialogues.durations) / 3600
    turns = dialogues.turns
    print(f"\nused dialogues {len(turns)}, hours {hours:.1f}")
    print(
        f"duration s: p10 {quantile(dialogues.durations, 0.1):.0f}, median "
        f"{quantile(dialogues.durations, 0.5):.0f}, p90 {quantile(dialogues.durations, 0.9):.0f}, "
        f"max {max(dialogues.durations):.0f}"
    )
    print(
        f"turns per dialogue: mean {sum(turns) / len(turns):.1f}, median {quantile(turns, 0.5)}, "
        f"p90 {quantile(turns, 0.9)}"
    )
    print(f"speakers: user {speakers['user']}, assistant {speakers['assistant']}")
    words = dialogues.assistant_words
    print(
        f"words per assistant reply: mean {sum(words) / len(words):.1f}, median "
        f"{quantile(words, 0.5)}, p90 {quantile(words, 0.9)}"
    )
    print(f"turns with loss off: {dialogues.unsupervised / sum(turns):.3f}")
    print(f"dialogues with a preamble: {dialogues.preambles / len(turns):.3f}")
    per_minute = [c / (d / 60) for c, d in zip(narrations.captions, narrations.durations)]
    print(
        f"used narrations {len(narrations.captions)}, captions per minute: mean "
        f"{sum(per_minute) / len(per_minute):.2f}, median {quantile(per_minute, 0.5):.2f}, "
        f"total captions {sum(narrations.captions)} over "
        f"{sum(narrations.durations) / 3600:.1f} h, spans {sum(narrations.spans)}"
    )
    print("caption tags: " + ", ".join(f"{tag} {count}" for tag, count in tags.most_common()))


if __name__ == "__main__":
    fire.Fire(main)
