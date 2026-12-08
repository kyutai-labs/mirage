"""Release files of MIRAVID for Hugging Face: the training export and the narrations, as JSONL
shards with video paths relative to their dataset, and a dataset card. No video is written.

Usage: ``python -m data.miravid.release --export=EXPORT_JSONL --output=DIR``
"""

import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TextIO

import fire

from mirage.train.sources.miravid import _is_caption, _is_eval_video
from mirage.train.sources.video import eval_video_keys

#: Folders of the datasets, as they appear in the paths of the export
LLAVA_DIR = "llava_video_178k"
REPCOUNT_DIR = "RepCount"
#: The fields of a record that are released, the others (absolute paths, internal fields) are not
RECORD_KEYS = ("video", "duration", "system_prompt", "preamble", "narration", "turns")
FRAME_KEYS = ("t", "t_end", "tag", "text")
TURN_KEYS = ("t", "role", "text", "loss")

CARD = """---
configs:
- config_name: export
  data_files: export/*.jsonl
- config_name: narrations
  data_files: narrations/*.jsonl
---

# MIRAVID annotations

Annotations of videos for a streaming assistant: a running narration of what changes on screen, and
a conversation between a user and an assistant, each turn placed at the time it is said. The videos
are not included.

## Videos

Each record names its video by its path relative to LLaVA-Video-178K (`lmms-lab/LLaVA-Video-178K`),
for example `0_30_s_academic_v0_1/academic_source/Charades/00MFE.mp4`. Download the videos there and
join them to this path.

The videos of the evaluation benchmarks (the exclusion list of the MIRAGE training code) are left
out of this release. The RepCount dialogues are left out for now and will come in a later
release.

## Files

- `export/`: one record per video, in the training format. `video` is the path, `duration` the
  length in seconds, `system_prompt` the prompt of the assistant, `preamble` an optional user turn
  before the first frame, `narration` the captions and spans (`t`, `t_end`, `tag`, `text`; a span
  has a `t_end`) and `turns` the dialogue (`t`, `role`, `text`, `loss`). Times are seconds from the start of the video. A turn with
  `loss` false is context only, the assistant is not trained to say it.
- `narrations/`: the narration of each video: `video`, `duration` and `narration` as above.

## Counts

{counts}

Records of videos with a narration but no dialogue (`turns` empty) are kept, see `export/`.
"""


def split_video(video: str) -> tuple[str, str]:
    """The dataset of a video and its path below the folder of the dataset.

    :param video: Path of the video, as stored in the export.
    :return: The folder of the dataset, or ``""`` if the video is in neither, and the path below it.
    """
    parts = Path(video).parts
    for dataset in (LLAVA_DIR, REPCOUNT_DIR):
        if dataset in parts:
            index = parts.index(dataset)
            return dataset, "/".join(parts[index + 1 :])
    return "", ""


def drop_reason(dataset: str, video: str, eval_videos: set[str]) -> str:
    """Why a record is left out of the release, or ``""`` if it is kept.

    :param dataset: The dataset of the video, see :func:`split_video`.
    :param video: The path of the video below its dataset.
    :param eval_videos: The videos of the evaluation benchmarks, see :func:`eval_video_keys`.
    :return: The reason, one of ``outside_root``, ``repcount``, ``eval_video``, or ``""``.
    """
    if not dataset:
        return "outside_root"
    if dataset == REPCOUNT_DIR:
        return "repcount"
    if _is_eval_video(video, eval_videos):
        return "eval_video"
    return ""


def release(record: dict[str, Any], video: str) -> dict[str, Any]:
    """The record as released: the video by its relative path, and the fields of the schema only.

    :param record: A record of the export.
    :param video: The path of the video below its dataset.
    :return: The released record.
    """
    out = {key: record[key] for key in RECORD_KEYS if key in record}
    out["video"] = video
    out["narration"] = [{key: frame[key] for key in FRAME_KEYS} for frame in record["narration"]]
    out["turns"] = [{key: turn[key] for key in TURN_KEYS} for turn in record["turns"]]
    return out


def read_lines(export: Path, sample: int | None) -> Iterator[str]:
    """The lines of the export, or ``sample`` lines spread evenly over the file by byte offset.

    :param export: The export of MIRAVID.
    :param sample: Number of lines to read, or ``None`` for all of them.
    :return: The lines, in the order of the file.
    """
    if sample is None:
        with export.open() as file:
            yield from file
        return
    size = export.stat().st_size
    with export.open("rb") as file:
        for index in range(sample):
            file.seek(index * size // sample)
            if index:
                file.readline()
            yield file.readline().decode()


class Shards:
    """JSONL files of ``size`` lines in a folder, named ``<name>-<index>.jsonl``.

    :param folder: Folder of the shards, created if needed.
    :param name: Prefix of the file names.
    :param size: Lines per file.
    """

    def __init__(self, folder: Path, name: str, size: int) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.folder, self.name, self.size = folder, name, size
        self.count = 0
        self.file: TextIO | None = None

    def write(self, record: dict[str, Any]) -> None:
        """Append a record, in a new file every ``size`` records."""
        if self.count % self.size == 0:
            self.close()
            path = self.folder / f"{self.name}-{self.count // self.size:05d}.jsonl"
            self.file = path.open("w")
        assert self.file is not None
        self.file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.count += 1

    def close(self) -> None:
        """Close the file being written, if any."""
        if self.file is not None:
            self.file.close()
            self.file = None


def main(export: str, output: str, shard_size: int = 20000, sample: int | None = None) -> None:
    """Write the release files of the export, and print the counts of the records.

    :param export: The export of MIRAVID, one JSON line per video.
    :param output: Folder of the release, written to as ``export/``, ``narrations/`` and
        ``README.md``.
    :param shard_size: Records per shard file.
    :param sample: Read this many records spread evenly over the export, for a dry run.
    """
    folder = Path(output)
    exported = Shards(folder / "export", "export", shard_size)
    narrated = Shards(folder / "narrations", "narrations", shard_size)
    eval_videos = eval_video_keys()
    kept: Counter[str] = Counter()
    dropped: Counter[str] = Counter()
    excluded: Counter[str] = Counter()
    for line in read_lines(Path(export), sample):
        record = json.loads(line)
        dataset, video = split_video(record["video"])
        reason = drop_reason(dataset, video, eval_videos)
        if reason:
            dropped[reason] += 1
            if reason == "eval_video":
                excluded["dialogues"] += any(t["text"].strip() for t in record["turns"])
                excluded["narrations"] += any(_is_caption(f) for f in record["narration"])
            continue
        kept[dataset] += 1
        out = release(record, video)
        exported.write(out)
        narrated.write({"video": video, "duration": out["duration"], "narration": out["narration"]})
    exported.close()
    narrated.close()
    (folder / "README.md").write_text(CARD.format(counts=counts(kept, dropped, excluded)))
    print(f"kept {dict(kept)}, dropped {dict(dropped)}, excluded {dict(excluded)}")


def counts(kept: Counter[str], dropped: Counter[str], excluded: Counter[str]) -> str:
    """The counts of the records, as a Markdown list for the dataset card.

    :param kept: Records kept, per dataset folder.
    :param dropped: Records left out, per reason.
    :param excluded: Evaluation videos among the dropped records, with the dialogues that have turn
        text and the narrations that have a caption, as the training index counts them.
    :return: One list item per dataset and per reason.
    """
    lines = [f"- kept {dataset}: {count}" for dataset, count in kept.items()]
    lines += [f"- dropped ({reason}): {count}" for reason, count in dropped.items()]
    if excluded:
        lines.append(
            f"- evaluation videos among the dropped: {excluded['dialogues']} dialogues with turn "
            f"text and {excluded['narrations']} narrations with a caption"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    fire.Fire(main)
