"""Release files of MIRAVID: relative video paths, stripped fields, and the two flags."""

import json
from pathlib import Path

from data.miravid.release import main

LLAVA = "/fake/video_root/llava_video_178k/"
EVAL = "0_30_s_academic_v0_1/academic_source/Charades/00T1E.mp4"  # in exclusions/llava.txt


def record(video: str, **extra: object) -> dict:
    return {
        "video": video,
        "duration": 10.0,
        "system_prompt": "P",
        "narration": [{"t": 0.0, "t_end": None, "tag": "first_frame", "text": "A.", "x": 1}],
        "turns": [{"t": 1.0, "role": "user", "text": "Hi", "loss": True, "frame": 2}],
        "internal_note": "x",
        **extra,
    }


def released(folder: Path, name: str) -> list[dict]:
    lines = [line for path in sorted((folder / name).glob("*.jsonl")) for line in path.open()]
    return [json.loads(line) for line in lines]


def test_release(tmp_path: Path) -> None:
    export = tmp_path / "export.jsonl"
    records = [
        record(
            LLAVA + "0_30_s_academic_v0_1/academic_source/Charades/00MFE.mp4",
            preamble="Before we start",
        ),
        record(LLAVA + EVAL),
        record("/fake/video_root/RepCount/video/train/stu8_0.mp4"),
        record("/elsewhere/video.mp4"),
    ]
    export.write_text("".join(json.dumps(r) + "\n" for r in records))

    release_folder = tmp_path / "release"
    main(str(export), str(release_folder))
    [kept] = released(release_folder, "export")
    assert kept["video"] == "0_30_s_academic_v0_1/academic_source/Charades/00MFE.mp4"
    assert set(kept) == {"video", "duration", "system_prompt", "preamble", "narration", "turns"}
    assert kept["preamble"] == "Before we start"
    assert set(kept["narration"][0]) == {"t", "t_end", "tag", "text"}
    assert set(kept["turns"][0]) == {"t", "role", "text", "loss"}
    assert released(release_folder, "narrations") == [
        {"video": kept["video"], "duration": 10.0, "narration": kept["narration"]}
    ]
    card = (release_folder / "README.md").read_text()
    assert "- dropped (eval_video): 1" in card
    assert "1 dialogues with turn text and 1 narrations with a caption" in card
    assert "- dropped (repcount): 1" in card
    assert "- dropped (outside_root): 1" in card
