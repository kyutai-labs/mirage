"""Command line of MIRAVID: ``python -m data.miravid narrate|dialogue|export ...``.

The stages write one JSON file per video, in the same folders as the videos are in, and skip the
videos that already have one, so an interrupted run is resumed by running it again.
"""

import json
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import fire

from .config import DialogueConfig, NarrationConfig
from .dialogue import dialogue as dialogue_video
from .export import export_video
from .narrate import Narration
from .narrate import narrate as narrate_video
from .vlm import VLM

VIDEO_SUFFIXES = {".mp4", ".mkv", ".webm", ".avi", ".mov"}


def annotate_all(videos: str, output: str, workers: int, annotate: Callable[[Path], dict]) -> None:
    """Write ``annotate(video)`` to ``output``, for every video that has no file there yet.

    Videos that fail are logged and skipped.
    """
    root, out = Path(videos), Path(output)

    def target(video: Path) -> Path:
        return out / video.relative_to(root).with_suffix(".json")

    def process(video: Path) -> None:
        try:
            result = annotate(video)
        except Exception:
            logging.exception("failed on %s", video)
            return
        path = target(video)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".tmp").write_text(json.dumps(result, indent=2) + "\n")
        path.with_suffix(".tmp").replace(path)

    todo = [v for v in sorted(root.rglob("*")) if v.suffix.lower() in VIDEO_SUFFIXES]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(process, [v for v in todo if not target(v).exists()]))


def narrate(
    videos: str, output: str, endpoint: str = "http://localhost:8000/v1", workers: int = 16
) -> None:
    """Narrate the videos of a folder (stage 1).

    :param videos: Folder of videos, searched recursively.
    :param output: Folder the narrations are written to, one file per video.
    :param endpoint: Base URL of the server of the annotator VLM.
    :param workers: Number of videos annotated at the same time.
    """
    vlm, config = VLM(endpoint), NarrationConfig()
    annotate_all(videos, output, workers, lambda v: asdict(narrate_video(vlm, v, config)))


def dialogue(
    videos: str,
    narrations: str,
    output: str,
    endpoint: str = "http://localhost:8000/v1",
    workers: int = 16,
) -> None:
    """Write a dialogue about each video of a folder, from its narration (stage 2).

    :param videos: Folder of videos, searched recursively.
    :param narrations: Folder of the narrations written by ``narrate`` for the same videos.
    :param output: Folder the dialogues are written to, one file per video.
    :param endpoint: Base URL of the server of the annotator VLM.
    :param workers: Number of videos annotated at the same time.
    """
    vlm, config = VLM(endpoint), DialogueConfig()

    def annotate(video: Path) -> dict:
        path = Path(narrations) / video.relative_to(videos).with_suffix(".json")
        return dialogue_video(vlm, video, Narration.load(path), config)

    annotate_all(videos, output, workers, annotate)


def export(narrations: str, dialogues: str, output: str) -> None:
    """Join the narrations and dialogues into one JSON line per video, see :mod:`.export`.

    :param narrations: Folder of the narrations.
    :param dialogues: Folder of the dialogues.
    :param output: The ``.jsonl`` file to write.
    """
    with open(output, "w") as f:
        for path in sorted(Path(dialogues).rglob("*.json")):
            narration = Narration.load(Path(narrations) / path.relative_to(dialogues))
            record = export_video(narration, json.loads(path.read_text()))
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    fire.Fire({"narrate": narrate, "dialogue": dialogue, "export": export})
