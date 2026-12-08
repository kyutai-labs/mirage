"""DOCCI, dense descriptions of photographs, served to the camera scan family."""

import json
from pathlib import Path

from PIL import Image

from . import Row


class DocciPhotos:
    """The train split of DOCCI: a photograph and the long description of all of it.

    A description is far too long to be the condition of a standing instruction, so these rows are
    never drawn as frames. Only the camera scan family reads them.

    :param root: directory of the DOCCI release, holding ``docci_descriptions.jsonlines`` and the
        photographs in ``images/``.
    """

    name = None
    kind = "dense_caption"

    def __init__(self, root: str | Path) -> None:
        self.images = Path(root) / "images"
        with (Path(root) / "docci_descriptions.jsonlines").open() as file:
            entries = [json.loads(line) for line in file]
        self.rows = [(e["image_file"], e["description"]) for e in entries if e["split"] == "train"]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Row | None:
        image_file, description = self.rows[index]
        if not description.strip():
            return None
        photo = Image.open(self.images / image_file).convert("RGB")
        return Row([photo], [(description.strip(), "")], "dense_caption", Path(image_file).stem)
