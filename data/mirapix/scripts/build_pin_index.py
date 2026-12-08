"""Index the PIN synthetic objects by the phrase that names them.

The bank has one directory per LVIS class. The index (``index.json`` in the bank directory, or ``--output``) maps a
phrase to the cut-outs that are kept for it, which are those with a shorter side of at least
``--min-side`` pixels, since a smaller one needs upscaling to be pasted. Reading the 60,687 PNG
headers is the whole cost.

    python -m data.mirapix.scripts.build_pin_index OBJECTS_DIR [--min-side 256] [--output FILE]
"""

import argparse
import json
from pathlib import Path

from PIL import Image

# Names of a part or an appurtenance of a host object. Their crops show the host (the
# ``blinder_(for_horses)`` cut-out is a whole horse head), so the class does not name what is drawn.
PART_OF_HOST_CLASSES = frozenset(
    {
        "blinder_(for_horses)",
        "cleat_(for_securing_rope)",
        "headstall_(for_horses)",
        "home_plate_(baseball)",
        "knocker_(on_a_door)",
        "mound_(baseball)",
        "nosebag_(for_animals)",
        "noseband_(for_animals)",
        "runner_(carpet)",
        "saddle_(on_an_animal)",
        "window_box_(for_plants)",
        "yoke_(animal_equipment)",
    }
)

# Names too generic to point at in an instruction ("tell me when you see the cover").
AMBIGUOUS_CLASSES = frozenset({"clasp", "cover", "figurine", "handle", "jewel", "pole"})


def phrase_of(class_name: str) -> str:
    """The phrase for a class directory.

    The parentheses of LVIS disambiguate homonyms and do not mark defects, and 103 of the 108
    parenthesised heads are unique without them, so the qualifier is dropped. The five that collide
    (bow, fish, octopus, pan, salmon) stay ambiguous, and the family keeps two objects with one phrase
    out of a stream.
    """
    return class_name.partition("_(")[0].replace("_", " ").strip()


def build_index(root: Path, min_side: int) -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for directory in sorted(path for path in root.iterdir() if path.is_dir()):
        # One directory of the bank is a malformed pair of synonyms, which has a space.
        if directory.name in PART_OF_HOST_CLASSES | AMBIGUOUS_CLASSES or " " in directory.name:
            continue
        for path in sorted(directory.glob("*.png")):
            with Image.open(path) as image:
                if min(image.size) < min_side:
                    continue
            index.setdefault(phrase_of(directory.name), []).append(str(path.relative_to(root)))
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory with one subdirectory per class")
    parser.add_argument("--min-side", type=int, default=256)
    parser.add_argument("--output", type=Path, help="index file, default: index.json in the root")
    args = parser.parse_args()
    index = build_index(args.root, args.min_side)
    (args.output or args.root / "index.json").write_text(
        json.dumps(index, indent=0, sort_keys=True)
    )
    print(f"{len(index)} phrases, {sum(len(paths) for paths in index.values())} cut-outs")


if __name__ == "__main__":
    main()
