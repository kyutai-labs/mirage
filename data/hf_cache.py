"""Read a dataset from the Arrow files of a Hugging Face cache.

``datasets.load_dataset`` recomputes where a cached dataset lives from its own version, and another
version of the library rebuilds (or downloads again) a cache that is already there. The Arrow
files are read directly instead.
"""

from pathlib import Path

from datasets import Dataset, concatenate_datasets


def cached_split(folder: str | Path, split: str = "train") -> Dataset:
    """The ``split`` of the cached dataset in ``folder``.

    :param folder: Cache folder of one dataset configuration, e.g.
        ``<cache>/HuggingFaceM4___fine_vision/<subset>``; its Arrow files are in a
        ``<version>/<hash>`` subfolder.
    """
    copies = sorted({f.parent for f in Path(folder).glob(f"*/*/*-{split}*.arrow")})
    assert copies, f"no cached {split} split in {folder}"
    # A cache can hold the same split twice, under two hashes (downloads by different versions of
    # datasets): read one of them
    files = sorted(copies[0].glob(f"*-{split}*.arrow"))
    return concatenate_datasets([Dataset.from_file(str(f)) for f in files])
