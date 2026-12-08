"""Run one evaluation cell on all the GPUs of a node, then score it.

    python -m eval.run_cell <checkpoint> <cell> <out_dir> <data_dir> [--videos <toml>]

One generation process per GPU (or per group of ``gpus_per_shard`` GPUs, for a model that does not
fit on one GPU), each on its own shard of the queries (see :mod:`eval.generate`); the merged
predictions are then scored (see :mod:`eval.score`).
"""

import os
import subprocess
import sys

import fire

from eval.cells import CELLS, VIDEOS, video_root


def main(
    checkpoint: str,
    cell: str,
    out_dir: str,
    data_dir: str,
    videos: str = str(VIDEOS),
    num_gpus: int = 8,
    gpus_per_shard: int = 1,
    **kwargs: str,
) -> None:
    """:param data_dir: Benchmark annotations, for scoring (see :mod:`eval.score`).
    :param videos: The videos config, which gives the videos folder of each benchmark (see
        ``eval/videos.toml``).
    :param gpus_per_shard: GPUs each generation process sees (the model is split over them if
        it asks for it, as MOSS-VL does with ``device_map="auto"``).
    :param kwargs: Passed on to :mod:`eval.generate` (e.g. ``queries_dir``).
    """
    if not CELLS[cell].images:
        video_root(CELLS[cell].benchmark, videos)  # fail before starting the shards
    extra = [f"--{key}={value}" for key, value in kwargs.items()] + [f"--videos={videos}"]
    assert num_gpus % gpus_per_shard == 0, f"{gpus_per_shard} GPUs per shard on {num_gpus} GPUs"
    num_shards = num_gpus // gpus_per_shard
    shards = [
        subprocess.Popen(
            [sys.executable, "-m", "eval.generate", checkpoint, cell, out_dir]
            + [f"--shard={i}", f"--num_shards={num_shards}", f"--data_dir={data_dir}", *extra],
            env=os.environ
            | {
                "CUDA_VISIBLE_DEVICES": ",".join(
                    str(gpu) for gpu in range(i * gpus_per_shard, (i + 1) * gpus_per_shard)
                )
            },
        )
        for i in range(num_shards)
    ]
    failed = [i for i, shard in enumerate(shards) if shard.wait() != 0]
    assert not failed, f"shards {failed} failed: a missing row would score as a wrong answer"
    predictions = f"{out_dir}/{cell}.shard*.jsonl"
    subprocess.run(
        [sys.executable, "-m", "eval.score", cell, predictions, f"--data_dir={data_dir}"],
        check=True,
    )


if __name__ == "__main__":
    fire.Fire(main)
