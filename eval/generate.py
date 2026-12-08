"""Generate the replies of a model on one shard of an evaluation cell.

    python -m eval.generate <checkpoint or baseline> <cell> <out_dir> --shard 0 --num_shards 8
        [--videos <toml>]

Writes ``<out_dir>/<cell>.shard<i>.jsonl``, one line per query: ``{"sample_id", "emissions"}``,
where ``emissions`` are the non-silent replies ``{"t": seconds in the video, "text"}``, stamped with
the second of the 1 FPS grid of the frame they answer (the same for every model). A shard that
was interrupted resumes where it stopped.
"""

import json
from pathlib import Path

import fire
import torch
from datasets import load_dataset

from eval.baselines import BASELINES, load_baseline
from eval.cells import CELLS, VIDEOS, video_root
from eval.drives import run_stream
from eval.streams import (
    image_stream,
    load_queries,
    matrix_stream,
    streamingbench_proactive_questions,
    streamingbench_proactive_stream,
)

QUERIES = Path(__file__).parent / "queries"
SB_ANNOTATIONS = "streaming_bench/StreamingBench/src/data/questions_proactive.json"


def main(
    checkpoint: str,
    cell: str,
    out_dir: str,
    shard: int = 0,
    num_shards: int = 1,
    queries_dir: str = str(QUERIES),
    data_dir: str = "data",
    videos: str = str(VIDEOS),
) -> None:
    """:param queries_dir: Where the query files are.
    :param data_dir: Benchmark annotations (see :mod:`eval.score`), for StreamingBench proactive.
    :param videos: The videos config, which gives the videos folder of each benchmark.
    """
    spec = CELLS[cell]
    root = None if spec.images else video_root(spec.benchmark, videos)
    images = load_dataset(spec.images[0], split=spec.images[1]) if spec.images else None
    out = Path(out_dir) / f"{cell}.shard{shard}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["sample_id"] for line in out.open()} if out.exists() else set()
    if checkpoint in BASELINES:
        model = load_baseline(checkpoint)
    else:
        from mirage.model import load_model

        model = load_model(checkpoint)

    if spec.queries is None:
        questions = streamingbench_proactive_questions(Path(data_dir) / SB_ANNOTATIONS, root)
        rows = [(q["sample_id"], q, -1.0) for q in questions[shard::num_shards]]
    else:
        queries = load_queries(Path(queries_dir) / spec.queries, root, shard, num_shards)
        # Answers to a question are timed at the question
        rows = [
            (str(q["sample_id"]), q, max(float(t["t"]) for t in q["user_turns"])) for q in queries
        ]

    with out.open("a") as f, torch.no_grad():
        for sample_id, query, asked_at in rows:
            if sample_id in done:
                continue
            if spec.queries is None:
                stream = streamingbench_proactive_stream(
                    query, model.vision.preprocess, spec.seek_mode
                )
            elif images is not None:
                stream = image_stream(query, images, model.vision.preprocess)
            else:
                stream = matrix_stream(query, model.vision.preprocess, spec.seek_mode)
            replies = run_stream(model, stream, spec.max_new_tokens, cell)
            reply_times = stream.grid_times or stream.video_times
            emissions = [
                {
                    "t": reply_times[i] if stream.drive == "proactive" else asked_at,
                    "text": text,
                }
                for i, text in replies
                if text
            ]
            f.write(json.dumps({"sample_id": sample_id, "emissions": emissions}) + "\n")
            f.flush()


if __name__ == "__main__":
    fire.Fire(main)
