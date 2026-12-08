"""Evaluate the MIRAGE models on every cell of :mod:`eval.cells` (the cells of Table 1, and the
RIVER memory cells ``river_live`` and ``river_retro``), one 8-GPU node per (model, cell).

    python sweeps/evaluate.py print name             # list the experiments
    python sweeps/evaluate.py filter cell = nextqa_mc submit
    python sweeps/evaluate.py table                   # Table 1 of the finished experiments

The jobs do not install anything: run ``uv sync --group eval --group qwen3_5`` once before
submitting (jobs that start together would otherwise install into the same environment at once).

Set ``MIRAGE_CHECKPOINTS`` to the directory holding the released checkpoints (unset: each model
is downloaded from its Hugging Face repo, see :data:`MODELS`), ``MIRAGE_EVAL_DIR`` to where results
go, ``MIRAGE_QUERIES`` to the query files, ``MIRAGE_EVAL_DATA`` to the
benchmark annotations (see :mod:`eval.score`), ``MIRAGE_VIDEOS`` to the videos config (default
``eval/videos.toml``, see :mod:`eval.cells`) and ``MIRAGE_PARTITION`` to the Slurm partition
(unset: the cluster's default partition).

A baseline of :mod:`eval.baselines` is evaluated by the same grid with ``MIRAGE_BASELINE=<name>``
(its only model), from its own environment: set ``MIRAGE_PYTHON`` to the python of the environment
built from ``eval/baselines/<name>.requirements.txt`` (default: this checkout's), and
``MIRAGE_WORK_DIR`` to the checkout to run from (default: this one). ``MIRAGE_GPUS_PER_SHARD`` gives
each generation process several GPUs of the node, for a model that is split over them (MOSS-VL on
the longest RIVER streams); the node then runs fewer shards. AURA, MMDuet2 and OneStreamer
also need the authors' code: set ``MIRAGE_AURA_REPO``, ``MMDUET2_HARNESS`` or
``ONESTREAMER_HARNESS`` to its local clone (see the header of each requirements file).
"""

import json
import os
from pathlib import Path

from launcheon import SlurmExperimentGrid

from eval.cells import CELLS
from eval.score import METRICS
from eval.table import markdown

# Short name of each released model, and its Hugging Face repo id
MODELS = {
    "qwen3_5_0_8b": "kyutai/mirage-Qwen3.5-0.8B",
    "qwen3_5_4b": "kyutai/mirage-Qwen3.5-4B",
    "qwen3_5_9b": "kyutai/mirage-Qwen3.5-9B",
    "qwen2_5_vl_3b": "kyutai/mirage-Qwen2.5-VL-3B",
    "qwen2_5_vl_7b": "kyutai/mirage-Qwen2.5-VL-7B",
    "lfm2_5_vl_1_6b": "kyutai/mirage-LFM2.5-VL-1.6B",
    "lfm3_vl_2b": "kyutai/mirage-LFM3-VL-2B",
}


def checkpoint(model: str) -> str:
    """The local checkpoint of ``model`` under ``MIRAGE_CHECKPOINTS``, else its Hugging Face repo.

    :param model: A short name of :data:`MODELS`.
    """
    local = os.environ.get("MIRAGE_CHECKPOINTS")
    return str(Path(local) / model) if local else MODELS[model]


class EvalGrid(SlurmExperimentGrid):
    def table(self) -> None:
        """Print Table 1 of the paper for the finished experiments, with the paper's rows."""
        scores: dict[str, dict[str, float]] = {}
        for exp in self:
            cell = exp.get_value_from_anyquery("cell")
            metrics = Path(exp.log_dir) / f"{cell}.metrics.json"
            if cell in METRICS and metrics.exists():
                model = exp.get_value_from_anyquery("model", expand=False)
                scores.setdefault(model, {})[cell] = (
                    100 * json.loads(metrics.read_text())[METRICS[cell]]
                )
        print(markdown(scores, paper=True))


if __name__ == "__main__":
    baseline = os.environ.get("MIRAGE_BASELINE")
    # A baseline runs from its own environment (``eval/baselines/<name>.requirements.txt``)
    python = os.environ.get("MIRAGE_PYTHON", "uv run --no-sync python")
    gps = int(os.environ.get("MIRAGE_GPUS_PER_SHARD", "1"))
    EvalGrid(
        base_name="mirage_eval",
        base_cmd=f"pixi run --frozen {python} -m eval.run_cell",
        log_dir=os.environ.get("MIRAGE_EVAL_DIR", "eval_runs"),
        partition=os.environ.get("MIRAGE_PARTITION"),
        work_dir=os.environ.get("MIRAGE_WORK_DIR", str(Path(__file__).parents[1])),
        num_nodes=1,
        num_gpus=8,
        num_cpus_per_gpu=8,
        parser_format="argparse",
        expand_kwargs_in_name=False,
        kwargs_nicknames=({} if baseline else {m: checkpoint(m) for m in MODELS})
        | {"model": "checkpoint"},
        model=[baseline] if baseline else list(MODELS),
        cell=list(CELLS),
        out_dir="{{launcheon.exp.log_dir}}",
        queries_dir=os.environ.get("MIRAGE_QUERIES", "eval/queries"),
        data_dir=os.environ.get("MIRAGE_EVAL_DATA", "data"),
        videos=os.environ.get("MIRAGE_VIDEOS", "eval/videos.toml"),
        **({"gpus_per_shard": gps} if gps != 1 else {}),
    ).fire()
