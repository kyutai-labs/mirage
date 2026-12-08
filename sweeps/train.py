"""Train one phase of the MIRAGE models, one run of 16 GPUs (2 nodes) per backbone.

    MIRAGE_PHASE=phase0 python sweeps/train.py print name       # list the experiments
    MIRAGE_PHASE=phase0 python sweeps/train.py filter backbone = qwen3_5_4b submit

The jobs do not install anything: run ``uv sync --group train --group qwen3_5`` once before
submitting (jobs that start together would otherwise install into the same environment at once).

``MIRAGE_PHASE`` is ``phase0``, ``phase1`` or ``phase2`` (see :mod:`mirage.train.recipes`).
Set ``MIRAGE_INIT`` to a directory with the checkpoint to start from for every backbone, in
``<MIRAGE_INIT>/<backbone>``: for Phase 0 the checkpoints of ``python -m mirage.train.init``, for
the next phases the last checkpoint of the previous phase. ``MIRAGE_RUNS`` is where the runs go.
The datasets are those of :func:`mirage.train.sources.build`, which reads the folder
``MIRAGE_DATA``; ``MIRAGE_DATASETS`` is a ``module:function`` that replaces it (see
:mod:`mirage.train.__main__`). ``MIRAGE_PARTITION`` is the Slurm partition (unset: the cluster's
default partition).
"""

import os
from pathlib import Path

from launcheon import SlurmExperimentGrid

from mirage.train.recipes import BACKBONES, RECIPES

INIT = Path(os.environ.get("MIRAGE_INIT", "init"))
PHASE = os.environ.get("MIRAGE_PHASE", "phase0")
assert PHASE in RECIPES, f"MIRAGE_PHASE must be one of {list(RECIPES)}"

if __name__ == "__main__":
    SlurmExperimentGrid(
        base_name=f"mirage_{PHASE}",
        base_cmd=f"pixi run --frozen uv run --no-sync deepspeed --module mirage.train {PHASE}",
        log_dir=os.environ.get("MIRAGE_RUNS", "runs"),
        partition=os.environ.get("MIRAGE_PARTITION"),
        work_dir=str(Path(__file__).parents[1]),
        num_nodes=2,
        num_gpus=8,
        num_cpus_per_gpu=8,
        parser_format="argparse",
        expand_kwargs_in_name=False,
        arm={b: dict(backbone=b, init=str(INIT / b)) for b in BACKBONES},
        output_dir="{{launcheon.exp.log_dir}}",
        datasets=os.environ.get("MIRAGE_DATASETS", "mirage.train.sources:build"),
    ).fire()
