"""Train one phase of a MIRAGE model::

    MIRAGE_DATA=<data> deepspeed --module mirage.train phase1 --backbone qwen3_5_4b \\
        --init <checkpoint> --output_dir <dir>

``--init`` is a checkpoint directory (see :func:`mirage.model.load_model`): for Phase 0 one made by
``python -m mirage.train.init``, for the other phases the last checkpoint of the previous phase.
``--datasets`` names a function ``build(name, recipe) -> Dataset`` that gives the dataset called
``name`` in ``recipe.mixture``: its items are :class:`mirage.train.render.Stream`, and a dataset
that the recipe packs up to a number of frames also has ``frames_of(i)``, the number of frames of
item ``i``. The default, :func:`mirage.train.sources.build`, reads the data in ``$MIRAGE_DATA``.
"""

import dataclasses
import importlib
import os
from functools import partial

import fire
from torch.utils.data import Dataset

from mirage.train.packing import PackedDataset, Rows, Singles, collate
from mirage.train.recipes import RECIPES, Recipe
from mirage.train.trainer import MirageTrainer, Step, load_for_training, training_arguments


def build_datasets(model, recipe: Recipe, datasets: str) -> list[Dataset]:
    """The rows of every dataset of the mixture."""
    module, function = datasets.split(":")
    build = getattr(importlib.import_module(module), function)
    rows = []
    for name in recipe.mixture:
        dataset = build(name, recipe)
        if name in recipe.packed:
            assert recipe.packing is not None
            frames, streams = recipe.packing
            packs = PackedDataset(
                dataset, streams, recipe.seed, dataset.frames_of if frames else None, frames
            )
        else:
            packs = Singles(dataset)
        rows.append(
            Rows(
                packs,
                model.format,
                recipe.render,
                model.vision,
                recipe.budget,
                recipe.shared_system_prompt,
            )
        )
    return rows


def main(
    recipe: str,
    backbone: str,
    init: str,
    output_dir: str,
    datasets: str = "mirage.train.sources:build",
    num_workers: int = 8,
    steps: int | None = None,
    save_steps: int | None = None,
    local_rank: int = 0,
) -> None:
    """Train ``recipe`` (``phase0``, ``phase1`` or ``phase2``) of ``backbone``.

    :param steps: Overrides the number of steps of the recipe, e.g. for a short test run.
    :param save_steps: Overrides its checkpoint interval.
    :param local_rank: Given by the DeepSpeed launcher.
    """
    recipe_ = RECIPES[recipe](backbone)
    overrides = {"steps": steps, "save_steps": save_steps}
    recipe_ = dataclasses.replace(recipe_, **{k: v for k, v in overrides.items() if v is not None})
    model = load_for_training(init, recipe_, device=f"cuda:{local_rank}")
    step = Step(model, recipe_.loss(model.format.silence_id), recipe_.structural)
    trainer = MirageTrainer(
        step,
        recipe_,
        backbone,
        build_datasets(model, recipe_, datasets),
        init,
        training_arguments(recipe_, output_dir, int(os.environ.get("WORLD_SIZE", 1)), num_workers),
        data_collator=partial(collate, preprocess=model.vision.preprocess),
    )
    trainer.train()


if __name__ == "__main__":
    fire.Fire(main)
