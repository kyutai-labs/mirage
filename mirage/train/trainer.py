"""The trainer: a ``transformers.Trainer`` with the parameter groups and the mixture of a recipe."""

import re
import shutil
from pathlib import Path
from typing import Any

import safetensors.torch
import torch
from torch.utils.data import ConcatDataset, Dataset, Sampler
from transformers import Trainer, TrainerCallback, TrainingArguments

from mirage.losses import TokenWeighting
from mirage.model import Mirage, default_mode, load_model
from mirage.train.loss import row_loss
from mirage.train.packing import MixtureSampler
from mirage.train.recipes import Recipe, group_patterns

#: DeepSpeed ZeRO-2 with bf16: the weights are replicated, the gradients and the optimizer state
#: sharded. ``auto`` values come from the training arguments.
DEEPSPEED = {
    "zero_optimization": {"stage": 2, "overlap_comm": True, "contiguous_gradients": True},
    "bf16": {"enabled": True},
    "gradient_accumulation_steps": "auto",
    "gradient_clipping": "auto",
    "train_micro_batch_size_per_gpu": "auto",
    "train_batch_size": "auto",
}


def load_for_training(path: str, recipe: Recipe, device: str = "cuda") -> Mirage:
    """Load a checkpoint to train it with ``recipe``: flash attention (which keeps the packed
    streams apart), gradient checkpointing, and the frame size of the recipe."""
    model = load_model(path, device)
    model.language_model.set_attn_implementation("flash_attention_2")
    model.language_model.gradient_checkpointing_enable(dict(use_reentrant=False))
    model.vision.max_area = recipe.image_size**2
    return model.train()


def parameter_groups(
    model: torch.nn.Module, patterns: dict[str, str], scales: dict[str, float], lr: float
) -> list[dict[str, Any]]:
    """Freeze the parameters whose group has a scale of 0, and group the others by scale.

    A parameter belongs to the group, among those of ``scales``, whose pattern matches the longest
    start of its name; a parameter in no group is frozen.

    :param patterns: Regular expression of every group, which names the parameters it matches.
    :param scales: Learning-rate scale of each group in use.
    :return: The groups of the optimizer, ``lr`` times their scale.
    """
    members: dict[str, list[torch.nn.Parameter]] = {name: [] for name in scales}
    for name, parameter in model.named_parameters():
        spans = {g: m.end() for g in scales if (m := re.match(patterns[g], name))}
        if spans:
            members[max(spans, key=lambda g: spans[g])].append(parameter)
        parameter.requires_grad = False
    groups = []
    for name, parameters in members.items():
        if scales[name] > 0 and parameters:
            for parameter in parameters:
                parameter.requires_grad = True
            groups.append(dict(name=name, params=parameters, lr=lr * scales[name]))
    return groups


class Step(torch.nn.Module):
    """The forward pass and loss of one row, as the one module that the trainer wraps.

    :param model: The model, with its parameters already frozen or not.
    :param weighting: The recipe's correction of the silence tokens.
    :param structural: Whether the model predicts the structural tokens.
    """

    #: Tells the trainer to pass ``num_items_in_batch`` to the forward
    accepts_loss_kwargs = True

    def __init__(self, model: Mirage, weighting: TokenWeighting, structural: bool) -> None:
        super().__init__()
        self.mirage = model
        self.weighting = weighting
        self.structural = structural

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        segments: torch.Tensor,
        frames: list[torch.Tensor],
        frame_positions: list[int],
        opens_window: list[bool],
        num_items_in_batch: int | torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """The loss of a batch of one row (see :func:`mirage.train.packing.collate`)."""
        hidden = self.mirage.forward_train(
            input_ids[0],
            self.mirage.encode_frames(frames),
            frame_positions,
            opens_window,
            segments[0],
        )
        loss = row_loss(
            self.mirage,
            hidden,
            labels[0],
            segments[0],
            self.weighting,
            num_items_in_batch,
            self.structural,
        )
        return dict(loss=loss)


class SetEpoch(TrainerCallback):
    """Tells the datasets the epoch at its start, so that they draw their streams anew (a stream
    is a function of the seed, the epoch and its index). The sampler's own ``set_epoch`` keeps the
    dataloader from doing it."""

    def __init__(self, datasets: list[Dataset]) -> None:
        self.datasets = datasets

    def on_epoch_begin(self, args, state, control, **kwargs) -> None:
        for dataset in self.datasets:
            dataset.set_epoch(int(state.epoch or 0))  # pyright: ignore


class MirageTrainer(Trainer):
    """Trains a :class:`Step` on the rows of a mixture of datasets.

    :param recipe: The phase to train.
    :param backbone: Name of the backbone, which gives the parameter groups.
    :param datasets: The datasets of the mixture, in the order of ``recipe.mixture``.
    :param init: The checkpoint trained from, whose tokenizer files go in every checkpoint.
    """

    def __init__(
        self,
        step: Step,
        recipe: Recipe,
        backbone: str,
        datasets: list[Dataset],
        init: str,
        args: TrainingArguments,
        **kwargs: Any,
    ) -> None:
        self.recipe = recipe
        self.datasets = datasets
        self.init = Path(init)
        # Before the model is wrapped, as DeepSpeed needs to know what is frozen
        self.parameter_groups = parameter_groups(
            step.mirage, group_patterns(backbone), recipe.groups, recipe.lr
        )
        super().__init__(model=step, args=args, train_dataset=ConcatDataset(datasets), **kwargs)
        self.add_callback(SetEpoch(datasets))

    def create_optimizer(self, model=None) -> torch.optim.Optimizer:
        if self.optimizer is None:
            self.optimizer = torch.optim.AdamW(
                self.parameter_groups,
                betas=(self.args.adam_beta1, self.args.adam_beta2),
                eps=self.args.adam_epsilon,
                weight_decay=self.args.weight_decay,
            )
        return self.optimizer

    def _get_train_sampler(self, train_dataset: Dataset | None = None) -> Sampler:
        return MixtureSampler(
            [len(d) for d in self.datasets],  # pyright: ignore
            list(self.recipe.mixture.values()),
            self.recipe.seed,
        )

    def _save(self, output_dir: str | None = None, state_dict: dict | None = None) -> None:
        """Save the weights, with the files of the checkpoint it started from, so that the output
        is a checkpoint that :func:`mirage.model.load_model` reads."""
        output = Path(output_dir or self.args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        model = self.accelerator.unwrap_model(self.model).mirage
        # DeepSpeed keeps the weights in flat buffers, which safetensors cannot save as such: copy
        # them out, with one name per tied weight (``load_model`` ties them again)
        weights, seen = {}, set()
        for name, tensor in model.state_dict(keep_vars=True).items():
            if id(tensor) not in seen:
                seen.add(id(tensor))
                weights[name] = tensor.detach().clone()
        safetensors.torch.save_file(weights, str(output / "model.safetensors"))
        default_mode(output / "model.safetensors")
        for file in self.init.iterdir():
            if file.name != "model.safetensors":
                shutil.copy(file, output / file.name)


def training_arguments(
    recipe: Recipe, output_dir: str, world_size: int, num_workers: int
) -> TrainingArguments:
    """Arguments of a phase: AdamW (0.9, 0.95) without weight decay, clipping at 1, a constant
    learning rate with linear warmup and cosine decay, one row per device and step."""
    assert recipe.rows_per_update % world_size == 0, "rows per update must split over the devices"
    return TrainingArguments(
        output_dir=output_dir,
        max_steps=recipe.steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=recipe.rows_per_update // world_size,
        learning_rate=recipe.lr,
        lr_scheduler_type="warmup_stable_decay",
        lr_scheduler_kwargs=dict(num_decay_steps=int(recipe.decay * recipe.steps)),
        warmup_steps=recipe.warmup,
        weight_decay=0.0,
        adam_beta1=0.9,
        adam_beta2=0.95,
        max_grad_norm=1.0,
        bf16=True,
        deepspeed=DEEPSPEED,
        save_steps=recipe.save_steps,
        save_only_model=True,
        logging_steps=10,
        remove_unused_columns=False,
        dataloader_num_workers=num_workers,
        seed=recipe.seed,
        report_to="none",
    )
