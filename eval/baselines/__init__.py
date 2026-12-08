"""The baselines of the paper, run under the same protocol as the MIRAGE models.

A baseline is one module of this package that wraps the official inference code and weights of a
model behind the interface of :class:`Baseline`, so that :mod:`eval.drives` drives it like a MIRAGE
model and every cell of :mod:`eval.cells` can be evaluated on it (``python -m eval.generate
<name> <cell> <out_dir>``). Each module says in its docstring which weights and revision it loads,
which upstream code it calls, the licence of both, and every point where the model's own way of
running differs from the protocol (its prompt, its memory policy, an acknowledgement turn).

The upstream stacks pin versions of torch and transformers that conflict with the ones of the
MIRAGE models (and with each other), which a dependency group of ``pyproject.toml`` cannot
express since the base dependencies are pinned too. A baseline therefore has its own environment,
described by ``eval/baselines/<name>.requirements.txt``, and is run from it with this package on
the path (``eval.generate`` and ``eval.run_cell`` import ``mirage`` only for a MIRAGE checkpoint).
Its module is only imported when the baseline is asked for.
"""

from abc import ABC, abstractmethod
from importlib import import_module
from types import SimpleNamespace
from typing import Callable

import torch

#: The name of each baseline (the name of its rows in the tables) and its class, as
#: ``module:Class`` of this package
BASELINES: dict[str, str] = {
    "moss_vl_rt": "moss_vl:MossVL",
    "aura": "aura:Aura",
    "mmduet2": "mmduet2:MMDuet2",
    "onestreamer": "onestreamer:OneStreamer",
}


class BaselineSession(ABC):
    """One stream through one baseline, with the interface of
    :class:`mirage.session.StreamingSession`.

    Turns are pushed in the order of the stream and only :meth:`generate` asks the model for a
    reply, at the last frame pushed.
    """

    @abstractmethod
    def push_preprocessed_frame(self, frame: torch.Tensor, t: float) -> None:
        """Add a frame preprocessed with the ``vision.preprocess`` of the baseline, shown at ``t``
        seconds."""

    @abstractmethod
    def push_user(self, text: str) -> None:
        """A user turn, with the last frame."""

    @abstractmethod
    def push_silence(self) -> None:
        """The model stays silent on the last frame, without being asked."""

    @abstractmethod
    def push_reply(self, text: str) -> None:
        """The model says ``text`` on the last frame, without being asked."""

    @abstractmethod
    def generate(self, max_new_tokens: int = 64, forbid_silence: bool = False) -> str:
        """The reply of the model on the last frame, greedy; ``""`` if it stays silent.

        :param max_new_tokens: Longest reply, in tokens.
        :param forbid_silence: The model must reply (video QA and grounding).
        """


class Baseline(ABC):
    """A loaded baseline model.

    :param vision: Has ``preprocess``, the function from a ``(3, H, W)`` uint8 frame to what
        :meth:`BaselineSession.push_preprocessed_frame` takes (at most 448 x 448 pixels).
    """

    vision: SimpleNamespace

    @abstractmethod
    def new_session(self, cell: str) -> BaselineSession:
        """A session on a new stream of ``cell``; the model holds the state of one session at a
        time (a baseline that runs a benchmark differently says so in its docstring)."""


def load_baseline(name: str) -> Baseline:
    """The baseline of :data:`BASELINES` called ``name``, loaded.

    :raises KeyError: if there is no baseline of that name
    """
    module, cls = BASELINES[name].split(":")
    loader: Callable[[], Baseline] = getattr(import_module(f"eval.baselines.{module}"), cls)
    return loader()
