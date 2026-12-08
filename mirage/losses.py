"""Losses that correct the imbalance between silence and speak tokens.

A stream asks the model for a decision at every frame, and the answer is mostly "stay silent":
silence tokens far outnumber speak tokens. Each correction is a :class:`TokenWeighting`, which
weights the cross-entropy of every supervised token; the training loss is then
``sum(weight * cross_entropy) / num_supervised_tokens``.

* :class:`NoCorrection`: plain cross-entropy (Phase 0).
* :class:`HardSilenceMining`: keep the loss of the silence tokens the model is the least sure of,
  and weigh speak tokens up (Phase 1).
* :class:`AlphaWeightedSilence`: weigh each silence token by how long ago the model last spoke
  (Phase 2).
"""

from dataclasses import dataclass

import torch

IGNORE = -100


@dataclass
class TokenWeighting:
    """Interface: the loss weight of every token, 0 for the tokens out of the loss.

    :param silence_id: Id of ``<|silence|>``; ``<|start_speaking|>`` is the next one.
    """

    silence_id: int

    @property
    def speak_id(self) -> int:
        return self.silence_id + 1

    def __call__(
        self, labels: torch.Tensor, segments: torch.Tensor, margins: torch.Tensor
    ) -> torch.Tensor:
        """Weights ``(batch, seq)`` for ``labels`` ``(batch, seq)``.

        :param segments: Index of the packed stream each token belongs to, ``(batch, seq)``.
        :param margins: ``logit(speak) - logit(silence)`` at every position, ``(batch, seq)``.
        """
        raise NotImplementedError


class NoCorrection(TokenWeighting):
    def __call__(
        self, labels: torch.Tensor, segments: torch.Tensor, margins: torch.Tensor
    ) -> torch.Tensor:
        return (labels != IGNORE).float()


@dataclass
class HardSilenceMining(TokenWeighting):
    """In each stream with ``n`` speak tokens, the loss only keeps the ``ratio * n`` silence tokens
    with the highest speak margin, i.e. the silences closest to a wrong reply; a stream without
    any speak token keeps all its silences. Speak tokens are weighted by ``speak_weight``.
    """

    ratio: float = 2.0
    speak_weight: float = 8.0

    def __call__(
        self, labels: torch.Tensor, segments: torch.Tensor, margins: torch.Tensor
    ) -> torch.Tensor:
        weights = (labels != IGNORE).float()
        weights[labels == self.speak_id] = self.speak_weight
        is_silence = labels == self.silence_id
        for row in range(labels.shape[0]):
            for segment in segments[row].unique():
                in_segment = segments[row] == segment
                num_speak = int((in_segment & (labels[row] == self.speak_id)).sum())
                silences = (in_segment & is_silence[row]).nonzero()[:, 0]
                if num_speak == 0 or len(silences) == 0:
                    continue
                num_kept = min(round(self.ratio * num_speak), len(silences))
                kept = margins[row, silences].detach().topk(num_kept).indices
                dropped = torch.ones_like(silences, dtype=torch.bool)
                dropped[kept] = False
                weights[row, silences[dropped]] = 0.0
        return weights


@dataclass
class AlphaWeightedSilence(TokenWeighting):
    """A silence ``d`` decisions after the last speak token weighs
    ``alpha(d) = floor + (1 - floor) * decay ** (d - 1)``, so that long silences count less and the
    model does not learn to fall silent for good. Silences before the first speak token weigh
    ``floor``.
    """

    floor: float = 0.1
    decay: float = 0.5

    def __call__(
        self, labels: torch.Tensor, segments: torch.Tensor, margins: torch.Tensor
    ) -> torch.Tensor:
        weights = (labels != IGNORE).float()
        for row in range(labels.shape[0]):
            last_speak, last_segment = None, None
            decisions = (labels[row] == self.silence_id) | (labels[row] == self.speak_id)
            for rank, position in enumerate(decisions.nonzero()[:, 0].tolist()):
                segment = int(segments[row, position])
                if segment != last_segment:
                    last_speak, last_segment = None, segment
                if labels[row, position] == self.speak_id:
                    last_speak = rank
                    continue
                kernel = 0.0 if last_speak is None else self.decay ** (rank - last_speak - 1)
                weights[row, position] = self.floor + (1 - self.floor) * kernel
        return weights


def stream_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    num_items: int | torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted cross-entropy of next-token predictions.

    :param logits: ``(n, vocab)`` logits at the supervised positions.
    :param labels: ``(n,)`` their labels.
    :param weights: ``(n,)`` their weights.
    :param num_items: Number of supervised tokens to average over (over all gradient accumulation
        steps); defaults to ``n``.
    """
    losses = torch.nn.functional.cross_entropy(logits.float(), labels, reduction="none")
    return (losses * weights).sum() / (num_items if num_items is not None else len(labels))
