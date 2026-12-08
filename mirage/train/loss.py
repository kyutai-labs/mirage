"""The training loss of a packed row: weighted cross-entropy at the supervised positions."""

import torch
from torch.utils.checkpoint import checkpoint

from mirage.losses import IGNORE, TokenWeighting, stream_loss
from mirage.model import Mirage

#: Positions whose logits are held at once. The vocabulary is large (up to 250k), so the logits
#: of a whole row do not fit: they are computed by chunks and again in the backward pass.
CHUNK = 1024


def row_loss(
    model: Mirage,
    hidden: torch.Tensor,
    labels: torch.Tensor,
    segments: torch.Tensor,
    weighting: TokenWeighting,
    num_items: int | torch.Tensor | None = None,
    structural: bool = True,
) -> torch.Tensor:
    """Loss of the hidden states of a packed row, summed over its supervised tokens and divided by
    ``num_items``.

    :param hidden: ``(n, dim)`` output of :meth:`mirage.model.Mirage.forward_train`.
    :param labels: ``(n,)`` next-token targets, :data:`IGNORE` where not supervised.
    :param segments: ``(n,)`` stream of each position.
    :param num_items: Number of supervised tokens over all the gradient accumulation steps and
        devices; defaults to the number in this row.
    :param structural: Whether the output vocabulary has the two structural tokens (Phase 0
        trains without them).
    """
    keep = labels != IGNORE
    hidden, labels, segments = hidden[keep], labels[keep], segments[keep]
    tokens = model.structural
    margins = hidden.detach() @ (tokens.head[1] - tokens.head[0]) + (
        tokens.bias[1] - tokens.bias[0]
    )
    weights = weighting(labels[None], segments[None], margins[None])[0]
    num_items = max(len(labels), 1) if num_items is None else num_items

    def chunk_loss(h: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        logits = model.logits(h) if structural else model.lm_head(h)
        return stream_loss(logits, y, w, num_items)

    chunks = zip(hidden.split(CHUNK), labels.split(CHUNK), weights.split(CHUNK))
    # A row without supervised token still gives a (null) gradient to every parameter it used
    return sum(
        (checkpoint(chunk_loss, *chunk, use_reentrant=False) for chunk in chunks),
        start=0.0 * hidden.sum(),
    )
