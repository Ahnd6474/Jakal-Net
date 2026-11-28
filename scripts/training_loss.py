"""Bound vocabulary-logit activation memory without changing masked LM loss."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _block_loss(hidden: Tensor, weight: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    logits = F.linear(hidden, weight)
    losses = F.cross_entropy(logits.float(), target, reduction="none")
    return (losses * mask).sum()


def chunked_lm_loss(
    hidden: Tensor, weight: Tensor, target: Tensor, mask: Tensor, chunk_size: int = 256
) -> Tensor:
    """Use dense CPU loss or bounded, recomputed CUDA vocabulary blocks.

    The checkpointed function contains no randomness. Model activations and
    state retain their usual graphs; only the CUDA LM head and CE recompute.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    hidden = hidden.flatten(0, -2)
    target, mask = target.flatten(), mask.flatten()
    # On CPU, a single ordinary CE block is faster than recomputation and
    # avoids checkpoint bookkeeping. CUDA keeps vocabulary activations bounded.
    if hidden.device.type != "cuda":
        return _block_loss(hidden, weight, target, mask) / mask.sum().clamp_min(1)
    return _recomputed_lm_loss(hidden, weight, target, mask, chunk_size)


def _recomputed_lm_loss(
    hidden: Tensor, weight: Tensor, target: Tensor, mask: Tensor, chunk_size: int
) -> Tensor:
    """Device-independent implementation, also tested on CPU for math/gradients."""
    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, hidden.shape[0], chunk_size):
        inputs = (
            hidden[start : start + chunk_size],
            weight,
            target[start : start + chunk_size],
            mask[start : start + chunk_size],
        )
        loss = (
            checkpoint(_block_loss, *inputs, use_reentrant=False, preserve_rng_state=False)
            if torch.is_grad_enabled()
            else _block_loss(*inputs)
        )
        total = total + loss
    return total / mask.sum().clamp_min(1)
