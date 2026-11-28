"""Shared explicit recurrent-state containers for current and archived models."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from jakal_net.core import Layer


@dataclass(frozen=True, slots=True)
class ModelRecurrentState:
    memory_state: tuple[Tensor, ...]
    knowledge_state: Tensor | None = None


@dataclass(frozen=True, slots=True)
class MemoryScanOutput:
    logits: Tensor
    memory_state: tuple[Tensor, ...]
    knowledge_state: Tensor | None = None
    sequence_layer: Layer | None = None
    query_layer: Layer | None = None

    @property
    def recurrent_state(self) -> ModelRecurrentState:
        return ModelRecurrentState(
            memory_state=self.memory_state,
            knowledge_state=self.knowledge_state,
        )


class ValueNormStateProjection(nn.Module):
    def __init__(self, *, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, val: Tensor) -> Tensor:
        return torch.linalg.vector_norm(val, ord=2, dim=-1, keepdim=True).clamp_min(self.eps)


