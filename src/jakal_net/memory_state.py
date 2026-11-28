"""Explicit runtime memory and outputs for Jakal-Net V2.3."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from jakal_net.core import Layer


@dataclass(frozen=True, slots=True)
class ModelRecurrentState:
    memory_state: tuple[Tensor, ...]


@dataclass(frozen=True, slots=True)
class MemoryScanOutput:
    logits: Tensor
    memory_state: tuple[Tensor, ...]
    sequence_layer: Layer | None = None
    query_layer: Layer | None = None

    @property
    def recurrent_state(self) -> ModelRecurrentState:
        return ModelRecurrentState(
            memory_state=self.memory_state,
        )
