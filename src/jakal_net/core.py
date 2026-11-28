"""Tensor container for V2.3 sequence diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass(slots=True)
class Layer:
    dim: int
    num_nodes: int
    state: Tensor
    val: Tensor

    def __post_init__(self) -> None:
        if self.dim <= 0:
            raise ValueError("dim must be positive.")
        if self.num_nodes <= 0:
            raise ValueError("num_nodes must be positive.")
        if self.state.ndim < 1:
            raise ValueError("state must end with [num_nodes].")
        if self.val.ndim < 2:
            raise ValueError("val must end with [num_nodes, dim].")
        if self.state.shape[-1] != self.num_nodes:
            raise ValueError(f"state.shape[-1] must be {self.num_nodes}, got {self.state.shape[-1]}.")
        if self.val.shape[-2] != self.num_nodes:
            raise ValueError(f"val.shape[-2] must be {self.num_nodes}, got {self.val.shape[-2]}.")
        if self.val.shape[-1] != self.dim:
            raise ValueError(f"val.shape[-1] must be {self.dim}, got {self.val.shape[-1]}.")
        if self.val.shape[:-1] != self.state.shape:
            raise ValueError("val must match state on every dimension except the trailing value dim.")
