"""Jakal-Net V2.3: global context, query-based inference, explicit memory states."""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from jakal_net.core import Layer
from jakal_net.memory_state import (
    MemoryScanOutput,
    ModelRecurrentState,
)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        scale = torch.rsqrt(work.square().mean(dim=-1, keepdim=True) + self.eps)
        return (work * scale).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, output_dim: int | None = None) -> None:
        super().__init__()
        self.gate = nn.Linear(dim, hidden_dim, bias=False)
        self.value = nn.Linear(dim, hidden_dim, bias=False)
        self.output = nn.Linear(hidden_dim, output_dim or dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.output(F.silu(self.gate(x)) * self.value(x))


class QueryProjection(nn.Module):
    """Two linear projections of a pre-normalized current state."""

    def __init__(self, dim: int, query_dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.qg = nn.Linear(dim, query_dim, bias=False)
        self.qa = nn.Linear(dim, query_dim, bias=False)

    def forward(self, state: Tensor) -> tuple[Tensor, Tensor]:
        state = self.norm(state)
        return self.qg(state), self.qa(state)


class JAttn(nn.Module):
    """Signed dense attention: SiLU(Sg) * Sa / (1 + row absolute sum).

    Queries are already projected. Keys and values are private to the answering
    module. Each head uses its own residual-L1 denominator; no graph is stored.
    """

    def __init__(self, memory_dim: int, query_dim: int, heads: int) -> None:
        super().__init__()
        if heads <= 0 or query_dim <= 0 or query_dim % heads:
            raise ValueError("heads must be positive and divide query_dim.")
        self.heads = heads
        self.query_dim = query_dim
        self.head_dim = query_dim // heads
        self.kg = nn.Linear(memory_dim, query_dim, bias=False)
        self.ka = nn.Linear(memory_dim, query_dim, bias=False)
        self.value = nn.Linear(memory_dim, query_dim, bias=False)

    def _heads(self, x: Tensor) -> Tensor:
        return x.reshape(*x.shape[:-1], self.heads, self.head_dim).transpose(-3, -2)

    def project_memory(self, memory: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self._heads(self.kg(memory)), self._heads(self.ka(memory)), self._heads(self.value(memory))

    def _connection_weights(self, qg: Tensor, qa: Tensor, kg: Tensor, ka: Tensor) -> Tensor:
        qg, qa = self._heads(qg), self._heads(qa)
        # Accumulate scores and denominators in float32 under mixed precision.
        with torch.autocast(device_type=kg.device.type, enabled=False):
            if qg.dtype in (torch.float16, torch.bfloat16):
                qg, qa, kg, ka = (x.float() for x in (qg, qa, kg, ka))
            sg = qg @ kg.transpose(-1, -2) / math.sqrt(self.head_dim)
            sa = qa @ ka.transpose(-1, -2) / math.sqrt(self.head_dim)
            activation = F.silu(sg) * sa
            return activation / (1 + activation.abs().sum(dim=-1, keepdim=True))

    def connection_weights(self, qg: Tensor, qa: Tensor, memory: Tensor) -> Tensor:
        return self._connection_weights(qg, qa, self._heads(self.kg(memory)), self._heads(self.ka(memory)))

    def attend_projected(self, qg: Tensor, qa: Tensor, projected: tuple[Tensor, Tensor, Tensor]) -> Tensor:
        kg, ka, values = projected
        weights = self._connection_weights(qg, qa, kg, ka)
        response = weights.to(values.dtype) @ values
        return response.transpose(-3, -2).reshape(*qg.shape[:-1], self.query_dim)

    def forward(self, qg: Tensor, qa: Tensor, memory: Tensor) -> Tensor:
        return self.attend_projected(qg, qa, self.project_memory(memory))


class ContextEncoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ffn_norm = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ff_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden: Tensor, mask: Tensor | None, *, is_causal: bool = False) -> Tensor:
        normalized = self.attention_norm(hidden)
        response, _ = self.attention(
            normalized, normalized, normalized, attn_mask=mask, need_weights=False, is_causal=is_causal
        )
        hidden = hidden + self.dropout(response)
        return hidden + self.dropout(self.ffn(self.ffn_norm(hidden)))


class MemoryModule(nn.Module):
    """Functional memory module: callers own its [batch, slots, dim] state."""

    def __init__(
        self,
        slots: int,
        dim: int,
        query_dim: int,
        heads: int,
        ff_dim: int,
        update_rate: float,
        writable: bool = True,
    ) -> None:
        super().__init__()
        self.slots, self.dim = slots, dim
        self.update_rate = update_rate
        # Distinct learned seeds break slot symmetry; runtime state is external.
        self.initial_state = nn.Parameter(torch.empty(slots, dim))
        nn.init.normal_(self.initial_state, std=0.02)
        self.query_projection = QueryProjection(dim, query_dim)
        self.retrieval = JAttn(dim, query_dim, heads)
        self.interaction_output = nn.Linear(query_dim, dim, bias=False)
        self.interaction_norm = RMSNorm(dim)
        self.interaction_ffn = SwiGLU(dim, ff_dim)
        self.update_candidate = SwiGLU(2 * dim, ff_dim, dim)
        self.update_gate = nn.Linear(2 * dim, dim)
        self.write_attention = JAttn(query_dim, query_dim, heads) if writable else None
        self.write_output = nn.Linear(query_dim, dim, bias=False) if writable else None

    def initialize(self, batch_size: int, *, device, dtype) -> Tensor:
        return (
            self.initial_state.to(device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1, -1).clone()
        )

    def query(self, state: Tensor) -> tuple[Tensor, Tensor]:
        return self.query_projection(state)

    def ask(self, qg: Tensor, qa: Tensor, state: Tensor, *, projected=None) -> Tensor:
        return (
            self.retrieval(qg, qa, state)
            if projected is None
            else self.retrieval.attend_projected(qg, qa, projected)
        )

    def update(self, state: Tensor, response: Tensor, *, candidate: Tensor | None = None) -> Tensor:
        combined = torch.cat((state, response), dim=-1)
        if candidate is None:
            candidate = self.update_candidate(combined)
        gate = torch.sigmoid(self.update_gate(combined))
        return state + self.update_rate * gate * (candidate - state)

    def write(self, state: Tensor, representation: Tensor) -> Tensor:
        if self.write_attention is None or self.write_output is None:
            raise ValueError("External writes target fast memory only.")
        qg, qa = self.query(state)
        response = self.write_output(self.write_attention(qg, qa, representation))
        return self.update(state, response)

    def interact(self, state: Tensor) -> Tensor:
        qg, qa = self.query(state)
        response = self.interaction_output(self.ask(qg, qa, state))
        residual = state + response
        candidate = residual + self.interaction_ffn(self.interaction_norm(residual))
        return self.update(state, response, candidate=candidate)


class MemoryNetwork(nn.Module):
    def __init__(
        self,
        *,
        slots: Sequence[int],
        dims: Sequence[int],
        rates: Sequence[float],
        query_dim: int,
        heads: int,
        ff_dim: int,
    ) -> None:
        super().__init__()
        self.memories = nn.ModuleList(
            MemoryModule(n, d, query_dim, heads, ff_dim, rate, writable=(i == 0))
            for i, (n, d, rate) in enumerate(zip(slots, dims, rates, strict=True))
        )
        # (requester, responder): slower asks faster to consolidate; reverse refines.
        self.connections = tuple(
            (i, j) for i in range(len(slots)) for j in (i - 1, i + 1) if 0 <= j < len(slots)
        )
        self.response_outputs = nn.ModuleDict(
            {f"{i}_{j}": nn.Linear(query_dim, dims[i], bias=False) for i, j in self.connections}
        )

    def project_memories(self, states: tuple[Tensor, ...]) -> tuple[tuple[Tensor, Tensor, Tensor], ...]:
        # The cache is local to one forward and remains connected to autograd.
        return tuple(
            module.retrieval.project_memory(state)
            for module, state in zip(self.memories, states, strict=True)
        )

    def forward(self, states: tuple[Tensor, ...], write_repr: Tensor) -> tuple[Tensor, ...]:
        written = (self.memories[0].write(states[0], write_repr), *states[1:])
        interacted = tuple(
            module.interact(state) for module, state in zip(self.memories, written, strict=True)
        )
        # Read one snapshot for every path so loop order cannot change responses.
        responses = [torch.zeros_like(state) for state in interacted]
        queries = (
            tuple(module.query(state) for module, state in zip(self.memories, interacted, strict=True))
            if self.connections
            else ()
        )
        projected = self.project_memories(interacted) if self.connections else ()
        for i, j in self.connections:
            qg, qa = queries[i]
            response = self.memories[j].ask(qg, qa, interacted[j], projected=projected[j])
            responses[i] = responses[i] + self.response_outputs[f"{i}_{j}"](response)
        return tuple(
            module.update(state, response) if len(interacted) > 1 else state
            for module, state, response in zip(self.memories, interacted, responses, strict=True)
        )


class InferenceStage(nn.Module):
    def __init__(self, dim: int, ff_dim: int, memory_count: int, dropout: float) -> None:
        super().__init__()
        self.query_projection = QueryProjection(dim, dim)
        self.response_fusion = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(memory_count))
        self.ffn_norm = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ff_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, hidden: Tensor, network: MemoryNetwork, states: tuple[Tensor, ...], projected
    ) -> Tensor:
        qg, qa = self.query_projection(hidden)
        responses = [
            output(module.ask(qg, qa, state, projected=cache))
            for output, module, state, cache in zip(
                self.response_fusion, network.memories, states, projected, strict=True
            )
        ]
        hidden = hidden + self.dropout(torch.stack(responses).sum(dim=0))
        return hidden + self.dropout(self.ffn(self.ffn_norm(hidden)))


class _TokenEmbeddingStack(nn.Module):
    def __init__(self, vocab_size: int, dim: int, max_seq_len: int) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.position_embedding = nn.Embedding(max_seq_len, dim)

    def forward(self, input_ids: Tensor) -> Tensor:
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        return self.token_embedding(input_ids) + self.position_embedding(positions)


class CausalMemoryLM(nn.Module):
    """V2.3 model. All inference stages read the incoming memory snapshot.

    New states are formed only after inference and are returned explicitly.
    Carry them only to later chunks of the same document. Old trace-model
    checkpoints/configurations are intentionally incompatible with V2.3.
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        dim: int = 256,
        max_seq_len: int = 2048,
        context_layers: int = 2,
        inference_stages: int = 4,
        heads: int = 4,
        ff_dim: int = 768,
        dropout: float = 0.0,
        memory_slots: Sequence[int] = (256, 64, 16),
        memory_dims: Sequence[int] | None = None,
        memory_update_rates: Sequence[float] = (0.5, 0.1, 0.01),
        share_inference_weights: bool = False,
        causal: bool = True,
        tie_embedding_head: bool = True,
    ) -> None:
        super().__init__()
        if min(vocab_size, dim, max_seq_len, context_layers, inference_stages, ff_dim) <= 0:
            raise ValueError("vocab_size, dim, max_seq_len, layer counts and ff_dim must be positive.")
        if heads <= 0 or dim % heads:
            raise ValueError("heads must be positive and divide dim.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1).")
        slots = tuple(memory_slots)
        dims = tuple(memory_dims) if memory_dims is not None else (dim,) * len(slots)
        rates = tuple(memory_update_rates)
        if not slots or len(slots) != len(dims) or len(slots) != len(rates):
            raise ValueError(
                "memory_slots, memory_dims and memory_update_rates must have matching nonzero lengths."
            )
        if any(n <= 0 for n in slots) or any(d <= 0 for d in dims):
            raise ValueError("memory slots and dimensions must be positive.")
        if any(not 0 <= rate <= 1 for rate in rates):
            raise ValueError("memory_update_rates must be in [0, 1].")
        self.vocab_size, self.dim, self.max_seq_len = vocab_size, dim, max_seq_len
        self.memory_slots, self.memory_dims = slots, dims
        self.inference_stage_count = inference_stages
        self.share_inference_weights = share_inference_weights
        self.causal = causal
        self.s_module = _TokenEmbeddingStack(vocab_size, dim, max_seq_len)
        self.context_encoder = nn.ModuleList(
            ContextEncoderBlock(dim, heads, ff_dim, dropout) for _ in range(context_layers)
        )
        self.inference_core = nn.ModuleList(
            InferenceStage(dim, ff_dim, len(slots), dropout)
            for _ in range(1 if share_inference_weights else inference_stages)
        )
        self.memory_network = MemoryNetwork(
            slots=slots, dims=dims, rates=rates, query_dim=dim, heads=heads, ff_dim=ff_dim
        )
        self.write_projection = nn.Linear(dim, dim, bias=False)
        self.output_norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        nn.init.normal_(self.s_module.token_embedding.weight, std=0.02)
        nn.init.normal_(self.s_module.position_embedding.weight, std=0.02)
        if tie_embedding_head:
            self.lm_head.weight = self.s_module.token_embedding.weight
        self._track_stats = False
        self._last_stats: dict[str, float] = {}

    def set_track_stats(self, enabled: bool) -> None:
        self._track_stats = enabled
        self._last_stats = {}

    def collect_internal_stats(self) -> dict[str, float]:
        return dict(self._last_stats)

    def initialize_memory_state(self, batch_size: int, *, device=None, dtype=None) -> tuple[Tensor, ...]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        return tuple(
            memory.initialize(batch_size, device=device, dtype=dtype)
            for memory in self.memory_network.memories
        )

    def _coerce_memory_state(
        self, memory_state, hidden: Tensor, reset_mask: Tensor | None
    ) -> tuple[Tensor, ...]:
        batch_size = hidden.shape[0]
        if isinstance(memory_state, ModelRecurrentState):
            memory_state = memory_state.memory_state
        fresh_start = memory_state is None
        states = (
            self.initialize_memory_state(batch_size, device=hidden.device, dtype=hidden.dtype)
            if memory_state is None
            else tuple(memory_state)
        )
        if len(states) != len(self.memory_slots):
            raise ValueError(f"memory_state must contain {len(self.memory_slots)} tensors.")
        if reset_mask is not None and reset_mask.shape != (batch_size,):
            raise ValueError(f"reset_mask must have shape ({batch_size},).")
        result = []
        for i, (state, module) in enumerate(zip(states, self.memory_network.memories, strict=True)):
            expected = (batch_size, module.slots, module.dim)
            if not isinstance(state, Tensor) or state.shape != expected:
                raise ValueError(f"memory_state[{i}] must have shape {expected}.")
            state = state.to(device=hidden.device, dtype=hidden.dtype)
            if reset_mask is not None and not fresh_start:
                fresh = module.initial_state.to(device=hidden.device, dtype=hidden.dtype).unsqueeze(0)
                state = torch.where(
                    reset_mask.to(device=hidden.device, dtype=torch.bool)[:, None, None], fresh, state
                )
            result.append(state)
        return tuple(result)

    def forward(
        self,
        input_ids: Tensor,
        *,
        memory_state: Sequence[Tensor] | ModelRecurrentState | None = None,
        reset_mask: Tensor | None = None,
        return_memory_state: bool = False,
        return_layers: bool = False,
        return_logits: bool = True,
        update_memory: bool = True,
    ) -> Tensor | MemoryScanOutput:
        if input_ids.ndim != 2 or input_ids.shape[0] == 0 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must have nonempty shape [batch, sequence].")
        seq_len = input_ids.shape[1]
        if seq_len > self.max_seq_len:
            raise ValueError(f"input sequence length {seq_len} exceeds max_seq_len={self.max_seq_len}.")
        hidden = self.s_module(input_ids)
        states = self._coerce_memory_state(memory_state, hidden, reset_mask)
        mask = (
            torch.ones(seq_len, seq_len, device=hidden.device, dtype=torch.bool).triu(1)
            if self.causal
            else None
        )
        for block in self.context_encoder:
            hidden = block(hidden, mask, is_causal=self.causal)
        context = hidden
        projected = self.memory_network.project_memories(states)
        for r in range(self.inference_stage_count):
            stage = self.inference_core[0 if self.share_inference_weights else r]
            hidden = stage(hidden, self.memory_network, states, projected)
        output = self.output_norm(hidden)
        logits = self.lm_head(output) if return_logits else output.new_empty((0,))
        if not (return_memory_state or return_layers):
            return logits
        next_states = self.memory_network(states, self.write_projection(hidden)) if update_memory else states
        if self._track_stats:
            self._last_stats = {
                f"memory/{i}/rms": float(state.detach().float().square().mean().sqrt().item())
                for i, state in enumerate(next_states)
            }

        def layer(value: Tensor) -> Layer:
            return Layer(
                dim=self.dim, num_nodes=seq_len, state=torch.linalg.vector_norm(value, dim=-1), val=value
            )

        return MemoryScanOutput(
            logits=logits,
            memory_state=next_states,
            sequence_layer=layer(context) if return_layers else None,
            query_layer=layer(output) if return_layers else None,
        )


JakalNet = CausalMemoryLM
