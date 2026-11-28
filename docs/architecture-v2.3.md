# Jakal-Net V2.3 execution contract

The current architecture is **Query-Coupled Hierarchical Memory Network**.
See [README](../README.md) for equations, API, defaults, and training commands.

## Naming migration

| Previous name | Current name |
| --- | --- |
| Local Propagation | Context Encoding |
| Processing Module | Inference Core |
| Working State | Inference State |
| Sparse Propagation | Memory Interaction |
| Transition | Inter-Memory Query |
| Memory Read | Memory Retrieval |
| State Transformation | State FFN |
| Memory Integration | Response Fusion |
| Memory Write | Memory Write |
| Hierarchical Memory Bank | Memory Network |
| Sparse Bilinear Attention | JAttn |
| Memory Update | Memory Update |
| Bottom-up Consolidation | Memory Consolidation |
| Top-down Propagation | Memory Refinement |

The original shared knowledge-table model (`legacy_causal_memory_lm.py`) differs
from both the older propagation designs and the current query-memory model.
It is retained solely for existing experiments and checkpoint access.

## Dataflow

```mermaid
flowchart TD
    X[Input embeddings] --> E[Global Context Encoder]
    E --> I[Inference Core]
    I --> O[Output head]
    M[Incoming Memory Network] -->|Responses| I
    I -->|Queries| M
    I -->|Final state after inference| U[Memory Formation]
    M --> U
    U --> N[Next chunk memory]
```

`M_t` remains fixed throughout the context/inference/output computation.
`M_(t+1)` is an explicit output, never input to the current chunk's inference.
The context encoder has a causal mask for LM use and no mask for bidirectional
encoder experiments. Current input states produce both queries by linear
projection after RMSNorm; no separate query generator is used.

## Memory Formation schedule

1. Project the final, pre-output-norm inference state for writing.
2. Fast memory queries that representation with its own state-derived queries.
3. Apply fast-memory gated interpolation.
4. Each memory performs internal JAttn, a projected residual and a pre-RMSNorm
   SwiGLU FFN; apply its gated interpolation to the resulting candidate.
5. Read the resulting snapshot for all adjacent inter-memory paths. The slower
   requester consolidates faster memory; the faster requester refines from
   slower memory. Sum path-specific projected responses per requester.
6. Apply one gated candidate update per requester and return the tensors.

Different memory dimensions map to the same per-head query space. Each memory
owns its query/key/value projections. Each inference stage owns linear query
projections, per-memory output projections, and its State FFN. Shared-stage
mode reuses that same module for every inference round. Write attention uses
its own key/value projections for the external representation.

The snapshot schedule is an implementation choice where the supplied design
leaves inter-memory ordering open. It avoids in-place updates and order-dependent
responses. It does not run repeated consolidation/refinement sweeps in a chunk.

## State ownership and optimization

Each incoming state is a tensor `[batch, n_l, d_l]`. Fresh/reset memory uses
learned, distinct slot seeds to avoid permutation-symmetric zero slots. Forward
passes allocate new tensors and preserve autograd connections across chunks.
Runtime tensors are not registered parameters or buffers and do not appear in
`state_dict()`. No optimizer is needed to form a runtime memory update.

Caller responsibilities:

- Carry memory only forward in chronological order, preserving batch-row identity.
- Reset selected rows when their documents or independent sessions change.
- Detach after the desired training span, before reusing a graph after backward.
- Persist both weights and explicit memory when resuming a live session.

The default trainer uses two chunks per backward and the final chunk's LM loss.
This is necessary because logits are computed before new memory formation.
Detaching after every chunk would leave the write/update-only parameters
without a learning signal. Mixed-precision JAttn score calculation and L1
normalization use float32; float64 is preserved for numerical gradient tests.

## Checkpoint migration

There is no faithful automatic conversion from a learned dense slot relation
matrix and per-layer traces to stateful JAttn modules. Old checkpoints must be
loaded with `jakal_net.legacy_causal_memory_lm.CausalMemoryLM` and the original
configuration. New models need fresh training. Unsupported old constructor
keywords raise `TypeError` instead of silently selecting another architecture.
