# Jakal-Net V2.3

**Query-Coupled Hierarchical Memory Network** implemented in PyTorch.

Jakal-Net combines a global softmax **Context Encoder**, a query-based
**Inference Core**, and an independent, dynamic **Memory Network**. `JakalNet`,
`CausalMemoryLM`, and `CausalHierarchicalMemoryLM` all select this architecture.

The previous shared knowledge-table / dense-relation model is archived in
`jakal_net.legacy_causal_memory_lm`. Its checkpoints and runtime states are
incompatible with V2.3. Existing experiment results do not establish V2.3's
accuracy, speed, or memory usefulness; those require new training runs.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=src
```

Python 3.10+ is recommended. Install the PyTorch wheel appropriate for your CPU
or CUDA environment. On Windows, activate `.venv\Scripts\Activate.ps1` and set
`$env:PYTHONPATH = "src"`.

## Quick start

```python
import torch
from jakal_net import JakalNet

model = JakalNet(vocab_size=16_384)
x = torch.randint(0, 16_384, (2, 128))
first = model(x, return_memory_state=True)
print(first.logits.shape)  # [2, 128, 16384]
print([m.shape for m in first.memory_state])
# [torch.Size([2, 256, 256]), torch.Size([2, 64, 256]), torch.Size([2, 16, 256])]

# Subsequent chronological chunks of the same documents:
next_x = torch.randint(0, 16_384, (2, 128))
second = model(
    next_x,
    memory_state=first.recurrent_state,
    reset_mask=torch.tensor([False, True]),  # row 1 starts a new document
    return_memory_state=True,
)
```

With no output flags, `model(x)` returns logits. `return_memory_state=True`
returns a `MemoryScanOutput` with the next memory tensors. `return_layers=True`
also exposes the context representation in `sequence_layer` and normalized
final inference representation in `query_layer`. `return_logits=False` skips
the vocabulary projection for chunked-head loss. `update_memory=False` returns
the incoming, optionally reset states without forming new memories.

Runtime memory belongs to the caller; a forward pass never mutates supplied
states or model weights. Fresh rows use distinct learned slot seeds. Reset
rows at document boundaries and keep each batch row attached to its own stream.
Save the returned memory tensors separately from `model.state_dict()` when
saving a live session. Calls without returned states discard memory updates.

## Architecture

![Jakal-Net V2.3](docs/architecture.svg)

1. **Context Encoding:** token and position embeddings, followed by global
   softmax attention and SwiGLU FFNs, each with pre-RMSNorm and residuals.
2. **Memory-assisted Inference:** linearly project the normalized inference
   state to `qg, qa`; ask every memory module; sum per-memory projected responses;
   apply a residual SwiGLU State FFN. Repeat for each inference stage.
3. **Output:** normalize the final inference state and compute logits.
4. **Memory Formation:** project the final state, write to fast memory, perform
   internal Memory Interaction, then adjacent Inter-Memory Queries. Return the
   updated tensors for the next chunk.

Every inference stage reads **the same incoming memory snapshot**. Memory
formation happens after the current logits, preventing a causal LM from reading
future tokens through a memory updated from that same chunk. Global attention
is causal by default; `causal=False` enables bidirectional context for encoder
experiments. A task-specific classification head is not included.

### JAttn

Only memory-related attention uses JAttn. Each head computes

```math
S_g = Q_g K_g^T / \sqrt{d_h}, \qquad S_a = Q_a K_a^T / \sqrt{d_h}
```

```math
A = \operatorname{SiLU}(S_g) \odot S_a, \qquad
\widetilde A_{ij} = \frac{A_{ij}}{1 + \sum_k |A_{ik}|}, \qquad
R = \widetilde A V.
```

Queries are linear projections of normalized requester states. Each answering
module owns its key and value projections. Signed weights permit positive and
negative contributions. There is no softmax, top-k routing, or stored slot
adjacency matrix. JAttn is **dense**: dynamically computing connections does
not make their computation sparse. Scores and denominators accumulate in
float32 for fp16/bf16 input projections.

### Memory Network

Memory is indexed **fast → intermediate → slow**. Each module supports
`query(state)`, `ask(qg, qa, state)`, `interact(state)`, and
`update(state, response)`. States have shape `[batch, slots, memory_dim]`;
optional `memory_dims` supports distinct widths with a common query space.

| Requester | Responder | Role |
| --- | --- | --- |
| Intermediate | Fast | Memory Consolidation |
| Slow | Intermediate | Memory Consolidation |
| Fast | Intermediate | Memory Refinement |
| Intermediate | Slow | Memory Refinement |
| Inference Core | Every module | Memory Retrieval |

Inter-Memory Query paths read a single snapshot after writing and internal
interaction. Responses are projected separately per path, summed per requester,
and applied once. This synchronous schedule makes results independent of loop
order; information advances one adjacent level per such exchange.

All writes and interactions use gated interpolation:

```math
G = \sigma(W_g[M;C] + b_g), \qquad
M' = M + \alpha G \odot (\widehat M - M).
```

Writes and inter-memory updates use a SwiGLU candidate from `[M; C]`. Internal
interaction uses `U = M + C`, then candidate `U + FFN(RMSNorm(U))`, followed by
the same gated update. Only fast memory accepts external writes.

## Configuration

| Argument | Default | Meaning |
| --- | --- | --- |
| `dim` | 256 | Context and inference width |
| `context_layers` | 2 | Global softmax attention blocks |
| `inference_stages` | 4 | Query, Response Fusion, State FFN rounds |
| `heads` | 4 | Context and memory attention heads |
| `ff_dim` | 768 | SwiGLU hidden width |
| `memory_slots` | `(256, 64, 16)` | Fast, intermediate, slow slots |
| `memory_update_rates` | `(0.5, 0.1, 0.01)` | Per-update interpolation rates |
| `memory_dims` | `None` | Defaults each memory width to `dim` |
| `share_inference_weights` | `False` | Reuse one stage across all inference rounds |
| `causal` | `True` | Mask future tokens in global context attention |
| `dropout` | 0 | Context and inference residual dropout |
| `max_seq_len` | 2048 | Maximum context length per chunk |
| `tie_embedding_head` | `True` | Share token embedding and LM-head weights |

Slot counts, rates, and module count are experiment settings. If changing module
count, supply matching slot, width, and rate lists. Rates apply to each operation,
not once to the combined effect of an entire chunk.

## Training

The main trainer selects V2.3 by default:

```bash
PYTHONPATH=src python scripts/train_causal_memory_lm.py \
  --text-file corpus.txt --device cuda --precision bf16 \
  --dim 256 --context-layers 2 --inference-stages 4 \
  --heads 4 --ff-dim 768 --batch-size 4 --seq-len 512 \
  --memory-slots 256 64 16 --memory-update-rates 0.5 0.1 0.01 \
  --curriculum-stage1-ratio 0 --curriculum-stage2-ratio 0 \
  --curriculum-stage3-span 2
```

Use chronological document chunks with **at least two connected chunks per
backward pass** to train the post-inference writer and memory update paths.
The trainer defaults to stage 3 with a two-chunk span; it backpropagates the
last chunk's loss through prior memory formation, then detaches state before
the next training iteration. Reset document rows normally. If every row resets
before chunk two, that span provides no writer learning signal. A single-chunk
loss can train retrieval and inference, but cannot train the later writes.

Epoch-size estimates include each stage's batch size **and document span**, so
an iteration processing two batches counts both toward `--epochs`. Curriculum
ratios weight their respective chunk consumption when sizing the run and its
optimizer/LR schedules.

For V2.3 DDP training, memory-free warmup skips memory formation and enables
unused-parameter detection. Intermediate chunk forwards defer synchronization
until the final chunk's backward; gradient accumulation retains its outer
`no_sync` policy. Reducer regression tests cover repeated warmup steps, the
transition to connected-memory training, and gradient accumulation using one
local rank with an identity communication hook. Multi-rank communication and
CUDA execution remain unvalidated.

`--share-inference-weights`, `--memory-dims`, and the options above configure the
new model. `--transformer-heads` remains an alias for `--heads`.
`--model-kind transformer` selects the comparison Transformer. Use
`--model-kind legacy_causal_memory` for the old shared-table architecture and
its `--knowledge-*`, `--s-layers`, `--prediction-layers`, and legacy FFN options.
These legacy architecture options do not configure V2.3. The existing
`train_kaggle_tpu_hop1.py` entry point and old launch scripts are historical
experiments; the TPU entry point explicitly imports the archived model.

Native propagation kernels in `native/` implement earlier architectures and
are not used by V2.3. CPU tests do not establish CUDA, TPU, distributed-training,
or compiled execution parity.

## Complexity and limitations

For input length `N`, total memory slots `M`, width `d`, and `L` inference
stages, attention costs are `O(N²d)` per context block, `O(LNMd)` for retrieval,
`O(NMd)` for writing, `O(Σ n_l² d)` for internal interaction, and
`O(Σ n_i n_j d)` for configured inter-memory paths. Projection and FFN costs
are additional. Explicit runtime memory uses `O(Md)` elements per batch row
when widths match. The full architecture is quadratic in input length.

Learned positional embeddings restart within each chunk; this implementation
does not carry a context-attention KV cache. Persistence requires explicit
state passing. Whether memory replacement improves generalization, or fewer
context-attention blocks improve speed at comparable quality, is unverified.

## Testing

```bash
PYTHONPATH=src python -m unittest discover -s tests
PYTHONPATH=src python scripts/smoke_test.py --device cpu
```

Tests cover JAttn math and gradients, causality, independent batch state,
resets, distinct memory widths, sharing, checkpoint round trips, bf16 forward
and backward, and writer gradients through the trainer's two-chunk loss path.
The archived implementation retains separate regression tests.

Core code is in `src/jakal_net/`, training utilities in `scripts/`, architecture
notes in `docs/`, and historical outputs in `artifacts/` and `reports/`.
See [the architecture specification](docs/architecture-v2.3.md) for the naming
migration and execution contract. License: [MIT](LICENSE).
