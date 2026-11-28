# Jakal-Net V2.3

**Query-Coupled Hierarchical Memory Network** implemented in PyTorch.

Jakal-Net combines a global softmax **Context Encoder**, a query-based
**Inference Core**, and an independent, dynamic **Memory Network**. `JakalNet` and
`CausalMemoryLM` select this architecture.

Earlier architectures and experiment launchers are available in Git history.
The current source tree contains V2.3 only. Previous experiment results do not
establish V2.3 quality or speed; fresh training is required.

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

Core training requires PyTorch and `tokenizers`. Install optional corpus and
Hugging Face tools with `pip install -r requirements-data.txt`; install
`tensorboard` separately to use `--tensorboard`. A CUDA compiler or vendored
kernel library is not required.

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

One training loop uses **AdamW with a constant learning rate**, a fixed batch
size, and fixed chronological memory spans. Every chunk contributes an LM loss.
There are no curriculum stages, parameter-freezing schedules, learning-rate
schedules, optimizer variants, automatic batch-size searches, or training
prefetch modes.

```bash
PYTHONPATH=src python scripts/train_causal_memory_lm.py \
  --text-file corpus.txt --steps 1000 \
  --output-dir artifacts/training_runs/v2_3
```

Use `--device cuda --precision bf16` on a compatible NVIDIA GPU. `--device auto`
selects CUDA when available and CPU otherwise; fp32 is the portable default.
`--jsonl-source` can be repeated for JSONL corpora, including dialogue records.
Raw data uses a byte-BPE tokenizer by default; `--vocab-size` and
`--tokenizer-prefix` control its vocabulary and cache. Optional Hugging Face
support uses `--tokenizer hf_auto --hf-tokenizer-model PATH_OR_ID`.

| Training option | Default | Meaning |
| --- | --- | --- |
| `--steps` | 1000 | Total optimizer updates, including restored updates |
| `--batch-size` | 4 | Independent document streams per rank |
| `--memory-span` | 2 | Connected chronological chunks per backward pass |
| `--grad-accum-steps` | 1 | Spans accumulated per optimizer update |
| `--learning-rate` | 0.0003 | Constant AdamW learning rate |
| `--weight-decay` | 0.01 | AdamW weight decay |
| `--grad-clip` | 1.0 | Gradient norm limit |
| `--loss-chunk-size` | 256 | CUDA vocabulary-logit block size in token positions |
| `--eval-interval` | 100 | Evaluate after this many optimizer updates |
| `--checkpoint-interval` | 100 | Save `last.pt` at this interval and at the end |

Memory spans must contain **at least two connected chunks** so later losses
train the earlier post-inference writer. Each batch row keeps its own document
and advances in order; rows reset when their documents end. Document order is
shuffled between traversals. Memory is detached after each backward pass.
If a row starts a new document on every chunk, it provides no cross-chunk
writer signal. An update consumes `batch_size × memory_span × grad_accum_steps`
chunks per rank. There is no epoch estimator or stage-dependent step budget.

### Runtime optimizations

Memory key/value projections are computed once per incoming snapshot and reused
across inference stages. Inter-memory paths also share snapshot projections and
requester queries. These caches are local to one forward and keep their autograd
graphs; no runtime states are detached or stored inside the model. Context
attention passes the causal hint to PyTorch's SDPA backend.

On CUDA, the trainer skips the full vocabulary output and computes LM-head loss
in `--loss-chunk-size` blocks. Only the projection and cross-entropy are
recomputed during backward, bounding their vocabulary activation storage. For
2048 token positions and vocabulary 16,384, one fp32 logits block goes from
128 MiB to at most 16 MiB with the default 256-position blocks. This is a bound
on one logits allocation, not a measured reduction in total VRAM. CPU uses one
ordinary dense head loss because recomputation was slower in the measured CPU
workload. Masking and the training objective remain the same.

New CUDA runs select fused AdamW and use non-blocking batch copies. Loss logging
copies a scalar to CPU once per optimizer step; evaluation avoids per-chunk loss
copies and skips the final memory update in each document. Model parameter names
and versioned checkpoint layout are unchanged. Execution tuning does not add
new training stages or schedules.

A single-thread CPU synthetic benchmark measured about 11% higher throughput
(1260 to 1401 tokens/s); CPU peak RSS was essentially unchanged. CUDA speed,
actual VRAM use, and multi-rank communication have not been measured. See the
[optimization validation](reports/2026-11-28-training-optimization.md) for the
workload, raw results, and numerical comparisons.

```bash
python scripts/benchmark_training.py --device cpu --steps 10 --warmup 3
```

### Existing data and preprocessing

`--pretokenized-path cache.pt` reads one existing flat-v2 tokenized cache.
`--pretokenized-dir shards/` indexes existing flat-v2 shards and loads token
tensors lazily through one cache; `--max-loaded-shards` defaults to 2.
`--seq-len` must match the stored chunk length.

Corpus builders, `train_hf_fast_bpe_tokenizer.py`, `build_pretokenized_cache.py`,
and `pretokenize_causal_memory_shards.py` remain available. Their parsing,
tokenization, masks, and cache serialization live in `scripts/training_data.py`
and no longer import the trainer. Offline data preparation can still use
workers; it does not add alternate execution paths to the training loop.

### Evaluation and resume

Validation uses held-out documents, resets memory for each document, and
reports token-weighted loss. A single long input document is split into
disjoint chronological chunk groups when there are no separate documents.
`history.jsonl` records losses and the constant LR. `--tensorboard` optionally
writes the same scalar metrics.

Resume with the same data, tokenizer, model, and fixed training arguments:

```bash
PYTHONPATH=src python scripts/train_causal_memory_lm.py \
  --text-file corpus.txt --steps 2000 \
  --output-dir artifacts/training_runs/v2_3 \
  --resume artifacts/training_runs/v2_3/last.pt
```

A checkpoint includes weights, AdamW state, runtime memory, document-row
positions, shuffle state, and random-number states. Resume checks its model
and training configuration and its source-file fingerprint. Dropout training
has an exact CPU resume regression test. Checkpoints from earlier trainer
implementations are incompatible; flat-v2 data caches remain usable.

`torchrun` is supported through its standard rank environment variables.
Each rank saves its own `last.rankN.pt` alongside rank 0's `last.pt`; preserve
all files and the same world size for resume. Intermediate chunk forwards and
accumulation steps defer DDP synchronization until their shared backward.
Local reducer tests use one rank and an identity communication hook; actual
multi-rank communication, CUDA/TPU parity, and compiled execution are unverified.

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
Trainer tests cover chronological row state, lazy cache parity, exact resume,
writer updates, fixed CLI options, and local DDP reducer bookkeeping.

See [cleanup validation](reports/2026-11-28-training-cleanup.md) and
[optimization validation](reports/2026-11-28-training-optimization.md) for checks.

Core code is in `src/jakal_net/`, training utilities in `scripts/`, architecture
notes in `docs/`, and historical outputs in `artifacts/` and `reports/`.
See [the architecture specification](docs/architecture-v2.3.md) for the naming
migration and execution contract. License: [MIT](LICENSE).
