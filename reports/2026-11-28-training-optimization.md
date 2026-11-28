# V2.3 training optimization validation

Baseline: commit `8eb4c5c3b70aee01639221be43e16b34280efd71`.
The model architecture, parameter names, fixed AdamW configuration, and
checkpoint format are preserved.

## Changes

- Reuse each memory's incoming key/value projections across all inference
  stages. Reuse inter-memory snapshot projections and requester queries too.
  The caches remain attached to autograd and exist only for the current
  forward. A four-stage retrieval now projects each memory once, rather than
  four times. Avoid redundant cloning of fresh/reset slot seeds.
- Pass the causal hint to context attention's SDPA implementation.
- CUDA loss uses bounded vocabulary blocks (default 256 token positions) and
  standard PyTorch non-reentrant checkpointing of only LM-head/CE computation.
  Ordinary CPU loss remains dense for its measured throughput advantage.
- Select fused AdamW for new CUDA runs and non-blocking batch copies. Existing
  checkpoint optimizer settings continue to restore normally.
- Remove per-chunk scalar loss synchronization. Check/log one accumulated loss
  per optimizer update. Evaluation accumulates on-device, uses inference mode,
  and skips final memory formation when a document has no next chunk.

## CPU measurement

Python 3.12, PyTorch 2.4.1+cpu, one CPU thread. Synthetic workload: batch 2,
sequence length 256, vocabulary 16,384, width 128, FFN width 384, two context
blocks, four inference stages, memory slots 128/32/8, and two-chunk spans.
Three warmup optimizer steps preceded ten timed steps in separate processes.
Both use fp32 and the same initialization/data seeds. This is a scaled
benchmark, not a default-model or language-quality evaluation.

| Metric | Before | After |
| --- | ---: | ---: |
| Seconds per optimizer step | 0.812913 | 0.730765 |
| Token positions per second | 1259.67 | 1401.27 |
| Process peak RSS, MiB | 659.55 | 657.20 |
| Final training loss | 9.728205204 | 9.728204727 |

Observed throughput increased **11.24%** and step time fell **10.11%** in this
run. CPU peak RSS is essentially unchanged. These are short synthetic
measurements on a shared CPU host, not universal performance guarantees.
Raw settings/results: [JSON](2026-11-28-training-optimization.json).

Reproduce the optimized workload:

```bash
python scripts/benchmark_training.py --steps 10 --warmup 3 --output /tmp/after.json
```

Use `--source-root PATH_TO_BASELINE_WORKTREE` with the same benchmark script to
run the baseline. CUDA/bf16 can be selected on a suitable machine, but were not
available here. Peak RSS is captured before the extra saved-tensor inspection
step; the JSON's saved-storage metric is an autograd diagnostic, not peak RAM.

## Memory and numerical verification

For 2048 token positions and vocabulary 16,384, a dense fp32 logits tensor is
128 MiB; a 256-position logits block is 16 MiB. Recomputed blocks avoid retaining
vocabulary-sized activations until backward. Tests inspect saved tensors and
compare dense/block losses plus hidden-state and head-weight gradients, covering
partial blocks, fractional/zero masks, and bf16 recomputation. This establishes
the loss algorithm on CPU; actual CUDA allocator peaks are unmeasured.

A direct fp64 comparison with the baseline model loaded from the old commit
produced identical logits (maximum absolute difference 0) and a maximum model
gradient difference of `1.734723475976807e-18`. Cached/uncached projection tests
also compare returned memories and every parameter gradient. Parameter keys
remain identical and old model state dicts load strictly.

The complete suite passes **31 tests**, including exact dropout checkpoint
resume and local DDP reducer tests. The DDP test also exercises recomputed
vocabulary blocks with gradient accumulation on CPU using one rank and an
identity communication hook. It does not test inter-rank communication.

A versioned checkpoint from before this optimization resumed at step 3 and
completed step 4, evaluation, and save using the optimized CLI. CPU model smoke,
Python compilation, and `git diff --check` passed. CUDA execution, fused AdamW,
actual asynchronous transfer speed, multi-rank communication, and model quality
remain unvalidated on hardware.
