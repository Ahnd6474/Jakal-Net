# V2.3 training cleanup validation

The current tree supports one V2.3 model and one fixed AdamW training path.
Historical experiment outputs under `artifacts/` and `reports/` were preserved.

## Scope

- Replace the 7,858-line trainer with a 686-line trainer; retain reusable corpus
  parsing, tokenization, mask handling, and flat-v2 cache I/O in the separate
  1,453-line `scripts/training_data.py` module.
- Reduce trainer CLI arguments from 148 to 38. Remove curriculum stages,
  freezing schedules, epoch estimates, LR schedules, Lion variants, auxiliary
  RNNs, compatibility flags, CUDA graph runners, and parallel/persistent
  training-prefetch engines. Use a constant LR and explicit optimizer steps.
- Train on the mean loss of all chunks in each fixed memory span (minimum 2).
  Keep gradient accumulation, evaluation, mixed precision, document-row
  resets, checkpoint resume, and optional TensorBoard logging.
- Remove the archived model, its launchers/benchmarks/TPU wrapper, unused
  graph operators, native propagation kernels, and the unused CUTLASS vendor
  tree (approximately 166 MB in the checkout). Prior implementations remain
  accessible in Git history.
- Keep offline corpus builders and flat-v2 caches usable; their modules no
  longer import the trainer. Remove unrelated notebook/plot dependencies
  from core installation and put optional corpus/Hugging Face dependencies
  in `requirements-data.txt`.

## Verification

Environment: Python 3.12, PyTorch 2.4.1+cpu.

- `PYTHONPATH=src OMP_NUM_THREADS=1 python -m unittest discover -s tests`:
  **25 passed**. These are the current model/trainer tests; tests targeting
  removed implementations and removed schedule APIs were deleted.
- CPU model smoke passed, including a finite nonzero writer gradient.
- Exact checkpoint regression: after restoring weights, AdamW, row positions,
  runtime memory, and RNG state, the next training update with dropout produces
  bitwise-identical model weights, memory tensors, and loss to an uninterrupted
  run.
- Raw JSONL CLI run completed two optimizer updates, evaluation and checkpoint
  save, then resumed to update three.
- Existing offline shard builder produced a flat-v2 cache from 12 synthetic
  documents. Lazy shard training completed two updates and resumed through
  update three; single-cache training completed one update.
- Lazy shard and in-memory context/target/mask parity, document boundaries,
  chronological row state, and obsolete argument rejection are unit tested.
- Local DDP reducer test covers repeated fixed spans and gradient accumulation
  with every model parameter participating in backward. It uses a fake process
  group at world size 1 and an identity communication hook, without sockets.
- Python compilation, local import resolution, retained Bash script syntax,
  and `git diff --check` passed.

Sample shard-training logs:

```text
Jakal-Net V2.3 | device=cpu | params=20,472 | steps=0->2 | batch=2 | memory_span=2 | AdamW lr=0.0003
{"step": 1, "train_loss": 5.712579250335693, "learning_rate": 0.0003}
{"step": 2, "train_loss": 5.694951057434082, "learning_rate": 0.0003, "val_loss": 5.693913455125762, "val_ppl": 297.0538558302726}
Jakal-Net V2.3 | device=cpu | params=20,472 | steps=2->3 | batch=2 | memory_span=2 | AdamW lr=0.0003
{"step": 3, "train_loss": 5.702697038650513, "learning_rate": 0.0003, "val_loss": 5.688645244226223, "val_ppl": 295.4930284630496}
```

These checks establish execution correctness on synthetic data, not model
quality or speed. Actual multi-rank communication, CUDA/TPU parity, and fp16
GPU execution remain unvalidated. The simplified trainer resumes its own
versioned checkpoints; earlier trainer checkpoints need their matching Git
revision. Flat-v2 data caches remain supported.
