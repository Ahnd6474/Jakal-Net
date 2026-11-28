# Repository Guidelines

## Project Structure & Module Organization
V2.3 model code lives in `src/jakal_net/`. The single trainer is `scripts/train_causal_memory_lm.py`; corpus parsing and cache I/O live in `scripts/training_data.py`. Keep offline corpus builders independent of the trainer. Tests live in `tests/`, architecture docs in `docs/`, and historical experiment outputs in `artifacts/` and `reports/`. Treat `artifacts/` as generated data, not hand-edited source.

## Build, Test, and Development Commands
Set up a local environment with:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=src
```

Key commands:

- `PYTHONPATH=src python scripts/smoke_test.py --device cpu` runs the basic CPU smoke check.
- `PYTHONPATH=src python -m unittest discover -s tests` runs the full test suite.
- `tensorboard --logdir artifacts/training_runs` inspects training logs.

## Coding Style & Naming Conventions
Follow existing Python style: 4-space indentation, type hints where practical, dataclass-based structures, and `snake_case` for functions, files, and variables. Classes use `PascalCase`. Test modules follow `test_*.py`. No dedicated formatter or linter is configured here, so match surrounding code closely and keep imports, typing, and error messages consistent with existing modules.

## Testing Guidelines
This repository uses `unittest`. Add or update tests in `tests/` whenever behavior changes in `src/jakal_net/` or training utilities. Cover operator math, causality, chronological memory streams, cache parity, and checkpoint resume. Run the full suite before opening a PR. Keep CPU reducer tests distinct from actual multi-rank/CUDA validation.

## Commit & Pull Request Guidelines
Recent history favors short, imperative commit subjects such as `Fix dense low-rank propagation and unit-norm diagnostics`. Keep commits scoped to one change. PRs should describe the behavioral change, list validation commands, and attach logs or screenshots for training, benchmarking, or TensorBoard-visible changes. Link related issues when applicable.

## Artifact & Configuration Tips
Do not commit large generated datasets, checkpoints, TensorBoard runs, or local CUDA installer packages unless the change explicitly requires them. Prefer referencing paths under `artifacts/` in docs rather than checking in new bulky outputs.

## Training scope

Use one fixed AdamW configuration and constant learning rate. Keep memory spans >=2 so later losses train earlier memory writes. Do not reintroduce curriculum stages, compatibility model branches, unused native kernels, or alternate training prefetch engines. Preserve flat-v2 data cache support and explicit per-document memory resets.
