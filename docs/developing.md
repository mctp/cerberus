# Developing

## Setup

```bash
pip install -e ".[dev]"
pre-commit install
```

This installs test dependencies, ruff, and pre-commit, then registers the
pre-commit hooks so that linting and formatting run automatically on every
`git commit`.

## Code quality tools

| Tool | Purpose | Command |
|------|---------|---------|
| **ruff check** | Linting (unused imports, bugbear, pyupgrade, isort) | `ruff check src/ tests/ tools/ benchmarks/` |
| **ruff format** | Deterministic formatting | `ruff format src/ tests/ tools/ benchmarks/` |
| **pyright** | Static type checking | `npx pyright tests/ src/ benchmarks/` |
| **pytest** | Test suite | `pytest -v tests/` |

### Ruff rules

The project enforces these rule sets (configured in `pyproject.toml`):

- **F** — Pyflakes: unused imports/variables, undefined names, redefined symbols
- **I** — isort: import sorting and grouping
- **UP** — pyupgrade: modernize syntax for Python 3.12+ (e.g., `X | Y` in `isinstance`, `collections.abc` imports, `yield from`)
- **B** — flake8-bugbear: likely bugs (mutable defaults, missing exception chaining, `zip()` without `strict=`)

### Pre-commit hooks

Two hooks run on every commit via [pre-commit](https://pre-commit.com/):

1. **ruff-format** — reformats staged files in place
2. **ruff --fix** — auto-fixes lint violations where safe

If a hook fails, it either fixes the files (re-stage and commit again) or
prints an error you need to fix manually.

To run hooks against all files (not just staged):

```bash
pre-commit run --all-files
```

To skip hooks temporarily (not recommended):

```bash
git commit --no-verify
```

## Running tests

Run these commands from the repository root. `pytest -v tests/` collects all
three tiers. Tests that need downloads or expensive opt-in runs are skipped
by default. A marker selects tests without enabling downloads.

| Tier | What it covers | Command |
|------|----------------|---------|
| `unit` | Focused checks using small local or synthetic inputs | `pytest -m unit tests/` |
| `integration` | Workflows, training loops, compilation and complete tool runs | `pytest -m integration tests/` |
| `real_data` | Reference genomes and experimental tracks | `RUN_SLOW_TESTS=1 pytest -m real_data tests/` |

`RUN_SLOW_TESTS=1` also enables multiprocess sampler checks and a longer
optimization test in the integration tier. `RUN_VERY_SLOW_TESTS=1` enables
two additional gradient tests. To run all tiers with both opt-ins, use
`RUN_SLOW_TESTS=1 RUN_VERY_SLOW_TESTS=1 pytest -v tests/`. Unset the
variables to restore the defaults. Any value, including `0`, enables a flag.

Combine a marker and a path to narrow the run. For example,
`pytest -m integration tests/preprocessing/` runs complete preprocessing
workflows while `pytest -m unit tests/preprocessing/` checks their helpers.

Group tests by feature, for example `tests/models/`, `tests/data/` or
`tests/training/`. Cross-component suites live in `tests/integration/`.
For a single integration case in a feature module use `@pytest.mark.integration`.
For real data, request `real_data_dir` or a fixture that depends on it, such
as `human_genome`. `tests/conftest.py` assigns the tier before `-m` selection
and checks the opt-in before accessing the cache. Other tests default to `unit`.

Small version-controlled inputs live in `tests/fixtures/`. The real-data
fixtures can download several GB into the ignored `genome/` and `dataset/`
subdirectories of `tests/data/`. Set `CERBERUS_DATA_DIR` to use another cache.
Pytest retains downloaded files for reuse. It never prunes these directories,
even if an old shell sets `CERBERUS_PRUNE_DOWNLOADS`. Manage cache space manually.

### Experiment tests

The model swap matrix stays in `tests/integration/test_experiment.py`.
The other `test_experiment_*.py` files cover configuration, examples, training,
resume, hand-offs, evaluation and the full pipeline. To check just the
comparison between training and held-out scoring, run

```bash
pytest -v tests/integration/test_experiment_pipeline.py::test_held_out_metrics_match_training_and_validation
```

The pipeline fixture trains once per module. Checks that rerun a stage or
exercise a failure write to separate copies of the completed run.

### CPU checks on pull requests

The `CPU tests` workflow runs unit tests, Pyright and integration tests
on Python 3.12. It installs the CPU builds of PyTorch and torchvision,
the development extras and the AlphaGenome port. Local slow tests run
with the integration tier. The workflow excludes `real_data` throughout.

To reproduce the checks from the repository root in a fresh Python 3.12
virtual environment with Node.js available, run

```bash
python -m pip install uv==0.12.13
uv pip install --python "$(command -v python)" --torch-backend cpu -r .github/requirements-ci.txt
(
  set -e
  xml_dir=$(mktemp -d)
  trap 'rm -f "$xml_dir/unit.xml" "$xml_dir/integration.xml"; rmdir "$xml_dir"' EXIT
  python -m pytest tests/ --strict-markers -q -ra -m "unit and not real_data" --junitxml="$xml_dir/unit.xml"
  npx --yes pyright@1.1.409 tests/ src/ benchmarks/
  RUN_SLOW_TESTS=1 RUN_VERY_SLOW_TESTS=1 python -m pytest tests/ --strict-markers -q -ra -m "integration and not real_data" --junitxml="$xml_dir/integration.xml"
  python .github/check_test_results.py "$xml_dir/unit.xml" "$xml_dir/integration.xml"
)
```

Pytest fails the job on test failures or collection errors. The final step
checks both JUnit XML files for skipped tests and fails the job on any skip.
The workflow keeps the files in `$RUNNER_TEMP` and uploads no reports.
The local commands above remove their temporary files on exit.

## Benchmarks

Run timing scripts directly. `benchmarks/data/` covers loading, sequence
encoding and interval statistics, `benchmarks/samplers/` measures sampling
and `benchmarks/models/` compares PyTorch layers. For example,

```bash
python benchmarks/data/bench_encode_dna.py
RUN_SLOW_TESTS=1 python benchmarks/samplers/bench_sampler_context_length.py
```

To measure batch throughput with the existing hg38 and mdapca2b_ar caches
under `tests/data/` or `CERBERUS_DATA_DIR`, run the following from the repo root
after installing the project. Add `--in-memory` only if RAM can hold the genome
and both tracks.

```bash
python benchmarks/data/bench_batch_size.py
python benchmarks/data/benchmark_gc_sorting.py --num-intervals 2000
```

For the current SnapATAC2 pseudobulk path, use the tests in
`tests/preprocessing/test_scatac_pseudobulk.py`. The retired `benchmark_pseudobulk.py`
measured an earlier Python implementation.

## Type checking

```bash
npx pyright tests/ src/ benchmarks/
```

The project targets zero errors. Warnings for missing parameter type
annotations in tests are expected and tracked via `pyrightconfig.json`.

## Style conventions

- **Line length**: 88 (ruff/Black default)
- **Quotes**: double
- **Imports**: sorted by isort (stdlib → third-party → local), one `from` per line for multi-name imports
- **Type annotations**: PEP 604 style (`X | None`, not `Optional[X]`); `from __future__ import annotations` in all `src/` modules
- **`zip()`**: always pass `strict=True` when iterables must be the same length
- **Exception chaining**: use `raise ... from err` or `raise ... from None` inside `except` blocks
