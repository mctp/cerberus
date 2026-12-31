i'm following agent.md

Start the first user-facing message of each task in this repository with the exact line above.

# AGENTS.md

## Coding Principles

### Simplicity
- Prefer the simplest correct implementation over a more general one.
- Keep the common path short, direct, and readable.
- Every branch, abstraction, and dependency must justify its complexity.
- Do not design for hypothetical future requirements.

### Avoid Over-Defensive Programming
- Validate external inputs once at the system boundary.
- Trust internal contracts, validated types, and established invariants.
- Do not repeatedly check conditions already guaranteed by upstream code.
- Handle edge cases only when they are reachable through supported usage
  or pose a meaningful correctness risk.
- Let invalid internal states fail clearly.
- Avoid speculative fallbacks, redundant guards, broad exception handling,
  and silent error recovery.

### High Cohesion, Low Coupling
- Keep related logic together and give each module a clear responsibility.
- Minimize dependencies between modules.
- Depend on stable public interfaces, not implementation details.
- Avoid passing unrelated state or entire configuration objects when only
  a few values are needed.
- Introduce abstractions only when they simplify existing code or express
  a meaningful domain concept.
- Avoid unnecessary wrappers, indirection, and fragmentation.

### Efficiency
- Prefer appropriate algorithms and data structures.
- Avoid redundant computation, repeated validation, unnecessary copies,
  conversions, and intermediate allocations.
- Keep expensive operations out of hot loops.
- Optimize demonstrated bottlenecks without sacrificing readability.
- Consider both runtime and memory usage when processing large datasets.

### Refactoring
- Preserve intended behavior and public contracts unless explicitly
  requested otherwise.
- Simplify at the source. Delete obsolete code, consolidate duplicate
  logic, and reuse existing implementations before adding code.
- Add substantial new code, helper modules, or compatibility layers only
  when a concrete requirement justifies the added complexity.
- Assess complexity across the whole repository, including new files.
  Moving complexity elsewhere does not count as simplification.

### Before Completing a Change
Review the implementation and ask:
- Can any code be removed without losing required behavior?
- Is any condition checked more than once?
- Is any complexity justified only by a hypothetical edge case?
- Does each abstraction make the code easier to understand or maintain?
- Is any computation or memory allocation unnecessary?

Simplify wherever the answer reveals unnecessary complexity.

## Architecture Plan (Read Before Any Refactor)

`docs/experiment_components.md` is the architecture plan of cerberus, and every refactor and new feature follows it strictly. Read it before writing code. It gives the stages of an experiment (preprocess, train, evaluate, interpret), the parts at each stage, the options each part can be swapped for, which of them exist, and the rules for changes. In short:

- **One configuration, one entry.** An experiment is one configuration, run by `tools/run_experiment.py` (`cerberus.experiment`). A new option is a class or a configuration value in training, or a stand-alone tool used as a step in the other stages. Do not add a `tools/train_*.py`, a script that chains tools, a stage, a configuration block or an entry point, and do not name a tool, model or flag in the entry.
- **Place the change first.** Find the stage and the part the change belongs to in the plan, and check its tables for an existing mechanism (`ContrastBasis`, `Quantity`, the interpret backends). If the change fits none, or the plan itself would have to change, stop and ask the user.
- **Keep the plan true in the same change.** Update its status marks, the swap matrix in `tests/integration/test_experiment.py` and the files in `examples/configs/`; map every new configuration key in `cerberus.components.RULES`.

## Post-Task Requirements

After completing each task, always:

1. **Update documentation** — Update or add relevant docstrings, comments, and any affected files in `docs/` to reflect the changes made. Specifically:
   - Check **public docs pages** in `docs/*.md` that reference the changed module or feature. Use `grep` to find them: `grep -rl 'keyword' docs/ --include='*.md'`.
   - For new library modules: add API docs and usage examples to the relevant `docs/*.md` page.
   - For new CLI tools: add a section in `docs/prediction.md` (or the relevant page).
   - Regenerate LLM context files: `python tools/generate_llms_txt.py`
2. **Update tests** — Add or update unit tests in `tests/` to cover the new or modified functionality. Ensure all existing tests still pass.
3. **Update examples and tools** — Review and update any affected scripts in `examples/`, `tools/`, and `notebooks/` to stay consistent with the changes.
4. **Update changelog** — Add an entry to `CHANGELOG.md` under the current unreleased version describing what was added, changed, or fixed.

## Config Conventions

- **Config types are Pydantic V2 `BaseModel` classes** with `frozen=True` and `extra="forbid"`.
- Always use **attribute access**: `config.key` (not `config["key"]`).
- Defaults are declared in the model field definition: `Field(default=...)` or `Field(default_factory=...)`.
- Mutations use `config.model_copy(update={...})` — never assign to attributes.
- `CerberusConfig.model_config_` is used to access `ModelConfig` (Pydantic reserves `model_config` for its own `ConfigDict`).
- Validation happens at model construction time — no separate `validate_*` calls.
- Serialization: `config.model_dump(mode="json")` replaces `_sanitize_config()`.
- `count_pseudocount` lives on `ModelConfig` in scaled units (not `DataConfig`).
- Use `model_construct()` in tests to skip validation when paths don't exist.

## Logging Conventions

- Every module with I/O, initialization, or file loading must use `import logging` and `logger = logging.getLogger(__name__)` at module level.
- Use `logger.info()` for significant lifecycle events: loading files into memory, completing initialization, setup summaries.
- Use `logger.debug()` for detailed operational info: lazy-loading, file routing decisions, interval counts, fallback-to-zeros.
- Pure computation modules (loss, metrics, layers, transforms, complexity) do **not** need logging.
- Never use `print()` for diagnostics in library code — always use `logger`.

## Run and Fix All Tests (After Each Task)

- `pytest -v tests/`

## Run and Fix Pyright (After Each Task)

- `npx pyright tests/ src/ benchmarks/` — run on the **full** codebase, not just changed files.

## Documentation (MkDocs)

- Public docs live in `docs/` as plain markdown. Nav structure is in `mkdocs.yml`.
- Files in `docs/internal/` are excluded from the published site.
- After changing docs, regenerate LLM context files: `python tools/generate_llms_txt.py`
- Preview locally: `mkdocs serve` (live-reload at `http://127.0.0.1:8000/cerberus/`)
- To add a new page: create a `.md` file in `docs/`, then add it to `nav:` in `mkdocs.yml`.

### Deployment

- **CI/CD is configured.** Docs auto-deploy when `docs/`, `mkdocs.yml`, or `pyproject.toml` change on `main` (via `.github/workflows/docs.yml`).
- PRs touching docs get a build check (`mkdocs build --strict`) without deploying.
- Manual deploy is also possible: `mkdocs gh-deploy` (from any branch).
- Site URL: `https://mctp.github.io/cerberus/`
- GitHub Pages source branch is `gh-pages` in repo Settings → Pages.

## Versioning

- Format follows [Semantic Versioning](https://semver.org/): `MAJOR.MINOR.PATCH` with `aN` alpha suffixes (e.g. `1.0.0a2`).
- **Convention A**: `version` in `pyproject.toml` always matches the latest released version in `CHANGELOG.md`. Do **not** bump it ahead of the changelog.
- Between releases, new changes accumulate under `## [Unreleased]` in `CHANGELOG.md`. The version in `pyproject.toml` stays unchanged.
- At release time, in a single commit: rename `[Unreleased]` to `[X.Y.Z] - YYYY-MM-DD`, add a fresh empty `[Unreleased]` above it, and update `version` in `pyproject.toml` to match.

## Commit Messages (Every Commit)

- Summarize the changes included in each commit in its commit message.

## Commit Checklist (Every Commit That Adds or Changes Public API)

Before committing, verify all of these—do not batch them for later:

1. [ ] New function/class is in `__init__.py` exports
2. [ ] Documented in the relevant `docs/*.md` page (grep to find it)
3. [ ] Entry added to `CHANGELOG.md` under `[Unreleased]`
4. [ ] `python tools/generate_llms_txt.py` regenerated
5. [ ] `pytest -v tests/` passes
6. [ ] `npx pyright tests/ src/ benchmarks/` has 0 errors
7. [ ] The change follows `docs/experiment_components.md`, and the plan's status and the swap matrix are updated
