# OVR loss / evaluation / attribution decoupling

Date: 2026-09-08. User explicitly requested no compatibility with previously
trained models; retain a historical record instead. No model artifact was
edited, migrated or deleted, and no commit was created by this refactor.

## Before

The working tree was based on `b613105c1b9804e83ca44bc47f0f0966882ebf47`
(`joanne-feature1`) with uncommitted OVR/KL work. HEAD alone does not contain
that prototype. The adjacent `ovr_pre_decoupling_2026-09-08.patch` captures
the pre-change tracked `src/`, multitask trainer and `tests/` diffs from that
HEAD, plus both untracked OVR/KL test files. It is a source-history artifact,
not code loaded by the package; it excludes unrelated documentation edits.
If historical reconstruction is needed, apply it only to a separate checkout
of that base commit, never to the new working tree.

The prototype stored `emit_one_vs_rest_log_counts` in model args, optionally
stored `one_vs_rest_contrast.matrix` in model weights, and allowed the OVR
loss, metrics and attribution to consume a model-specific OVR tensor or fall
back to count-derived contrasts. The OVR criterion also stored its own matrix.

## After

- Models return ordinary profile/count outputs with no OVR fields or switches.
- `one_vs_rest_contrast` is the shared stateless tensor operation.
- OVR Huber supervision derives contrasts inside the loss; zero weight still
  reproduces the absolute objective, including regularization.
- Metrics derive contrasts after their explicit count/pseudocount transforms;
  they can be constructed without a training loss.
- Attribution derives its differentiable target from ordinary log counts.
- The training CLI selects loss/metrics but does not alter the model schema.
- Strict loading and external input validation remain; no compatibility
  adapter, old-class alias, checkpoint conversion or `strict=False` is added.

## Affected historical artifacts

The GSE194028 Method-1 OVR sweep saved the old output switch as `True` and
references the OVR criterion/metrics. Recent KL base/fine configs also saved
the switch as `False`; removing the constructor parameter makes those saved
configs unsupported too, even without OVR weight keys. Other runs must be
identified by their actual config/state rather than by the model nickname.
Historical metrics and reports remain valid records of the old implementation;
they are not newly evaluated results from this refactor. Running old reports
that reload such models requires the recorded old source, not silent migration.

The experiment repository's active evaluator/validation tools no longer emit
or require the removed flag. Saved evaluation tables and checkpoints are left
in place. Training-time metrics/loss construction in `module.py` retains its
existing pseudocount injection; independent evaluation supplies those
conventions explicitly.

## Verification

These counts describe the initial decoupling; see the follow-up audit below
for subsequent simplification and verification.

- Core full suite: `pytest -v tests/` — 2380 passed, 25 skipped.
- Targeted loss/metrics/attribution/output/trainer suite: 256 passed, 3 skipped.
  After the final test-only typing adjustment, the OVR suite again passed
  all 24 tests.
- Full `tests/` and `src/` Pyright check: 0 errors. The npm invocation could
  not reach the registry; cached Pyright 1.1.409 was run directly with a
  temporary config extending the repository config, explicitly locating the
  existing `.venv`, repository root and `src/`. No diagnostic rules were
  weakened and no repository type-check configuration was changed.
- Experiment repository full suite: 486 passed, 1 failed. The failure is
  `test_inventory_covers_canonical_active_tools_and_jobs`, because the
  existing ownership inventory does not cover all active scripts; inventory
  cleanup is outside this refactor.
- `git diff --check` passed in both repositories. Scoped implementation/test
  lint passed; the package export file still has four pre-existing unused
  imports, which were not changed as part of this work.

## Follow-up duplication audit (2026-09-08)

The user authorized cleanup after an additional review. A two-batch minimal
case (length-one targets, zero first batch) exposed automatic TorchMetrics
state sharing between profile MSE and OVR MSE: the collection returned
37.88482666 while independent OVR MSE was 0.61817998. This reproduces a code
boundary bug, not evidence that a historical experiment encountered it.

- Disabled automatic grouping in the combined collection.
- Removed the three uncommitted `OneVsRestLogCounts*` metric wrappers. The
  collection converts inputs once and routes them to ordinary MSE/MAE and a
  small macro wrapper around the existing per-task streaming Pearson.
- Pearson no longer retains all region predictions. Constant and near-zero
  variance semantics follow the shared TorchMetrics implementation instead
  of the prototype's absolute `1e-8` denominator threshold. The metric remains
  a `nanmean` over per-task correlations, not a flattened correlation.
- Removed the OVR loss contrast-shape check guaranteed by the parent loss.
- Centralized objective conflicts and CLI hyperparameter checks, including
  moving the existing fixed-cosine checks to the same early validation point.
- Added regression coverage for zero-first-batch state isolation, update and
  forward, prefixed clones, reset, task-sized Pearson state, constant/small
  columns, and centralized fixed-cosine argument validation.

Historical model artifacts and result reports remain untouched. This audit
does not add checkpoint compatibility or migrate metric states.

Final verification: full `pytest -v tests/` — 2387 passed, 25 skipped;
targeted OVR/trainer tests — 76 passed; full `tests/` and `src/` Pyright —
0 errors (same cached tool and explicit environment configuration described
above). Scoped Ruff checks and `git diff --check` passed. Public LLM docs
were regenerated. No commit was created.

## Atomic OVR metric composition (2026-09-08)

A subsequent review found that nesting the collection in another
`MetricCollection` flattened away its custom input dispatch and passed
`ProfileCountOutput` directly to tensor metrics. Direct training usage passed
tests, but this composition boundary raised an AttributeError.

`OneVsRestLogCountsMetrics` now owns input conversion and the three tensor
metrics as one indivisible Metric. It uses TorchMetrics' `WrapperMetric`
base to delegate compute caching and synchronization to the children and
explicitly delegates update, forward, compute and reset. This avoids losing
child state through the base Metric's batch-forward cache/restore mechanism.
The BPNet collection only composes this metric with absolute metrics; it no
longer overrides update or forward.

Output dictionary keys are unchanged. Component lookup now uses
`collection["ovr_log_counts"]`, whose `.metrics` holds the tensor metrics.
The new atomic metric is also exported from the package for standalone use.
No checkpoint adapter, historical result change or loss change is involved.

Regression coverage includes direct, one-level and two-level collection
composition; grouping enabled/disabled; update and forward; prefixed/suffixed
clones; compute between updates; reset and clone independence. OVR input
conversion is checked to occur once per call.

Verification: full suite — 2400 passed, 25 skipped; targeted OVR tests —
42 passed, including after the final type-narrowing assertions; full Pyright
on `tests/` and `src/` — 0 errors using the cached tool/environment config
described above. Scoped Ruff and `git diff --check` passed. No commit was
created.

## Scoped commit series

The preceding audit notes describe the working tree before this commit series.
The implementation was split on `joanne-feature1` using an isolated worktree.
Every intermediate snapshot was tested with that worktree's source ahead of
the installed editable package. Source, tools and tests after the CLI step
match the reviewed pre-split implementation byte for byte.

| Step | Commit | Scope | Full tests | Pyright errors |
| --- | --- | --- | --- | --- |
| 1 | `8d4cdf5` | NFS fixture timestamps | 2325 passed, 25 skipped | 0 |
| 2 | `3fbe1be` | OVR evaluation and attribution | 2359 passed, 25 skipped | 0 |
| 3 | `b9f0ef6` | OVR Huber library loss | 2370 passed, 25 skipped | 0 |
| 4 | `f94dde1` | Softmax-KL library loss | 2378 passed, 25 skipped | 0 |
| 5 | `b2f8471` | Training CLI integration | 2400 passed, 25 skipped | 0 |
| 6 | This documentation commit | History and conventions | 2400 passed, 25 skipped | 0 |

Public exports, relevant documentation, changelog entries and regenerated
LLM context files accompany their respective feature commits. Evaluation
documentation has its own section, separate from the loss descriptions.
The final documentation commit records this history, the unchanged prototype
patch, development conventions and remaining descriptions of existing
features. It changes no runtime source, tools or tests. No historical model
or result artifact is migrated, and the experiment repository is outside
this commit series. Nothing is pushed to a remote.
