# Experiment architecture

Start with the **[workflow map](workflow_map.html)** to choose components, trace a
workflow or find its source files, configuration examples and tests. This plan defines
the contracts that let those components work together. Read the
[rules for changes](#rules-for-changes) before extending Cerberus.

## Flow

One experiment is one configuration. `cerberus.experiment` merges and checks it.
`tools/run_experiment.py` runs the configured stages in the order below. `run.stages`
selects a subset. Stages exchange files, so evaluation and interpretation can each
start from a saved run independently.

| Stage | Responsibility | Output for later stages |
|---|---|---|
| [Preprocess](workflow_map.html#all/protocol) | Prepare signal tracks and regions for a particular split. | Tracks, peaks and optionally `data_config.yaml` |
| [Train](workflow_map.html#all/train) | Fit the configured model using `train_single` or rotate folds with `train_multi`. | A run directory with weights and configuration per fold |
| [Evaluate](workflow_map.html#all/evaluate) | Score a saved model on specified regions and splits. | Predictions and reports with the measurement settings |
| [Interpret](workflow_map.html#all/interpret) | Attribute a specified model readout to the input. | Attribution arrays, intervals and downstream analyses |

For a [condition-specific ablation](prediction.md#condition-specific-ablation),
follow the [two runs](workflow_map.html#ablation/contrasts) through the same
steps. The [connections view](workflow_map.html#links/contrasts) shows each
input and consumer. Solid arrows carry a file or result. Dashed lines show
dependencies such as the choice of task contrast.

## The configuration

Use the [Config explorer](workflow_map.html?config) to move between a component,
its settings and the files that set them. Selecting a component's example opens
the embedded YAML, including offline. The explorer reads a generated index
of the configuration models, example files, step parsers and comparison rules.
The runner remains the authority on which combinations can execute.

The training blocks are `genome_config`, `data_config`, `sampler_config`, `model_config`
and `train_config`. The [short model form](configuration.md#model-configuration) in
`examples/configs/model.yaml` expands to the same `ModelConfig` schema used by
`hparams.yaml` after overrides, references and any training hand-off. The runner sets
the top-level `seed` (default 42) once before the first fold. Each stage outside training runs its named steps in declaration order.

- **Merge order.** YAML files merge in command-line order, key by key. In `model.yaml`,
  switch selectors in place. Use only one model form per experiment.
  `--set dotted.key=value` replaces the entire value, including a mapping.
- **References.** `${dotted.key}` resolves an explicit configuration value. A reference
  on its own keeps the value's type. Write out any default a step needs to reference.
- **Execution.** `run.dir` identifies the run. `run.multi` selects all folds.
  `run.train` supplies runtime settings such as precision and devices. It cannot
  override the training blocks, seed, run directory or folds.
- **Validation.** Before execution, the runner checks the selected stages, references, training
  configuration and Python step arguments. `--dry-run` prints the configuration and resolved commands.
  Checks that depend on a stage's future output wait until that output exists.

[Single-task](usage.md#single-task-training) and [multitask](usage.md#multitask-training)
runs share `data.yaml`, `sampler.yaml`, `model.yaml`, `train.yaml` and `run.yaml`.
Use `inputs/` for reference and dataset paths. A preprocessing hand-off can
provide the targets instead. The [model settings reference](training_settings.md)
records historical choices without coupling the optimizer or sampler to a backbone.

### Configuration schema and validation

The five resolved training blocks in `cerberus.config` are Pydantic V2
`BaseModel` classes. `GenomeConfig`, `DataConfig`, `SamplerConfig`, `ModelConfig`
and `TrainConfig` use `ConfigDict(frozen=True, extra="forbid")`. This prevents
field reassignment and rejects unknown keys in each block.

- Declare types, defaults and constraints on the owning model. Use
  `Field(default_factory=...)` for per-instance collections. Validate related
  fields together at construction. Keep cross-block checks in `CerberusConfig`,
  such as whether the sampler window covers the input plus jitter on both sides.
- Let each component check its own arguments. Defer checks that need files or
  training data until those inputs exist. Downstream code can rely on validated
  fields without repeating the same checks.
- Read fields by attribute. For trusted changes, use `model_copy(update=...)`.
  It skips validation of updates, so validate external mappings with
  `model_validate` before passing them to components.
- The experiment loader rejects unknown top-level keys. `CerberusConfig` uses
  `extra="ignore"` at the outer level so it can also read Lightning metadata in
  saved `hparams.yaml` files.
- Pydantic reserves `model_config`, so the Python attribute is `model_config_`.
  Use `model_dump(mode="json", by_alias=True)` to preserve `model_config` in
  serialized settings. See the [Python API](configuration.md#python-api) for examples.

### Hand-offs and saved runs

`run.handoff` names configuration files by the stage that writes them. The runner
applies each file once, after that stage or at startup if the stage is skipped, and
reapplies `--set` last. A hand-off must preserve `run`, `seed`, selected stages and
any declared target set. Newly generated files must be at least as recent as the
stage that produced them. If a launcher starts all ranks together, only rank zero
runs preprocessing and other ranks can reach the hand-off too early. In that case,
pass the generated [preprocessing configuration](preprocessing.md#handing-the-result-to-training-data_configyaml)
to a separate training invocation.

A completed stage records `<run.dir>/<stage>.yaml` with applied hand-offs folded in
and `run.stages` starting at that stage. The fold's `hparams.yaml` records what was
built. Use the published fold's `model.pt` for inference or initialization of a new
run via `model_config.pretrained`. [Resuming training](usage.md#selecting-and-resuming-folds)
requires compatible training state in a checkpoint such as `last.ckpt`.

### Data and fold invariants

- Sorted `data_config.targets` names define channel order. Explicit `output_channels`,
  task counts, contrast rows and downstream channel indices must agree with that order.
- Use `resolve_folds` and `fold_pairs` for split selection. With multiple folds,
  validation and test must differ. Validation defaults to the next fold. Route
  predictions using the actual split saved for each model.
- For normalized tracks, check the selected files and `target_fit_id` against the
  `target_fit` record before training or scoring. Only `--fit-peaks train` binds the
  fit to a split. Refit training statistics and adaptive calibration for each fold.
- Compare scores only for compatible measurements on verified matching windows.
  Keep raw values when a difference cannot be reported. See [run comparisons](workflow_map.html#all/compare).

## The tool contract

Every Python step is a standalone script in `tools/`. Its configuration names the
`tool` without the file suffix. `args` supplies positional or repeated arguments
before named flags. Use the tool's flag spelling, `true` for a bare flag and `null`
to omit it. Use the tool's negative flag to disable a default. `false` is rejected.

1. `build_parser()` returns an argument parser without opening data or loading a model.
   Put checks across flags in `StepParser.add_check` so the CLI and
   `cerberus.experiment.check_steps` enforce the same rules.
2. `main(argv=None)` takes all inputs as arguments, creates its output directory
   and exits nonzero on failure. A failed step stops the run.
3. Define shared flags once in sibling helpers such as `_step_cli`, `_heldout_cli`,
   `_readout_cli` and `_loci_cli`. Keep existing aliases. Tools must not import each other.
4. Use `write_record` for JSON reports consumed downstream. It writes atomically
   and represents non-finite values as `null`.

`tests/integration/test_tool_contract.py` checks the Python interface. Shell steps have no Python
parser, so the dry run identifies them as unchecked.

## Output contracts

When changing [model families](workflow_map.html#all/trunk), check window lengths,
channel order, the bias wrapper, loss, metrics and readout together. The
[model outputs map](workflow_map.html#all/outputs) identifies each model's return type.
These examples pair output types with compatible consumers from `tests/models/test_output_contract.py`.

| Output type | Loss example | Metric collection example | Standard readout |
|---|---|---|---|
| `ProfileCountOutput` | `MSEMultinomialLoss` | `BPNetMetricCollection` | Profile and count quantities |
| `LogCountOutput` | `LogCountSoftmaxKLLoss` | `LogCountRegressionMetricCollection` | `log_counts` only |
| `PeakRegressionOutput` | `CosineMSELogLoss` | `DeepPBMCMetricCollection` | None |
| `ProfileLogRates` | `ProfilePoissonNLLLoss` | `DefaultMetricCollection` | None |
| `FactorizedProfileCountOutput` | `DalmatianLoss` | `BPNetMetricCollection` | Total branch only |

`CerberusModule` checks the model's `forward` return annotation against each declared
`accepts` tuple with `check_output_contract`. Types must match exactly. For example,
`LogCountOutput` inherits from `PeakRegressionOutput`, but the two use different scales.
Undeclared types bypass this check. `check_task_count` checks task counts separately.

Match the bias branch's `bias_args` and training split to its pretrained weights.
Loss and metric wrappers declare `accepts_from`. Both output validation and
[bias count calibration](workflow_map.html#calibration/bias) use `cerberus.output_consumer`
to find the underlying loss. Calibration follows its count units and pseudocount,
preserves profile logits and restores the fitted shift on resume.

## Swappable parts

Use the map for individual choices. The status marks below distinguish implemented
interfaces (✓), limited support (◐) and planned features (○).

| Interface | Status and boundary |
|---|---|
| [Model configuration](configuration.md#model-configuration) | ✓ All built-in predictors and both architecture variants share `model.yaml`. The runner resolves `objective: auto` and `metrics: auto` from the output, checks compatibility with the protocol, and records the selected classes. |
| [Training](workflow_map.html#all/train) | ✓ One shared file set supports every task structure. The runner expands the model choices into class paths and arguments. Existing class-path configurations and custom classes remain supported. |
| [Two-phase differential training](usage.md#two-phase-multitask-differential-training) | ◐ The BPNet and ChromBPNet workflows transfer weights and splits between phases. ChromBPNet can restrict fine-tuning to the count head. For ordinary fits and single-stage differential objectives, select the model in YAML and use the experiment runner. |
| [Task structure](workflow_map.html#all/film) | ✓ Select `multitask` heads, `film` conditioning, `single` for one target or `stranded` for two BPNet strands. FiLM and external bias support BPNet, Pomeranian, their variants and Cherimoya. ◐ Independent tasks train as separate runs. ○ Combining them into one multi-output model is planned. |
| [Readout](workflow_map.html#all/quantity) | ✓ `Quantity` selects the per-task value and branch. `ContrastBasis` combines tasks. ◐ Custom bases are built in Python and passed to steps as saved files. |
| [Held-out comparisons](workflow_map.html#ablation/compare) | ✓ Compare correlations for per-task log counts and task contrasts on matching windows. ◐ Sampling and preprocessing changes are recorded as protocol changes. Each model is scored against its own target tracks. |
| [Attribution](workflow_map.html#all/attr) | ◐ Estimators depend on the model and readout. Use the existing [interpretation backends](interpret.md#models-outside-pytorch) for model access. |

## Rules for changes

1. Identify the stage and component in the map and check the contracts above. If a
   change fits none or requires revising the architecture, ask before writing code.
2. Extend training with a class or configuration value. Add a standalone tool for a
   step outside training. Keep the entry generic, without tool, model, loss or
   tool-specific flag names. Do not add stages, configuration blocks, entry points,
   `tools/train_*.py` scripts or scripts that chain tools.
3. Reuse the existing configuration, fold, readout and backend implementations.
   New models return an existing output type. Losses, metrics and quantities must
   declare or enforce which outputs they accept.
4. Map each new key in `cerberus.components.RULES` to every choice it affects.
   `components.unmapped` must stay empty for examples. See [configuration comparisons](configuration.md#experiment-components).
5. Update the workflow map, affected status marks, swap matrix in `tests/integration/test_experiment.py`
   and presets in `examples/configs/` together when support changes. Preserve existing
   model behavior and keep old checkpoints and `hparams.yaml` files loadable.
