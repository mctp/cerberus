# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- Score equal task values as zero one-vs-rest contrasts so floating-point
  rounding cannot give a shared signal a spurious correlation.
- Compare contrast means only over matching rows and across-task summaries
  only over verified matching windows.
- Selector-based log-count metrics align predicted and observed pseudocounts
  for raw count losses. Stranded BPNet metrics normalize both strands jointly.
  Profile-only bias fits skip count metrics. Dalmatian prediction uses the
  count convention of its configured base loss.
- Training and held-out scoring verify normalized task names, files and
  fit identity after YAML merging, including when using a custom region set.
- Differential BPNet restores the saved model and B minus A direction on
  Phase 2 reuse. Explicit labels can reverse a contrast deliberately.
- Default checkpoints save every completed epoch for resume and keep the
  best validation score across log versions for testing and model export.

### Internal development notes
- Split experiment tests by behavior and share one CPU run across pipeline
  checks. Restore logging after shared fixtures and limit optional
  interpretation imports to the cases that use them.
- Run unit tests, Pyright and CPU integration tests on pull requests.
  Fail the CPU job if either test suite reports a skip.
  Narrow the ISM return type for the published tangermeme package.
- Verify signed variant effects, dinucleotide counts, and per-head scores
  read back from the variant and motif CLIs. Check BED split windows after
  jitter and target cropping, and isolate training fits from held-out signal.
- Remove automatic deletion of pytest download caches. Exercise real VCF and
  TSV scoring, compare BPNet compiled outputs and gradients with eager mode,
  and keep sampler and plotting checks independent of unrelated skips.
- Group tests by feature and add `unit`, `integration` and `real_data`
  selections. Move timing scripts to `benchmarks/` and small tracked inputs
  to `tests/fixtures/`. Keep the existing opt-ins and download locations.
- Consolidate duplicate checkpoint, seed, metric and validation checks.
  Retire the benchmark for the removed Python pseudobulk implementation.
- Restore numerical ASAP checks for the RMSNorm model, exercise real bias
  checkpoints, loader reloads and storage modes, and check both states of
  training switches. Separate throughput measurements from correctness tests.
- The uncommitted OVR prototype and its unsupported configurations are
  documented under `docs/internal/history/`. Source snapshots are retained
  for historical reconstruction; no checkpoint migration or compatibility
  adapter is introduced.

### Added
- Trace inputs and consumers in the workflow map. The paired ablation example
  opens inside the map, including offline, and shows how to score both runs
  on a fixed BED with `evaluate_contrasts.yaml`.
- Choose any built-in backbone, task structure, external bias, objective and metrics
  in [`model.yaml`](examples/configs/model.yaml). Objective and metrics default to
  `auto`. Dry runs report the selected classes and reject incompatible combinations,
  targets and windows. Gopher and ASAP metrics follow the protocol's log1p setting.
  [Migration examples](docs/configuration.md#migrating-existing-experiments) cover
  the former combination files and bias pretraining. Saved class paths and
  checkpoints remain readable. Whole YAML references can reuse argument mappings.
- ChromBPNet wrappers accept `model_args.bias_logcount_offset` as `none`, a
  fixed number or `adaptive` in the model preset. Calibration is off by
  default. Adaptive fitting uses the training background once per fold,
  follows the base loss's count units and pseudocount through nested wrappers
  via `cerberus.output_consumer`, and restores the shift on resume.
  The standalone Python helper keeps its
  total-count default and accepts `per_task=True` for per-task calibration.
  The legacy `--adjust-bias-logcounts` uses the same centered training
  negatives without augmentation and reuses sampled backgrounds when present.
- Both metric exporters accept `--regions` for a held-out BED independent
  of the training sampler. `export_contrast_metrics --metrics-output`
  also writes standard scores with one forward per batch.
- Added `prepare_multitask` to prepare named tracks and persistent BEDs through
  `run.handoff`. Multi-task trainers share the same input preparation.
- Added `cerberus.fold_pairs` and `model_config.loss_args.noise_floor` for
  split-specific training statistics. Differential training pairs the two
  phases by fold and preserves B minus A after sorting signal channels.
- Added the `dinucleotide` reference option alongside the differential BPNet
  script's historical two-base block shuffle.
- Automatic resume protects inference-only weights. Train-fitted normalization
  records the split and checks cache inputs. Run comparisons with incompatible
  measurements retain raw scores and omit differences.
- Added a searchable workflow map linking experiment components to their
  configuration, source files, output types and tests.
- **`run.handoff`: a stage hands what it writes to the stages after it, so
  preprocessing and training run in one invocation.** A step's output can be a
  configuration file (`tools/scatac_normalize_pseudobulk.py` writes
  `data_config.yaml`: the normalized tracks and their fitted `target_scale`).
  `run.handoff` names such a file by the stage that writes it, and
  `tools/run_experiment.py` lays it over the configuration when that stage has
  finished, as if it had been passed after the files of the command line, with
  the `--set` overrides applied again on top. The entry refuses a hand-off file
  that was not written, one that is older than the stage that was to write it,
  one that changes `run`, `seed` or the stages, and one whose targets are not
  the targets of the configuration (a target of one and not the other would be
  trained on a track the stage never wrote, or add a task the configuration
  does not ask for). A hand-off file of a stage that the invocation does not
  run was written earlier and is laid over before the first stage, so the same
  configuration trains again with `--set run.stages=train`. When a hand-off
  reaches training, the five blocks, the fold indices and the already-trained
  check wait until it has been laid over; the `run` block and its precision
  preset, the steps and their flags, the references and the stages are checked
  before the first stage as before. Each `<stage>.yaml` holds the values that
  were handed over and drops the hand-off entries already laid over, so a
  recorded run repeats without reading those files again.
- **`run.train.resume` lifts the entry's refusal of a fold that is already
  trained**, so the same command continues an interrupted run of several folds:
  a finished fold with its checkpoint is skipped at the same epoch budget,
  and the interrupted one goes on. Without `resume` the refusal is
  unchanged, and its message now names `--set run.train.resume=true` as the
  third way out.
- **The tool contract, and the flags of every step checked before the first
  stage.** Every tool that runs as a step exposes `build_parser()` (it opens
  no file) and `main(argv=None)`. `tools/run_experiment.py` gives the
  arguments of every step of the selected stages to the parser of its tool
  before anything runs, and in `--dry-run` (`cerberus.experiment.check_steps`):
  a misspelled flag, a value that is not one of the choices, a missing
  required flag and a refused combination of flags now stop the run before
  training instead of after it. The parsers run in one separate interpreter,
  so the training process imports no tool; a shell step cannot be checked and
  the dry run says so. Flags that several tools take are defined once in
  modules next to the tools: `tools/_step_cli.py` (`StepParser`, a parser
  that also checks flags against each other; `add_run_dir_argument`;
  `write_record`, a JSON result written whole or not at all),
  `tools/_heldout_cli.py` (the held-out fold: `--fold`, `--split`, `--seed`,
  `--batch-size`, `--num-workers`, `--device`) and `tools/_readout_cli.py`
  (the readout: `--quantity`, `--branch`, `--basis`, `--basis-row`).
  `docs/experiment_components.md` gains the section "The tool contract", and
  `tests/integration/test_tool_contract.py` holds every tool to it.
- **`tools/export_contrast_metrics.py`: held-out contrast metrics.** On the
  held-out fold of each trained fold, predicted and observed log counts are
  read on every named `ContrastBasis` (`--basis`, one or several: `absolute`,
  `one_vs_rest`, `pairwise`, or the file of a saved lineage, PCA or custom
  basis), and every row is scored in one run with the Pearson and the
  Spearman correlation across regions, plus the correlation across tasks at
  each region. Both sides are in the `log(count + pseudocount)` space of
  `cerberus.quantity.log_count_contrasts`. One JSON file, a step of the
  `evaluate` stage; `examples/configs/evaluate_metrics.yaml` is new.
  `tools/_readout_cli.py` gains the two halves of a readout for such a tool
  (`add_quantity_arguments`, `add_basis_arguments`), and
  `tools/_heldout_cli.py` the loader of one fold's model (`fold_model`).
- **What an independent review found in the new tools and checks.** A fresh
  agent read this stretch against the plan; the findings are fixed with the
  tests that would have caught them. The output contract refused two valid
  combinations (`BPAITACPoissonNLLLoss`, which reads a profile and a count,
  and the `Coupled*` losses, which read log rates whatever their parent
  reads). `compare_runs` raised on a metric a tool could not compute at a
  locus, dropped the per-row contrast metrics (`bases.<basis>.rows`), split a
  metric whose interval was `null` into keys that could not line up, and
  compared only the keys both configurations had, so a value written in one
  run and defaulted in the other was never a difference; it now warns when
  two results were not measured the same way. `bulk_insertions` held a dense
  array per chromosome (25 GB for hg38 per BAM), read every contig of a sizes
  file because `--species` could not be given with it, and on a rerun
  rewrote `group_summary.tsv` and `insertion_qc.json` from the groups of that
  invocation only. `train_multi` accepted a checkpoint path, which would have
  continued every fold from one fold's weights. A composed objective refuses
  `adaptive` inside `base_loss_args`, where it would have reached the base
  loss as a string. A table of loci may not list one region twice, and
  `run.train.resume` is mapped in `cerberus.components`. The estimator flags
  (`--n-references`, `--ig-steps`, `--ig-engine`) are defined once in
  `tools/_readout_cli.py` and taken by the three tools that integrate
  gradients.
- **The documented path is the configuration entry.** `README.md`,
  `docs/README.md` and `docs/usage.md` now lead with
  `tools/run_experiment.py` and the example configuration files, and
  `docs/experiment_components.md` moved up in the navigation, next to the
  overview. The model-specific `tools/train_*.py` scripts stay and keep
  their own section, as what came first and what still works for quick
  training on custom data; the section says what a configuration gives
  that they do not.
- **An interrupted training run continues from where it stopped.**
  `run.train.resume: true` (or `train_single(resume=True)`) continues each
  fold from its last checkpoint, which Lightning has always written
  (`save_last=True`): the epoch, the optimizer and the schedulers come
  back, so the epochs that already ran are not trained again. The same
  command can be run again after an interruption without being edited: a
  fold with nothing to resume from trains from scratch, and the runner
  skips completed folds with compatible state. A path resumes from that
  checkpoint instead (`cerberus.resume_checkpoint`).
- **Output contracts checked before training.** A combination whose parts
  do not read the same output type now fails when the Lightning module is
  built, not at the first step or, worse, never:
  `cerberus.output.check_output_contract` reads the type a model returns
  from its own `forward` annotation and the types a loss or a metric
  collection declares (`accepts`; `accepts_from` for a wrapper such as
  `UncertaintyWeightedLoss` or `ComposedLoss`), and compares them exactly
  rather than by subclass. That is the mismatch the plan named as silent: a
  `LogCountOutput` is a `PeakRegressionOutput`, but one holds log counts
  and the other counts, so a loss of either row ran on the other and read
  its values on the wrong scale. `cerberus.module.check_task_count` refuses
  a part built for another number of tasks than the model predicts
  (`loss_args.num_tasks`). A part that declares nothing is left alone.
  `tests/conftest.py` now restores the `cerberus` logger around every test,
  so a test that runs a tool's `main` no longer hides later `caplog`
  assertions.
- **`cerberus.loss.ComposedLoss`: the objective's cross-task terms come
  from the configuration.** Until now each cross-task term had a loss class
  of its own and a class added exactly one, so two terms at once, or a term
  on a lineage or PCA basis, needed new code. A composed objective is a
  per-task loss (`base_loss_cls`) plus any number of `terms`, each one a
  `CrossTaskTerm`: a `ContrastBasis` (`absolute`, `one_vs_rest`,
  `pairwise`, or a saved basis, built for the number of tasks the model
  predicts), a space (`log` or `linear`) and a distance (`huber`, `mse`,
  `l1`, `kl`, `cosine`), with a weight relative to the count term or
  absolute. The named combinations are the existing classes, and
  `tests/losses/test_composed_loss.py` holds the composed objective to each of
  their numbers. Set `objective: composed` and `loss_args.terms` in `model.yaml`.
  The base loss still supports `alpha: adaptive`. The existing loss classes are unchanged.
  `MAX_COUNT_LOG_EXPONENT` and the linear-count inversion move from
  `cerberus.models.bpnet` to `cerberus.loss` as `linear_counts`, and
  `bpnet.py` calls it under its old name.
- **`tools/bulk_insertions.py`: bulk ATAC alignments to Tn5 insertion
  tracks.** A bulk ATAC library is a BAM, and what a model is trained on is
  where Tn5 cut, not how much read coverage piled up. The tool keeps the
  reads that passed filtering (proper pair, none of the flags 3852, mapping
  quality at least `--mapq`) and counts the insertion of each one (forward
  `reference_start + 4`, reverse `reference_end - 5`, the centre of the 9-bp
  duplication), dropping what falls in a `--blacklist` region or off the
  end of a chromosome. The BAMs of one `--bam NAME=FILE` group are pooled.
  The output directory is the layout of `tools/scatac_pseudobulk.py` — one
  raw-count BigWig per group, its peaks (MACS3 on the insertion sites with
  `--call-peaks`, or the peaks that came with the data with `--peaks`), the
  merged consensus set, `group_summary.tsv` with the library sizes and
  `insertion_qc.json` — so `tools/scatac_normalize_pseudobulk.py` reads it
  and writes the `data_config.yaml` training reads, with nothing in
  between. A step of the `preprocess` stage;
  `examples/configs/preprocess_bulk_atac.yaml` is new.
  `tools/_tracks_cli.py` is new and holds what the two track tools share:
  `load_chrom_sizes`, `bgzip_and_tabix`, `merge_peaks` (moved from
  `scatac_pseudobulk.py`, which calls them under their old names) and
  `call_peaks_macs3`.
- **`tools/compare_runs.py`: two runs side by side.** Reads the
  configurations of a run and one or more baselines and says which
  components differ (`cerberus.components.diff`, `label`), then puts every
  number the steps of both runs wrote next to each other (a result is a JSON
  file under the run directory whose top level has `run_dir` and `folds`,
  paired by its path relative to the run). Where both runs scored the same
  loci, the difference is taken locus by locus and carries a 95% interval
  from resampling 1-Mb genomic blocks
  (`cerberus.interpret.paired_difference`), so a difference can be read
  against the noise of the locus sample. A markdown table on standard
  output, the whole comparison as JSON with `--output`; a step of the
  `evaluate` stage.
- **The estimators of `cerberus.interpret` as attribution methods of the
  step.** `tools/export_tfmodisco_inputs.py --attribution-method` gains
  `expected_ig` (expected integrated gradients from `--n-references`
  shuffled references, with `--ig-engine`; the step writes the complete
  allocation and records the completeness of every map as
  `expected_ig_scaled_residual`), `saliency` and `input_x_gradient`. The
  three need the readout named by `--quantity`, since they take the readout
  and its weights apart; the existing methods and their output are
  unchanged. `tools/_readout_cli.named_readout` now returns a `NamedReadout`
  (the weighted target, the readout, the weights, the attributed module and
  the record).
- **`tools/score_edit_panel.py`: the edit panel as a step.** On held-out loci
  that are specific to one task each, 20-bp windows are shuffled and single
  bases are substituted, and each fold's model is scored on the edits
  (`cerberus.interpret.interpret_locus`): whether the window that occlusion
  finds lowers that task more than the others (selectivity), and whether the
  input gradient and expected integrated gradients find the same window
  (readability), with the mean of every metric and a 95% interval from
  resampling 1-Mb genomic blocks. The loci are chosen from the *observed*
  tracks (the peaks with the strongest one-vs-rest log-count contrast), so two
  runs trained on the same data are scored on the same loci and
  `paired_difference` compares them locus by locus; `--loci` reads a table of
  loci instead. One JSON file, a step of the `evaluate` stage.
- **`tools/check_attributions.py`: the checks of an attribution as a step.**
  Expected integrated gradients of the readout an attribution step names
  (`--quantity`, `--branch`, `--basis`, `--basis-row`) is computed on the
  regions that step reads and checked: completeness, agreement with the same
  references at more integration steps, agreement with an independent
  reference set, and the sign offset of the maps pooled over the loci. The
  tool reports; it applies no threshold. One JSON file, a step of the
  `interpret` stage. `cerberus.interpret.check_locus` runs the three checks of
  one locus for one setting, and `interpret_locus` now takes the edit bank to
  score (`bank=`; the default is unchanged), so a model whose input is shorter
  than 1,000 bp can be scored too. `tools/_loci_cli.py` is new: the loci a
  tool reads from a trained run (`first_loci`, `specific_loci`, `listed_loci`),
  shared by both tools.
- **Held-out metrics: `CerberusModule.test_step` and
  `tools/export_metrics.py`.** `CerberusModule` scores a test fold as it
  scores the validation fold (the loss, its terms and the metric collection,
  logged as `test_*`), with a metric collection of its own that adds nothing
  to the state dict, so older checkpoints load as before.
  `train_single(run_test=True)` and `run.train.run_test: true` of an
  experiment configuration now work: they failed before for every model,
  because the module had no test step. `tools/export_metrics.py RUN_DIR`
  runs the same step on a finished run, on `fold_k/model.pt` of each fold and
  on its test fold (or `--split val`), and writes one JSON file; it is a step
  of the `evaluate` stage for single-task and multi-task models alike. With
  the seed of the training run it reproduces the test pass of that run, and
  with `--split val` the validation of the selected epoch.
- **`tools/scatac_normalize_pseudobulk.py` writes `data_config.yaml`, the
  hand-off to training.** The file holds the normalized tracks (by absolute
  path) and `target_scale` under `data_config`, as a configuration file for
  `tools/run_experiment.py`: passed after the protocol file, it makes
  training read the tracks of the preprocess stage at their count scale, and
  nothing is copied by hand. With `--input-scale cpm` it names the tracks
  only. Running the tool again on existing outputs writes the file from
  `normalization_metadata.json` without touching the tracks.
- **`tools/export_tfmodisco_inputs.py` names a readout by its parts:
  `--quantity`, `--branch`, `--basis`, `--basis-row`.** `--quantity` is a
  `cerberus.quantity.Quantity` output (with `--window-start` / `--window-end`),
  `--basis` a `cerberus.contrast.ContrastBasis` (`absolute`, `one_vs_rest`,
  `pairwise`, or the file of a saved lineage, PCA or custom basis) and
  `--basis-row` one of its rows by task name (`B_cell_vs_rest`), so a step of
  the `interpret` stage no longer counts tasks by position and can attribute
  a lineage or PCA contrast. The branch defaults to the accessibility branch
  when the model has one. The metadata JSON records the readout as
  `{"quantity", "basis"}`, the `score_config.readout` record of
  `cerberus.components`. `--target-mode` is unchanged and remains the
  default; a command line that names the readout both ways is refused. For
  every target mode a named readout gives the same scores.
- **`ContrastBasis.from_name(name, tasks)`**: the basis a configuration or a
  command line names. `absolute`, `one_vs_rest` and `pairwise` (both orders of
  every pair) are built from the task names; any other value is the path of a
  saved basis, which must be over the same tasks in the same order.
- **`cerberus.models.film.MultitaskFiLM`: FiLM conditioning as a task
  structure.** One trunk with a single output channel (`trunk_cls`,
  `trunk_args`: `BPNet`, `Pomeranian`, `PomeranianK5`, `CherimoyaNative`)
  runs once per task, and a learned task embedding scales and shifts its
  stream at `sites`, the sub-modules of the trunk named by their path
  (`y * (1 + gamma) + beta`; an `nn.ModuleList` stands for its members). The
  output is that of a multi-task model, so it is a `model_cls` of its own and
  an `accessibility_cls` behind the Tn5 bias wrapper, and trains with every
  multi-task loss. The trunk is not modified (the conditioning is a forward
  hook), so its parameters keep their names and a trained one-task trunk
  loads into `trunk`. The rows per task are added to the input of the first
  site, so every module returns as many rows as it receives, and gradient,
  integrated gradients and DeepLIFT-SHAP of a task equal those of the
  one-task trunk with that task's scale and shift. The conditioning starts
  at zero: at initialization every task gets the prediction of the one-task
  trunk. A forward pass costs about one pass of the trunk per task from the
  first site on.
  `cerberus.components` maps `sites` and `embedding_dim` to the task
  structure. Select `task_structure: film` in `model.yaml`.
  The swap matrix of `tests/integration/test_experiment.py` builds four trunks x two
  task structures x three bias modes x four objectives.
- **`cerberus.utils.resolve_model_class` and `accepts_keyword`**: how a model
  that builds another model from configuration resolves its class and its
  optional arguments. Moved from `cerberus.models.chrombpnet`, where they
  were private, and shared with `MultitaskFiLM`.
- **`cerberus.experiment`: one experiment, from preprocessing to
  interpretation, as one configuration.** The configuration is a superset of
  `hparams.yaml`: the five blocks and `seed` say what is trained;
  `preprocess`, `evaluate` and `interpret` hold steps, each an existing tool
  in `tools/` with its arguments spelled as in the tool's `--help`
  (`step_arguments`); `run` holds the run directory, the stages to run and
  the settings of the training run (`RunConfig`). `load_experiment` merges
  YAML files in order and applies `dotted.key=value` overrides;
  `${dotted.key}` references (`resolve_references`) let paths follow
  `run.dir` and fold flags follow `genome_config.fold_args`.
  `experiment_config` validates the five blocks and fills
  `model_args.output_channels` with the sorted names of `data_config.targets`
  when it is not written, so the tasks are named once, and refuses a written
  list in another order (tools name a model's outputs by position in it).
  `genome_config` may give `species` instead of `chrom_sizes` (read from the
  FASTA index), and `1e-5` is read as a number. `selected_stages` gives the
  stages a configuration runs (all it describes, or those of `run.stages`),
  and `dump_experiment` writes a configuration that loads back unchanged.
- **`tools/run_experiment.py`: the entry that runs an experiment
  configuration.** It takes one or more configuration files and
  `--set dotted.key=value` overrides. Before the first stage it checks the
  shape of the configuration, the tool of every step and, for training, the
  five blocks, the folds (for one fold, equal test and validation folds are
  refused) and the precision; the flags of a step are checked by its
  tool when the step runs. It trains with `train_single` (or `train_multi`
  with `run.multi`), runs the steps of the other stages, and after each stage
  writes `<run.dir>/<stage>.yaml`, a configuration that repeats the run from
  that stage on. `run.stages` runs some stages only, for example `interpret`
  on a finished run; `--dry-run` prints the checked configuration, itself a
  configuration file, and the resolved command of every step as a comment.
  The seed also seeds torch, so weight initialization repeats.
- **`cerberus.components` labels the keys of an experiment configuration.**
  `run.dir` and `run.stages` are `record`, `run.multi` is `protocol`, and the
  settings of `run.train` that can change a result are `recipe`. The steps of
  `preprocess`, `evaluate` and `interpret` are `protocol`, except the flags
  of an `interpret` step that choose the estimator (`attribution`) and the
  readout (`readout.quantity`, `readout.basis`).
- **`docs/experiment_components.md`: the architecture plan.** A flow diagram of
  the four stages (preprocess, train, evaluate, interpret) with the status of
  every part, the blocks of the configuration, the output contracts that
  decide which parts combine, one table of swappable parts for the protocol,
  for training and for evaluation and interpretation with the keys that
  select each option, what is not built yet, and the rules for changes.
  `CLAUDE.md` and `AGENTS.md` require refactors to follow it.
  `tests/integration/test_experiment.py` builds four accessibility trunks x two task
  structures x three bias modes x four objectives from configuration (a
  forward and a backward pass each) and runs preprocess, train, evaluate and
  interpret end to end on a synthetic genome on the CPU.
- **`Quantity("log_counts")` reads scalar log-count models
  (`AlphaGenomeFinetune`); new `cerberus.output.LogCountOutput`.**
  `Quantity.predicted` took only a profile + count output, so
  `Quantity.readout`, `LogCountsReadout` and `AttributionTarget` raised
  `AttributeError` on an AlphaGenome 1 fine-tune, which needed a hand-written
  wrapper to be scored or attributed. `AlphaGenomeFinetune` now returns
  `LogCountOutput`, a `PeakRegressionOutput` whose `predictions` are log
  counts and are also exposed as `log_counts`; the values, and the losses and
  metrics that read them, are unchanged. `Quantity("log_counts")` reads it,
  and `AttributionTarget`'s three log-count reductions (`log_counts`,
  `one_vs_rest_log_counts`, `delta_log_counts`) no longer need `logits`. The
  profile quantities and reductions raise a `ValueError` saying the output
  has no profile logits. A plain `PeakRegressionOutput` is still refused,
  because its scale is not stated: DeepPBMC's scalars are linear signal.
  Values for profile + count models are unchanged.
- **`--fold-type` / `--num-folds` / `--fold-bed` on the remaining training
  tools**: `train_bpnet.py`, `train_asap.py`, `train_gopher.py`,
  `train_biasnet.py`, `train_dalmatian.py`, `train_dalmatian_multitask.py`,
  `train_multitask_differential_bpnet.py` and
  `train_chrombpnet_multitask_differential_parallel.py`. Each hard-coded a
  five-fold `chrom_partition` split; they now take the flag family of
  `tools/_fold_cli.py`, so the single-task models train on region-level splits
  (AlphaGenome FOLD_1, Borzoi) or another number of folds. Defaults are
  unchanged.
- **`--fold-type` / `--num-folds` / `--fold-bed` on `tools/train_chrombpnet_multitask.py`
  and `tools/train_pomeranian.py`.** Both tools hard-coded a five-fold
  `chrom_partition` split and could only pick folds within it, so neither could
  train on the region-level splits (AlphaGenome FOLD_1, Borzoi) that
  `tools/train_chrombpnet.py` and `tools/scatac_normalize_pseudobulk.py`
  already accept. The flag family now lives in `tools/_fold_cli.py`
  (`add_fold_cli_args`, `fold_args_from_args`) and `tools/train_chrombpnet.py`
  takes it from there; names, defaults and behaviour are unchanged.
- **`tools/scatac_pseudobulk.py --blacklist`: blacklisted regions are left out
  when the tracks are built.** The BED is passed to SnapATAC2's coverage export
  and to MACS3. With `insertion` counting each cut site inside a blacklisted
  region is dropped; with `fragment` counting every overlapping fragment is.
  The artifacts therefore never enter the BigWig totals the normalizer uses as
  library sizes.
- **`tools/scatac_pseudobulk.py`: several fragment files and table metadata.**
  The tool takes one or more fragment files; `--barcode-format` (one per file,
  with a `{barcode}` placeholder) maps a barcode in each file to a cell ID in
  the metadata, so a barcode string shared by two samples stays two cells.
  Files are imported separately and joined in a SnapATAC2 `AnnDataSet`. A
  rerun without `--overwrite` reuses the imported fragments and labels the
  cells from the metadata it is given, so a new `--groupby` column (`sample`
  included) or edited labels need no new import. The metadata argument may be
  a tab- or comma-separated table (cell IDs in the first column) as well as an
  `.h5ad`. `main()` accepts `argv`.
- **`tools/scatac_normalize_pseudobulk.py` records `target_scale`.**
  `normalization_metadata.json` holds `mean(library_size) / 1e6`, the constant
  that puts the CPM-scale output back on a count-like scale. It is meant for
  `--target-scale` / `DataConfig.target_scale`, so no second set of count-scale
  BigWigs is needed.
- **`tools/scatac_normalize_pseudobulk.py --specific-gini-std K`** writes
  `specific_peaks.bed`: peaks whose Gini across groups on the normalized peak
  heights exceeds `mean + K * SD` (CREsted's `filter_regions_on_specificity`).
  The cutoff is fitted on the fit peaks and applied to every peak.
- **`cerberus.standard_chrom_sizes(chrom_sizes, species)`**: the standard
  chromosomes `create_genome_config` builds folds on, from any chromosome-size
  mapping.
- **`tools/scatac_normalize_pseudobulk.py --anchor-set shared`: constitutive
  weights on one common anchor set.** The default `per-group` rule (CREsted's)
  averages each group over its own strong low-Gini peaks, which favours peaks
  where that group is relatively high and pulls its weight toward 1.
  `shared` averages every group over the peaks that are anchors in all groups
  and fails if fewer than `--min-anchor-peaks` are shared (no fallback).
  `normalization_metadata.json` now records `anchor_set` and
  `n_shared_anchor_peaks` (the intersection size, reported for both rules).
  Default output is unchanged.
- **`Quantity("profile_shape")`: the profile attribution target of BPNet and
  ChromBPNet.** `cerberus.quantity.profile_shape(logits)` reads, for each
  task, `sum_l p_l * (z_l - mean(z))` with `p = softmax(z)` over the output
  bins and `p` detached (ChromBPNet's `get_weightedsum_meannormed_logits`).
  The value is 0 for a flat profile, equals
  `KL(p || uniform) + KL(uniform || p)`, and does not depend on the count
  head, so it attributes where reads fall and `log_counts` attributes how
  many there are. It is a fourth `Quantity.output` (both branches, no
  `window`, no observed value) and a ninth `AttributionTarget` reduction
  (`--target-mode profile_shape` in `tools/export_tfmodisco_inputs.py`). The
  existing `profile_window_sum` sums raw logits, which over the whole window
  is the per-task constant the softmax ignores.
- **`cerberus.loss.LogCountSoftmaxKLLoss` and
  `cerberus.metrics.LogCountRegressionMetricCollection`: training scalar
  log-count models through the standard pipeline.** Both read
  `PeakRegressionOutput.predictions` as per-task `log(count + count_pseudocount)`
  and compare them with the observed log counts of the `(B, T, L)` targets. The
  loss is log-count MSE plus `classification_weight` times the cross-task
  softmax KL (as `MultitaskBPNetSoftmaxKLLoss`, without the profile term); its
  `count_loss` component is logged as `val_count_loss`. The collection reports
  log-count MSE, pooled Pearson (with the validation scatter plot) and, given
  `num_tasks`, the mean per-task Pearson. `CosineMSELogLoss` keeps DeepPBMC's
  linear-signal convention.
- **`cerberus.models.AlphaGenomeFinetune`: AlphaGenome 1 fine-tuning.** Wraps
  the `alphagenome-pytorch` port (new optional extra
  `cerberus[alphagenome]`, pinned to 0.3.1; imported only when the model is
  built). It keeps the 128 bp embedding path (encoder, organism embedding,
  Transformer tower, 128 bp output embedder) and adds a flatten-linear
  per-task head with a fixed `offset`, returning `PeakRegressionOutput`.
  `precision="bf16"` (AlphaGenome's own policy: float32 parameters, bfloat16
  compute) or `"fp32"`; the head always runs in float32 and
  `compute_dtype` reports the trunk's arithmetic. The constructor takes the
  shared `input_len`/`output_len`/`output_bin_size`/`input_channels`/
  `output_channels` arguments, so `ModelConfig.model_cls` can name it;
  `input_channels` must be A, C, G, T. Tests check the embeddings against the
  port's `encode` in both precisions, bitwise, and build the model through
  `instantiate_model`.
- **`cerberus.quantity`: which per-task value is read, defined once.**
  `Quantity(output, branch, window)` (also `cerberus.Quantity`) names the
  value read for each task: `output` is `log_counts`, `profile_window_sum`
  or `pred_count_window_sum`; `branch` is `total` or `accessibility`.
  `predicted(model_output)` and `observed(targets, pseudocount)` give the
  matching `(B, T)` values, `readout(model)` returns a `QuantityReadout`
  module for attribution, and `to_dict()` is the run's
  `score_config.readout.quantity` record. The log-count contract is a set
  of tensor functions: `observed_counts`, `observed_log_counts`,
  `predicted_log_counts`, `total_log_counts`, `log_count_contrasts` and
  `log_count_deltas`.
  `cerberus.components` takes the quantity options from this module.
- `ContrastBasis.project_log` (`project(log(values))`, the log of the ratio
  for a pairwise basis) and `cerberus.contrast.pair_basis` (cached one-row
  delta between two channels).
- `ChromBPNet.accessibility_output`: the accessibility branch's profile
  logits and log counts as one `ProfileCountOutput`, so every quantity can
  be read without the Tn5 bias branch.

### Changed
- Both READMEs now guide new readers from the [workflow map](docs/workflow_map.html)
  to the architecture plan and Python API examples.
- Single-task and multitask experiments now share [five training files](docs/usage.md#shared-training-files)
  in `examples/configs/`. Reference and dataset paths live in `inputs/`. Use
  `preprocess_tracks.yaml` for inputs supplied by a JSON manifest. The
  [training settings reference](docs/training_settings.md) replaces the
  per-model files and includes the original single-task defaults, variants,
  bias pretraining and AlphaGenome fine-tuning. The legacy CLIs remain available.
- Moved the Pydantic V2 configuration rules to the [architecture plan](docs/experiment_components.md#configuration-schema-and-validation).
  The [configuration guide](docs/configuration.md) now covers YAML settings first
  and groups Python API examples at the end.
- Consolidated the overview, workflow and codebase structure guides into
  [Core Components](docs/components.md). The page follows a sampled interval
  through training and prediction and links to the workflow map for source files.
- Made the [workflow map](docs/workflow_map.html) the main guide to experiment
  components. The architecture plan now focuses on stage boundaries, tool and
  model output contracts, and rules for extending Cerberus.
- Differential trainers share the Phase 2 contrast and pseudocount settings.
  ChromBPNet relies on the bias freeze for DDP strategy selection. BPNet
  handles the unused profile head in its count-only phase.
- Multi-task training now merges overlapping and touching per-task peaks into
  one persistent consensus using the bulk ATAC and scATAC merge rules. A region
  contributes once, even when several tasks share it. Sampling uses the median
  known summit or the region midpoint. Supply the original BED with `--peaks`
  to replay historical sampling. Differential BPNet accepts this option too.
  Bulk ATAC and scATAC record the selected peak files in `bulk_merge.inputs.json`
  and reuse the indexed consensus while those inputs are unchanged.
- Normalization reuses the same fit when only export options, unused library
  sizes or inactive fold settings change. Older caches without input revisions
  need a new output directory or `--overwrite`. Training checks split metadata
  once and retains the checks for dry runs and completed resumes.
- **One spelling for the flags the tools share; every earlier spelling still
  works.** The run directory is `--run-dir` in every tool that reads a trained
  run: `export_bigwig`, `export_predictions`, `export_metrics`,
  `score_variants` and `plot_training_results` take it as the flag or, as
  before, as their first argument (giving both is refused), and in
  `export_tfmodisco_inputs`, `score_motif_insertions` and `run_tpcav` it is
  the new name of `--checkpoint-dir`. Flags written with an underscore gain
  the dash spelling the other tools use: `--batch-size`, `--use-folds`,
  `--max-batches` (`export_bigwig`, `export_predictions`, `score_variants`)
  and `--input-len`, `--output-len` (`print_model_dims`). The tools'
  `_build_arg_parser()` is now `build_parser()`, and `main` takes `argv`.
  `run_tpcav` and `export_bigwig` refuse an incomplete or contradictory
  command line in the parser, with the messages they had. The documentation
  and `examples/configs/` use the shared spellings.
- **`WeightedReadout` refuses values of another width than its weights.** A
  model with one shared count per sequence (`(B, 1)`) was broadcast over the
  weights of `T` tasks and attributed without an error; it now raises.
- **`examples/configs/`**: `preprocess_scatac.yaml` makes raw insertion
  tracks, so the normalization knows the library sizes and writes
  `target_scale` into `data_config.yaml`. In `interpret_tfmodisco.yaml`,
  quantity and basis select the readout.
- **`train_single` reads the held-out folds from `genome_config.fold_args`**
  (`cerberus.train.resolve_folds`). `test_fold` and `val_fold` now default to
  `None`: an argument wins, then `genome_config.fold_args`; without either the
  test fold is 0 and the validation fold is the one after the test fold, the
  rule of `train_multi`. A call that passed no folds used to train on folds 0
  and 1 whatever the configuration said, so a configuration with other folds
  was silently ignored. Calls that pass both folds, and configurations
  without them, are unchanged. An index that is not one of the `k` folds (out
  of range, or not an integer) raises before the fold directory and
  `ensemble_metadata.yaml` are written. Equal test and validation folds log a
  warning, and so does a validation fold that is not the fold after the test
  fold: `ModelEnsemble` assigns the fold roles of `use_folds` by that rule.
- **`tools/scatac_normalize_pseudobulk.py` fits the anchor weights on training
  peaks only (`--fit-peaks train`, the new default).** The tool takes the fold
  arguments of the `train_*` tools (`--fold-type`, `--num-folds`, `--fold-bed`,
  `--val-fold`, `--test-fold`, `--species`, same defaults), builds the folds
  with `create_genome_folds` and leaves out peaks owned by the validation or
  test fold, or by no fold. Before, every peak given was used, so held-out
  signal entered the scale of the training targets. `--fit-peaks all` restores
  the old behaviour; use it when `--peaks` is already a training-only file.
  `normalization_metadata.json` records `fit_peaks`, `n_fit_peaks` and the
  fold arguments.
- `cerberus.interpret.LogCountsReadout` is now the log-count
  `QuantityReadout`, and `AttributionTarget` computes its eight reductions
  through `Quantity` and `ContrastBasis`. Outputs and gradients are
  unchanged bit for bit (pinned by tests against the previous formulas).
- **Losses and metrics take the observed log counts from
  `cerberus.quantity`.** `log(sum_l targets + pseudocount)` was written out
  in `MSEMultinomialLoss`, `CoupledMSEMultinomialLoss`, the multi-task BPNet
  one-vs-rest and softmax-KL losses, `LogCountsMeanSquaredError`,
  `LogCountsPearsonCorrCoef`, the one-vs-rest metric extractor and
  `estimate_bias_logcount_offset`; all now call `observed_log_counts`. The
  total over per-channel log counts (`compute_total_log_counts` and the two
  log-count metrics) is `total_log_counts`. The two log-count metrics share
  one private input function instead of two copies. Loss values, gradients
  and metric values are unchanged bit for bit.
- **Contrast-space losses and metrics call `ContrastBasis`.**
  `DifferentialCountLoss` and the differential log-count metrics had two
  copies of the same delta pair; both now call
  `cerberus.quantity.log_count_deltas` (new), a `pair_basis` row.
  `MultitaskBPNetOneVsRestLoss` and `OneVsRestLogCountsMetrics` both call
  `log_count_contrasts` on the one-vs-rest basis. Loss values, gradients
  and metric values are unchanged bit for bit. The edit-panel
  `mean_ovr_drop` of `selectivity_metrics` is now row `target` of the
  one-vs-rest basis; it differs from the previous `drop[target] -
  rest.mean()` only by float64 rounding (at most 2.2e-16 in the check).
- `cerberus.one_vs_rest_contrast` and `cerberus.interpret.readout_weights`
  now call `ContrastBasis.one_vs_rest` / `ContrastBasis.absolute`. Their
  outputs are unchanged bit for bit (pinned by tests against the previous
  formulas).
- **`cerberus.attribution` moved into `cerberus.interpret`, by component**:
  `AttributionTarget` and `TARGET_REDUCTIONS` (Readout) are in
  `cerberus.interpret.readout`; `compute_ism_attributions`,
  `compute_taylor_ism_attributions`, `resolve_ism_span`,
  `mean_center_attributions`, `N_NUCLEOTIDES` and `IsmSpan` (Attribution)
  are in `cerberus.interpret.estimators`. All are exported from
  `cerberus.interpret`. `cerberus.attribution` re-exports the same objects,
  so existing imports keep working; the code itself is unchanged.

### Fixed
- Training-only normalization selects anchors and fits Gini by the original
  summit or midpoint, even when the signal window moves. Regenerate older
  BED-based training fits without that assignment record.
- Normalized JSON links to the fitted YAML. Both fit modes now require a
  completion record. An interrupted overwrite invalidates the hand-off.
  After a successful overwrite, training rejects stale YAML copies and saved
  configurations by `data_config.target_fit_id`. Cache hits retain the ID,
  and explicit target scale overrides still work. Specific peaks keep summits
  and Gini. Older generated training fragments without a fit link must be rebuilt.
- Automatic and explicit resume check training file revisions, targets,
  sampler, optimizer and gradient accumulation. Extending a budget-linked
  timm cosine schedule applies the new curve from the first resumed step.
  Later hand-offs consume only the new stage's files.
- Ensembles select models by interval centre and each exported test and
  validation split. Comparisons ignore a root single-fold `train.yaml` for
  another fold. Phase 2 plots read the published fold version.
- Training and training-only normalization default to validation after test,
  wrap at the last fold and reject identical folds when `k > 1`.
- Shared multi-task input preparation, device parsing and global rank-zero
  output handling replace duplicated trainer code.
- Resume validates the actual partition before skipping or continuing a
  fold. New checkpoints retain the original model settings, seed and
  partition even when interrupted before the first export.
- Held-out scores track target revisions and partition identity. A loss-only
  change preserves comparisons of unchanged metrics. Equal scored windows
  allow different sampler seeds without relaxing randomized analyses.
- Differential BPNet checks reused Phase 2 splits before interpretation.
- Merging, normalization, training and held-out selection now agree on
  summits in unambiguous ten-column MACS files named `.bed` or `.bed.gz`.
  Ordinary BED12 block counts no longer shift normalization windows.
- Resume associates a completed export with its Lightning version so an
  interrupted extension can continue. Train-fitted targets and Phase 1
  reuse check genome partitions. Differential Phase 2 detects unused
  profile parameters for automatic multi-device strategies.
- Standard reports record the loss, metric definitions, task order,
  pseudocount and target scale. Incompatible measurements retain raw
  scores without differences. ChromBPNet reports only the requested
  folds and plots their exported versions.
- Held-out metrics and contrast reports now identify the sampled target
  windows per fold. `compare_runs` keeps raw scores and withholds differences
  and paired intervals for a fold with different counts, coordinates or
  repeat counts, or missing region evidence. Reordering the same draws has
  no effect on the fingerprint.
- **A fold index outside the partition is rejected.**
  `partition_intervals_by_fold` raises a `ValueError` for a `test_fold` or
  `val_fold` that is not one of the folds; it used to return an empty
  held-out set and train on everything.
- **`tools/export_bigwig.py` and `tools/export_predictions.py` create the
  directory of `--output`**, as the other export tools do.
- **`predict_to_bigwig` raises when the track is not written in full.** The
  BigWig writer prints and drops an error raised while it reads the
  predictions (a `channel_index` the model does not have, a model without a
  profile, an interrupt), and its own write errors (overlapping values, from
  regions that overlap or lie within about one stride of each other), so the
  function returned normally and `tools/export_bigwig.py` exited 0 with an
  empty or unreadable track. The function now removes the incomplete file and
  raises the error, or a `RuntimeError` when the writer stopped by itself.
- **`tools/generate_llms_txt.py` includes `experiment_components.md`** in
  `docs/llms.txt` and `docs/llms-full.txt`.
- **Eight more training tools ignored `--val-fold` / `--test-fold`**
  (`train_bpnet.py`, `train_asap.py`, `train_gopher.py`, `train_biasnet.py`,
  `train_dalmatian.py`, `train_dalmatian_multitask.py`,
  `train_multitask_differential_bpnet.py`,
  `train_chrombpnet_multitask_differential_parallel.py`). As in the two tools
  below, the flags reached `GenomeConfig.fold_args` and not `train_single`, so
  every single-fold run used test fold 0 and validation fold 1. They are now
  forwarded; `train_multitask_differential_bpnet.py` forwards them in both
  phases, and now reads the `model.pt` of the fold it trained
  (`fold_<test-fold>/` for a single-fold run, `fold_0/` with `--multi`, as
  before) for Phase 2 and interpretation instead of the first one found under
  the output directory, which a run with another `--test-fold` into the same
  directory would have got wrong. A `--phase1-dir` named `fold_<n>` must be
  the fold being trained.
  `tests/integration/test_train_tools_folds.py` runs each tool's `main()`.
- **`tools/train_chrombpnet_multitask.py` and `tools/train_pomeranian.py`
  ignored `--val-fold` / `--test-fold`.** Both put the folds in
  `GenomeConfig.fold_args` but never passed them to `train_single`, whose own
  defaults (`test_fold=0`, `val_fold=1`) then won: single-fold runs trained on
  and validated against folds the caller had not asked for, silently. Both now
  forward them; `--multi` walks every fold and takes neither.
- **`MultitaskBPNetCosineLoss` no longer overflows float32 into NaN**:
  the loss recovers linear counts as `exp(log_counts) - pseudocount`, and
  a count head that starts well below the target count scale can
  overshoot past float32's `exp` ceiling of ~88 within a handful of
  optimizer steps. The resulting `inf` became NaN, poisoned Adam's
  moments, and left training permanently non-finite. The exponent is now
  capped at `MAX_COUNT_LOG_EXPONENT = 30` (linear counts ~1e13) in both
  `MultitaskBPNetCosineLoss` and `MultitaskBPNetCosineMSELogLoss`, which
  is inert for any model whose counts are physically meaningful and turns
  the overshoot into a transient excursion that the log-count MSE term
  pulls back.

### Added
- **Contrast bases (`cerberus.contrast.ContrastBasis`)**: `K` named linear
  readouts over `T` task outputs as one `(K, T)` weight matrix, with
  constructors `absolute`, `one_vs_rest`, `pairwise`, `lineage` (shared
  row plus unit-norm isometric log-ratio balances of a task tree) and
  `pca` (principal directions of a training target matrix), plus
  `from_rows` for any user rows. `project()` works on numpy arrays and
  torch tensors along any axis; `row()`, `subset()`, `is_orthonormal()`
  and JSON `save()`/`load()` let a fitted basis travel with a run.
  `cerberus.interpret.ContrastReadout` reads out every row of a basis.
- **Experiment components (`cerberus.components`)**: the nine components a
  run is described by (architecture, task structure, Tn5 bias, objective,
  recipe, pretraining, readout, attribution, seed) and an ordered table
  that maps every configuration key to one of them, to `protocol` (data,
  genome, split) or to `record` (names, provenance, logging). The table
  covers saved library configurations and the normalized run configuration
  (`cerberus.run_config/0`) used for runs trained outside
  `train_single`. `unmapped()` lists keys the table misses, `describe()`
  groups a configuration by component, and `diff()` plus `label()` report
  whether two runs differ in one component or are confounded. A key that
  fixes several components at once (`model_cls`) is never reported as a
  single-component change. The readout is two independent choices
  (`Part`), compared as `readout.quantity` (output: log counts, profile
  window sum or predicted count window sum; branch: total or
  accessibility) and `readout.basis` (a `ContrastBasis` kind); both and
  the attribution method are read from a `score_config` block, and
  `TARGET_REDUCTION_READOUT` writes every `AttributionTarget` reduction as
  a (quantity, basis) pair.
- **Interpretation layer (`cerberus.interpret`)**: estimators are called from
  Captum and tangermeme; the protocol around them is defined here (see
  `docs/interpret.md`).
  - Estimators: `saliency` and `input_x_gradient` (Captum),
    `expected_integrated_gradients` (Captum `IntegratedGradients`, or the
    backend's own gradients for non-PyTorch models), `deep_lift_shap` and
    `ism` (tangermeme), `dinucleotide_references` (tangermeme) and
    `shuffled_references`. `estimator_versions` records the library versions.
  - Captum 0.9.0's `riemann_trapezoid` weights sum to `(n - 1)/n`; the Captum
    engine rescales them to the trapezoid rule, and a test fails if Captum
    changes the convention.
  - What is attributed: `LogCountsReadout` (total or accessibility branch),
    `readout_weights` (absolute, mean one-vs-rest) and `WeightedReadout`.
  - Backends: `ForwardBackend` (predictions only, e.g. a model behind an API),
    `GradientBackend` (e.g. JAX) and the PyTorch `ReadoutBackend`.
  - Checks: `step_convergence`, `reference_convergence`,
    `contribution_offset`, `map_agreement`, plus the completeness residual
    on `ExpectedIG`.
  - Edit panel: `make_edit_bank`, `score_locus`, `evaluate_locus` and
    `interpret_locus` separate occlusion selectivity from gradient
    readability; a forward-only backend gets the occlusion rows.
    `block_bootstrap_mean`, `paired_difference` and `retrieval_ratio`
    summarize loci with genomic-block bootstrap intervals. With
    `engine="backend"` the edit panel reproduces the PBMC interpretation
    benchmark bit for bit.
  - `tangermeme>=1.0.3` added to the `extras` dependencies.
- **ChromBPNet accessibility architecture selector**: `ChromBPNet` and
  `MultitaskChromBPNet` take `accessibility_cls` (dotted path or class;
  default `cerberus.models.bpnet.BPNet`).
  - Pomeranian, CherimoyaNative or another profile/count model can sit behind
    the same shared, frozen BPNet bias via configuration.
  - The BPNet defaults apply only to a BPNet branch.
  - `predict_total_count=False` is pinned only for classes that take it.
  - `accessibility_l2` is rejected for non-BPNet branches.
  - New `ChromBPNet.accessibility_log_counts(x)` returns the bias-free
    branch output.
  - Default construction and state-dict keys are unchanged. Checkpoints from
    the experiments' swapped-branch `BiasPomeranian` load strictly.
- **Pomeranian gate and normalization switches**: `PGCBlock(gate=..., norm=...)`,
  `ConvNeXtV2Block(norm=...)` and `Pomeranian`/`PomeranianK5`
  `gate`, `norm`, `stem_norm` and `stem_grn` arguments make each component
  ablatable on its own. `gate=False` replaces `x * v` with `GELU(x)` and keeps
  the projections. `norm` is `"rms"` (per position, default), `"group"` (one
  scale per example over the whole sequence) or `"none"`. Defaults keep
  parameter names and outputs identical, so existing checkpoints load
  unchanged (outputs on the PBMC Pomeranian KL10 checkpoint are bit-identical
  to the previous code). New helpers: `cerberus.layers.make_channel_norm` and
  `apply_channel_norm`.
- **Native Cherimoya components**: `cerberus.layers.CheriBlock` and
  `cerberus.models.CherimoyaNative` reimplement the architecture in plain
  PyTorch with upstream parameter names and seeded initialization, and
  `CherimoyaNative.from_upstream_checkpoint` loads upstream weights without
  the upstream package. Tests compare initialization, outputs and input
  gradients with values recorded from upstream `cherimoya==0.2.1`, which is
  not a dependency. The upstream training recipe is available as independent switches:
  - `cerberus.loss.UncertaintyWeightedLoss` (learned profile/count scales
    with upstream's squared-log regularizer and gradient-based freezing);
  - `optimizer="muon_adamw"` (`torch.optim.Muon` on `nn.Linear` weights,
    AdamW elsewhere), with trainable loss parameters on their own SGD
    optimizer for any model optimizer (`CompositeOptimizer`);
  - `scheduler_type="warmup_cosine"` (per-step linear warmup, cosine to an
    absolute floor, optional constant groups);
  - `TrainConfig.ema_decay` (`ExponentialMovingAverage` callback: EMA
    weights for validation, checkpoints and the final model);
  - `TrainConfig.checkpoint_monitor`/`checkpoint_mode` for checkpoint
    selection and early stopping (e.g. maximum validation count Pearson).
  New `TrainConfig` fields (`optimizer_args`, `ema_decay`,
  `checkpoint_monitor`, `checkpoint_mode`) have defaults that keep existing
  behavior. Losses may define `on_train_epoch_end`, which `CerberusModule`
  calls at each training epoch end.
- **OVR/KL training CLI**: expose OVR Huber and softmax-KL parameters, resolve
  loss and metric configuration independently of model architecture, and
  centralize objective conflicts and parameter validation for fixed cosine,
  dynamic cosine, OVR and KL training modes.
- **Softmax-KL supervision**: add `MultitaskBPNetSoftmaxKLLoss` for soft
  condition-composition targets derived from pseudocount-adjusted counts.
  Support relative KL weights, shared temperature and temperature-squared
  scaling while preserving the absolute objective and regularization.
- **OVR Huber supervision**: add `MultitaskBPNetOneVsRestLoss`, using shared
  stateless contrasts and an auxiliary Huber term weighted relative to the
  absolute count coefficient. Preserve profile/count losses, regularization,
  zero-weight equivalence and ordinary model outputs/checkpoint state.
- **Independent OVR evaluation and attribution**: add a stateless differentiable
  contrast transform, an atomic OVR MSE/MAE/macro-Pearson metric and its BPNet
  collection, plus an OVR attribution target. Evaluation is independent of
  training loss and supports nested collections, clone and reset. Pearson
  uses shared streaming statistics; metric states remain isolated.
- **Count-error-weighted cosine objectives for multitask BPNet/ChromBPNet**:
  `MultitaskBPNetDynamicCosineLoss` exposes the coupled objective
  `profile + count_anchor_weight * alpha * count_MSE + dynamic_cosine_scale *
  alpha * count_MSE * (1 - cosine)`. The multitask ChromBPNet trainer selects
  it with `--dynamic-cosine-scale` and `--count-anchor-weight`, supporting both
  an independently anchored absolute-count objective and a profile-preserving
  DeepPBMC-style product without changing the existing fixed-cosine default.
- **`--gradient-clip-val` for `tools/train_chrombpnet_multitask.py`**:
  exposes `TrainConfig.gradient_clip_val`, which the tool previously
  hard-coded to `None`. Omitting the flag keeps gradients unclipped, so
  every existing training contract is unchanged; supplying a norm gives
  cosine-weighted count objectives a way to survive the large
  first-step gradients that otherwise drive the accessibility tower to
  non-finite weights.
- **Reusable multitask correlation metrics**:
  `PerTaskPearsonCorrCoef` reports one region-wise Pearson correlation per
  task, while `FlattenedPearsonCorrCoef` and
  `FlattenedConcordanceCorrCoef` pool every region-task pair. All support
  optional CREsted-style `log1p` preprocessing and stable streaming/DDP
  accumulation. DeepPBMC now uses the shared flattened implementations rather
  than a private raw-moment metric.
- **`cerberus.models.DeepPBMC`**: PyTorch implementation of CREsted 1.4's
  released DeepPBMC dilated CNN (512-filter kernel-5 GELU stem, eight
  valid-padding residual convolutions with dilations 2–256, global average
  pooling, softplus peak-regression head). Matches Keras initializers,
  batch-norm settings, and convolution-only L2. Accompanied by
  `DeepPBMCMetricCollection` (CREsted's seven mean peak-regression metrics)
  and the new `cerberus.output.PeakRegressionOutput`. See `docs/deeppbmc.md`.
- **`cerberus.loss.CosineMSELogLoss`**: CREsted's peak-regression objective —
  batch-global log-space MSE plus dynamically weighted negative cosine
  similarity, defaulting `max_weight` to the released checkpoint value of
  100, with the model's L2 penalty added through
  `PeakRegressionOutput.regularization_loss`.
- **`cerberus.models.bpnet.MultitaskBPNetCosineLoss`**: `MultitaskBPNetLoss`
  plus an independently weighted cosine distance between observed and
  predicted per-condition *linear* total-count vectors. Exposed by
  `tools/train_chrombpnet_multitask.py` as `--cosine-weight` for the default
  `multinomial-mse` objective; `--cosine-weight 0` (the default) selects the
  original `MultitaskBPNetLoss` and is behaviour-identical to before.
- **`cerberus.models.bpnet.MultitaskBPNetCosineMSELogLoss`**: count-only
  adapter that applies CREsted's exact dynamic cosine + log-MSE objective to
  BPNet/ChromBPNet per-task mean-count predictions while ignoring profile
  logits and preserving model-supplied accessibility L2. Exposed by
  `tools/train_chrombpnet_multitask.py` as `--loss crested-cosine-mse` with
  configurable CREsted maximum weight and log-transform multiplier.
- **Direct softplus accessibility-count head for ChromBPNet**:
  `ChromBPNet` and `MultitaskChromBPNet` now accept
  `accessibility_count_mode="softplus_mean"`, which converts each positive
  mean prediction to the existing log-total output contract while leaving the
  profile branch unchanged. `tools/train_chrombpnet_multitask.py` exposes the
  mode through `--accessibility-count-mode`; the default `log_counts` behavior
  is unchanged.
- **Gradient accumulation in the multitask ChromBPNet trainer**:
  `--accumulate-grad-batches` forwards to Lightning, allowing effective global
  batch size to remain fixed when an ablation is rerun on fewer devices. The
  companion `--val-batch-size` flag controls validation memory independently.
- **Independent DeepPBMC-style ChromBPNet ablation controls**: `BPNet` now
  supports separate stem/tower activation, optional BatchNorm, and separate
  stem/residual dropout without changing default state-dict keys.
  `ChromBPNet(accessibility_l2=...)` adds convolution-only accessibility L2
  through a keyword-only `ProfileCountOutput.regularization_loss`, which the
  multinomial/count, fixed-cosine, and CREsted cosine-MSE losses include only
  when present. The multitask trainer exposes all controls with
  `--accessibility-*` flags.
- **Explicit paired-strand training presentation**:
  `DataConfig.reverse_complement_mode="paired"` doubles only the training
  presentation so each region contributes adjacent forward and
  reverse-complement examples. Validation/test sets and saved region manifests
  remain unduplicated. The existing `"random"` mode remains the default; the
  multitask ChromBPNet trainer exposes both through
  `--reverse-complement-mode`.

### Fixed
- **Training-only regularization metadata during inference aggregation**:
  model and interval aggregation now skip `regularization_loss`, so DeepPBMC
  and accessibility-L2 ChromBPNet predictions merge without treating the
  scalar weight penalty as genomic signal. Training and validation losses are
  unchanged.
- **Centralized DeepPBMC metric input normalization**:
  `DeepPBMCMetricCollection` now unwraps peak-regression outputs and reduces
  profile targets once before dispatch, allowing its MAE and MSE entries to
  use the standard TorchMetrics implementations directly.
- **DeepPBMC metric state isolation**: disabled TorchMetrics' automatic
  compute grouping so raw and log-space correlations cannot accidentally
  share state after an all-zero first batch, and reject non-positive metric
  multipliers at construction.
- **Shared peak-regression input normalization**: moved the output/target
  adapter from the loss module to
  `cerberus.output.reduce_peak_regression_tensors`, and replaced the private
  DeepPBMC cosine metric with TorchMetrics' standard implementation.
- **Deterministic ensemble hparams discovery on tied mtimes**:
  `find_latest_hparams` now uses the path as a stable tie-breaker when files
  created in rapid succession have identical modification timestamps.

## [1.0.0a9] - 2026-06-24

### Added
- **Region-level cross-validation folds (`fold_type="bed_partition"`)**: folds
  may now be defined by a 4-column `(chrom, start, end, fold_id)` BED file
  instead of whole chromosomes. `fold_id` accepts a bare integer in `[0, k)` or
  a Borzoi-style `fold<N>` label; the BED may be gzipped. The reader
  (`genome._create_folds_bed_partition`) validates that regions of *different*
  folds are mutually disjoint (within-fold overlap is allowed, e.g. dense
  sliding windows) and warns about chromosomes absent from `chrom_sizes`.
  `fold_args = {"k": int, "path": str, "test_fold": int, "val_fold": int}`.
- **`cerberus.fold_bed_path(species)`**: returns the packaged Borzoi 8-fold
  cross-validation definitions (`src/cerberus/data/sequences_{human,mouse}.bed.gz`,
  196,608 bp windows) for direct use as the `bed_partition` `path`.
- **`cerberus.create_mouse_genome_config`** is now exported from the top-level
  package (previously only the human helper was).

### Changed
- **Fold assignment is now single-owner and centre-based.**
  `samplers.partition_intervals_by_fold` (new helper `samplers.owning_fold`)
  assigns each interval to exactly one owning fold — the fold whose region
  contains the interval's centre — then routes it (`test_fold` → test,
  `val_fold` → val, otherwise train). Intervals whose centre lies outside every
  fold (an inter-fold buffer, or uncovered genome) are **dropped** rather than
  added to training. This is behaviour-identical to the previous overlap-based
  split for `chrom_partition` (full genome coverage, one fold per chromosome),
  but makes boundary-straddling intervals unambiguous for region folds and
  prevents buffer-zone leakage into training. `test_fold == val_fold` still
  duplicates owned intervals into both test and val.

## [1.0.0a8] - 2026-06-24

Closes correctness audit (`docs/internal/correctness_audit_2026_06_10.md`)
items #3 (stranded reverse-complement) and #8 (`prepare_data` cache
concurrency).  Items #1, #2, #4, #5, #6, #7, and #9 remain open.

### Added
- **`cerberus.predict_bigwig.predict_to_bigwig(..., channel_index=0)`** and
  **`tools/export_bigwig.py --channel-index`**: select which output channel of
  a multi-channel model is written to the single-track BigWig. Default 0
  preserves previous behaviour; out-of-range and negative values raise
  `ValueError` (no silent IndexError, no Python-style wraparound). The
  multi-channel warning is now silent on explicit non-default selection.
- **`cerberus.loss.ProfileJSDLoss`**: profile-only base-2 Jensen-Shannon
  divergence loss for bpAI-TAC-style Tn5 bias training (treat bias as a
  profile-shape effect, not a count signal). No scalar count-head loss; the
  model may still instantiate a count head for checkpoint compatibility, but
  that head receives no gradient. Epsilon stabilisation defends both pred
  (softmax) and target normalisation against `log(0)`.
- **`cerberus.models.ChromBPNet.bias_count_mode`** (and on
  `MultitaskChromBPNet`): selects how the frozen bias branch contributes to
  count predictions. `"profile_and_counts"` (default) preserves the existing
  `torch.logaddexp(acc, bias + offset)` combination. `"profile_only"` adds
  bias logits to profile shape but takes final log-counts entirely from the
  accessibility branch — matching bpAI-TAC. `bias_logcount_offset` is preserved
  for state-dict compatibility but becomes a no-op in `profile_only`.
- **`tools/train_chrombpnet.py --bias-count-mode`** and
  **`tools/train_chrombpnet_multitask.py --bias-count-mode`**: expose the new
  ChromBPNet bias-count routing. Combining `--bias-count-mode profile_only`
  with `--adjust-bias-logcounts` logs a warning and skips the offset
  estimation (which is a no-op in that mode).
- **`tools/train_chrombpnet_bias.py --loss profile-jsd`**: stage-1 bias-model
  training with `ProfileJSDLoss`. Forces zero count pseudocount.
- **`tools/train_chrombpnet_multitask.py --loss poisson-multinomial`**: third
  multi-task objective alongside the default MNLL+MSE and `bpaitac-pnll`.
  Wires `PoissonMultinomialLoss` with per-channel shifted Poisson count NLL
  and channel-averaged profile MNLL — mirrors `MultitaskBPNetLoss`'s
  mean-over-(B, C) reduction so the profile/count weighting stays calibrated
  as task count grows. Forces zero count pseudocount.
- **`tools/train_bpnet.py` standard-BPNet architecture overrides**:
  `--filters`, `--n-layers`, `--conv-kernel-size`, `--dil-kernel-size`,
  `--profile-kernel-size`. Defaults (64, 8, 21, 3, 75) preserve the existing
  BPNet variant; the new flags enable training a ChromBPNet-accessibility-sized
  standalone BPNet (`--filters 512 --n-layers 8 --conv-kernel-size 21
  --dil-kernel-size 3 --profile-kernel-size 75 --residual-architecture
  residual_post-activation_conv`) from the same trainer. Resolved dimensions
  are logged.
- **Stranded reverse-complement channel swaps**
  (`DataConfig.reverse_complement_input_channel_pairs` /
  `reverse_complement_target_channel_pairs`): named channel pairs are swapped
  after the positional flip so strand-specific tracks (e.g.
  `{"plus": plus.bw, "minus": minus.bw}`) RC correctly. Closes audit #3 —
  prior behaviour reversed stranded targets along length but never swapped
  strand channels, silently corrupting training data on stranded multi-channel
  runs. Pair lists are validated at construction (self-pairs and overlapping
  pairs rejected).
- **`tools/train_bpnet.py --plus-bigwig`/`--minus-bigwig` and
  `--no-reverse-complement`**: stranded BPNet training mode wires the
  `("plus", "minus")` channel-pair swap automatically and configures
  multinomial losses with `flatten_channels=True, count_per_channel=False` so
  the joint plus/minus count is what is regressed.
- **`cerberus.loss.BPAITACPoissonNLLLoss`**: bpAI-TAC-style Poisson NLL on the
  reconstructed base-resolution log-rate `log_softmax(logits) +
  log_counts.unsqueeze(-1)`. Preserves the factored `ProfileCountOutput` API
  (per-task `log_counts`, `(batch, task)`) and applies one direct PNLL on the
  `(batch, task, length)` rate tensor. Requires `predict_total_count=False` on
  the accessibility branch.
- **`tools/train_chrombpnet_multitask.py --loss bpaitac-pnll`**: wires
  `BPAITACPoissonNLLLoss` into the multi-task ChromBPNet trainer alongside
  the default MNLL+MSE. Forces zero count pseudocount.

### Changed
- **`PoissonMultinomialLoss` and `CoupledPoissonMultinomialLoss` default to a
  shifted count term** (`shift_poisson_loss=True`) that subtracts the
  target-dependent optimum `y - y·log(y+ε)` before mean reduction. The
  count_loss is now non-negative and exactly 0 at perfect prediction
  (`λ = log y`). **Gradients are identical** to the legacy
  `nn.PoissonNLLLoss(log_input=True, full=False)` path because the shift is
  target-only — training trajectories are unchanged, only the logged scalar
  moves. Pass `shift_poisson_loss=False` to opt back in. All downstream
  PoissonMultinomial users (BPNet, BiasNet, Dalmatian, Pomeranian, ChromBPNet
  multitask `poisson-multinomial`) silently inherit the new default.
- **`tools/train_bpnet.py` now defaults to `--precision full`** (was `bf16`).
  Supersedes the 1.0.0a7 policy line that grouped BPNet with the bf16-default
  trainers — same numerical sensitivity that motivated the ChromBPNet trainers'
  flip in 1.0.0a7 (softmax-over-length pileup spikes can overflow in bf16).
  Pass `--precision bf16` to opt back into mixed precision.
- **`docs/preprocessing.md`** scATAC pseudobulk normalization section expanded
  with full math, anchor-selection logic, baseline-weight strategy, biological
  tradeoff discussion, and CREsted source references. CLI flag names are
  annotated alongside the algorithm variables they control.

### Fixed
- **`ReverseComplement` now also DNA-complements when `dna_channels` is
  `list[int]`** (e.g. `[0, 1, 2, 3]`). Previously the channel-flip step was
  gated on `isinstance(slice)` and silently skipped for the list form. The
  `slice` callers (all current call sites) were unaffected.
- **`cache.save_prepare_cache` writes the `prepare_data` metrics cache
  atomically** (temp file in the same directory + `os.replace` with `fsync`
  before rename), closing audit #8 layer 1. Previously `np.savez_compressed`
  wrote `metrics_cache.npz` in place, so two independent runs sharing a cache
  key — common for parallel cross-validation folds or sweeps since the key
  excludes the model, LR, and fold and the seed defaults to a fixed `42` —
  could tear the file when their writes overlapped on a cold cache. The
  `ready` sentinel is now touched only after the payload is fully published.
  `save_prepare_cache` also raises on ragged metric arrays instead of writing
  a non-roundtrippable npz, and corrects the misleading `seed` docstring
  (default is fixed `42`, not auto-generated).
- **`prepare_data` serialises cache construction with an advisory lock**
  (`cache.cache_build_lock`, `fcntl.flock` + double-checked `ready` re-check),
  closing audit #8 layer 2. Among runs sharing a cache key, only one computes
  the complexity metrics while the others block and reuse the result. The lock
  auto-releases on process exit (no stale locks) and degrades to a no-op on
  filesystems without `flock` (writes stay atomic, runs merely recompute).

## [1.0.0a7] - 2026-05-31

### Added
- **`MultitaskBPNetJointDifferentialLoss`** and **`JointBPNetMetricCollection`**
  (`cerberus.models.bpnet`, exported from `cerberus.models`): a from-scratch
  multi-task objective that keeps the standard per-channel absolute
  profile/count loss and adds a delta-log-count term between two task channels
  (default weight equal to the absolute count term). `JointBPNetMetricCollection`
  reports both the absolute BPNet metrics and the differential log-count metrics.
- **`tools/train_chrombpnet_multitask_differential_parallel.py`**: from-scratch
  trainer pairing the absolute multi-task ChromBPNet objective with the parallel
  differential loss above (counterpart to the phase-2-only
  `train_chrombpnet_multitask_differential.py`).
- **`tools/train_chrombpnet_multitask_differential.py --accessibility-count-head-only`**:
  freezes the pretrained accessibility branch except `accessibility_model.count_dense`
  during phase-2 fine-tuning.
- **`tools/train_chrombpnet.py --reload-dataloaders-every-n-epochs`** (default
  0): exposes Lightning's dataloader-reload cadence, which is what triggers the
  sampler's per-epoch `resample()`. Default 0 preserves prior behavior (negative
  set drawn once and frozen for the whole run). Set to 1 to draw a fresh
  background subset every epoch — e.g. a new complexity-matched 1×-peaks subset
  from the candidate pool (the intended dynamic-sampler regularization), or a
  fresh subsample of a fixed negative set.
- **`FixedBackgroundSampler`** and **`PeakFixedBackgroundSampler`**
  (`cerberus.samplers`), plus the `"peak_fixed_background"`
  `sampler_type` in `create_sampler`. These mix peaks with a **fixed,
  externally-supplied** negative set (e.g. a GC-matched
  `negatives.bed`) loaded once from disk and held static every epoch —
  unlike `PeakSampler`, which regenerates complexity-matched negatives.
  This reproduces reference chrombpnet-pytorch's static-negatives data
  setup so the two implementations can be compared on an identical peak
  **and** negative set. `FixedBackgroundSampler.split_folds` is
  overridden so fold splits keep a distinct `"FixedBackgroundSampler"`
  interval source (the base `ListSampler` would collapse it to
  `"ListSampler"`, breaking peak/background separation in evaluation).
- **`tools/train_chrombpnet.py --negatives <bed>`**: when set, trains on
  the given fixed negative set via `peak_fixed_background` (and estimates
  the optional bias log-count offset on the same negatives). Honored by
  `tools/export_predictions.py --include-background` for evaluation on the
  identical negatives.

### Changed
- **ChromBPNet trainers default to `--precision full`.** `train_chrombpnet.py`,
  `train_chrombpnet_bias.py`, `train_chrombpnet_multitask.py`,
  `train_chrombpnet_multitask_differential.py`, and
  `train_chrombpnet_multitask_differential_parallel.py` now all default to
  `full` precision (previously some defaulted to `bf16`), reflecting the
  bias-subtraction / count-head numerical sensitivity of the ChromBPNet family.
  Non-ChromBPNet trainers (BPNet, ASAP, Gopher, Pomeranian, Dalmatian, BiasNet)
  keep their `bf16` default. Override per run with `--precision`.
- **Differential objective now shrinks the *predicted* log-fold-change too.**
  `DifferentialCountLoss` and the differential log-count metrics
  (`mse/rmse/pearson_delta_log_counts`) changed the predicted delta from the
  bare head difference `log_counts[:, b] - log_counts[:, a]` to the
  pseudocount-shrunk form `log((exp(log_counts[:, b]) + pc) /
  (exp(log_counts[:, a]) + pc))`, matching the shrinkage already applied to the
  target `log((sum_b + pc) / (sum_a + pc))`. With `pc` acting as the
  empirical-Bayes shrinkage prior, shrinking only the target previously biased
  the objective at the noise floor (the model was optimized against a target it
  could not structurally match); shrinking both sides makes loss and metric
  symmetric. **This changes the differential loss surface** — models trained
  before and after this release are not directly comparable. `pc == 0` recovers
  the prior bare-difference behavior. (Differential *attribution* via
  `AttributionTarget(reduction="delta_log_counts")` is unaffected and remains
  the bare head difference.)
- **Capability-based pseudocount injection in `instantiate_metrics_and_loss`.**
  Each pseudocount (`count_pseudocount`, `delta_count_pseudocount`,
  `log_counts_include_pseudocount`) is now passed to a loss/metric constructor
  only when that constructor (or an ancestor, via `**kwargs` forwarding)
  declares the parameter, and only as a default — an explicit value in
  `loss_args`/`metrics_args` still wins. Replaces the previous universal
  injection plus a `delta_count_pseudocount` reflection special-case. No
  behavior change for existing configs.

### Removed
- **Legacy `chrombpnet_wo_bias` attribute fallback.** The ChromBPNet
  accessibility-branch resolvers in `export_tfmodisco_inputs.py` and
  `score_motif_insertions.py` no longer check a `chrombpnet_wo_bias` model
  attribute (no Cerberus model ever exposed one); they resolve
  `accessibility_model` directly. The standalone `chrombpnet_wo_bias.pt`
  *checkpoint filename* is unchanged.
- **Backwards-compat strip of the legacy `pretrained[].freeze` hparams key.**
  `model_ensemble.parse_hparams_config` no longer silently removes a `freeze`
  key from `pretrained` entries (`PretrainedConfig.freeze` was removed in the
  2026-04-18 FreezeSpec migration; freezing lives on `ModelConfig.freeze`).
  `hparams.yaml` written between 2026-03-18 and 2026-04-18 with
  `pretrained[].freeze` now fails `extra="forbid"` validation — re-train or
  delete the obsolete key from the YAML.
- **`count_pseudocount` alias on the differential API.**
  `DifferentialCountLoss`, `DifferentialLogCountsMeanSquaredError`,
  `DifferentialLogCountsPearsonCorrCoef`, and `DifferentialBPNetMetricCollection`
  no longer accept `count_pseudocount` (a backwards-compatible alias for
  `delta_count_pseudocount`) or the unused `log_counts_include_pseudocount`
  parameter. Pass `delta_count_pseudocount` directly. The joint
  `MultitaskBPNetJointDifferentialLoss` / `JointBPNetMetricCollection` retain
  both `count_pseudocount` (absolute count term) and `delta_count_pseudocount`
  (differential term), which are genuinely distinct quantities there.

### Fixed
- **`score_motif_insertions.py --chrombpnet-accessibility-only` now works on
  current ChromBPNet checkpoints.** It resolved the accessibility branch via the
  legacy `getattr(model, "chrombpnet_wo_bias")` attribute, which current
  ChromBPNet/MultitaskChromBPNet models never expose (they use
  `accessibility_model`), so the flag raised "no chrombpnet_wo_bias branch". Now
  resolves `accessibility_model`, matching `export_tfmodisco_inputs.py`.
- **Peak/background interval-source predicate unified via `PEAK_INTERVAL_SOURCES`.**
  Peak intervals report source `"IntervalSampler"` before a fold split and
  `"ListSampler"` after one (the base `ListSampler.split_folds` materializes
  peak subsets as plain `ListSampler`). Callers that classified peaks by a
  single label were inconsistent: `Differential... ` aside, `DalmatianLoss`
  checked `!= "IntervalSampler"` for its bias-only term — so on the **split
  training sampler** peaks were misclassified as background and leaked into the
  bias reconstruction (an active training-objective bug); `predict_misc.get_eval_intervals`
  had the same `== "IntervalSampler"` mistake. Introduced
  `cerberus.samplers.PEAK_INTERVAL_SOURCES = {"IntervalSampler", "ListSampler"}`
  as the single source of truth and routed `DalmatianLoss`, `predict_misc`, and
  `tools/export_predictions.py` through it. **Fixes Dalmatian training** (peaks
  are now correctly excluded from the bias term) and adds regression tests.
- **Type annotations on the joint differential BPNet API.**
  `MultitaskBPNetJointDifferentialLoss.loss_components`/`forward` now match the
  parent `MSEMultinomialLoss` signatures (`dict[str, torch.Tensor]` /
  `-> torch.Tensor`) instead of `dict[str, object]`, and `bpnet.py` now imports
  `torch`. `JointBPNetMetricCollection` is built by passing its two
  sub-collections to `MetricCollection` as a list (torchmetrics flattens nested
  collections) rather than constructing them only to `dict()` them apart and
  rebuild — clearing the pyright errors and removing the construct-to-destruct
  pattern. `_resolve_chrombpnet_accessibility_model` is annotated `model: object`
  (it only calls `getattr`). No behavior change.

## [1.0.0a6] - 2026-05-20

### Added
- **`tools/train_chrombpnet_multitask.py`**: stage-2 multi-task
  ChromBPNet trainer.  Loads a single-channel stage-1 ChromBPNet bias
  checkpoint and broadcasts it across N task-specific accessibility
  heads via :class:`cerberus.models.MultitaskChromBPNet`.  Per-task
  BigWig + peak paths come from a `targets.json` file; freezes the
  bias subtree via `ModelConfig.freeze=[FreezeSpec(...)]` by default
  (use `--no-freeze-bias` to keep both branches trainable).  Exports
  an accessibility-only `chrombpnet_wo_bias.pt` next to each
  `model.pt`.
- **`tools/train_chrombpnet_multitask_differential.py`**: phase-2
  differential fine-tuning for an existing multi-task ChromBPNet.
  Reloads the phase-1 accessibility branch as trainable, keeps the
  bias frozen via FreezeSpec, supervises
  `log_counts[:, cond_b] - log_counts[:, cond_a]` with
  `DifferentialCountLoss` + `DifferentialBPNetMetricCollection`.
  Pseudocount is derived from training data by default via
  `resolve_noise_floor_pseudocount` (override with
  `--phase2-pseudocount-override`).  Local
  `_select_phase2_strategy` helper promotes DDP's
  `find_unused_parameters` to `True` so the un-touched profile heads
  don't trip bucket-rebuild errors.  The "Phase 2" terminology stays
  scoped to this trainer (matches the BPNet differential trainer's
  convention).
- **`tools/scatac_normalize_pseudobulk.py`**: standalone two-stage
  scATAC pseudobulk normaliser.  (1) CPM scaling using per-group
  library sizes (read from a `group_summary.tsv` or computed inline);
  (2) CREsted-style constitutive-peak baseline rescaling — selects
  top-K% accessible peaks per group, filters by Gini coefficient,
  rescales every group to the chosen reference (default: max anchor
  mean).  Emits normalised BigWigs, per-group summary TSV, anchor
  diagnostics, metadata JSON, and a `targets.json` consumable by
  `train_chrombpnet_multitask.py`.  See `docs/preprocessing.md` for
  the workflow.
- **`tools/score_motif_insertions.py`**: bpAI-TAC-style motif
  marginalisation scorer.  Substitutes deterministic motif sequences
  (inline `name=ACGT` or extracted from a MEME database) at the
  centre of training intervals against a dinucleotide-shuffled
  background, then measures per-head log-count / count deltas.  Emits
  a detail TSV (one row per `interval × motif × head`) plus a summary
  TSV with mean / median / IQR / Wilcoxon signed-rank p-value per
  motif and head.  See `docs/prediction.md`.
- **`cerberus.models.MultitaskChromBPNet`**: multi-condition ChromBPNet
  with a reusable single-channel bias branch.  The accessibility
  branch predicts one profile + one count scalar per task
  (`predict_total_count=False`, mirroring `MultitaskBPNet`'s
  per-channel count contract); the bias branch stays one channel and
  broadcasts across tasks at forward time, so one stage-1 bias BPNet
  can be frozen and reused across every task from the same normalised
  assay (chrombpnet-pytorch convention).  Subclass of `ChromBPNet`
  that pins the two `predict_total_count` flags (warning on caller
  override) and validates `len(output_channels) >= 2`.  Pairs with
  `MultitaskBPNetLoss` for absolute-counts training and with
  `DifferentialCountLoss` for differential fine-tuning across two of
  the task channels.  See `docs/models.md#multitaskchrombpnet`.
- **`ChromBPNet(shared_bias=True)`**: low-level escape hatch on the
  single-task class for callers who need shared-bias broadcasting
  without the `MultitaskChromBPNet` count-mode pins.  Builds the bias
  branch with `output_channels=["bias"]` (one channel) and routes the
  forward through a new `_resolve_branch_shapes` helper that
  broadcasts singleton-channel branches over the accessibility
  branch's channels; existing single-task ChromBPNet behaviour is
  unchanged (pass-through when shapes match).

### Changed
- **`tools/export_tfmodisco_inputs.py`**: new flags for differential
  + ChromBPNet interpretation workflows.
  - `--target-mode delta_log_counts` and `--target-mode
    delta_profile_window_sum`, paired with `--target-cond-a` /
    `--target-cond-b`, derive the per-region delta target (condition B
    minus condition A) at attribution time for multi-task models
    trained with `DifferentialCountLoss`.
  - `--chrombpnet-accessibility-only` (default: auto-detect via
    `getattr(model, "chrombpnet_wo_bias", None)`) routes attribution
    through the accessibility branch on ChromBPNet /
    MultitaskChromBPNet checkpoints so motif discovery excludes the
    frozen Tn5 bias.
  - `--intervals-as-simple-sampler` (with `--intervals-path`) swaps
    the training sampler for a plain IntervalSampler over the supplied
    BED, avoiding the peak/background sampler reconstruction.
  - `--target-mode` choices now come from
    `cerberus.attribution.TARGET_REDUCTIONS` (single source of truth).
- **`tools/run_tfmodisco.py`**: adds `--run-descriptive-report`
  (modiscolite descriptive report with embedded base64 logos +
  optional Python tomtom-lite motif matching) with
  `--descriptive-report-{dir,tomtom-lite,top-n-matches,n-examples,
  trim-threshold}` knobs.  Requires `modisco>=2.5.2`; raises a clear
  RuntimeError naming the right PyPI package if the install is
  missing or too old.  See dependency note below.
- **`tools/plot_biasnet_ism.py`**: recognises the
  `ChromBPNetBiasBPNet` model type (stage-1 ChromBPNet bias
  checkpoints) alongside the existing BiasNet / Dalmatian dispatch.
  Adds a batched-forward helper `_batch_forward_center(model, batch,
  output_idx, batch_size)` so ISM forward passes amortise the per-
  position mutation cost; expose `--batch-size` on the CLI (default
  512).
- **`pyproject.toml [extras]`**: replaced `modisco-lite` with
  `modisco` (unpinned).  The two PyPI packages install to the same
  `modiscolite` Python import name and conflict; `modisco`
  (kundajelab/tfmodisco, post-lite-merge) is the current upstream
  shipping the `descriptive_report` module from 2.5.2 onward, and
  `modisco-lite` (jmschrei/tfmodisco-lite) is the historical fork
  with max 2.4.0 on PyPI.  Anyone with `modisco-lite` installed must
  uninstall first.  See `tools/run_tfmodisco.py` module docstring and
  `docs/prediction.md` for the full disambiguation.

## [1.0.0a5] - 2026-05-19

### Added
- **`tools/train_chrombpnet_bias.py`: stage-1 bias-branch trainer.**
  Trains the small BPNet used as the frozen bias model in ChromBPNet
  (stage 2).  Defaults match the reference chrombpnet-pytorch bias
  stage (`filters=128, n_dilated_layers=4`,
  `sampler_type="negative_peak"`, `background_ratio=1.0`,
  `count_pseudocount=1.0`, `target_scale=1.0`).  The exported
  `model.pt` is loaded into `ChromBPNet.bias_model` in stage 2.
  Example end-to-end invocation in
  `examples/scatac_kidney_chrombpnet_bias.sh`; the shell-script header
  notes that the upstream pseudobulk workflow was tested against
  `snapatac2==2.8.0` (pyproject does not pin -- install that version
  explicitly for byte-level pseudobulk reproducibility).
- **`tools/train_chrombpnet.py`: stage-2 ChromBPNet trainer.**  Loads a
  pre-trained small-BPNet bias checkpoint, freezes the bias subtree via
  `ModelConfig.freeze=[FreezeSpec(pattern="bias_model", eval_mode=True)]`
  (use `--no-freeze-bias` to keep both branches trainable), optionally
  calibrates the scalar `bias_logcount_offset` on non-peak regions
  before training (`--adjust-bias-logcounts`), trains the full
  `ChromBPNet` through the standard `train_single` / `train_multi`
  pipeline, then on rank 0 exports an accessibility-only
  `chrombpnet_wo_bias.pt` checkpoint next to each `model.pt`, plots
  training curves, and runs a held-out prediction evaluation on the
  test fold.  Example invocation in
  `examples/scatac_kidney_chrombpnet.sh`.  CLI-construction logic and
  the accessibility-only checkpoint export are guarded by
  `tests/test_chrombpnet_reporting.py`; end-to-end
  bias-load-and-freeze contract is guarded by a new case in
  `tests/test_chrombpnet.py`.
- **`ChromBPNet` model class.** Native cerberus implementation of the
  bias-factorized ATAC model from `chrombpnet-pytorch`. Composes two
  `BPNet` sub-networks (large accessibility branch, smaller bias
  branch); profiles combine by logit addition and counts by
  `torch.logaddexp`. Reference-equivalent training settings
  (Xavier/Glorot init, `relu`, no weight norm, post-activation
  residuals, `log1p` count target via `count_pseudocount=1.0` +
  `target_scale=1.0`) are documented in `docs/models.md#chrombpnet`.
  Returns a plain `ProfileCountOutput` so it plugs into the standard
  loss/metric/prediction infrastructure. The bias-count calibration
  step (chrombpnet-pytorch's `adjust_bias_model_logcounts`) is
  available as a standalone `estimate_bias_logcount_offset(bias_model,
  dataloader)` helper; the returned scalar is intended for the
  non-trainable `bias_logcount_offset` buffer on `ChromBPNet`, leaving
  the loaded bias `state_dict` pristine.
- **Multitask differential trainer wiring for the new metric collection
  and pseudocount helpers.** `tools/train_multitask_differential_bpnet`
  Phase 1 now uses the shared scale-aware pseudocount CLI family
  (`--pseudocount-reads`, `--read-length`, `--input-scale`,
  `--total-reads`).  Phase 2 derives its `count_pseudocount` from the
  training fold's per-channel quantile via
  `cerberus.pseudocount.resolve_noise_floor_pseudocount`; new flags
  `--phase2-pseudocount-quantile` (default 0.10),
  `--phase2-pseudocount-samples` (default 2000), and
  `--phase2-pseudocount-override` (escape hatch) control the
  computation.  Phase 2 `metrics_cls` is now
  `DifferentialBPNetMetricCollection`, so per-epoch metrics and the
  val-end scatter live in the differential space.
- **Scale-aware pseudocount CLI flag family across all single-task
  trainers.** `train_bpnet`, `train_asap`, `train_biasnet`,
  `train_gopher`, `train_pomeranian`, `train_dalmatian`, and
  `train_dalmatian_multitask` each accept four new flags --
  `--pseudocount-reads`, `--read-length`, `--input-scale {raw,cpm}`,
  `--total-reads` -- alongside the existing `--count-pseudocount`.
  When `--pseudocount-reads` is set, the helper computes the scaled
  `count_pseudocount` via
  `cerberus.pseudocount.resolve_read_coverage_pseudocount` and
  `--count-pseudocount` is ignored.  Otherwise legacy behaviour
  (`args.count_pseudocount * target_scale`) is preserved.  Shared
  argparse plumbing lives in the new `tools/_pseudocount_cli`
  module so the per-tool diffs reduce to two function calls.
- **Validation scatter auto-selects absolute or delta variant.**
  `CerberusModule.on_validation_epoch_end` now dispatches against a
  `_SCATTER_DISPATCH` table keyed on Pearson metric name:
  `pearson_delta_log_counts` (from `DifferentialBPNetMetricCollection`)
  takes priority over `pearson_log_counts`. When the differential key
  is present the per-epoch PNG is emitted as
  `val_delta_log_counts_scatter_epoch_NNN.png` with delta-specific
  axis labels; otherwise behaviour is unchanged. Pure addition —
  callers that surface only the absolute key keep their existing
  output.
- **`save_count_scatter` accepts custom axis labels, title prefix, and
  filename prefix.** Four optional kwargs (`x_label`, `y_label`,
  `title`, `filename_prefix`) with defaults that reproduce the current
  output exactly. Lets a future caller emit a second per-epoch scatter
  (e.g. for delta log-counts) without duplicating the plotting code or
  overwriting the absolute-counts PNG.
- **`DifferentialBPNetMetricCollection`.** New `MetricCollection`
  wrapping the three differential metrics from `cerberus.metrics`
  under keys `mse_delta_log_counts`, `rmse_delta_log_counts`, and
  `pearson_delta_log_counts`.  Constructor signature mirrors
  `BPNetMetricCollection` so `instantiate_metrics_and_loss` dispatches
  through the same `log1p_targets` / `count_pseudocount` /
  `log_counts_include_pseudocount` triple.  Set
  `metrics_cls="cerberus.models.bpnet.DifferentialBPNetMetricCollection"`
  in the Phase-2 `ModelConfig` to surface the delta-log-count metrics
  during fine-tuning.
- **Differential log-count metrics.** Three TorchMetrics classes in
  `cerberus.metrics` that score predictions in the same space
  `DifferentialCountLoss` optimises:
  `DifferentialLogCountsMeanSquaredError`,
  `DifferentialLogCountsRootMeanSquaredError`,
  `DifferentialLogCountsPearsonCorrCoef`. Each derives the per-example
  delta target inline from the `(B, N, L)` targets tensor and compares
  it against `log_counts[:, b] - log_counts[:, a]`.
- **`cerberus.pseudocount` module with two role-named helpers.**
  `resolve_read_coverage_pseudocount(reads_equiv, read_length,
  bin_size, target_scale, input_scale, total_reads)` converts a
  user-facing read-coverage specification into the scaled value for
  `ModelConfig.count_pseudocount` (Phase 1 / single-task absolute
  models — the pseudocount as a `log(0)`-avoidance offset).
  `resolve_noise_floor_pseudocount(datamodule, quantile=0.10,
  n_samples=2000, seed=None)` derives the value from the training
  fold's per-channel count distribution (Phase 2 differential — the
  pseudocount as an empirical-Bayes shrinkage prior in
  `log((c_b + pc) / (c_a + pc))`). The Phase-2 helper takes
  per-channel quantiles and the **max** across channels so the deeper
  condition's noise floor is still shrunk. Both names emphasise the
  pseudocount's role rather than the calibration method. Seeded
  reproducibility flows through `compute_count_quantile_samples`.
- **`CerberusDataModule.compute_count_quantile_samples()`.** New method
  that draws length-summed target-count samples from the training fold
  for quantile-based Phase-2 pseudocount calibration. Mirrors the
  fork-safety and target-scale handling of the existing
  `compute_median_counts`; adds a `seed` parameter (via an isolated
  `random.Random(seed)` stream that does not consume the module-level
  RNG) for reproducible calibration across runs. Returns 2D
  `(n_samples, C)` with `per_channel=True` so consumers can compute
  per-channel quantiles rather than flattening into a misleading union
  10th-percentile. No caller yet — feeds the upcoming
  `cerberus.pseudocount.resolve_quantile_pseudocount` helper.
- **`export_tfmodisco_inputs.py --split all`.** New choice on the
  `--split` flag that iterates the full sampler interval set without
  fold splitting, for motif discovery over a dataset rather than a
  per-fold slice. Constructs the dataset directly (bypassing
  `CerberusDataModule.setup` and any `test_fold`/`val_fold` in
  `genome_config.fold_args`) with DataLoader kwargs mirroring the
  per-split loaders (`shuffle=False`, `pin_memory`, `worker_init_fn`,
  `persistent_workers`). The existing `train`/`val`/`test` modes are
  unchanged.
- **`resolve_device("auto")` honors `$LOCAL_RANK` under DDP.** When CUDA
  is available and the env var is set by a DDP launcher (`torchrun`,
  `srun`), auto-detection returns `cuda:LOCAL_RANK` instead of bare
  `cuda` (which resolves to `cuda:0` on every rank until
  `torch.cuda.set_device` runs inside `trainer.fit`). Closes a footgun
  for pre-Trainer GPU work — calibration passes, statistics, warmups —
  that would otherwise pile every rank's allocations onto card 0.
  Misconfigured `LOCAL_RANK` values (non-integer, out of range) log a
  warning and fall back to bare `cuda` rather than crashing. Single-
  process callers are unaffected.
- **DDP rank handoff barrier at the end of `_train`.** Internal helper
  `_barrier_if_distributed()` calls `torch.distributed.barrier()` after
  rank 0 writes `model.pt` and interval manifests, so downstream
  callers that glob those paths immediately after `train_single` /
  `train_multi` returns no longer race non-rank-0 workers into
  `FileNotFoundError`. No-op when `torch.distributed` is not
  initialised.
- **Declarative parameter freezing via `ModelConfig.freeze`.** New
  `FreezeSpec(pattern, eval_mode)` type plus `cerberus.freeze`
  module exposing `apply_freeze`, `FreezeReport`, and
  `maybe_promote_ddp_strategy`. `pattern` is an **exact path** into
  `named_modules()` (subtree freeze) or `named_parameters()`
  (single parameter); module matches additionally call `.eval()` on
  the subtree root so Dropout / BatchNorm inside the frozen branch
  stop firing / drifting. Applied by `_train` after pretrained
  weight loading; DDP strategy auto-promotes
  `ddp_find_unused_parameters_false` → `_true` whenever any
  parameter is frozen. Zero-match specs raise to catch typos. See
  `docs/configuration.md#freezing-parameters` and
  `docs/models.md#named-submodules-reference`.

### Changed
- **`train_multitask_differential_bpnet` Phase 2 pseudocount is now
  data-derived by default.**  Previously Phase 2 reused Phase 1's
  `count_pseudocount * target_scale` (a log(0)-avoidance offset), which
  conflated two different roles -- additive offset for absolute counts
  vs. shrinkage prior for log-fold-changes.  Phase 2 now defaults to
  the 10th-percentile-per-channel of training counts (max-combined
  across channels), which is the right magnitude for the shrinkage role
  and adapts automatically to raw / CPM bigWigs and library depth.
  Existing runs may see Phase 2 MSE / RMSE values shift; Pearson is
  invariant.  Pass `--phase2-pseudocount-override
  <args.count_pseudocount * args.target_scale>` to reproduce previous
  behaviour.
- **Dropped dead `loss_args["count_pseudocount"]` from Dalmatian
  trainers.** `tools/train_dalmatian.py` and
  `tools/train_dalmatian_multitask.py` no longer set
  `count_pseudocount` inside `loss_args`: the value was unconditionally
  overridden by `instantiate_metrics_and_loss` from
  `ModelConfig.count_pseudocount` before it ever reached the loss
  constructor.  Comment in place at each call site explains the
  override path.
- **`DifferentialCountLoss` target switched from log2 to natural log.**
  Phase 1 absolute count heads train against `log(count + pc)`. The
  Phase 2 differential target now uses the same natural-log base —
  `target_delta = log((sum_b + pc) / (sum_a + pc))` — so both phases
  live in one log-space. Pearson is invariant to log base, so existing
  qualitative comparisons hold; absolute loss / RMSE magnitudes change
  by a factor of `log(2)` (≈0.693 for RMSE, `log(2)²` ≈0.480 for MSE)
  and tuned learning-rate / `--alpha` choices may need to scale
  proportionally.
- **`cerberus.pretrained._extract_prefix` renamed to `extract_prefix`.**
  The helper that slices a sub-module state dict out of a full-model
  checkpoint (used internally by `load_pretrained_weights`) is now a
  public name on the submodule. No alias is kept: the function was
  never exported from the top-level `cerberus` package, so callers
  outside this repo could not have imported the underscored name in
  the first place. Internal call site and tests updated.
- **Dalmatian `--freeze-bias` correctness fix.** The flag now
  populates `ModelConfig.freeze=[FreezeSpec("bias_model",
  eval_mode=True)]` instead of the legacy
  `PretrainedConfig.freeze=True`. The new surface pairs the
  `requires_grad` flip with `bias_model.eval()` so the 5×
  `Dropout(p=0.1)` layers inside BiasNet become identity during
  training — frozen bias logits now match what inference sees,
  eliminating a silent train/infer distribution shift (measured up
  to 0.257-magnitude per-logit difference pre-fix).
- `_train` now constructs `pl.Trainer` after `apply_freeze` so the
  promoted DDP strategy reaches the trainer. No change for callers
  that leave `ModelConfig.freeze` empty.

### Removed (breaking)
- **`PretrainedConfig.freeze` field.** Freezing is now exclusively
  expressed via `ModelConfig.freeze`. Update any hand-written
  configs or scripts: drop `freeze=...` from `PretrainedConfig(...)`
  calls; if you were passing `freeze=True`, add a
  `FreezeSpec(pattern=target, eval_mode=True)` to
  `ModelConfig.freeze`. All shipped tools have been migrated; the
  `--freeze-bias` CLI flag on Dalmatian is unchanged.

### Tests
- `tests/test_freeze.py` (~40 cases) covering the new module end to
  end: exact-path matching, sibling/parameter prefix collisions
  (`bias_model` vs `bias_model_v2`, `weight` vs `weight_logit`,
  `encoder.block.conv` vs `encoder.block.conv_bias`), multi-branch
  composition, torch.compile unwrapping, `weight_norm`
  parametrization (`parametrizations.weight.original0/1`), DDP
  strategy promotion, a live `trainer.fit` verifying PL 2.2+
  preserves per-submodule eval state across epochs, and the
  `PretrainedConfig` + `FreezeSpec` composition flow.
- `tests/test_train_wrapper.py`: three new cases exercising the
  freeze wiring inside `_train` (apply_freeze is invoked, DDP
  strategy is promoted when frozen, strategy passes through
  unchanged when not).
- `tests/test_train_multitask_differential_tool.py`: added the same
  `sys.path.insert(0, tools/)` shim used by
  `tests/test_chrombpnet_reporting.py` so the tool's sibling
  `from _pseudocount_cli import ...` resolves under
  `importlib.util.spec_from_file_location` loading. Recovers six
  previously-failing regression guards (DDP-strategy override +
  checkpoint-glob semantics).

### Docs
- Streamlined Phase 1/2 terminology to live only where the
  two-phase strategy is actually executed (the trainer
  `tools/train_multitask_differential_bpnet.py`, its tests, the
  `docs/usage.md` two-phase section, and internal design notes).
  Library-class docstrings (`DifferentialCountLoss`,
  `MultitaskBPNet`, `MultitaskBPNetLoss`), the val-end scatter
  dispatch in `cerberus.module`, the Dalmatian `--patience` help
  text, and the reference sections in `docs/models.md` now
  describe these components in self-contained generic terms and
  point at the trainer doc for the end-to-end recipe.
- Doc accuracy fixes: corrected `resolve_quantile_pseudocount`
  references in `CerberusDataModule.compute_count_quantile_samples`
  (the helper is `resolve_noise_floor_pseudocount`); fixed the
  `Pomeranian` default-pseudocount group in the
  `_pseudocount_cli.py` summary comment (it's 150.0, not 1.0);
  corrected the `--count-pseudocount` table row in `docs/usage.md`
  (Phase 1 loss is `MultitaskBPNetLoss`, and Phase 2 now derives
  its own pseudocount from data); replaced the "must match Phase
  1" prescription in `DifferentialCountLoss`'s docstring with the
  noise-floor recommendation.
- Extended the training-tools list in `docs/usage.md` to cover
  `train_biasnet`, `train_dalmatian_multitask`, and the ChromBPNet
  stage-1 / stage-2 trainers, plus the pseudocount-CLI rollout
  list in `docs/configuration.md` to mention all adopting tools.

## [1.0.0a4] - 2026-04-18

### Added
- **Two-phase multitask-differential BPNet workflow.** New library primitives
  plus an end-to-end CLI for training a shared-trunk BPNet on N conditions
  and fine-tuning its count heads on the per-peak log2FC derived from the
  two-condition signal:
  - `MultitaskBPNet` / `MultitaskBPNetLoss` (`src/cerberus/models/bpnet.py`):
    Phase 1 shared-trunk model with one profile + count output per condition
    (bpAI-TAC style, Chandra et al. 2025). Enforces `predict_total_count=False`
    and `>=2` output channels; the loss pins `count_per_channel=True`,
    `average_channels=True`, `flatten_channels=False`, `log1p_targets=False`
    and maps `alpha`/`beta` to `count_weight`/`profile_weight`.
  - `DifferentialCountLoss` (`src/cerberus/loss.py`): Phase 2 fine-tuning loss
    supervising `log_counts[:, B] - log_counts[:, A]` on the per-peak log2FC
    derived inline from the `(B, N, L)` targets tensor as
    `log2((sum_B + pc) / (sum_A + pc))`. Pseudocount is on linear scale
    (same units as the length-summed signal, shared with Phase 1's
    `MSEMultinomialLoss.count_pseudocount`). Profile loss is disabled
    following Naqvi et al. 2025. Constructor:
    `DifferentialCountLoss(cond_a_idx, cond_b_idx, count_pseudocount)`;
    `forward(outputs, targets)` returns a single MSE scalar.
  - `AttributionTarget` delta reductions (`src/cerberus/attribution.py`):
    two new reductions `delta_log_counts` and `delta_profile_window_sum`
    wrap a multi-condition model output into a scalar `f_B - f_A` target
    for ISM/TISM/IG/DLS attribution. Activated by passing
    `channels=(cond_a_idx, cond_b_idx)` — the same class handles both
    single-channel and delta attributions. Required for nonlinear
    attribution (DeepLIFT/DeepLIFTSHAP) where
    `attr(f_B) - attr(f_A) != attr(f_B - f_A)`.
  - `tools/train_multitask_differential_bpnet.py`: end-to-end CLI running
    Phase 1 multi-task training → Phase 2 differential fine-tuning via the
    standard `train_single` / `train_multi` pipeline with
    `pretrained=[PretrainedConfig(path=phase1_ckpt)]` → optional
    DeepLIFTSHAP + TF-MoDISco interpretation.
- **`get_precision_kwargs`** (`src/cerberus/utils.py`): shared helper
  returning standardized PyTorch Lightning trainer precision kwargs for the
  three supported modes (`full` / `mps` / `bf16`). Auto-opts into
  `ddp_find_unused_parameters_false` for multi-GPU CUDA runs; callers can
  disable the DDP override via `use_ddp_find_unused_parameters_false=False`
  (used by BiasNet). Rejects unknown precision strings. Covered by
  `tests/test_train_precision.py`.
- **Minimal TPCAV adapter for single-task BPNet.** New `cerberus.tpcav`
  module providing `build_tpcav_target_model` (wraps a BPNet output through
  `AttributionTarget` so upstream [tpcav](https://github.com/seqcode/TPCAV)
  sees a scalar-output `nn.Module`), `list_tpcav_probe_layers` (exposes
  stable Cerberus-friendly probe-layer aliases such as `tower_out`,
  `tower_block_i`, `profile_head`, `count_head`), and
  `resolve_tpcav_layer_name`. The MVP intentionally rejects non-BPNet
  models and multi-task BPNet. New `tools/run_tpcav.py` CLI loads the
  checkpoint via `ModelEnsemble(fold=args.fold)`, resolves probe-layer
  aliases, and delegates concept construction / CAV training to the
  upstream `tpcav` package. New `[tpcav]` optional extra holds the
  dependency. Documented in `docs/usage.md`; tests in `tests/test_tpcav.py`
  and `tests/test_package_api.py` (verifies the TPCAV helpers stay off the
  top-level `cerberus.*` API surface).
- **Interval-aligned attribution export.** `tools/export_tfmodisco_inputs.py`
  now emits `intervals.tsv` (row-aligned to the NPZ outputs) and
  `attribution_meta.json` (full provenance: checkpoint, fold, seed, method,
  target config, DLS convergence stats). Adds `--intervals-name` /
  `--meta-name` flags. Strictly validates that each batch carries `intervals`
  metadata with a count matching the batch size.
- **BigWig attribution exporter.** New `tools/export_attribution_bigwig.py`
  converts `ohe`/`attr` NPZ + `intervals.tsv` to a BigWig of projected
  attributions `(ohe * attr).sum(axis=1)` using chrombpnet-style
  nearest-center midpoint overlap splitting. Covered by
  `tests/test_export_attribution_bigwig.py`. `docs/usage.md` documents the
  new outputs and BigWig workflow.

### Changed
- **`AttributionTarget` unifies single-channel and delta reductions into one
  class.** The `channels` field is now `int | tuple[int, int]` — `int` for
  the five single-channel reductions (`log_counts`, `profile_bin`,
  `profile_window_sum`, `pred_count_bin`, `pred_count_window_sum`) and
  `(cond_a_idx, cond_b_idx)` for the two delta reductions
  (`delta_log_counts`, `delta_profile_window_sum`, new — see **Added**).
  Arity is validated at construction time. `bin_index`, `window_start`,
  `window_end` now default to `None` (previously required positional).
  `TARGET_REDUCTIONS` now has 7 entries (was 5).
- **`ModelEnsemble` now accepts `fold: int | None`.** When set, only the
  requested fold is loaded (raises `ValueError` if absent from
  `ensemble_metadata.yaml`); when `None` (default), behaviour is unchanged —
  all folds listed in the metadata are loaded. Lets per-fold tools avoid the
  memory/disk cost of loading unused folds.
- **`tools/export_tfmodisco_inputs.py` now uses `ModelEnsemble(fold=...)`**
  instead of its own manual fold-resolution + hparams parsing + model
  instantiation chain. Drops ~35 lines of duplicated logic; the
  `--checkpoint-dir` argument now requires the standard training-root layout
  (containing `ensemble_metadata.yaml` and `fold_N/` subdirs) — previously
  it also accepted a direct fold directory or nested intermediate, but no
  caller was exercising those shapes.
- **Training CLIs share `get_precision_kwargs`.** `tools/train_asap.py`,
  `tools/train_biasnet.py`, `tools/train_bpnet.py`, `tools/train_dalmatian.py`,
  `tools/train_dalmatian_multitask.py`, `tools/train_gopher.py`,
  `tools/train_pomeranian.py`, and
  `tools/train_multitask_differential_bpnet.py` now call the shared helper
  instead of each carrying a private `_get_precision_kwargs` copy.
- **`load_intervals_bed` now reads gzipped files transparently**
  (`src/cerberus/interval.py`). `.gz`-suffixed paths are opened with
  `gzip.open(..., "rt")`; plain-text paths keep the previous behavior.
  Matches the format of the shipped test fixtures (e.g.
  `tests/data/fixtures/chip_ar_mdapca2b_intervals_test.bed.gz`) so notebooks
  no longer need to inline their own `gzip.open` read loops.
- **ISM-vs-Taylor notebook now bypasses the dataset pipeline.** Previously
  built a full `CerberusDataset` + fold-split just to extract one peak's
  one-hot; now uses `load_intervals_bed` (fixture) + `SequenceExtractor`
  directly, shaving ~5 s of setup and removing unnecessary `download_*` /
  fold-split overhead. No API change — just a consumer migration to
  existing, lighter-weight primitives.
- **Pyright: silence `reportPrivateImportUsage` project-wide**
  (`pyrightconfig.json`). The rule was flagging 1769 legitimate
  `torch.*` references (`torch.zeros`, `torch.softmax`, etc.) that
  `torch`'s re-exports don't expose in `__all__`, drowning out the 3
  real errors. No source code change required.

### Tests
- **Regression guards for the differential-workflow public surface.**
  Added tests for hidden assumptions the Option B rewrite now depends on:
  sign convention (`DifferentialCountLoss` negates predictably when
  `cond_a_idx` / `cond_b_idx` swap; `AttributionTarget(channels=(b, a))`
  returns the negation of `(a, b)`), batch-context `**kwargs` are
  silently ignored by the loss (required by
  `CerberusModule._shared_step`), `loss_components["delta_loss"]` equals
  `forward(...)`, integer-dtype targets work, `(B,)` / 4D targets raise
  cleanly, `ModelConfig.count_pseudocount` injects through
  `instantiate_metrics_and_loss` into `DifferentialCountLoss`, the
  `log_counts.shape[1] == 1` single-task branch of `AttributionTarget`,
  `bool` rejection in `channels` arity validation, the wrong-arity /
  non-int-tuple paths, and the training tool's Phase 2 DDP strategy
  override (`ddp_find_unused_parameters_false` →
  `ddp_find_unused_parameters_true`). Tests live in
  `tests/test_multitask_differential_bpnet.py`,
  `tests/test_attribution.py`, and
  `tests/test_train_multitask_differential_tool.py`.

### Fixed
- **`ModelEnsemble(fold=N)` now uses fold-specific `hparams.yaml`.** In a
  `train_multi` layout each fold writes its own `hparams.yaml` with
  fold-specific `test_fold` / `val_fold` values. Previously
  `find_latest_hparams` was called on the training root, which by `mtime`
  returned the most-recently-trained fold's hparams — so attribution /
  TF-MoDISco exports that load a non-latest fold would silently sample
  peaks from the wrong held-out split. Now prefers
  `root/fold_N/…/hparams.yaml` when present, falling back to the root for
  the pretrained single-fold layout (hparams directly at the training
  root). Regression test in `tests/test_model_ensemble_fold_resolution.py`.
- **`DifferentialCountLoss` rejects negative `cond_*_idx`** (previously
  silently selected from the end of the tensor via Python slice semantics
  and supervised the wrong channel pair).

### Removed
- **`DifferentialAttributionTarget` class and `DIFFERENTIAL_TARGET_REDUCTIONS`
  constant.** Folded into `AttributionTarget` (see **Changed** above). Use
  `AttributionTarget(reduction="delta_log_counts", channels=(a, b))` (or
  `"delta_profile_window_sum"`). No compatibility shim. In-tree callers
  in `tools/train_multitask_differential_bpnet.py` and
  `tests/test_attribution.py` were updated in the same commit.
- **`AttributionTarget.channel` attribute renamed to `.channels`.** Callers
  constructing the target with `channel=` (kwarg) must update to
  `channels=`. Call sites in `tools/export_tfmodisco_inputs.py`,
  `src/cerberus/tpcav.py`, and the ISM-vs-Taylor notebook updated in the
  same commit.

### Internal
- **Differential-learning workflow redesign design doc**
  (`docs/internal/differential_workflow_redesign.md`). Selects Option B:
  collapse `DifferentialCountLoss` to a single-path loss that derives the
  delta from the `(B, N, L)` `targets` tensor, unify `AttributionTarget`
  and `DifferentialAttributionTarget` into a single class dispatched by
  `reduction` (with `channels: int | tuple[int, int]`), and run
  `tools/train_multitask_differential_bpnet.py` Phase 2 on the standard
  `train_single` / `train_multi` path (no `_DiffWrapper`, no offline log2FC
  precompute, no `_Phase2Module`). Drives the other entries in this
  release.

### Changed
- **`ModelEnsemble` now accepts `fold: int | None`.** When set, only the
  requested fold is loaded (raises `ValueError` if absent from
  `ensemble_metadata.yaml`); when `None` (default), behaviour is unchanged —
  all folds listed in the metadata are loaded. Lets per-fold tools avoid the
  memory/disk cost of loading unused folds.
- **`tools/export_tfmodisco_inputs.py` now uses `ModelEnsemble(fold=...)`**
  instead of its own manual fold-resolution + hparams parsing + model
  instantiation chain. Drops ~35 lines of duplicated logic; the
  `--checkpoint-dir` argument now requires the standard training-root layout
  (containing `ensemble_metadata.yaml` and `fold_N/` subdirs) — previously
  it also accepted a direct fold directory or nested intermediate, but no
  caller was exercising those shapes.
- **Training CLIs share `get_precision_kwargs`.** `tools/train_asap.py`,
  `tools/train_biasnet.py`, `tools/train_bpnet.py`, `tools/train_dalmatian.py`,
  `tools/train_dalmatian_multitask.py`, `tools/train_gopher.py`,
  `tools/train_pomeranian.py`, and
  `tools/train_multitask_differential_bpnet.py` now call the shared helper
  instead of each carrying a private `_get_precision_kwargs` copy.
- **`load_intervals_bed` now reads gzipped files transparently**
  (`src/cerberus/interval.py`). `.gz`-suffixed paths are opened with
  `gzip.open(..., "rt")`; plain-text paths keep the previous behavior.
  Matches the format of the shipped test fixtures (e.g.
  `tests/data/fixtures/chip_ar_mdapca2b_intervals_test.bed.gz`) so notebooks
  no longer need to inline their own `gzip.open` read loops.
- **ISM-vs-Taylor notebook now bypasses the dataset pipeline.** Previously
  built a full `CerberusDataset` + fold-split just to extract one peak's
  one-hot; now uses `load_intervals_bed` (fixture) + `SequenceExtractor`
  directly, shaving ~5 s of setup and removing unnecessary `download_*` /
  fold-split overhead. No API change — just a consumer migration to
  existing, lighter-weight primitives.

### Added
- **ISM vs Taylor-ISM notebook**
  (`notebooks/chip_ar_mdapca2b_attribution_ism_vs_taylor.py`):
  Loads the pretrained BPNet AR-ChIP model, picks a random test-fold peak
  (seeded), computes both exact ISM and Taylor-ISM on the central 200 bp,
  reports Pearson correlation between them (Sasse et al. 2024 report a mean
  of ~0.7 — this notebook hits 0.74 on the first random peak), and renders
  paper-style logo+heatmap panels via the new `plot_attribution_panel`.
  Also runs TISM full-length (2114 bp) in one forward+backward to
  demonstrate the asymptotic speedup over exact ISM. A final cross-
  architecture section runs TISM on the same peak with the Pomeranian
  ensemble and compares the two attribution maps element-wise — typical
  cross-architecture Pearson R ~0.58 matches the paper's reported
  inter-model variability and is meaningfully lower than the within-model
  TISM↔ISM R, illustrating that motif features can be confirmed across
  architectures even when per-base magnitudes differ. A pairwise-correlation
  summary section runs all four combinations (BPNet ISM, BPNet TISM,
  Pomeranian ISM, Pomeranian TISM) and renders a 4×4 Pearson R heatmap —
  surfaces the paper's "non-linear models break TISM" hypothesis directly:
  on the random peak, Pomeranian's TISM↔ISM correlation (~0.49) is
  meaningfully worse than BPNet's (~0.74), while BPNet ISM ↔ Pomeranian
  ISM hits ~0.90 (architectures agree strongly when both compute exactly).
  Seven PNGs total in `notebooks/plots/`.
- **Sequence logo helpers** (`cerberus.plots`): `plot_seqlogo`,
  `plot_attribution_heatmap`, and `plot_attribution_panel` render attribution
  maps as stacked letter logos (via `logomaker`), diverging-colormap heatmaps,
  and a combined logo+heatmap panel respectively. Accept numpy arrays or
  torch tensors, any alphabet (`"ACGT"` / `"ACGU"` / 20-letter protein), and
  three logo-height modes (`"attribution"` / `"probability"` / `"ic"`).
  All helpers take a caller-owned `ax` / `fig`; no side effects on matplotlib
  backends, no filesystem I/O. Optional-import pattern: function body raises
  a clear error pointing at `pip install 'cerberus[extras]'` if `logomaker`
  isn't installed. `logomaker` added to `extras`; `pandas` arrives as its
  transitive dep (used only inside `plot_seqlogo`'s body).
- **`--attribution-method taylor_ism`** in `tools/export_tfmodisco_inputs.py`:
  wires the new Taylor-ISM function into the TF-MoDISco export pipeline.
  Re-uses the existing `--ism-start` / `--ism-end` window; output `ohe.npz` /
  `shap.npz` shape and dtype match the `ism` path exactly so downstream
  `tools/run_tfmodisco.py` needs no flag changes. Typically ~100× faster
  than `ism` at peak widths. Documented in `docs/usage.md` alongside the
  existing ISM example.
- **Taylor-approximated ISM** (`compute_taylor_ism_attributions`):
  First-order Taylor approximation of exact ISM per Sasse et al. 2024
  (*iScience*). Replaces ``3 * L`` forward passes with one forward plus one
  backward; on linear models the output is bit-identical to
  `compute_ism_attributions` (verified by `torch.allclose`). Reference-base
  gradient computed via the dot product ``(g * x).sum(dim=1)``, matching
  the TISM reference implementation exactly and extending cleanly to soft /
  PWM inputs. Input and output contracts (shape, dtype, span zeroing, DNA
  channel validation, default TF-MoDISco ref-channel formatting) match exact
  ISM. The optional ``tf_modisco_format=False`` flag returns raw TISM deltas
  (reference channel == 0 in span) for the Majdandzic-bridge use case —
  `mean_center_attributions(raw_tism)` then equals `grad - grad.mean(dim=1)`
  (paper Eq. 8 / 11 / 15). Wrapped in `torch.enable_grad()` so it works from
  within `@torch.no_grad()` eval loops.

### Fixed
- **Multi-node DDP ensemble metadata race** (`train.py`): `train_single` now
  gates `update_ensemble_metadata` on `rank_zero_only.rank == 0` (Lightning's
  global-rank-aware attribute) instead of `os.environ["LOCAL_RANK"]`. The old
  check let every node's rank-0 process enter the read-modify-write on
  `ensemble_metadata.yaml`, which could corrupt the fold list when a reader
  observed a zero-byte truncated snapshot mid-write. Single-node behaviour is
  unchanged. See `docs/internal/correctness_audit_2026_04_16.md` §2 for the
  failure analysis; regression tests live in `tests/test_train_wrapper.py`.

### Changed
- **Attribution module refactor** (`attribution.py`) — breaking, no deprecation shims:
  added `N_NUCLEOTIDES = 4` constant and `IsmSpan = tuple[int | None, int | None]`
  type alias; magic `4`s in `compute_ism_attributions` now use the named
  constant, and the DNA-alphabet assumption is greppable.
  `compute_ism_attributions(..., ism_start, ism_end)` →
  `compute_ism_attributions(..., span: IsmSpan)`; `resolve_ism_span(seq_len,
  start, end)` → `resolve_ism_span(seq_len, span)`. The TF-MoDISco reference
  override is now applied once after the ISM loop (vectorized `scatter_`)
  rather than per position, and lives in a private helper
  `_apply_tf_modisco_ref_override` that is ready for Taylor-ISM reuse.
  In-repo callers (tests, `tools/export_tfmodisco_inputs.py`) updated in the
  same commit; `--ism-start` / `--ism-end` CLI flags are unchanged (external
  contract; the tool packs into a tuple at the boundary).
- **Attribution API renames** (`attribution.py`) — breaking, no deprecation shims:
  `ATTRIBUTION_MODES` → `TARGET_REDUCTIONS` (the set names `AttributionTarget`
  *reductions*, not attribution *modes*, and would collide with the planned
  `AttributionMode` enum). `AttributionTarget` constructor arg `mode=` and
  attribute `.mode` → `reduction`. `apply_off_simplex_gradient_correction()`
  → `mean_center_attributions()` (shorter, and the operation is equivalent
  to Majdandzic off-simplex correction *and* paper ATISM *and* hypothetical
  uniform-baseline — "mean-center" names what it does without overloading
  one paper's framing). The `--target-mode` CLI flag in
  `tools/export_tfmodisco_inputs.py` is unchanged (external contract).
- **`tools/plot_training_results.py`** no longer depends on seaborn.
  The 9 repetitive per-metric plot blocks collapse into a single
  `_plot_curves` helper using `plt.plot` directly; the whitegrid look
  is preserved via matplotlib's bundled `seaborn-v0_8-whitegrid` style
  (no seaborn install required).  `seaborn` is removed from the
  `extras` dependency group in `pyproject.toml`.

### Added
- **`observed_log_counts` helper** (`predict_misc.py`):
  Mirror of `predict_log_counts` that extracts ground-truth total
  log-counts from a dataset's `target_signal_extractor` over each
  interval's `output_len`-centered window.  Auto-detects pseudocount and
  scaling from the model's `loss_cls` so predicted and observed values
  are guaranteed to be in the same log-space — designed to feed directly
  into evaluation scatter plots without manual config plumbing.
- **Pretrained-model comparison notebook**
  (`notebooks/chip_ar_mdapca2b_compare_models.py`):
  Loads both pretrained ensembles (BPNet and Pomeranian) for the
  MDA-PCA-2b AR ChIP-seq dataset, runs inference on the test intervals
  in `tests/data/fixtures/chip_ar_mdapca2b_intervals_test.bed.gz`, and
  produces a 3-panel scatter plot of predicted vs observed total
  log-counts plus model-vs-model agreement, with Pearson R annotated.
- **Batched variant effect scoring** (`predict_variants.py`):
  `score_variants()` generator composes `variant_to_ref_alt()` and
  `compute_variant_effects()` with batched model inference. Supports plain
  `nn.Module` or `ModelEnsemble` (with fold routing). Skips variants that
  fail sequence construction (boundary violations, ref mismatches) with
  logged warnings rather than crashing.
  `score_variants_from_ensemble()` convenience wrapper extracts `input_len`,
  `fasta_path`, and pseudocount parameters from the ensemble config.
  `VariantResult` frozen dataclass holds per-variant effects and provenance
  interval.
- **Saturation variant generation** (`variants.py`):
  `generate_variants(interval, fasta, max_indel_size=0)` yields all possible
  variants within a genomic interval. Default SNVs only (L x 3 alt bases);
  with `max_indel_size=k` also yields deletions up to k bases and insertions
  of all 4^k possible sequences. Composes directly with `score_variants`.
- **Variant scoring CLI tool** (`tools/score_variants.py`):
  Thin CLI wrapper around `score_variants_from_ensemble()`. Accepts VCF
  (`--vcf`) or TSV (`--variants`) input, writes per-variant effect metrics
  to TSV. Supports `--region` filtering, `--use_folds`, `--device`, and
  `--batch_size` options. Follows the `export_bigwig.py` pattern.
- **Variant scoring notebook** (`notebooks/chip_ar_mdapca2b_score_variants.py`):
  Demonstrates `score_variants_from_ensemble`, `score_variants`, and
  `generate_variants` with a pre-trained BPNet model. Includes named
  variants (peak summits, KLK3 missense, MSMB intergenic), saturation
  mutagenesis of a genomic region, and per-position max-effect tables.
- **Shared CLI utilities** (`utils.py`):
  `resolve_device()` auto-detects CUDA/MPS/CPU (replaces 6 inline copies
  across tools). `parse_use_folds()` parses `--use_folds` CLI arguments
  (replaces 3 inline copies). Both exported from `cerberus`.
- **Per-sample fold routing in ModelEnsemble** (`model_ensemble.py`):
  `_forward_models()` now routes each sample in a batch to the correct
  fold model(s) based on its interval, fixing a bug where heterogeneous
  batches (samples from different chromosomes/partitions) were all routed
  based on the first sample's interval.  New helpers
  `_get_partitions_for_interval()` and `_partitions_to_model_indices()`
  extracted from the routing logic.
- **Masked model aggregation** (`output.py`):
  `aggregate_models()` accepts an optional `masks` parameter — a list of
  `(B,)` bool tensors indicating which samples each model contributed to.
  Enables correct averaging when different models see different subsets
  of a batch.
- **Internal design document** (`docs/internal/variant_tool_design.md`):
  Records design process, tool audit, library gap analysis, and four
  design options (A-D) from minimal to full-pipeline.
- **Pretrained models** (`pretrained/`):
  Ships trained BPNet and Pomeranian models (AR ChIP-seq, MDA-PCA-2b,
  hg38) ready for inference via `ModelEnsemble("pretrained/chip_ar_mdapca2b_bpnet")` or
  `ModelEnsemble("pretrained/chip_ar_mdapca2b_pomeranian")`. Minimal footprint: `model.pt`,
  `hparams.yaml`, and `ensemble_metadata.yaml` only.

### Changed
- **Consolidated optional dependencies** (`pyproject.toml`):
  Replaced six optional-dependency groups (`variants`, `attribution`,
  `tfmodisco`, `interpret`, `plots`, `scatac`, `docs`) with two:
  `extras` (all non-core libraries) and `dev` (extras + tooling + mkdocs).
  Fixed modisco package name (`modisco` → `modisco-lite`). Removed unused
  `jupyter` and `ipywidgets`.
- **Simplified prediction notebook** (`notebooks/chip_ar_mdapca2b_predict_bpnet.py`):
  Now loads from `pretrained/chip_ar_mdapca2b_bpnet/` via `ModelEnsemble` instead of
  manually reconstructing all configs. Removed ~100 lines of redundant setup.

## [1.0.0a3] - 2026-04-08

### Added
- **`load_variants()` function** (`variants.py`):
  Lightweight alternative to `load_vcf()` for loading variants from
  tab-separated files with `chrom`, `pos`, `ref`, `alt` columns.
  Positions are 1-based by default (matching VCF/dbSNP/ClinVar convention);
  set `zero_based=True` for 0-based input. Supports optional `id` column,
  flexible column ordering, `#` comment lines, and extra columns.
- **Attribution module** (`attribution.py`):
  `AttributionTarget` wraps model output as a scalar for Captum attribution
  methods. `compute_ism_attributions()` computes single-position ISM deltas.
  `apply_off_simplex_gradient_correction()` subtracts per-position mean.
  Mode is validated at construction time via `ATTRIBUTION_MODES`.
- **TF-MoDISco interpretation tools** (`tools/export_tfmodisco_inputs.py`,
  `tools/run_tfmodisco.py`): Two-step workflow for exporting attribution
  arrays (Captum IG, DeepLiftShap, or ISM) and running TF-MoDISco motif
  discovery.
- **Internal analysis: attribution methods comparison**
  (`docs/internal/attribution_methods_tangermeme_vs_captum.md`): Technical
  reference comparing tangermeme and Captum attribution implementations.
- **Internal analysis: BPNet vs Pomeranian performance-interpretability tradeoff**
  (`docs/internal/interpretability_performance_tradeoff.md`): Documents why
  Pomeranian's higher predictive accuracy produces worse TF-MoDISco motifs,
  traces the cause to multiplicative gating, GRN, and non-linear profile head,
  and proposes concrete remediation strategies for both architectures.

### Changed
- **BPNet default residual architecture** (`bpnet.py`):
  Changed from `residual_post-activation_conv` to
  `residual_pre-activation_conv`.  Existing checkpoints trained with the old
  default are unaffected if `residual_architecture` is recorded in
  `hparams.yaml` (which it is for all cerberus-trained models).
- **BPNet final tower ReLU is now an `nn.Module`** (`bpnet.py`):
  Replaced `F.relu()` with `self.final_tower_relu = nn.ReLU()` so
  hook-based attribution methods (Captum DeepLiftShap) can register on the
  activation.  No effect on forward-pass numerics or checkpoint loading.
- **Refactored model-loading helpers** (`model_ensemble.py`):
  Extracted `find_latest_hparams()`, `select_best_checkpoint()`,
  `load_backbone_weights_from_checkpoint()`, and
  `load_backbone_weights_from_fold_dir()` as public module-level functions
  for reuse by interpretation tools.

### Fixed
- **Jitter mutation destroyed after first epoch** (`dataset.py`):
- **Case-insensitive narrowPeak detection** (`signal.py`, `samplers.py`):
  narrowPeak file detection is now case-insensitive and supports compound
  extensions: `.narrowPeak.bed.gz`, `.narrowPeak.bed`, `.narrowPeak.bb`,
  `.narrowPeak.bigbed`, `.narrowPeak.gz`, and plain `.narrowPeak`.
  Previously, files like `peaks.narrowPeak.bed.gz` silently lost summit
  information by falling through to the BED loader.
- **Extracted `_resolve_container_suffix()`** (`signal.py`):
  Compound extension resolution (stripping narrowPeak prefix, handling
  `.bed.gz`) is now a standalone helper, shared by `_resolve_extractor_cls`.

## [1.0.0a2] - 2026-04-08

### Changed
- **Simplified Dalmatian constructor** (`dalmatian.py`):
  Replaced 19 prefixed sub-model parameters (`bias_filters`, `signal_dropout`, etc.)
  with `bias_args`/`signal_args` forwarding dicts that use native sub-model parameter
  names (e.g. `bias_args={"filters": 12}`). Shared params (`input_len`, `output_len`,
  etc.) are injected automatically. Reduces constructor from 22 to 9 parameters.
- **Removed `zero_init` from Dalmatian** (`dalmatian.py`):
  The `zero_init` parameter and `_zero_init_signal_outputs()` method have been removed.
  Experiments showed zero-init is harmful with gradient detach.
- **Removed `_compute_shrinkage()` module-level function** (`dalmatian.py`):
  Replaced by `compute_shrinkage()` staticmethods on BiasNet, Pomeranian, and BPNet.
  Each model now owns its own geometry computation.

### Added
- **`Variant` dataclass** (`variants.py`):
  Frozen dataclass for genomic variants (SNPs, insertions, deletions) using
  0-based coordinates consistent with `Interval`.  Includes `ref_center` for
  symmetric window placement, `to_interval()` for fold routing, type
  classification properties (`is_snp`, `is_insertion`, `is_deletion`), and
  an `info` dict for VCF INFO fields.  First building block toward variant
  effect prediction support.
- **`load_vcf()` generator** (`variants.py`):
  Parses VCF/BCF files via cyvcf2 (optional dependency) and yields `Variant`
  objects with 0-based coordinates.  Supports region filtering (Interval or
  tabix string), PASS-only filtering, and selective INFO field capture.
  Requires biallelic, normalized input; multi-allelic records are skipped
  with a warning.
- **`variant_to_ref_alt()` function** (`variants.py`):
  Constructs one-hot ref and alt sequence tensors `(4, input_len)` from a
  `Variant` and a pyfaidx FASTA.  Window centered on `ref_center` (midpoint
  of ref allele footprint).  Indels handled via symmetric trimming from both
  flanks.  Validates ref allele against FASTA and rejects out-of-bounds
  windows.
- **`compute_signal()` function** (`output.py`):
  Converts any `ModelOutput` to linear-space predicted signal `(B, C, L)`.
  Handles `ProfileCountOutput` (softmax * counts), `ProfileLogRates`
  (exp), and `ProfileLogits` (raw fallback).  Supports batched and
  unbatched inputs with consistent pseudocount handling matching
  `compute_total_log_counts`.
- **`compute_profile_probs()` function** (`output.py`):
  Returns the normalized profile probability distribution `(B, C, L)` from
  any profile-producing model output.  Sums to 1 along the length axis.
- **`compute_channel_log_counts()` function** (`output.py`):
  Returns per-channel total counts in log space `(B, C)`.  Complements
  `compute_total_log_counts` which aggregates across channels to `(B,)`.
- **`compute_variant_effects()` function** (`variants.py`):
  Computes per-channel variant effect metrics (SAD, log fold change,
  Jensen-Shannon divergence, Pearson correlation, max absolute difference)
  between ref and alt model outputs.  Automatically adds `signal_*` metrics
  for `FactorizedProfileCountOutput` (Dalmatian) using the decomposed
  signal sub-model.
- **`shared_bias` parameter for Dalmatian** (`dalmatian.py`):
  When `shared_bias=True`, BiasNet has a single output channel (`["bias"]`) while
  SignalNet has the full N output channels. Enables multi-task training where Tn5
  insertion bias is shared across cell types (e.g. scATAC-seq pseudobulk).
- **`DalmatianLoss` shared bias support** (`loss.py`):
  When bias has fewer channels than targets, automatically sums targets across channels
  for L_bias computation (equivalent to ChromBPNet bulk training).
- **`compute_shrinkage()` staticmethod** on BiasNet, Pomeranian, and BPNet:
  Computes total valid-padding shrinkage in bp from architectural parameters.
- **Multi-task Dalmatian training tool** (`tools/train_dalmatian_multitask.py`):
  Accepts `--targets-json` for multi-task training on multiple BigWig targets.
  Adds `--shared-bias` flag for shared BiasNet across cell types.
- **Multi-task example files**: `examples/scatac_kidney_multitask_targets.json` and
  `examples/scatac_kidney_dalmatian_multitask.sh` for 14-cell-type kidney scATAC-seq.
- **Internal analysis: BPNet vs Pomeranian performance–interpretability tradeoff**
  (`docs/internal/interpretability_performance_tradeoff.md`): Documents why
  Pomeranian's higher predictive accuracy produces worse TF-MoDISco motifs,
  traces the cause to multiplicative gating, GRN, and non-linear profile head,
  and proposes concrete remediation strategies for both architectures.

### Fixed
- **Jitter mutation destroyed after first epoch** (`dataset.py`):
  `__getitem__` passed the sampler's stored `Interval` reference directly to
  transforms. Jitter mutated it in place (shrinking from `padded_size` to
  `input_len`), making jitter a no-op on all subsequent accesses to the same
  index. Now copies the interval before applying transforms.
- **Default bin pooling method changed to sum** (`transform.py`):
  `create_default_transforms` used the `Bin` class default of `"max"` pooling, but
  `predict_bigwig._process_island` divided by `output_bin_size` to recover per-bp
  signal, which is only correct for sum pooling. Explicitly set `method="sum"` in
  the default transform pipeline. Only affects models with `output_bin_size > 1`.
- **Off-by-one in peak exclusion zones** (`PeakSampler`, `NegativePeakSampler`):
  Peak intervals were added to the InterLap exclusion tree as closed `(start, end)`
  instead of `(start, end - 1)`, extending exclusion zones one base pair beyond
  each peak's half-open end. This caused background candidates starting exactly
  at a peak's exclusive end to be incorrectly rejected.
- **Shape mismatch with `count_per_channel=True` + `predict_total_count=True`**:
  The combination silently broadcast `(B, 1)` log_counts against `(B, C)` targets
  via PyTorch broadcasting, training the count head on the wrong objective. The
  affected losses (`MSEMultinomialLoss`, `PoissonMultinomialLoss`,
  `NegativeBinomialMultinomialLoss`) now raise `ValueError` on shape mismatch.
- **Misaligned windows in `predict_bigwig` near chromosome start**: When a region
  started within `offset` bp of position 0, the mid-loop `max(0, pos)` clamp
  broke stride alignment and produced an irregular first output gap. The clamp is
  now applied before the loop so the stride grid stays regular, and a warning is
  logged about the coverage gap.

## [1.0.0a1] - 2026-03-22

### Added
- **Ruff linter and formatter** configured in `pyproject.toml`: rules F (Pyflakes),
  I (isort), UP (pyupgrade), B (bugbear) enforced via `ruff check`; `ruff format`
  for deterministic whitespace normalization.
- **Pre-commit hooks** (`.pre-commit-config.yaml`): `ruff-format` and `ruff --fix`
  run automatically on every commit via the `pre-commit` framework.
- **`__all__` in `cerberus.models.__init__`**: All model re-exports are now explicit.
- `write_intervals_bed` and `load_intervals_bed` added to `cerberus.__all__`.

### Changed
- **Codebase-wide lint cleanup** (F, I, UP, B rules):
  - Removed ~150 unused imports (F401) and ~55 unused variable assignments (F841).
  - Sorted and formatted all import blocks (I001).
  - Modernized syntax: `collections.abc` imports (UP035), unquoted annotations
    (UP037), redundant open modes (UP015), `yield from` (UP028), `isinstance`
    union syntax (UP038).
  - Added exception chaining `raise ... from err/None` (B904).
  - Added `zip(strict=True)` for parallel iteration safety (B905); fixed a
    test mock in `test_complexity_matched_resample` that returned wrong-sized
    arrays (caught by `strict=True`).
  - Fixed mutable default argument in `MockSampler` (B006) and
    `ReverseComplement` (B008).
  - Prefixed unused loop variables with `_` (B007).
  - Removed duplicate `GenomeConfig` import in `dataset.py`.
- **`ruff format` applied to entire codebase**: 223 files reformatted for
  consistent whitespace, line wrapping, trailing commas, and quote style.

### Added
- **Eager file path validation** in `CerberusDataModule.setup()`: new
  `_validate_paths()` method checks that the genome FASTA and all input/target
  channel files exist before spawning DataLoader workers, surfacing missing-file
  errors immediately with a clear message naming the field and path.
- **Loss selection guide** in `docs/components.md`: added a "Choosing a Loss
  Function" table recommending a loss for common scenarios (ChIP-seq,
  low-coverage, coupled, bias-factorized, Poisson).
- **Expanded multi-GPU docs** (`docs/multi_gpu.md`): added minimal working
  examples for both CLI (`--multi` flag) and Python API, plus notes on
  `num_workers` interaction and `reload_dataloaders_every_n_epochs` in DDP.

### Breaking Changes
- **Pydantic V2 migration**: All config types (`GenomeConfig`, `DataConfig`,
  `SamplerConfig`, `TrainConfig`, `ModelConfig`, `CerberusConfig`) are now frozen
  Pydantic `BaseModel` classes instead of `TypedDict`. Bracket access
  (`config["key"]`) must change to attribute access (`config.key`). Mutations
  use `config.model_copy(update={...})`. See
  `docs/internal/pydantic_migration_breaking_changes.md` for full migration guide.
- **`count_pseudocount` moved from `DataConfig` to `ModelConfig`**: Specified in
  scaled units (raw × target_scale). `propagate_pseudocount()` deleted.
  `instantiate_metrics_and_loss()` now injects the value at construction time.
  Legacy `hparams.yaml` files are auto-migrated by `parse_hparams_config` with
  a deprecation warning.
- **`sampler_args` is `dict[str, Any]`**: Typed sampler args models
  (`PeakSamplerArgs`, `IntervalSamplerArgs`, etc.) have been removed.
  `SamplerConfig.sampler_args` is a plain dict; consumers use bracket access.
- **`fold_args` is `dict[str, Any]`**: The `FoldArgs` Pydantic model has been
  removed. `GenomeConfig.fold_args` is a plain dict; consumers use bracket
  access (e.g. `fold_args["k"]`).
- **Deleted functions**: `validate_genome_config`, `validate_data_config`,
  `validate_sampler_config`, `validate_train_config`, `validate_model_config`,
  `validate_data_and_sampler_compatibility`, `validate_data_and_model_compatibility`,
  `_sanitize_config`, `propagate_pseudocount`. Validation happens at Pydantic
  model construction time. Cross-validation runs in `CerberusConfig`'s
  `@model_validator`. Serialization uses `model.model_dump(mode="json")`.
- **`CerberusConfig.model_config_`**: The `ModelConfig` field is accessed as
  `model_config_` in Python (Pydantic reserves `model_config`). YAML key
  remains `"model_config"`.
- **Path validation removed from Pydantic models**: `@field_validator` on path
  fields has been deleted. Path resolution now happens only in
  `parse_hparams_config` via `_resolve_paths_in_config()`.
- **New dependency**: `pydantic>=2.0` added to `pyproject.toml`.

### Added
- **Expanded public API** (`__init__.py`): `TrainConfig`, `ModelConfig`,
  `PretrainedConfig`, `CerberusConfig`, `CerberusModule`, `instantiate`,
  `instantiate_model`, `train_single`, and `train_multi` are now importable
  directly from `cerberus`.
- **`pretrained.py` unit tests** (`tests/test_pretrained.py`): 19 tests
  covering prefix extraction, full/sub-module weight loading, freeze
  behavior, strict mode rejection, and multi-config application.
- **`predict_bigwig.py` unit tests** (`tests/test_predict_bigwig.py`): 18
  tests covering signal reconstruction (ProfileCountOutput, ProfileLogRates,
  multi-channel, pseudocount clamping), island processing (overlap averaging,
  target_scale undo), and end-to-end BigWig write (stride defaults, region
  mode, error cleanup).
- **`model_config_` alias warning** (`docs/configuration.md`): prominent
  admonition explaining the Pydantic V2 naming conflict and showing
  correct vs incorrect usage.
- **`model_copy()` examples** (`docs/configuration.md`): new section
  demonstrating how to derive modified copies of frozen configs.
- **Pydantic config regression tests** (`tests/test_pydantic_config.py`):
  76 tests covering construction, validation, typed sampler args, serialization
  round-trips, cross-validation, model_copy, backward compatibility, and the
  `model_config_` alias.
- **`complexity_center_size` parameter** for `PeakSampler`, `NegativePeakSampler`,
  and `ComplexityMatchedSampler`: crops intervals to their center N bp before
  computing complexity metrics. Default `None` preserves existing behavior.
- **Sampler and DataLoader context-length benchmarks**
  (`tests/benchmark/bench_sampler_context_length.py`,
  `bench_dataloader_context_length.py`, `bench_encode_dna.py`).

### Changed
- **All src/, tools/, tests/, notebooks/, docs/ migrated to Pydantic attribute
  access**: 158 files changed. `config["key"]` → `config.key`, `{**config}` →
  `model_copy(update=...)`, `_sanitize_config()` → `model_dump(mode="json")`,
  `cast(Config, dict)` → `Config(...)` or `Config.model_construct(...)`.
- **`encode_dna` rewritten with broadcast comparison**: ~11x faster at 128 kb.
- **`sampler_args` and `fold_args` simplified to plain dicts**: Deleted typed
  args classes (`FoldArgs`, `PeakSamplerArgs`, `NegativePeakSamplerArgs`,
  `IntervalSamplerArgs`, etc.). `SamplerConfig.sampler_args` is now
  `dict[str, Any]`; `GenomeConfig.fold_args` is now `dict[str, Any]`. All
  `tools/`, `notebooks/`, and `tests/` updated to use plain dict constructors
  and bracket access (`fold_args["test_fold"]` instead of `fold_args.test_fold`).

### Fixed
- **Post-migration audit of tools/, examples/, notebooks/, docs/**:
  - `tools/export_bigwig.py`: Fixed bracket access on frozen Pydantic config
    (`cerberus_config["data_config"]` -> `cerberus_config.data_config`) and
    replaced direct dict mutation with `model_copy(update=...)`.
  - `notebooks/model_ensemble_demo.py`: Removed unused `from typing import cast`
    and replaced `cast(ProfileCountOutput, ...)` calls with direct assignment.
  - `docs/prediction.md`: Replaced stale `search_paths` parameter documentation
    with the current config-override approach (`genome_config=`, `data_config=`).
- **`SamplerConfig.resolve_sampler_args` forwards validation context**: Passes
  `search_paths` via `model_validate()` instead of bare `__init__()`. Fixes
  `FileNotFoundError` when loading `hparams.yaml` with relative paths.

## [0.9.5] - 2026-03-20

### Added
- **Interval manifests saved at training time**: After training, each fold directory
  contains `intervals_{train,val,test}.bed` files recording the exact intervals and
  their source sampler (via `interval_source` column). This eliminates the need to
  reconstruct the sampler pipeline for evaluation and guarantees reproducibility even
  if sampler code changes. Saved from rank 0 only in multi-GPU training.
- **`Interval.to_bed_row()`**: New method for BED-format serialization.
- **`write_intervals_bed()` / `load_intervals_bed()`**: I/O utilities for interval
  manifest files with source labels.
- **`CerberusDataModule.save_interval_manifests()`**: Writes interval manifests for
  all splits to a given directory.
- **`uses_count_pseudocount` class attribute** on all loss classes: declares
  whether the loss trains log_counts in `log(count + pseudocount)` space.
  Eliminates `isinstance` checks against specific loss classes throughout
  inference code.
- **`get_log_count_params(model_config)`** in `config.py`: reads
  `uses_count_pseudocount` from the loss class and returns
  `(log_counts_include_pseudocount, count_pseudocount)`. Single source of
  truth for pseudocount transform parameters at inference time.
- **`compute_obs_log_counts`** in `output.py`: utility for computing observed
  total log-counts from raw targets, matching the loss function's transform.

### Changed
- **`get_peak_status()` replaced with `get_interval_source()`**: `MultiSampler.get_peak_status()`
  (returning binary `0`/`1`) is replaced by `get_interval_source()` which returns the class name
  of the sub-sampler that produced each interval (e.g. `"IntervalSampler"`,
  `"ComplexityMatchedSampler"`). The batch dict key is renamed from `peak_status` (int) to
  `interval_source` (str). `DalmatianLoss` converts `interval_source` to a peak mask internally.
  `get_interval_source()` is now defined on `BaseSampler` (returns own class name) and overridden
  in `MultiSampler` (returns sub-sampler class name).
- **Strict type hints across `src/cerberus/`**: Added missing parameter and return
  type annotations to all `__init__`, `forward`, `loss_components`,
  `_compute_profile_loss`, `compute`, and `update` methods in `layers.py`,
  `loss.py`, `metrics.py`, `module.py`, `datamodule.py`, `models/gopher.py`,
  and `models/asap.py`. Added return types to private methods in `samplers.py`,
  `sequence.py`, `mask.py`, `dataset.py`, `output.py`, and `download.py`.
  Narrowed `Any` to concrete union types for `query` parameters in
  `dataset.py` and bin-index dicts in `samplers.py`. Narrowed
  `instantiate_metrics_and_loss` return type from `tuple[Any, Any]` to
  `tuple[MetricCollection, CerberusLoss]`.
- Added `pyrightconfig.json` with `reportMissingParameterType` and
  `reportMissingReturnType` as warnings to catch future regressions.
- `count_pseudocount` validation relaxed from `> 0` to `>= 0` — allows `0.0`
  for Poisson/NB losses that do not use a pseudocount offset.
- `propagate_pseudocount` now warns when `count_pseudocount > 0` is paired
  with a loss that ignores it; also injects `log_counts_include_pseudocount`
  into `metrics_args` for correct multi-channel aggregation.
- `predict_to_bigwig` no longer takes a `count_pseudocount` parameter —
  auto-detects from the model config via `get_log_count_params`.
- `export_bigwig.py` CLI: removed `--count-pseudocount` argument (now automatic).
- `export_predictions.py`: replaced `isinstance` + `getattr` pseudocount
  detection with `get_log_count_params`; uses `compute_obs_log_counts`.

### Fixed
- **Multi-channel log-count metric aggregation with pseudocount**: `LogCountsMeanSquaredError`
  and `LogCountsPearsonCorrCoef` now correctly invert per-channel log-counts before summing
  when `log_counts_include_pseudocount=True`, avoiding the `log(total + C*pseudocount)` error
  from naive `logsumexp`. The new `log_counts_include_pseudocount` flag is propagated
  automatically via `propagate_pseudocount`.
- **Validation scatter plot refactored to use metric state**: Removed the separate
  `_accumulate_log_counts` method from `CerberusModule` which duplicated log-count
  accumulation and used the wrong dispatch mechanism (`hasattr` on instance attributes
  instead of the canonical `uses_count_pseudocount` class attribute). The scatter plot
  now reads directly from `LogCountsPearsonCorrCoef`'s accumulated `preds_list`/`targets_list`,
  ensuring correct pseudocount handling for all loss families including DalmatianLoss.
- **`PomeranianMetricCollection` and `BPNetMetricCollection` now accept `log_counts_include_pseudocount`**:
  Both model-specific MetricCollections were missing the `log_counts_include_pseudocount` parameter,
  causing `TypeError` when `instantiate_metrics_and_loss()` passed it from `propagate_pseudocount()`.
  The flag is now threaded through to the inner `LogCountsMeanSquaredError` and `LogCountsPearsonCorrCoef`
  sub-metrics, matching the existing behavior of `DefaultMetricCollection`.

## [0.9.4] - 2026-03-19

### Added
- **`CerberusLoss` protocol**: All loss classes now implement a uniform
  `loss_components(outputs, targets, **kwargs) -> dict[str, Tensor]` interface
  that returns named, unweighted loss components. Enables generic per-component
  logging in `CerberusModule._shared_step` without type-checking branches.
- **Per-component loss logging**: `_shared_step` now logs each named component
  (e.g. `train_profile_loss`, `val_count_loss`, `train_recon_loss`) as separate
  Lightning metrics alongside the combined `loss`, for all loss types.
- `export_predictions.py`: `--eval-split` argument (`test`/`val`/`train`/`all`, default `test`) restricts evaluation to the correct held-out chromosome set, preventing data leakage from training chromosomes into reported metrics.
- `export_predictions.py`: `--include-background` flag adds complexity-matched background intervals alongside peaks, replicating the training evaluation setup. The output TSV gains a `peak_status` column (1=peak, 0=background); background is fold-restricted to match the requested `--eval-split`. Also adds `--background-ratio` and `--seed`.
- **`tools/export_bigwig.py`**: CLI tool for exporting genome-wide model
  predictions to BigWig format. Loads a model ensemble, slides windows across
  all allowed chromosomes, and streams predictions to a BigWig file via
  `pybigtools`. Skips loading target extractors (only sequence inputs are
  needed). Supports custom stride, fold selection, batch size, and device.

### Fixed
- **`predict_bigwig` OOM on whole chromosomes**: Replaced per-window tensor list
  with a streaming accumulator in `_process_island`. Memory is now bounded by
  the accumulator array size, not the number of prediction windows.
- **`predict_bigwig` pseudocount inversion**: Added `count_pseudocount` parameter
  to `predict_to_bigwig` and `_reconstruct_linear_signal`. MSE-trained models
  (BPNet/Pomeranian/Dalmatian) that predict `log(count + pseudocount)` now
  correctly subtract the pseudocount before signal reconstruction.
  `tools/export_bigwig.py` auto-reads the value from the model config.
- **`predict_bigwig` resource leak**: BigWig file handle now closed via
  try/finally.
- **`predict_bigwig` dead `aggregation` parameter**: Removed from
  `predict_to_bigwig` and `_process_island` — per-window reconstruction
  requires "model" aggregation, which is now hardcoded internally.
- **`predict_bigwig` dead code**: Removed unused `while ndim > 2` squeeze loop
  and unused `numpy` import (now used by streaming accumulator).
- **`unbatch_modeloutput` preserved nested types**: Replaced `dataclasses.asdict()`
  with shallow field extraction via `dataclasses.fields()`. Fixes a latent bug
  where `Interval` objects were silently converted to plain dicts, and avoids
  unnecessary deep-copying of tensors. Same fix applied to `aggregate_models`.
- **`compute_total_log_counts` simplified**: Removed redundant single-channel vs
  multi-channel branching for `ProfileLogRates` — both paths computed the same
  `logsumexp` over all channels and positions.

### Changed
- **Model loading prefers `model.pt`**: `ModelEnsemble` now loads the clean
  `model.pt` state dict when available (written by training since the
  pretrained-weight-loading update), falling back to Lightning `.ckpt` files
  for backward compatibility. This eliminates checkpoint filename parsing and
  prefix stripping overhead for new training runs.

### Added
- **Pretrained weight loading** (`cerberus.pretrained`): Generic system for loading
  pretrained weights into any model or sub-module. New `PretrainedConfig` TypedDict
  and `pretrained` field on `ModelConfig`. Supports: whole-model warm-start,
  sub-module loading (e.g., BiasNet → Dalmatian's `bias_model`), extracting
  sub-module weights from full-model checkpoints (`source` prefix), and freezing
  loaded parameters. All training tools gain `--pretrained` CLI arg;
  `train_dalmatian.py` adds `--pretrained-bias` / `--freeze-bias`.
- **`tools/train_biasnet.py`**: Standalone BiasNet training tool matching the
  CLI conventions of `train_pomeranian.py` and `train_bpnet.py`. Defaults to
  `negative_peak` sampler (background-only training), `MSEMultinomialLoss`,
  and BiasNet architecture (f=12, 5 layers, linear head, ~9.3K params).
  Supports all BiasNet architecture parameters, multi-fold cross-validation,
  and cosine/warmup scheduling.
- **`examples/scatac_kidney_biasnet.sh`**: BiasNet training example for kidney
  scATAC-seq pseudobulk (negative peaks, reproduces exp19f).
- **`examples/atac_k562_biasnet.sh`**: BiasNet training example for K562
  ATAC-seq (negative peaks).
- **Dalmatian `signal_preset`**: ``"large"`` (default, f=256, ~3.9M params) or
  ``"standard"`` (f=64, ~150K params, matches Pomeranian K9). Individual
  `signal_*` args override the preset.
- **Dalmatian `zero_init` parameter**: Controls zero-initialization of signal
  output layers. `--no-zero-init` flag added to `tools/train_dalmatian.py`.

### Changed
- **DalmatianLoss simplified to 2-term loss**: Removed `signal_background_weight`
  and L_signal_bg (L1 penalty on signal outputs in background regions). Exp21
  confirmed this term had zero measurable effect on both kidney and K562 datasets
  — gradient detach already prevents SignalNet from activating on background.
  Loss is now `L_recon + bias_weight * L_bias`. The `signal_background_weight`
  parameter is accepted but ignored for backwards compatibility.
- **Dalmatian gradient separation**: Bias outputs are `.detach()`-ed before
  combining with signal outputs in `Dalmatian.forward()`. The combined
  reconstruction loss (L_recon) now trains only SignalNet; BiasNet receives
  gradients exclusively from L_bias (background reconstruction). This
  replicates ChromBPNet's freeze-bias design without two-stage training,
  preventing the bias model from learning TF footprints via L_recon.
- **Dalmatian BiasNet replaced**: The bias sub-network in `Dalmatian` is now a
  dedicated `BiasNet` (Conv1d + ReLU + residual, ~9.3K params, 105bp RF) instead
  of a Pomeranian (~72K params, 147bp RF). BiasNet is fully DeepLIFT/DeepSHAP
  compatible (no RMSNorm, GELU, or gating — only Conv1d, ReLU, and residual add).
  Default config: f=12, 5 residual tower layers, linear profile head. The
  `SimpleResidualBlock` layer is added to `cerberus.layers`. **Breaking change**:
  Dalmatian bias parameter names changed from `bias_expansion`/`bias_stem_expansion`
  to `bias_linear_head`/`bias_residual`. Default `bias_filters` changed from 64 to 12.
- **Dalmatian defaults updated** based on exp20 results: `zero_init` default
  changed from `True` to `False` (zero-init is harmful with gradient detach).
  `signal_preset` default changed from `"large"` to `"standard"` (24x fewer
  params with <0.01 Pearson difference).
- **PWMBiasModel** moved from `cerberus.models` to `debug/pwm_model/` as a
  self-contained debug package. No longer part of the cerberus public API.
  Includes `RegularizedProfileCountOutput` (output with optional reg_loss),
  `RegularizedMSEMultinomialLoss` (loss wrapper that consumes reg_loss), and
  cosine similarity decorrelation penalty (`decorrelation_weight` parameter)
  for encouraging distinct PWM filters.

### Added
- **BiasNet model** (`cerberus.models.BiasNet`): Lightweight bias model for
  Tn5 enzymatic sequence preference. Plain Conv1d + ReLU + residual stack with
  valid padding and linear profile head. 12 filters, 105bp RF, ~9.3K params.
  Fully DeepLIFT/DeepSHAP compatible via captum. Used as the bias sub-network
  in Dalmatian.
- **SimpleResidualBlock** (`cerberus.layers`): Conv1d + ReLU residual block
  with valid padding. All nn.Module-based (no F.relu) for captum compatibility.
- **Depthwise-only PGC mode** (`expansion=0`): Setting `expansion=0` in
  Pomeranian/Dalmatian model args skips all pointwise projections and gating
  in PGC tower blocks, producing a pure depthwise-convolution tower. Useful
  for lightweight baselines and ablation studies.
- **k562_chrombpnet dataset** (`cerberus.download`): New downloadable dataset
  from Zenodo (DOI: 10.5281/zenodo.15713376) with K562 ATAC-seq narrowPeak
  and unstranded BigWig files for ChromBPNet benchmarking.
- **`examples/atac_k562_dalmatian.sh`**: Dalmatian training example for K562
  ATAC-seq using the k562_chrombpnet Zenodo dataset (auto-downloaded).
- **NegativePeakSampler** (`cerberus.samplers`): Background-only sampler that
  generates complexity-matched non-peak intervals, excluding peak regions.
  Used for training bias-only models (Tn5 sequence bias) on non-peak regions.
  Config type: `"negative_peak"`, same args as `"peak"`.
- **Dalmatian model** (`cerberus.models.Dalmatian`): End-to-end bias-factorized
  sequence-to-function model for ATAC-seq. Composes two Pomeranian sub-networks
  (BiasNet ~147bp RF, SignalNet ~1089bp RF) with zero-initialized signal outputs,
  logit addition for profiles, and logsumexp for counts. Per-channel count
  prediction by default (ATAC-seq channels are independent samples).
- **FactorizedProfileCountOutput** (`cerberus.output`): Extends
  `ProfileCountOutput` with decomposed bias/signal logits and log_counts.
  Compatible with all existing losses and metrics expecting `ProfileCountOutput`.
- **DalmatianLoss** (`cerberus.loss`): Peak-conditioned loss wrapping any
  profile+count base loss. Adds bias-only reconstruction on background regions
  and L1 signal suppression on non-peak examples. Requires `peak_status` batch
  context.
- All loss classes now accept `**kwargs` for batch context forwarding.
  `CerberusModule._shared_step` passes all non-input/target batch fields as
  keyword arguments to the loss function.
- Input length validation (center-crop or `ValueError`) added to all models:
  Pomeranian, BPNet, ConvNeXtDCNN, GlobalProfileCNN.
- **`tools/train_dalmatian.py`**: Generic training tool for Dalmatian models.
  Supports MSE and Poisson base losses, BiasNet/SignalNet filter overrides,
  and all standard training options (multi-fold, precision, etc.).
- **`examples/scatac_kidney_dalmatian.sh`**: Example training script for
  Dalmatian on the kidney scATAC-seq pseudobulk dataset (renal
  beta-intercalated cell by default).

### Fixed
- **`negative_peak` sampler disk caching**: `NegativePeakSampler` was missing
  from the cacheable sampler types in `CerberusDataModule`, causing complexity
  metrics to be recomputed from scratch on every run instead of loading from
  the `~/.cache/cerberus/` disk cache.

### Changed
- `tools/scatac_pseudobulk.py`: Reworked CLI flags and output naming:
  - `--overwrite` flag (off by default) skips stages with existing outputs.
  - Replaced `bgzip`/`tabix` binaries with `pysam` (no htslib dependency).
  - Bulk BigWig (`bulk.bw`) is now always exported; `--bulk` replaced by
    `--bulk-peaks` (off by default) for the slow bulk peak calling step.
  - Peak merging on by default with `--call-peaks`; use `--no-merge` to
    disable. Single-group case copies the file instead of failing.
  - Output files renamed: merged peaks → `bulk_merge.narrowPeak.bed.gz`,
    bulk called peaks → `bulk_call.narrowPeak.bed.gz`. Bulk called peaks
    are excluded from the merge.
  - Default Tn5 shift converts 10x +4/-5 to +4/-4 (`--shift-right` default
    changed from 0 to 1, per Mao et al. 2024). `--no-shift` to keep
    original coordinates.

### Added
- `kidney_scatac` dataset in `download_dataset()`: human kidney 10x scATAC-seq
  from CellxGene (27,034 cells, 14 cell types, 5 donors, GRCh38). Downloads
  tabix-indexed fragment file, index, and gene activity h5ad.
- `tools/scatac_pseudobulk.py`: SnapATAC2-based pseudobulk BigWig generation
  and MACS3 peak calling from scATAC-seq fragments. Uses Rust-backed fragment
  import, multiprocessing-based parallel pipeline, and per-group narrowPeak BED
  output. Features: per-cell-type BigWigs and always-on bulk BigWig, peak
  calling (`--call-peaks`) with automatic merge into
  `bulk_merge.narrowPeak.bed.gz`, optional bulk peak calling (`--bulk-peaks`),
  built-in genomes (hg38/hg19/mm10/mm39), all counting strategies
  (insertion/fragment/paired-insertion), `--overwrite` for re-runs,
  `--n-jobs` budget with `--sequential` fallback.
- `examples/scatac_kidney_pseudobulk.sh`: example script for generating
  pseudobulk BigWigs and peaks from the kidney scATAC-seq dataset.
- `snapatac2` added to dev dependencies.

## [0.9.3] - 2026-03-03

### Added
- `prepare_data()` method on `CerberusDataModule` that pre-computes complexity
  metrics on rank 0 and caches them to disk, eliminating redundant FASTA reads
  across DDP ranks.
- `cache_dir` parameter on `CerberusDataModule` for configurable cache location
  (defaults to `$XDG_CACHE_HOME/cerberus` or `~/.cache/cerberus`).
- `src/cerberus/cache.py` module with cache directory resolution, serialization,
  and loading utilities.
- `prepare_cache` parameter threaded through `CerberusDataset`, `create_sampler()`,
  and `PeakSampler` to `ComplexityMatchedSampler`.
- `seed` parameter on `train_single()` and `train_multi()` (default: 42),
  propagated to `CerberusDataModule` for deterministic caching across DDP ranks.
- `--seed` CLI argument on all training tool scripts (`train_pomeranian.py`,
  `train_bpnet.py`, `train_asap.py`, `train_gopher.py`).
- Comprehensive test suite (`test_since_092.py`) covering all changes since v0.9.2.

### Fixed
- `CerberusDataModule.seed` is now `int` (default 42) instead of `int | None`.
  Previously, `seed=None` caused `random.Random(None)` to seed from system time,
  producing different cache directories across DDP ranks and defeating the
  `prepare_data()` cache.
- All sampler `__init__` seed parameters tightened from `int | None` to `int`
  (default 42), preventing accidental non-deterministic initialization.
- `generate_sub_seeds()` now requires `int` seed (removed `None` branch that
  returned `[None] * n`).

## [0.9.2] - 2026-03-03

### Added
- Extractor registry and enhanced `UniversalExtractor` functionality.
- Validation and tests for reverse complement functionality.
- Documentation system using mkdocs.

### Changed
- `export_predictions.py`: Default evaluation now covers only test-fold chromosomes (`--eval-split test`). Previous behaviour (all chromosomes) is available via `--eval-split all`.

## [0.9.1] - 2026-03-01

### Added
- Stable training mode for BPNet using weight normalization and GELU activation.

### Fixed
- Removed unused imports from `bpnet.py`.

## [0.9.0] - 2026-03-01

### Added
- Initial tracked release.
