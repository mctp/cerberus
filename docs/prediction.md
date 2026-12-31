# Prediction (Inference)

Prediction in Cerberus involves applying a trained model (or ensemble of models) to genomic intervals. This phase uses the `ModelEnsemble` class to manage model loading, fold selection, and output aggregation.

## Core Concepts

### ModelEnsemble
The `ModelEnsemble` class is the central entry point for prediction. It:
1.  **Loads Models**: Automatically detects single-fold or multi-fold model directories and loads weights. Prefers clean `model.pt` state dicts (faster, no prefix stripping) and falls back to Lightning `.ckpt` checkpoints for backward compatibility.
2.  **Manages Folds**: Identifies which model to run for a given genomic interval based on cross-validation fold definitions.
    *   For role-based predictions with intervals, the centre determines the owning partition. With a split at 1000, [822, 1078) belongs only to the partition containing 950.
    *   `use_folds=["test"]` selects models that held out that partition for testing. `["val"]` uses each model's saved validation fold, including explicit overrides.
    *   If no partition owns the centre or no model matches the requested role, prediction raises an error. Requesting all three roles runs every model.
3.  **Aggregates**: Combines outputs from multiple models or overlapping intervals.
4.  **Resolves Paths**: Handles path adjustments when models trained on one machine are loaded on another (see *Path Resolution*).

The ensemble uses `cerberus.trained_folds(run_dir)` to select the
published models. Each fold reads its own exported configuration with
`cerberus.load_fold_config`. A later interrupted attempt can leave a new
`hparams.yaml` without replacing the published weights. In that case the
loader uses the version recorded by `model.json`. The ensemble's shared
`cerberus_config` comes from the first selected configuration. Models keep
their individual fitted settings. Older runs without per-fold configurations
use the standard rotation from a shared configuration. Custom validation folds
cannot be recovered from that layout.

### Aggregation Strategies
When multiple models predict on the same interval, or when tiling produces overlapping predictions, Cerberus needs to merge them.
*   **"model"**: Aggregates outputs across models (e.g., averaging predictions from all folds). Returns batched `ModelOutput` objects.
*   **"interval+model"**: Aggregates across models AND merges overlapping interval predictions into a single contiguous track. Returns unbatched `ModelOutput` objects.

Fields marked as training-only output metadata are not aggregated. In
particular, DeepPBMC and accessibility-L2 ChromBPNet outputs carry
`regularization_loss` while computing training and validation objectives, but
aggregated inference outputs set that field to `None`.

    **Note on Alignment**: When merging overlapping predictions (e.g. from tiling), if `output_bin_size > 1`, Cerberus performs a **"snap-to-grid"** alignment. 
    Prediction starts are floored to the nearest bin relative to the merged interval start. This ensures consistent binning but means sub-bin shifts (e.g. from jitter) are quantized.

## Pretrained Models

Cerberus ships a pretrained BPNet model in the `pretrained/` directory, ready for inference without retraining:

| Model | Path | Dataset | Architecture |
|---|---|---|---|
| BPNet (AR ChIP-seq) | `pretrained/chip_ar_mdapca2b_bpnet/` | MDA-PCA-2b AR (hg38) | BPNet (kernel 21, 8 dilated layers) |
| Pomeranian (AR ChIP-seq) | `pretrained/chip_ar_mdapca2b_pomeranian/` | MDA-PCA-2b AR (hg38) | Pomeranian (ConvNeXtV2 stem, 8 PGC layers) |

```python
from cerberus.model_ensemble import ModelEnsemble

ensemble = ModelEnsemble("pretrained/chip_ar_mdapca2b_bpnet", device="cuda")
```

## Setup for Prediction

To perform prediction, you need to instantiate a `ModelEnsemble`.

```python
from cerberus.model_ensemble import ModelEnsemble

# Load from a training log directory (containing hparams.yaml and checkpoints)
ensemble = ModelEnsemble(
    checkpoint_path="logs/my_experiment",
    device="cuda"
)

# Access the configs used during training
genome_config = ensemble.cerberus_config.genome_config
data_config = ensemble.cerberus_config.data_config
```

### Path Resolution
If you move a trained model to a new environment (e.g., from a training cluster to a local machine), the absolute paths in `hparams.yaml` (pointing to FASTA or BigWig files) might be invalid.
You can override specific configs by passing `genome_config`, `data_config`, or `model_config` to `ModelEnsemble`:

```python
ensemble = ModelEnsemble(
    checkpoint_path="logs/my_experiment",
    genome_config=my_genome_config,  # Override genome paths
    data_config=my_data_config,      # Override data paths
)
```

## Prediction Methods

### 1. Batched Interval Prediction (Efficient)
Use `predict_intervals_batched` to process a large number of intervals (e.g. peaks) without loading everything into memory. It yields batches of results.

```python
# Create a sampler for your regions of interest
from cerberus.samplers import IntervalSampler
sampler = IntervalSampler(file_path="peaks.bed", ...)

# Iterate over batches
for batch_output, batch_intervals in ensemble.predict_intervals_batched(
    intervals=sampler,
    dataset=dataset,
    use_folds=["test", "val", "train"], # Use all folds to ensure coverage
    batch_size=256
):
    # Process batch_output (ModelOutput object)
    pass
```

### 2. Predict on Specific Intervals (In-Memory)
Use `predict_intervals` when you have a small list of intervals and want a single aggregated result tensor.

```python
output = ensemble.predict_intervals(
    intervals=my_intervals,
    dataset=dataset,
    use_folds=["test"],
    batch_size=64
)
```

### 3. Predict on Arbitrary Regions (Tiling)
Use `predict_output_intervals` when you have target regions of arbitrary length (e.g., entire peaks or genes). The system tiles the region with overlapping input windows and merges the results.

```python
outputs = ensemble.predict_output_intervals(
    intervals=gene_regions,
    dataset=dataset,
    stride=50,
    use_folds=["test"],
    batch_size=64
)
```

### 4. Genome-Wide Prediction (BigWig)
Use `predict_to_bigwig` to generate a genome-wide signal track. This is useful for visualization in genome browsers.

```python
from cerberus.predict_bigwig import predict_to_bigwig

predict_to_bigwig(
    output_path="predictions.bw",
    dataset=dataset,
    model_ensemble=ensemble,
    stride=50,
    use_folds=["test"],
    batch_size=256
)
```

`predict_to_bigwig` raises when the track is not written in full: an error raised while
predicting (for example a `channel_index` the model does not have) is raised as it is, and a
write error of the BigWig writer as a `RuntimeError`. The incomplete file is removed. With
`regions`, keep the regions more than one stride apart: the predictions of closer regions
overlap, which the writer rejects.

## CLI Tools

Cerberus provides command-line tools for common prediction tasks.

### Export BigWig (`tools/export_bigwig.py`)
Exports genome-wide model predictions as a BigWig signal track for visualization in genome browsers (e.g., IGV, UCSC).

```bash
python tools/export_bigwig.py \
    path/to/model_dir \
    --output predictions.bw \
    --stride 50 \
    --batch-size 256 \
    --device cuda
```

This tool:
1. Loads the model ensemble and automatically resolves dataset paths.
2. Clears target extractors (no observed signal is needed — only sequence inputs are used).
3. Slides a window across all allowed chromosomes, grouping contiguous windows into islands.
4. Reconstructs linear signal per window (softmax × counts for BPNet, exp for log-rates) then spatially merges overlapping predictions using a streaming accumulator.
5. Automatically reads `count_pseudocount` from the model config and subtracts it when inverting `log_counts` (MSE-trained models).

The exported track contains the reconstructed linear signal (counts per bp). BigWig is single-track, so multi-channel models must be exported one channel at a time via `--channel-index` (defaults to channel 0; out-of-range and negative values are rejected).

#### Optional arguments

| Argument | Description |
|---|---|
| `--output` | Output BigWig path (default: `predictions.bw`). |
| `--stride` | Sliding window stride in bp. Defaults to `output_len // 2` (50% overlap). |
| `--use-folds` | Folds to use, e.g. `test`, `test+val`, `all`. Defaults to `test+val`. |
| `--batch-size` | Batch size for inference (default: 64). |
| `--device` | Override device selection (`cuda`, `mps`, `cpu`). |
| `--channel-index` | Output channel index to export (default: `0`). Run once per channel for multi-channel models. |

### Export Predictions (`tools/export_predictions.py`)
Exports predicted vs observed log-counts for a set of peaks to a TSV file. This is useful for evaluating model performance on peak sets.

```bash
python tools/export_predictions.py \
    path/to/model_dir \
    path/to/peaks.bed \
    path/to/observed.bigwig \
    --output predictions.tsv.gz \
    --batch-size 128 \
    --device cuda
```

This tool:
1. Loads the model and automatically resolves dataset paths.
2. Overrides the target BigWig with the provided one (useful for cross-sample prediction).
3. Computes total log-counts for each peak.
4. Saves a compressed TSV with columns: `chrom`, `start`, `end`, `strand`, `pred_interval`, `predicted_log_count`, `observed_log_count`.
5. Saves a companion `predictions.metrics.json` with aggregated metrics and loss.

#### Log-space semantics

The `predicted_log_count` and `observed_log_count` columns are placed in the same log-space as the training objective, which depends on the loss:

| Loss family | Count head trains against | Column space |
|---|---|---|
| `MSEMultinomialLoss`, `CoupledMSEMultinomialLoss` | `log(total_counts + count_pseudocount)` | `log(x + p)` (defaults to `log1p` when `count_pseudocount=1.0`) |
| `PoissonMultinomialLoss`, `NegativeBinomialMultinomialLoss`, and their `Coupled` variants | `log(total_counts)` (via `PoissonNLLLoss(log_input=True)`) | `log` |

`get_log_count_params` reads `uses_count_pseudocount` from the loss class.
For Dalmatian it checks the selected base loss, so switching from
`mse_multinomial` to `poisson_multinomial` also changes the exported count scale.
The pseudocount added to both sides for [log-count metrics](configuration.md#override-the-objective-or-metrics)
with Poisson or negative binomial objectives does not change these TSV columns.

The observed total is computed from raw BigWig signal (bypassing transforms) and then multiplied by `data_config.target_scale` before the log transform, matching what the loss was trained against.

#### Multi-channel models (`count_per_channel=True`)

When the model has multiple output channels and was trained with `count_per_channel=True` under an MSE loss, each channel's `log_counts` is in `log(count + count_pseudocount)` space. The tool correctly aggregates these to a single global log-count via:

```
log((exp(lc_ch0) - p) + (exp(lc_ch1) - p) + ... + p)
```

where `p = count_pseudocount`, rather than the naive `logsumexp`, which would give `log(n_channels * p + total_counts)`.

#### Optional arguments

| Argument | Description |
|---|---|
| `--eval-split` | Which chromosome split to evaluate on: `test` (default, held-out test chromosomes), `val`, `train`, or `all`. Use `all` only for exploratory analysis — it includes training chromosomes and inflates metrics. |
| `--include-background` | Include complexity-matched background (non-peak) intervals alongside peaks, replicating the training evaluation setup. Requires the model to have been trained with a `peak` sampler. Adds an `interval_source` column to the output (sampler class name). |
| `--background-ratio` | Ratio of background intervals to peaks (default: taken from model's sampler config). Only used with `--include-background`. |
| `--seed` | Random seed for background interval generation (default: 1234). Only used with `--include-background`. |
| `--use-folds` | Folds to use, e.g. `test`, `test+val`, `all`. Defaults to `test+val` for multi-fold ensembles, `all` for single-fold. |
| `--max-batches` | Limit the number of batches processed (useful for quick checks). |
| `--device` | Override device selection (`cuda`, `mps`, `cpu`). |

### Choose regions independently of the score

Both held-out exporters accept `--regions BED`. Choose the report and the
candidate regions separately.

| Report | Command | Contents |
|---|---|---|
| Standard | `export_metrics.py --output standard.json` | Configured loss, loss terms and metrics |
| Contrasts | `export_contrast_metrics.py --output contrasts.json` | Log-count correlations on each basis and across tasks |
| Both | `export_contrast_metrics.py --output contrasts.json --metrics-output standard.json` | Both files from one pass per fold |

For normalized targets, both exporters check the saved fit ID, task names,
track paths and any training split restriction before loading the signals.
A new BED can change where a model is scored. It cannot make a replacement
normalization valid for an older model. Preserve the original tracks and
completion record in a separate output directory when fitting new tracks.
Raw targets and sequence-only prediction do not require a fit record.

Without `--regions` the original sampler draws the held-out examples, including
any background. With `--regions` the supplied BED replaces the candidate set.
A model trained on specific peaks can therefore be evaluated on all peaks.
Use the full BED, a specific-peak BED or a custom set such as differential peaks.
The tools do not infer these sets from file names or the training data.

The selected checkpoint still determines the genome, split, exclusions and
window sizes. Plain or gzipped BEDs follow the same
[peak format rules](preprocessing.md#multi-task-bigwigs-and-peak-sets)
as training. A recognized narrowPeak or MACS summit takes precedence over
the midpoint. Out-of-bounds and excluded windows are removed. Fold ownership
uses the centered window, including for BED partitions. Only the requested
test or validation split is scored. There is no added background, no merge
and no deduplication. An empty selected split is an error.

```bash
python tools/export_contrast_metrics.py --run-dir runs/demo --fold 0 --split test \
    --regions inputs/all.narrowPeak.gz --basis absolute one_vs_rest pairwise \
    --output runs/demo/evaluate/all_contrasts.json \
    --metrics-output runs/demo/evaluate/all_metrics.json
```

The same step in a runner configuration uses two distinct destination paths.

```yaml
evaluate:
  scores:
    tool: export_contrast_metrics
    run-dir: ${run.dir}
    regions: inputs/specific_peaks.bed
    split: test
    seed: ${seed}
    basis: [absolute, one_vs_rest, pairwise]
    output: ${run.dir}/evaluate/specific_contrasts.json
    metrics-output: ${run.dir}/evaluate/specific_metrics.json
```

Joint evaluation loads each model once. Lightning computes its usual test
loss and metrics. The contrast calculation collects task counts from the
same batches, retaining no full profiles between batches. `--branch` and
`--pseudocount` apply only to contrasts. On ChromBPNet, `--branch accessibility`
reads the accessibility output already used to make the combined prediction.
Standard scores always use the configured full model. Separate invocations
run independently. Use distinct paths for each region set you want to keep.

### Held-out Metrics (`tools/export_metrics.py`)
Scores a trained run on a held-out fold with the loss and the metric collection of its own
configuration, and writes one JSON file. It works for any model that trains from
configuration, single-task or multi-task.

```bash
python tools/export_metrics.py runs/pomeranian_kl10 \
    --seed 42 --output runs/pomeranian_kl10/evaluate/test_metrics.json
```

As a step of the `evaluate` stage ([architecture plan](experiment_components.md)):

```yaml
evaluate:
  metrics:
    tool: export_metrics
    args: ["${run.dir}"]
    seed: ${seed}
    output: ${run.dir}/evaluate/test_metrics.json
```

- **What is computed.** `CerberusModule.test_step`: the loss, its terms and the metric
  collection, as in validation. `train_single(run_test=True)` (`run.train.run_test: true`)
  runs the same step at the end of training on the selected checkpoint and logs the values as
  `test_*` in `metrics.csv`; this tool runs it on a finished run. A run trained on several
  devices runs that test pass on every rank, where Lightning may repeat regions to fill the
  last batch; this tool scores each region once, on one device.
- **Which model.** `fold_k/model.pt` of each trained fold, the weights every later stage
  reads. `--fold K` scores one fold.
- **Which regions.** `--split test` is the default. Use `--split val` to
  repeat validation. `--regions` selects a BED as described above. Without
  it, `--seed` controls the original sampler's background draws.
- **Region identity.** Both held-out exporters record `n_regions` and
  `region_fingerprint` for each fold. They use the sampler's actual draws,
  including backgrounds, after centering to the input and target widths.
  The fingerprint is the first 32 hex digits of SHA-256 over sorted,
  tab-separated chromosome, start, end and strand rows with a newline after
  each row. Order and source file names have no effect. Drawing a window
  twice gives it twice the weight, so repeats stay in the fingerprint.
  Both exporters also record the genome partition and the resolved path,
  size and modification time of each target in task order. Target revisions
  are file metadata, not a content digest. A copied or touched BigWig may
  therefore require re-exporting both reports against the same inputs.
- **Output.** `{"run_dir", "split", "seed", "folds": {"<k>": {"test_fold", "val_fold",
  "weights", "regions", "n_regions", "region_fingerprint", "tasks", "target_scale",
  "target_revisions", "partition_fingerprint", "pseudocount", "log_transform",
  "output_bin_size", "loss_config", "metrics_config", "metric_names", "metrics": {...}}}}`. The default path is
  `<run>/<split>_metrics.json`.
- **Limit.** The loss is built as configured. A loss with trainable weights
  (`UncertaintyWeightedLoss`) is not restored from the run, so its terms are those of its
  initial weights; the metric collection does not depend on them.

### Held-out Contrast Metrics (`tools/export_contrast_metrics.py`)
Scores how well a multi-task run predicts the differences between its tasks. On a held-out
fold, predicted and observed log counts are read on contrast bases
([`ContrastBasis`](experiment_components.md)), and every row of every basis is scored in one
run.

```bash
python tools/export_contrast_metrics.py --run-dir runs/pomeranian_kl10 \
    --seed 42 --basis absolute one_vs_rest pairwise
```

As a step of the `evaluate` stage:

```yaml
evaluate:
  contrasts:
    tool: export_contrast_metrics
    run-dir: ${run.dir}
    seed: ${seed}
    basis: [absolute, one_vs_rest, pairwise]
    output: ${run.dir}/evaluate/test_contrast_metrics.json
```

- **What is computed.** For each row of a basis, the Pearson and the Spearman correlation
  across regions between the predicted and the observed value of that row: a task
  (`absolute`), a task against the mean of the others (`one_vs_rest`), the log fold change
  between two tasks (`pairwise`, one row per pair), or the rows of a lineage, PCA or custom
  basis saved with `ContrastBasis.save` and named by its file. And `across_tasks`: per
  region, the correlation of predicted and observed log counts across the tasks, as the mean
  and the median over the regions where both vary (three tasks or more).
- **Log counts.** Both sides are `log(count + pseudocount)`, the log-count contract of
  `cerberus.quantity` that the contrast loss terms and the training metrics use
  (`log_count_contrasts`). The pseudocount is `model_config.count_pseudocount` of the run.
  A run whose loss uses none (Poisson, negative binomial) needs `--pseudocount`.
- **Which model and regions.** Use the same `--fold`, `--split`, `--regions`
  and `--seed` options as for standard scores. `--metrics-output` adds a
  separate standard report to the same pass.
- **Branch.** `--branch total` (default) is the model's output. `--branch accessibility`
  reads the accessibility branch of a bias-factorized model alone, as it is, against the
  same observed log counts.
- **Output.** `{"run_dir", "split", "seed", "folds": {"<k>": {"test_fold", "val_fold",
  "weights", "regions", "tasks", "target_scale", "target_revisions", "partition_fingerprint",
  "n_regions", "region_fingerprint", "quantity", "pseudocount", "bases": {"<basis>": {"kind", "rows": {"<row>":
  {"pearson", "spearman"}}, "mean": {...}}}, "across_tasks": {"pearson": {"mean", "median",
  "n_regions"}, "spearman": {...}}}}}`. A row that is constant on either side has no
  correlation and is written as `null` and left out of the mean. When all tasks
  share a value at a locus, the one-vs-rest contrasts there are exactly zero.
  A predictor that assigns a shared level to every task at every locus has
  undefined one-vs-rest correlations, even if it predicts absolute levels well.
  The default path is `<run>/<split>_contrast_metrics.json`.
- **Limit.** Log counts only. Counts in a window of the profile are not scored: the
  log-count contract does not define their pseudocount yet.

### Condition-specific ablation

Does adding a differential loss help predict which cell type is more accessible
at the same locus? Start with the [ablation route](workflow_map.html#ablation/contrasts).
Use one named target track per condition, one log count per target, and one
fixed BED of candidate regions for both runs. The holdout here tests new genomic
regions for known conditions. It does not test transfer to unseen conditions.

To change a different setting, open [Config explorer](workflow_map.html?config)
and select **Paired ablations**. Check that the setting is active in both
runs. For example, [differential_weight](workflow_map.html?config=model_config.loss_args.differential_weight)
only reaches the loss with `objective=one_vs_rest`. A change to an inactive
option can still appear in the comparison of the requested configurations.
Background sampling changes the protocol and may affect validation. Use
the same independent evaluation BED throughout.

Set the paths in `examples/configs/inputs/{hg38,atac_multitask}.yaml` and
replace `/data/fixed_peaks.bed` below. Run from the repository root in Bash.
The first run sets the weight of the one-vs-rest term to zero. Replay its
saved configuration with a new directory and change only that weight.
Both runs select the checkpoint with the same validation metric.
Choose one count weight from baseline training data and hold it fixed.
The example uses `alpha=10.0` for illustration. With `adaptive`, a sampler
change can also change this weight. Check the actual `loss_args.alpha` in
each fold's `hparams.yaml` before attributing a difference to sampling.

```bash
cfg=examples/configs
python tools/run_experiment.py "$cfg"/{data,sampler,model,train,run}.yaml \
    "$cfg"/inputs/{hg38,atac_multitask}.yaml "$cfg/evaluate_contrasts.yaml" \
    --set evaluate.scores.regions=/data/fixed_peaks.bed \
    --set model_config.backbone=bpnet --set model_config.objective=one_vs_rest \
    --set model_config.loss_args.alpha=10.0 --set model_config.loss_args.differential_weight=0.0 \
    --set train_config.checkpoint_monitor=val_pearson_log_counts \
    --set train_config.checkpoint_mode=max --set run.dir=runs/ovr_off

python tools/run_experiment.py runs/ovr_off/train.yaml \
    --set model_config.loss_args.differential_weight=1.0 --set run.dir=runs/ovr_on

python tools/compare_runs.py --run-dir runs/ovr_on --against runs/ovr_off \
    --output runs/ovr_on/evaluate/comparison.json
```

Expect `single component: objective`. Check the changed key, the resolved
`hparams.yaml` files and the actual score reports. A label describes recorded
settings. It cannot establish that an option was active or exclude unrecorded
changes. The contrast report in each run is `evaluate/test_contrast_metrics.json`.
Each comparable difference is the reported run minus the baseline.

| Question | What to read in the comparison table |
|---|---|
| Did absolute prediction improve? | `bases.absolute.rows.B_cell.pearson` across regions. Shared signal can dominate this score. |
| Did specificity improve? | `bases.one_vs_rest.rows.B_cell_vs_rest.pearson` uses the B-cell log count minus the mean log count of the other tasks. Check each task as well as `bases.one_vs_rest.mean.pearson`. |
| Did a particular pair improve? | `bases.pairwise.rows.B_cell_minus_T_cell.spearman` tests ranking of the signed log-count difference across regions. With two tasks the one-vs-rest rows repeat the same contrast up to sign. |
| Does each region have the right pattern across tasks? | `across_tasks.pearson.mean` and `across_tasks.pearson.n_regions` for three or more tasks. Constant vectors have no correlation. |

Keep the split, tracks, scale, pseudocount, branch, basis, validation rule and
evaluation windows fixed. Repeat each comparison with the same seed in each
arm, then repeat on other splits. Inspect per-seed and per-fold differences.
A change in the training loss makes its own loss values unsuitable for ranking
models. A null difference means the comparison was withheld.

**Change the training regions.** Use different training BEDs with identical
validation and test entries. Change `sampler_config.sampler_args.intervals_path`
while keeping `evaluate.scores.regions` fixed. Check the saved intervals and
hold adaptive loss weights fixed if the question concerns only sampling.
The label will flag a protocol difference. Checkpoint selection can also change
when a training sampler changes the validation background.

**Change the targets.** Changing the counting convention, normalization or
grouping can also change the observed answers. A common BED fixes locations
only. These exporters read the run's own targets. A comparison across different
targets needs a common reference and compatible prediction units first.

**Interpret the contrast.** Read the saved fold independently with
`export_tfmodisco_inputs`. For this example use `--quantity log_counts --branch total
--basis one_vs_rest --basis-row B_cell_vs_rest`. Pass the same BED with
`--intervals-path` and `--intervals-as-simple-sampler`, then check `intervals.tsv`
and `attribution_meta.json`. A subset of attributed loci need not cover every
scored window. With an external bias model, attribution defaults to the
accessibility branch while contrast scoring defaults to total.

### Edit Panel (`tools/score_edit_panel.py`)
Asks whether a task-specific prediction rests on sequence that an attribution finds. On
held-out loci that are specific to one task each, 20-bp windows are shuffled and single
bases are substituted, and each fold's model is scored on the edits
(`cerberus.interpret.interpret_locus`).

```bash
python tools/score_edit_panel.py --run-dir runs/pomeranian_kl10 --seed 42 --n-loci 100
```

As a step of the `evaluate` stage:

```yaml
evaluate:
  panel:
    tool: score_edit_panel
    run-dir: ${run.dir}
    seed: ${seed}
    n-loci: 100
    basis: [absolute, one_vs_rest]
    output: ${run.dir}/evaluate/edit_panel.json
```

- **What is computed.** Per locus and readout, one row per method: `occlusion` (the window
  chosen by shuffling, no gradient), `input_gradient`, `expected_ig`, `path_gradient`, and
  `random` (a window drawn from the same seed, the floor). A row carries the log drop of the
  target task and of the rest (`target_log_drop`, `mean_rest_log_drop`, `mean_ovr_drop`,
  `worst_rest_margin`, `preferential_drop_10pct`), the drop over the random floor
  (`random_adjusted_drop`), where the window ranks among the other windows of the locus
  (`heldout_window_percentile`), and on the input-gradient row the SNV-fidelity metrics
  (`snv_taylor_*`, `window_taylor_*`, `top5_taylor_fraction`). `gradient_over_expected_ig`
  is the retrieval ratio: how much of what path integration finds the local gradient finds.
- **Which loci.** For each task, the `--n-loci` held-out peaks most specific to it by the
  *observed* one-vs-rest log-count contrast. The choice uses no model, so two runs trained on
  the same data are scored on the same loci and can be compared locus by locus
  (`cerberus.interpret.paired_difference`). The contrast is taken in the log-count space of
  the run's own pseudocount, so two runs whose `count_pseudocount` differs do not choose
  exactly the same loci; the comparison then pairs the loci they share. `--loci` reads a
  table (`chrom`, `start`, `end`, `task`) instead; its loci outside the held-out fold are
  left out, and a region may not be listed twice.
- **Which readout.** `--quantity` and `--branch` as elsewhere; `--basis absolute` reads the
  task of the locus as it is, `--basis one_vs_rest` against the mean of the other tasks
  (the readout modes of `cerberus.interpret`). Both by default.
- **Seeds.** `--seed` plus the index of a locus seeds its edits, its references and its
  control window, so the panel does not depend on the model.
- **Output.** `{"run_dir", "split", "seed", "modes", "edits", "expected_ig", "versions",
  "folds": {"<k>": {"quantity", "n_loci", "loci_per_task", "summary", "rows",
  "gradient_over_expected_ig"}}}`. `summary` is the mean of every metric per readout and
  method with a 95% interval from resampling the 1-Mb genomic blocks of the loci. The
  default path is `<run>/edit_panel.json`.
- **Cost.** Expected IG takes `2 * n-references * (ig-steps + 1)` gradient evaluations per
  locus; `--no-expected-ig` keeps the occlusion, gradient and random rows. A model whose
  input is shorter than 1,000 bp needs a smaller `--edit-region`.

### Compare Runs (`tools/compare_runs.py`)
Puts a run next to one or more baselines: which component differs, and what the difference
is worth.

```bash
python tools/compare_runs.py --run-dir runs/pomeranian_kl10 \
    --against runs/pomeranian_nokl --output comparison.json
```

As a step of the `evaluate` stage, after the steps whose results it reads:

```yaml
evaluate:
  comparison:
    tool: compare_runs
    run-dir: ${run.dir}
    against: [runs/pomeranian_nokl]
    output: ${run.dir}/evaluate/comparison.json
```

- **The component.** `cerberus.components.diff` and `label` over the configurations of the
  two runs: `single component: objective`, `confounded: architecture + recipe`, or
  `protocol also differs`. The selected fold is the requested fold or the
  first common one. The comparison uses `train.yaml` when it describes
  that fold or a multi-fold run. If another single-fold invocation replaced
  it, or if it is absent, the comparison reads the selected fold's published
  `hparams.yaml`. `cerberus.fold_log_dir` reads
  the version named by `model.json`. Legacy comparisons without that record
  use the highest numeric Lightning version with a configuration. Two
  runs recorded the same way are compared on every key, so a value one of them wrote and the
  other left to its default is reported; two recorded different ways are compared on the
  keys both files have, and the table says so.
- **The numbers.** Every result a step of either run wrote — a JSON file under the run
  directory whose top level has `run_dir` and `folds` — paired by its path relative to the
  run directory. A cell that holds an estimate with its interval is read as the estimate, so
  `summary.absolute.occlusion.readout_drop` is one row of the table.
- **Comparable scores.** The file and fold settings must agree, including the
  split, task order, readout branch, pseudocount and contrast weights. When
  they differ, the table keeps both scores and leaves the difference blank.
  JSON records `measured_differently` in that fold, with a `null` difference
  and no paired interval. Older contrast reports without a basis definition
  need to be scored again to compare their weights.
- **Standard scores.** `cerberus.configured_objective` supplies the effective
  metric arguments, including injected pseudocounts. The report separates
  `loss_config` from `metrics_config` and records the actual `metric_names`.
  Changing only the loss weight `classification_weight` from 10 to 0 leaves
  an unchanged Pearson metric comparable. The loss and its terms retain
  both values with null differences. A change to the metric collection alone
  leaves the same loss comparable. JSON lists affected keys in `withheld`
  for partial comparisons. Changes to shared settings such as target revisions,
  partition, scale, transform, bin size or pseudocount affect the entire fold.
  Older reports cannot separate the two families reliably. Re-export them
  for this check.
- **Held-out regions.** For metrics and contrasts the fold's `n_regions`
  and `region_fingerprint` must both match. Once these agree, a different
  sampler seed alone does not block the scores. Randomized analyses such as
  attribution still check the seed. All test peaks and a selected
  subset can have the same split and seed but measure different regions.
  Even equal counts cannot establish a match. A missing fingerprint in
  either report also withholds the difference. Re-export the affected
  scores with the original inputs to compare them. Other folds and files
  remain eligible.
- **Undefined correlations.** A basis mean needs the same set of defined
  rows for that metric in both runs. For `across_tasks`, the exporter records an
  `excluded_region_fingerprint` per metric when it drops constant windows.
  The mean and median need the same included windows. For older reports
  with partial coverage, repeat scoring to identify the exclusions.
  Affected aggregates appear in `withheld` with a null difference.
  Comparable individual rows remain available.
- **The paired difference.** Where both runs wrote per-locus rows (the edit panel, the
  attribution checks), the difference is taken on the loci both scored and averaged with a
  95% interval from resampling 1-Mb genomic blocks. A locus whose value a tool could not
  compute (`null` in the file) is left out of that metric. This is the number to read: a difference
  of two means over different loci is not comparable, and the interval says whether the
  per-locus difference is larger than the sample of loci. It covers the sample of loci only,
  not the training seed.
- **Output.** A markdown table on standard output, and with `--output` the whole comparison
  as JSON: `{"run_dir", "comparisons": [{"against", "configurations", "components", "folds",
  "results", "results_only_in_run", "results_only_in_against"}]}`.

### Score Variants (`tools/score_variants.py`)
Scores the predicted effect of genomic variants (from VCF or TSV) by comparing model predictions on reference vs alternative sequences. See [Variant Effect Prediction](variants.md) for full documentation.

```bash
python tools/score_variants.py path/to/model_dir \
    --vcf variants.vcf.gz \
    --output effects.tsv \
    --batch-size 64 \
    --device cuda
```

| Argument | Description |
|---|---|
| `--vcf` / `--variants` | Variant source (mutually exclusive, required). |
| `--output` | Output TSV path (default: `variant_effects.tsv`). Supports `.gz`. |
| `--fasta` | Override FASTA path (default: from model config). |
| `--region` | Restrict to variants in a region (e.g. `chr1:1000000-2000000`). |
| `--batch-size` | Variants per inference batch (default: 64). |
| `--use-folds` | Folds for ensemble prediction (e.g. `test`, `test+val`, `all`). |
| `--device` | Device override (`cuda`, `mps`, `cpu`). |

## Model Outputs

Predictions return `ModelOutput` objects (defined in `cerberus.output`), which contain the raw tensors.

*   **ProfileLogits**: Unnormalized log-probabilities (shape `Batch, Channels, Length`).
*   **ProfileLogRates**: Log-scale counts/rates (shape `Batch, Channels, Length`). `exp(log_rates)` gives predicted counts per bin per channel.
*   **ProfileCountOutput**: Profile logits plus a total log-count head (BPNet style). `log_counts` has shape `Batch, Channels` when `count_per_channel=True`, otherwise `Batch, 1`.

You typically need to detach and post-process these (e.g., applying Softmax or Exponentials) for analysis.

### Extracting total log-counts

`cerberus.output.compute_total_log_counts` aggregates a `ModelOutput` into a scalar log-count per interval in the batch:

```python
from cerberus.output import compute_total_log_counts

# log_counts_include_pseudocount=True for MSEMultinomialLoss / CoupledMSEMultinomialLoss
# log_counts_include_pseudocount=False (default) for Poisson / NB losses
log_counts = compute_total_log_counts(batch_output, log_counts_include_pseudocount=True)
# → tensor of shape (batch_size,)
```

The `log_counts_include_pseudocount` parameter matters only for multi-channel `ProfileCountOutput` (i.e. `count_per_channel=True`):

- **`log_counts_include_pseudocount=False`** (default): assumes `log_counts` per channel is in natural-log space (Poisson/NB losses). Uses `logsumexp` to sum across channels: `log(Σ exp(log_counts_c))`.
- **`log_counts_include_pseudocount=True`**: assumes `log_counts` per channel is in `log(count + count_pseudocount)` space (MSE loss). Inverts per channel, sums, then reapplies: `log(Σ(exp(lc) - p) + p)`.

Using the wrong value with a multi-channel MSE model would give `log(n_channels * count_pseudocount + total_counts)` instead of `log(count_pseudocount + total_counts)`.

### Predicted vs observed log-counts

For evaluation (e.g. scatter plots of predicted vs ground-truth log-counts on a held-out fold), `cerberus.predict_misc` exposes mirrored helpers:

```python
from cerberus.predict_misc import (
    create_eval_dataset,
    observed_log_counts,
    predict_log_counts,
)

dataset = create_eval_dataset(ensemble.cerberus_config)

# Predicted total log-counts (one float per interval)
pred = predict_log_counts(ensemble, dataset, intervals)

# Observed total log-counts on the same intervals — extracted from the
# dataset's target signal over the model's output window.  Pseudocount and
# scaling are auto-detected from config.model_config_.loss_cls so the two
# arrays are guaranteed to be in the same log-space.
obs = observed_log_counts(dataset, intervals, ensemble.cerberus_config)
```

Both functions take the same input-length intervals; `observed_log_counts` internally crops to `output_len` before signal extraction, and `predict_log_counts` runs the ensemble's batched fold-routing inference.

## TF-MoDISco Interpretation Workflow

The two-step interpretation pipeline lives in `tools/export_tfmodisco_inputs.py` (export) and `tools/run_tfmodisco.py` (run + report). Both work against a `ModelEnsemble` checkpoint directory.

To report on an existing HDF5 file, set `modisco-output` to that file and
use `no-run-motifs: true` with `run-report: true` or
`run-descriptive-report: true`. The experiment preview requires both
`ohe-path` and `attr-path` for motif calling and at least one report when
motif calling is disabled.

### Export attribution arrays

```bash
python tools/export_tfmodisco_inputs.py \
    --run-dir models/foxa1/single-fold \
    --output-dir attributions/foxa1 \
    --target-mode log_counts --target-channel 0
```

The readout can also be named by its two parts, as the library defines them: `--quantity` is
the value read per task ([`Quantity`](interpret.md#quantities)) and `--basis` with
`--basis-row` is how the tasks are combined ([`ContrastBasis`](interpret.md#contrast-bases)).
Tasks are named, not counted:

```bash
python tools/export_tfmodisco_inputs.py \
    --run-dir runs/pomeranian_kl10 --output-dir attributions/B_cell \
    --quantity log_counts --basis one_vs_rest --basis-row B_cell_vs_rest
```

| Flag | Values |
|---|---|
| `--quantity` | `log_counts`, `profile_window_sum`, `pred_count_window_sum`, `profile_shape`. A window of output bins is `--window-start` / `--window-end` |
| `--branch` | `total` or `accessibility`. Default: `accessibility` when the model has a Tn5 bias branch, so the same step is valid with and without one |
| `--basis` | `absolute` (default), `one_vs_rest`, `pairwise`, or the path of a basis saved with `ContrastBasis.save` (a lineage, PCA or custom basis, over the same tasks in the same order) |
| `--basis-row` | a row of the basis by name: `B_cell`, `B_cell_vs_rest`, `B_cell_minus_T_cell`, or a row name of the saved basis. Tasks are the names of `data_config.targets`. Not needed when the basis has one row |

The metadata JSON then holds the readout as `{"quantity": {...}, "basis": {"kind", "row"}}`,
the `score_config.readout` record of `cerberus.components`. A command names its readout one
way: `--quantity` together with a `--target-*` flag, `--bin-index` or
`--chrombpnet-accessibility-only` is refused. For every `--target-mode` there is a named
readout that gives the same scores (a single bin is a window of one bin).

Flags for multi-condition / ChromBPNet workflows by target mode:

- `--target-mode one_vs_rest_log_counts` with `--target-channel` attributes
  that cell type's predicted log count minus the mean predicted log count of
  every other task. This is computed from ordinary count outputs and can
  interpret any compatible multitask model, regardless of its training loss.
- `--target-mode delta_log_counts` or `--target-mode delta_profile_window_sum` with `--target-cond-a` / `--target-cond-b` compute the per-region differential target (condition B minus condition A) for multi-task models trained with `DifferentialCountLoss`.
- `--chrombpnet-accessibility-only` (default: auto-detect) routes attribution through the `chrombpnet_wo_bias` branch on ChromBPNet / MultitaskChromBPNet checkpoints so motif discovery excludes the frozen Tn5-bias contribution.
- `--intervals-as-simple-sampler` (with `--intervals-path`) swaps the training sampler for a plain IntervalSampler over the supplied BED — useful for interpretation on a pre-materialised positive-split BED without reconstructing peak/background samplers.

#### Estimators

`--attribution-method` chooses the estimator. Three of them are the estimators of
`cerberus.interpret`, so a step writes the maps the library reads:

| Method | What it computes | Settings |
|---|---|---|
| `integrated_gradients` | Captum IG from a zero baseline | `--ig-steps`, `--ig-internal-batch-size` |
| `expected_ig` | `expected_integrated_gradients`: IG from `--n-references` mononucleotide-shuffled references, averaged. The step writes the complete allocation, which sums to the readout at the sequence minus its mean over the references, and records the completeness of every map in `attribution_meta.json` (`expected_ig_scaled_residual`) | `--n-references`, `--ig-steps`, `--ig-engine` |
| `saliency` | the raw input gradient, at all four bases | |
| `input_x_gradient` | that gradient times the sequence | |
| `deep_lift_shap` | Captum DeepLIFT-SHAP (BPNet with ReLU only) | `--dls-n-baselines`, `--dls-baseline-strategy` |
| `ism`, `taylor_ism` | mutation deltas, exact or first-order | `--ism-start`, `--ism-end` |

`expected_ig`, `saliency` and `input_x_gradient` need the readout named by its parts
(`--quantity` with `--branch`, `--basis`, `--basis-row`): they take the readout and its
weights apart, which `--target-mode` does not give. The references of a sequence are seeded
by `--seed` plus its index, so a rerun on the same split and seed draws the same ones.

### Check the attribution (`tools/check_attributions.py`)

An estimator's settings are not right for a model until they are checked. This tool
computes expected integrated gradients of one readout on the first `--n-loci` held-out peaks
and reports whether the map can be read (`cerberus.interpret.check_locus`).

```bash
python tools/check_attributions.py --run-dir runs/pomeranian_kl10 --seed 42 \
    --basis one_vs_rest --basis-row B_cell_vs_rest
```

As a step of the `interpret` stage, before the attribution it checks:

```yaml
interpret:
  checks:
    tool: check_attributions
    run-dir: ${run.dir}
    seed: ${seed}
    quantity: ${interpret.attributions.quantity}
    basis: ${interpret.attributions.basis}
    basis-row: ${interpret.attributions.basis-row}
    output: ${run.dir}/interpret/attribution_checks.json
```

- **What is checked.** `scaled_residual` and `relative_residual`: completeness, the map's sum
  against the readout at the sequence minus its mean over the references. `step_map_r`: the
  map against the map of the same references at `--ig-steps-fine` steps. `reference_map_r`:
  against the map of an independent reference set. `contribution_offset`, pooled over the
  loci: a map-wide sign offset would make TF-MoDISco call mostly one sign. The tool reports;
  it applies no threshold.
- **Which readout and loci.** The readout is named as in the attribution step (`--quantity`,
  `--branch`, `--basis`, `--basis-row`). With the same `--seed` and `--split` the loci are
  the regions that step attributes, in its order.
- **Output.** `{"run_dir", "split", "seed", "expected_ig", "versions", "folds": {"<k>":
  {"readout", "engine", "n_loci", "summary", "contribution_offset", "rows"}}}`, where
  `summary` is the mean, median and range of each check over the loci. The default path is
  `<run>/attribution_checks.json`.
- **Cost.** `n-references * (2 * ig-steps + ig-steps-fine + 3)` gradient evaluations per
  locus: three integrations.

### Run TF-MoDISco motifs and report

```bash
python tools/run_tfmodisco.py \
    --ohe-path attributions/foxa1/ohe.npz \
    --attr-path attributions/foxa1/shap.npz \
    --modisco-output attributions/foxa1/modisco.h5 \
    --run-descriptive-report \
    --meme-db path/to/HOCOMOCO.meme
```

`--run-descriptive-report` invokes `modiscolite.descriptive_report.generate_descriptive_report` to produce an HTML report with per-pattern logos, seqlet examples, and (when `--meme-db` is provided) tomtom-lite motif matches.

#### Dependency note: `modisco` vs `modisco-lite` on PyPI

The descriptive-report path requires the `modisco` PyPI package at version **≥ 2.5.2**. This is a frequent confusion point — two distinct packages install to the same `modiscolite` Python import name:

- **`modisco`** (kundajelab/tfmodisco, the current upstream after the lite-codebase migration): current latest 2.5.2 on PyPI. Ships `modiscolite.descriptive_report`. **This is what cerberus depends on.**
- **`modisco-lite`** (jmschrei/tfmodisco-lite, the historical fork): max 2.4.0 on PyPI, no `descriptive_report`. Do **not** install — both packages provide the same `modiscolite` Python module and conflict.

`cerberus[extras]` lists `modisco`, not `modisco-lite`. If you installed `modisco-lite` previously, run `pip uninstall modisco-lite && pip install modisco`. The runtime error from `_run_descriptive_report` includes the same diagnosis.

## Motif Marginalization (`tools/score_motif_insertions.py`)

bpAI-TAC-style motif marginalisation scorer: substitutes deterministic motif sequences at the centre of training intervals against a dinucleotide-shuffled background, then measures per-head log-count / count deltas. Useful for asking "does TF X's binding site drive my model's count predictions?" without running full attribution.

```bash
python tools/score_motif_insertions.py \
    --run-dir models/foxa1/single-fold \
    --intervals-path data/positive_split.bed \
    --motif FOXA1=AAACAA --motif GATA=GATAA \
    --background-mode dinuc-shuffle \
    --output reports/foxa1_motif_scores.tsv
```

- `--motif name=ACGT` can be repeated for multiple motifs (deterministic substitution).
- `--meme-path file.meme` with optional `--motif-name-regex` loads consensus sequences (argmax per position) from a MEME database.
- `--offset` shifts the motif window relative to the input centre; pass multiple `--offset` values to map the dose-response across positions.
- `--chrombpnet-accessibility-only` routes through the accessibility branch on ChromBPNet checkpoints.

Outputs a detail TSV (one row per `interval × motif × head`) plus a summary TSV with per-motif/head mean, median, IQR, fraction-above-zero, and Wilcoxon signed-rank p-value.
