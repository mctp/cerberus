# Core Components

Use the [workflow map](workflow_map.html) to find implementations and the
[architecture plan](experiment_components.md) to check which parts fit together.
This page follows one example from a genomic interval to a model prediction.

## Data flow

A sampler chooses **where** to look. Extractors decide **what** to read there.
For example, switching from peaks to sliding windows changes the intervals while
keeping the same FASTA and signal readers.

```mermaid
flowchart TD
    Config[Configuration] --> DM[CerberusDataModule]
    DM -->|sets up each split| DS[CerberusDataset]
    DS -->|index| S[Sampler]
    S -->|Interval| E[Sequence and track extractors]
    E -->|Inputs and targets| T[Transforms]
    T -->|Example with coordinates| L[DataLoader]
    L -->|Batch| M[CerberusModule]
    M -->|Model output and targets| C[Loss and metrics]
```

### CerberusDataModule

`cerberus.datamodule.CerberusDataModule.setup()` builds the dataset and splits
it into training, validation and test sets that share extractors. The module
creates loaders and seeds their workers. Rebuilding the training loader each
epoch calls `resample()` on the training dataset. See
[reproducibility and seeding](usage.md#reproducibility-and-seeding).

### CerberusDataset

Each `dataset[i]` from `cerberus.dataset.CerberusDataset` returns four fields.

| Field | Contents before batching |
|---|---|
| `inputs` | Channel-first tensor. DNA channels, when enabled, precede input tracks. |
| `targets` | Target tracks in sorted channel-name order, cropped and binned as configured, or an empty tensor when absent. |
| `intervals` | String describing the input interval after transforms, including any shift or strand change. |
| `interval_source` | Name of the sampler that supplied the interval, used to distinguish peaks from background. |

For a specific region, `dataset.get_interval(query)` bypasses the sampler and
omits `interval_source`. Supply a window wide enough for the configured crop.
See [manual dataset usage](usage.md#manual-usage-pytorch-dataset).

### Cross-validation (folds)

`GenomeConfig.fold_type` selects whole chromosomes (`chrom_partition`) or
BED regions (`bed_partition`). `split_folds()` assigns an interval by its
centre and drops intervals whose centres lie in a gap. Leave a buffer at least
as wide as the input window between regions in different folds to prevent
overlap. See [fold strategies](configuration.md#fold-strategies).

## Samplers

Use `IntervalSampler` for a list of regions, `SlidingWindowSampler` for a regular
scan and `RandomSampler` for random windows. `MultiSampler` combines sources.
`PeakSampler` mixes peaks with background and `ComplexityMatchedSampler` matches
background to a reference distribution. See [Samplers](samplers.md) for
configuration, fixed backgrounds and resampling, and [Sequence Complexity](complexity.md)
for the GC, DUST and CpG scores.

## Extractors

`Interval` uses zero-based, half-open coordinates. With a reference FASTA and
a BigWig covering `chr1`, the following calls read the same 100 bases.

```python
from pathlib import Path

from cerberus.interval import Interval
from cerberus.sequence import SequenceExtractor
from cerberus.signal import UniversalExtractor

region = Interval("chr1", 0, 100)
dna = SequenceExtractor(Path("genome.fa")).extract(region)  # (4, 100)
tracks = UniversalExtractor({"signal": Path("signal.bw")})
signal = tracks.extract(region)  # (1, 100)
```

`SequenceExtractor` returns one-hot DNA. `UniversalExtractor` groups tracks by
reader and returns channels in sorted name order. BigWig uses `SignalExtractor`,
BigBed uses `BigBedMaskExtractor` and BED or gzipped BED uses `BedMaskExtractor`.
Use `in_memory=True` to preload supported tracks. Register a new format with
`cerberus.register_extractor(extension, extractor_cls, in_memory_cls=None)`.

## Transforms

`cerberus.transform.Compose` passes `(inputs, targets, interval)` from one
transform to the next. `create_default_transforms` applies the enabled steps
in this order.

1. `Jitter` crops to `input_len`. Allow `input_len + 2 * max_jitter` bases for the full range of shifts.
2. Random `ReverseComplement` reverses positions, complements DNA and swaps configured strand pairs.
3. `TargetCrop` centres the targets on the shorter `output_len` window.
4. `Scale` multiplies the targets by `target_scale`.
5. `Bin` sums adjacent groups of `output_bin_size` positions.
6. `Log1p` applies `log(1 + x)` to the targets.

With `is_train=False` the default pipeline uses a centre crop and skips random
reverse complementation. In `reverse_complement_mode="paired"` the training
dataset exposes adjacent forward and reverse-complement examples, applying
the forced reversal after the other transforms.

## Model outputs

`cerberus.module.CerberusModule` runs the model, computes the loss, logs metrics
and configures optimization. It checks the annotated `forward` return type
against each loss and metric collection's declared `accepts` types. Matching
is exact when both are declared. A consumer of `PeakRegressionOutput` must
explicitly accept `LogCountOutput` to use it. The same rule applies to
`ProfileCountOutput` and `FactorizedProfileCountOutput`.
See [output contracts](experiment_components.md#output-contracts) for compatible
readouts and [the output map](workflow_map.html#all/outputs) for model families.

## Losses

### Choosing a Loss Function

Choose a loss in `cerberus.loss` by the units of the prediction and target.

| Model output | What the loss fits |
|---|---|
| `ProfileCountOutput` | `MSEMultinomialLoss` fits profile shape (`logits`) and `log_counts`. `PoissonMultinomialLoss` and `NegativeBinomialMultinomialLoss` fit the total with a count distribution. The latter requires integer counts and uses `total_count` for dispersion. |
| `ProfileLogRates` | `ProfilePoissonNLLLoss` fits per-bin rates. The `CoupledMSEMultinomialLoss`, `CoupledPoissonMultinomialLoss` and `CoupledNegativeBinomialMultinomialLoss` variants derive log totals from `log_rates` with `logsumexp`. |
| `LogCountOutput` | `LogCountSoftmaxKLLoss` fits per-task log counts (`predictions`) with MSE and a cross-task KL term. Set `classification_weight=0` for MSE alone. |
| `PeakRegressionOutput` | `CosineMSELogLoss` compares linear `predictions` with mean target signal and can include a regularization penalty. |
| `FactorizedProfileCountOutput` | `DalmatianLoss` applies the base loss to the combined prediction on all examples and uses `interval_source` to select background examples for the bias loss. |

For `ProfileCountOutput`, `BPAITACPoissonNLLLoss` fits per-base counts and
requires per-task `log_counts` (`predict_total_count=False` for multitask
ChromBPNet). `ProfileJSDLoss` fits only the profile shape.

Match the loss to the model's shared or per-task count head and to any target
scaling or log transform. `ModelConfig.count_pseudocount` is expressed in
[scaled count units](configuration.md#choosing-count_pseudocount).

### CerberusLoss protocol

A custom loss implements `__call__(outputs, targets, **kwargs)` for a scalar
and `loss_components(outputs, targets, **kwargs)` for named scalar terms.
The training step passes batch metadata to the loss and logs the components.

## Metrics

`cerberus.metrics.DefaultMetricCollection` reports Pearson correlation and MSE
for profile probabilities and log counts. `ProfilePearsonCorrCoef` measures
shape along the sequence. `LogCountsPearsonCorrCoef` compares totals across
examples. For reconstructed counts per bin from `ProfileCountOutput`, use
`CountProfilePearsonCorrCoef` or `CountProfileMeanSquaredError`.

For raw Poisson or negative binomial counts, set
`metrics_args.add_prediction_pseudocount: true` to add the same pseudocount to
predictions and observations before comparing log counts. For stranded BPNet,
set `metrics_args.flatten_channels: true` to normalize both strands together.
For a profile-only objective, set `metrics_args.profile_only: true` to skip the
untrained count head. All three options default to `false`.

For `LogCountOutput`, `LogCountRegressionMetricCollection` pools examples and
tasks. Set `metrics_args={"num_tasks": T}` to also average per-task correlations.
See [multitask correlation scopes](usage.md#multitask-correlation-scopes).

## From training to prediction

Pass the training directory containing `ensemble_metadata.yaml` to `ModelEnsemble`.
It loads the [published weights](usage.md#output-files) from `fold_<i>/model.pt`.
[Resuming training](usage.md#selecting-and-resuming-folds) requires a checkpoint
with training state such as `last.ckpt`. Each fold's `intervals_{train,val,test}.bed`
manifests record sampled windows and their `interval_source` labels.

For independent peaks, `predict_intervals_batched` keeps one result per input
with its default `aggregation="model"`. This example reads the first test batch
for a profile-and-count or log-rate model. Set `run_dir` to the training directory
and `fold` to a published fold with test intervals.

```python
from pathlib import Path

from cerberus.interval import load_intervals_bed
from cerberus.model_ensemble import ModelEnsemble
from cerberus.output import compute_signal, get_log_count_params
from cerberus.predict_misc import create_eval_dataset

run_dir, fold = Path("runs/example"), 0
ensemble = ModelEnsemble(checkpoint_path=run_dir, fold=fold)
config = ensemble.cerberus_config
dataset = create_eval_dataset(config)  # is_train=False
regions, sources = load_intervals_bed(run_dir / f"fold_{fold}" / "intervals_test.bed")
windows = (region.center(config.data_config.input_len) for region in regions)
batches = ensemble.predict_intervals_batched(windows, dataset, use_folds=["test"])
output, input_windows = next(batches)
signal = compute_signal(output, *get_log_count_params(config.model_config_))
```

For each `window` in `input_windows`, the target spans
`window.center(config.data_config.output_len)`. Match channel order, bin size and units when
comparing predictions with observations. See
[predicted vs observed counts](prediction.md#predicted-vs-observed-log-counts)
and `notebooks/chip_ar_mdapca2b_compare_models.py`.

Use `predict_intervals` to merge windows on one chromosome and strand into a
single region. `predict_output_intervals` tiles each requested region. Merging
averages count heads, so reconstruct per-window signal before any spatial merge.
See [prediction methods](prediction.md#prediction-methods),
`notebooks/chip_ar_mdapca2b_predict_bpnet.py` and
[choosing an attribution target](interpret.md#what-is-attributed).
