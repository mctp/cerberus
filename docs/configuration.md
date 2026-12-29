# Configuration

Cerberus relies on five Pydantic V2 `BaseModel` configuration objects that together define the full training pipeline: `GenomeConfig`, `DataConfig`, `SamplerConfig`, `TrainConfig`, and `ModelConfig`. All models are frozen and forbid extra fields. Validation happens automatically at construction time — there are no separate `validate_*` functions.

All config types can be imported directly from `cerberus`:

```python
from cerberus import (
    GenomeConfig, DataConfig, SamplerConfig,
    TrainConfig, ModelConfig, PretrainedConfig, FreezeSpec, CerberusConfig,
)
```

!!! warning "`model_config_` attribute on CerberusConfig"
    Pydantic V2 reserves the name `model_config` for its own internal `ConfigDict`.
    The `ModelConfig` field on `CerberusConfig` is therefore named **`model_config_`**
    (with a trailing underscore) in Python code. In YAML and dict serialization the
    key remains `"model_config"` (no underscore).

    ```python
    # Correct
    mc = cerberus_config.model_config_   # → ModelConfig instance

    # Wrong — silently returns Pydantic's internal ConfigDict, not your ModelConfig!
    mc = cerberus_config.model_config    # → ConfigDict({'frozen': True, ...})
    ```

### Mutating Frozen Configs

All config objects are frozen. To create a modified copy, use `model_copy(update=...)`:

```python
# Derive a config with a different learning rate
new_train = train_config.model_copy(update={"learning_rate": 1e-4})

# Override a nested config in CerberusConfig
new_cerberus = cerberus_config.model_copy(
    update={"data_config": cerberus_config.data_config.model_copy(update={"max_jitter": 0})}
)
```

## Experiment components

`cerberus.components` assigns every configuration key to one of nine experiment components, so two runs
can be compared component by component. The readout is two independent choices and is compared as two
units, `readout.quantity` and `readout.basis`. [Experiment Components](experiment_components.md) is the
architecture plan: it marks which of the options below are implemented, gives the configuration keys that
select each one, and describes `tools/run_experiment.py`, which runs an experiment from one configuration.

| Component | Options |
|---|---|
| `architecture` | CNN, Pomeranian (`norm`: rms or group), Cherimoya; AlphaGenome 1 fine-tuning (`AlphaGenomeFinetune`) |
| `task_structure` | shared trunk with one head per task, FiLM, independent (N single-task models stacked) |
| `tn5_bias` | none, frozen, profile_only |
| `objective` | profile + count, plus any combination of terms (softmax KL, cosine, PCA or lineage weighting) |
| `recipe` | optimizer, schedule, Base/Fine stages, checkpoint selection rule, augmentation |
| `pretraining` | scratch, initialized from a checkpoint |
| `readout.quantity` | which per-task output is read. `output`: log counts, profile window sum, predicted count window sum, profile shape; `branch`: total, or accessibility (Tn5 bias branch left out). Score time |
| `readout.basis` | how the tasks are combined, a [`ContrastBasis`](interpret.md) kind: absolute, one-vs-rest, pairwise, lineage, PCA, custom rows. Score time |
| `attribution` | saliency, Integrated Gradients, Expected IG, ISM, occlusion, DeepLIFT-SHAP (score time) |
| `seed` | random seed |

Keys that are not a component go to `protocol` (data, genome, split: a difference means the runs are not
on the same benchmark) or `record` (names, provenance, logging; ignored when comparing).

```python
from cerberus.components import describe, diff, label, unmapped

assert unmapped(config_a) == []        # every key has a component
describe(config_a)["objective"]        # {'model_config.loss_args.alpha': 14.57, ...}
label(diff(config_a, config_b))        # 'single component: architecture'
                                       # 'confounded: architecture + recipe'
                                       # 'single component: readout.basis'
```

The two score-time components are read from a `score_config` block:

```json
"score_config": {
  "readout": {
    "quantity": {"output": "log_counts", "branch": "accessibility"},
    "basis": {"kind": "one_vs_rest", "row": "B_cell_vs_rest"}
  },
  "attribution": {"method": "expected_ig"}
}
```

The `quantity` block is what `cerberus.Quantity.to_dict()` writes (see
[Quantities](interpret.md#quantities)) and the basis `kind` is a `cerberus.ContrastBasis` kind.
Changing both readout parts is reported as `confounded: readout.quantity + readout.basis`. The quantity
and the Tn5 bias are linked: `branch: accessibility` exists only on a model with a bias branch, and a
model trained without one predicts accessibility as its total. Comparing a bias-factorized model with a
no-bias model on `branch: total` therefore compares two different quantities although the readout keys
are equal. `TARGET_REDUCTION_READOUT` writes each `AttributionTarget` reduction name as a
(quantity output, basis kind) pair, e.g. `delta_profile_window_sum` is `profile_window_sum` on a
`pairwise` basis.

Configurations are plain nested dicts: a saved `*_config.json` / `hparams.yaml`, or a normalized run
configuration (`"schema": "cerberus.run_config/0"`) for runs trained outside `train_single`. A key no rule
covers makes `describe` and `diff` raise, so a new option has to be assigned a component before it can be
compared. A key that fixes several components at once, such as `model_config.model_cls` (trunk, task
structure and bias wrapper), counts as a change to all of them.

## GenomeConfig

Defines the reference genome and cross-validation strategy.

```python
class GenomeConfig(BaseModel):
    # Name of the genome assembly (e.g., "hg38")
    name: str

    # Path to the FASTA file
    fasta_path: Path

    # Dictionary mapping chromosome names to their lengths
    chrom_sizes: dict[str, int]

    # Dictionary mapping names to BED file paths of regions to exclude
    # (e.g., blacklists, gaps). Paths are resolved via parse_hparams_config.
    exclude_intervals: dict[str, Path]

    # Cross-validation strategy: "chrom_partition" or "bed_partition".
    fold_type: str

    # Arguments for the fold strategy (plain dict).
    # For "chrom_partition": {"k": 5, "test_fold": 0, "val_fold": 1}
    # For "bed_partition":    {"k": 8, "path": "folds.bed", "test_fold": 3, "val_fold": 4}
    # test_fold and val_fold can be omitted if passed directly to
    # CerberusDataModule or train_single. Without either, train_single holds out
    # fold 0 for testing and the fold after the test fold for validation
    # (cerberus.resolve_folds).
    fold_args: dict[str, Any]

    # List of chromosome names to include (e.g., ["chr1", ..., "chrX"])
    allowed_chroms: list[str]
```

### Fold strategies

`fold_type` selects how the genome is partitioned into the `k` cross-validation
folds. The fold containing an example's centre owns it. Unassigned centres
are excluded from training. For a single run, `cerberus.resolve_folds`
defaults to test 0 and validation `(test + 1) % k`. You may set another
validation fold. With `k > 1` it must differ from test. Multi-fold runs
rotate all pairs. Prediction reads the split recorded by each model.

- **`"chrom_partition"`** — whole chromosomes are greedily distributed into `k`
  size-balanced folds. Avoids train/test sequence leakage because folds never
  share a chromosome. `fold_args`: `{"k": int, "test_fold": int, "val_fold": int}`.

- **`"bed_partition"`** — folds are defined by a 4-column BED file
  `(chrom, start, end, fold_id)`, where `fold_id` is an integer in `[0, k)` (a
  Borzoi-style `fold<N>` label is also accepted). The file may be gzipped.
  This enables finer, region-level cross-validation that uses more of the
  genome. `fold_args`: `{"k": int, "path": str, "test_fold": int, "val_fold": int}`.

  Rules and guarantees:

  - Regions of **different** folds must be disjoint (validated at load — an
    overlap raises `ValueError`). Regions **within** one fold may overlap
    freely (e.g. dense sliding windows).
  - The genome need not be fully covered. An example whose centre falls in an
    inter-fold gap (a deliberate buffer, or simply uncovered genome) is
    **dropped** from train/val/test rather than leaking into training.
  - To eliminate sequence leakage at fold seams, separate regions of different
    folds by a buffer of at least `input_len + 2 * max_jitter` bp.

  `create_genome_config` builds folds on the species' standard chromosomes
  (autosomes, X and Y; no mitochondrial genome or contigs).
  `cerberus.standard_chrom_sizes(chrom_sizes, species)` returns that same set
  from any chromosome-size mapping, such as a BigWig header, so a preprocessing
  step can rebuild the training folds without the FASTA.

  Cerberus ships the Borzoi human/mouse 8-fold definitions
  (`sequences_{species}.bed.gz`, 196,608 bp windows). Resolve them with
  `cerberus.fold_bed_path(...)`:

  ```python
  from cerberus import create_genome_config, fold_bed_path

  genome_config = create_genome_config(
      name="hg38",
      fasta_path="hg38.fa",
      species="human",
      fold_type="bed_partition",
      fold_args={
          "k": 8,
          "path": str(fold_bed_path("human")),
          "test_fold": 3,
          "val_fold": 4,
      },
  )
  ```

## DataConfig

Defines the input and output data characteristics.

```python
class DataConfig(BaseModel):
    # Paths to input track files (BigWig, BigBed, BED).
    # Supported formats:
    # - BigWig (.bw, .bigwig): Continuous signal (coverage, fold-change).
    # - BigBed (.bb, .bigbed): Binary intervals (peaks, regions).
    # - BED (.bed, .bed.gz): Binary intervals (peaks, regions).
    inputs: dict[str, Path]

    # Paths to target track files (e.g., CAGE, ChIP-seq).
    # Supports same formats as inputs.
    targets: dict[str, Path]

    # Length of the input sequence window fed to the model
    input_len: int

    # Length of the output target signal
    output_len: int

    # Binning resolution for targets (1 = raw signal, >1 = pooled)
    output_bin_size: int

    # DNA one-hot encoding order (e.g., "ACGT")
    encoding: str

    # Maximum jitter (random shift) applied to the interval center during training
    max_jitter: int

    # Whether to apply log(1+x) transform to targets
    log_transform: bool

    # Whether to apply reverse complement augmentation during training
    reverse_complement: bool

    # "random" samples one orientation per region and epoch; "paired" doubles
    # the training dataset so every region has forward and reverse presentations.
    reverse_complement_mode: Literal["random", "paired"] = "random"

    # Input signal channel-name pairs to swap under reverse complement.
    # Use for stranded input tracks, e.g. [("plus", "minus")].
    # DNA sequence channels are handled separately and should not be listed here.
    reverse_complement_input_channel_pairs: list[tuple[str, str]] = []

    # Target channel-name pairs to swap under reverse complement.
    # Use for stranded target tracks, e.g. [("plus", "minus")].
    reverse_complement_target_channel_pairs: list[tuple[str, str]] = []

    # Multiplicative scaling factor applied to targets before log transform.
    # Useful for rescaling normalized BigWig values to integer-like counts.
    # Set to 1.0 to disable.
    target_scale: float

    # Training and scoring check the fit ID and selected tracks. Training fits also
    # require a matching split. Raw tracks can omit both fields.
    target_fit: Path | None = None
    # Generated with the tracks. A cached fit retains its ID across hand-offs.
    target_fit_id: str | None = None

    # Whether to include DNA sequence as an input channel (default: True)
    use_sequence: bool
```

`reverse_complement_mode="paired"` requires `reverse_complement=True`; only
the training split is doubled.

#### Reverse-complement channel swaps for stranded tracks

When targets (or inputs) are strand-specific, `reverse_complement=True` alone is
**not** sufficient: a `+`-strand pileup flipped along length stays in the `+`
channel, which teaches the model an inconsistent strand convention.  Declare
strand-paired channel names so the augmentation also swaps them after the
positional flip:

```python
DataConfig(
    inputs={},
    targets={"plus": "plus.bw", "minus": "minus.bw"},
    encoding="ACGT",
    use_sequence=True,
    reverse_complement=True,
    reverse_complement_target_channel_pairs=[("plus", "minus")],
    # ... other fields ...
)
```

Pair-order is symmetric (`("plus", "minus")` and `("minus", "plus")` resolve to
the same swap).  Self-pairs and overlapping pairs are rejected at construction
time.

### Performance: In-Memory vs Disk-Based

The `in_memory` flag (passed at runtime to `CerberusDataModule.setup()`) significantly impacts performance.

- **Disk-Based (`in_memory: False`)**:
  - **Pros**: Instant startup (< 1s). Low RAM usage.
  - **Cons**: Slower batch generation due to I/O. Throughput ~2,000 examples/sec.
  - **Use Case**: Huge datasets, quick debugging.

- **In-Memory (`in_memory: True`)**:
  - **Pros**: Extremely fast batch generation. Throughput ~16,000+ examples/sec.
  - **Cons**: Slow startup (reading all data). High RAM usage.
  - **Use Case**: Datasets that fit in RAM. Long training runs.

**Benchmark Results:**

| Mode       | Setup Time | Throughput (ex/s) |
|------------|------------|-------------------|
| Disk-Based | ~0.2s      | ~2,000            |
| In-Memory  | ~100s      | ~16,000           |

*Note: In-Memory loading pays a large upfront cost. For short training runs, Disk-Based may be faster overall.*

## SamplerConfig

Defines how data samples are selected from the genome.

```python
class SamplerConfig(BaseModel):
    # Type of sampler: "interval", "sliding_window", "random", "complexity_matched", "peak"
    sampler_type: str

    # Length of the window yielded by the sampler (after centering/padding).
    # Must be >= input_len + 2 * max_jitter to allow jitter headroom.
    padded_size: int

    # Arguments specific to the chosen sampler type (plain dict).
    # Keys depend on sampler_type — see "Sampler Arguments" below.
    sampler_args: dict[str, Any]
```

## TrainConfig

Defines hyperparameters for training.

```python
class TrainConfig(BaseModel):
    # Batch size
    batch_size: int

    # Maximum number of epochs
    max_epochs: int

    # Learning rate
    learning_rate: float

    # Weight decay
    weight_decay: float

    # Optimizer name: any timm optimizer (e.g. "adamw"), or "muon_adamw" for
    # torch.optim.Muon on nn.Linear weights and AdamW on everything else.
    optimizer: str

    # Scheduler type: "default" (none), "warmup_cosine" (Cerberus), or a timm
    # scheduler name (e.g. "cosine").
    scheduler_type: str

    # Arguments for the scheduler. timm schedulers receive them via
    # timm.scheduler.create_scheduler_v2; "warmup_cosine" takes warmup_epochs,
    # start_factor, min_lr and constant_groups.
    scheduler_args: dict[str, Any]

    # Whether to exclude bias and batch norm from weight decay
    filter_bias_and_bn: bool

    # Patience for EarlyStopping
    patience: int

    # Reload dataloaders every n epochs (0 to disable).
    reload_dataloaders_every_n_epochs: int

    # Epsilon for Adam/AdamW numerical stability (default: 1e-8).
    # BPNet-style models trained with TensorFlow/Keras conventions should use 1e-7
    # to match Keras' Adam default. train_bpnet.py defaults to 1e-7 for this reason.
    adam_eps: float

    # Maximum gradient norm for gradient clipping (default: None = disabled).
    # Passed directly to pl.Trainer as gradient_clip_val.
    # A value of 1.0 is a reasonable safeguard for unnormalized networks like BPNet.
    gradient_clip_val: float | None

    # Optimizer options beyond the shared fields (default: {}).
    # "muon_adamw": muon_lr and muon_weight_decay (required), muon_momentum,
    # muon_exclude (module names kept on AdamW, e.g. output heads).
    # Trainable loss parameters (any optimizer): loss_lr, loss_momentum,
    # loss_weight_decay for their SGD optimizer.
    optimizer_args: dict[str, Any]

    # EMA decay of the weights used for validation, checkpoints and the final
    # model (default: None = disabled).
    ema_decay: float | None

    # Metric that selects the best checkpoint and drives early stopping
    # (default: "val_loss"), and whether lower or higher is better (default: "min").
    # Select the best checkpoint across resumed versions. The default callback
    # also saves the latest complete epoch independently in last.ckpt.
    checkpoint_monitor: str
    checkpoint_mode: Literal["min", "max"]
```

The last four fields have defaults, so existing configurations and saved
`hparams.yaml` files load unchanged. See
[Cherimoya (native)](models.md#cherimoya-native) for how they combine.

*Note: Runtime parameters like `num_workers`, `in_memory`, `precision`, `matmul_precision`, `compile`, and `run_test` are passed directly to the `train_single`/`train_multi` functions, not included in `TrainConfig`.*

## PredictConfig (Runtime)

Defines configuration arguments for inference/prediction functions (e.g., `predict_to_bigwig`). These are passed as runtime arguments rather than a static configuration object.

```python
class PredictConfig(BaseModel):
    # List of fold roles to use for prediction (e.g. ["test"], ["train", "val"])
    use_folds: list[str]

    # Stride for tiling input intervals (used in tiling predictions and bigwig generation)
    stride: int

    # Aggregation strategy: "model" (default) or "interval+model"
    aggregation: str
```

## ModelConfig

Defines the model architecture and its training components.

```python
class ModelConfig(BaseModel):
    # Name of the model (used for logging)
    name: str

    # Model class (fully qualified class name, e.g. "cerberus.models.BPNet")
    model_cls: str

    # Loss class (fully qualified class name, e.g. "cerberus.loss.MSEMultinomialLoss")
    loss_cls: str

    # Arguments for loss instantiation.
    # Any value may be set to the string "adaptive" to have cerberus compute it
    # automatically from the training data before the module is instantiated.
    # The adaptive value is: median_total_counts / 10, where median_total_counts
    # is the median summed signal across a sample of training intervals (after
    # applying target_scale). This is the recommended setting for BPNetLoss.alpha
    # and similar count-weight parameters in BPNet-style models.
    # Example: {"alpha": "adaptive"} → alpha is resolved at fit time.
    # For a training-fold noise floor, set
    # loss_args: {noise_floor: {quantile: 0.1, n_samples: 2000}}
    # The maximum per-channel quantile of scaled counts becomes
    # count_pseudocount. An explicit delta_count_pseudocount stays independent.
    # Omit noise_floor to use a fixed count_pseudocount.
    loss_args: dict[str, Any]

    # Metrics class (fully qualified class name, e.g. "torchmetrics.MetricCollection")
    metrics_cls: str

    # Arguments for metrics instantiation
    metrics_args: dict[str, Any]

    # Arguments for model instantiation.
    # Note: "input_len", "output_len", and "output_bin_size" are automatically passed
    # from DataConfig and do not need to be specified here.
    model_args: dict[str, Any]

    # List of pretrained weight configs to load after model instantiation.
    # Empty list means no pretrained weights.
    pretrained: list[PretrainedConfig] = []

    # List of freeze rules applied after model instantiation and after
    # pretrained weights (if any) are loaded. Empty list = fully trainable.
    # See the "Freezing Parameters" section below for FreezeSpec semantics.
    freeze: list[FreezeSpec] = []

    # Additive offset before log-transforming count targets, specified in scaled
    # units (i.e. raw coverage × target_scale). Injected into loss_args and
    # metrics_args automatically so that loss and metrics receive the value in
    # their native (scaled) units.
    # A value of 1.0 with target_scale=1.0 reproduces the original log1p behaviour.
    # Set to 0.0 for Poisson/NB losses that do not use a pseudocount.
    count_pseudocount: float = 0.0
```

## Bias count calibration

Set the shift in the existing ChromBPNet wrapper's `model_args`. The BPNet,
Pomeranian and FiLM model examples leave this option commented out.

```yaml
model_config:
  model_args:
    bias_logcount_offset: adaptive  # omit to disable, or use a fixed number
```

To change one run, use `--set model_config.model_args.bias_logcount_offset=adaptive`.
The [bias calibration options](models.md#bias_logcount_offset-calibration) explain
total and per-task counts, the background sampler and the optional
`bias_calibration_max_batches` limit. The offset shifts the predicted bias
count. The pseudocount below sets the observed count scale.

## Choosing `count_pseudocount`

The value `count_pseudocount` consumes depends on the count loss it
feeds.  Two roles arise in practice, and `cerberus.pseudocount`
provides a helper for each.

### `log(count + pc)` losses — read-coverage specification

For absolute-count losses like the BPNet count head, the pseudocount
is an additive `log(0)`-avoidance offset.  Picking it by hand requires
reasoning about read length, bin size, target scale, and (for CPM
bigWigs) library depth.  Instead, specify the number of reads of
coverage the pseudocount should correspond to:

```python
from cerberus import resolve_read_coverage_pseudocount

count_pseudocount = resolve_read_coverage_pseudocount(
    reads_equiv=1.0,        # "shrink near 1 read of coverage"
    read_length=150,
    bin_size=1,
    target_scale=1.0,
    input_scale="raw",      # "cpm" requires total_reads
)
```

The training tools (`train_bpnet`, `train_asap`, `train_biasnet`,
`train_gopher`, `train_pomeranian`, `train_dalmatian`,
`train_dalmatian_multitask`, `train_chrombpnet_bias`, `train_chrombpnet`,
and `train_multitask_differential_bpnet`'s Phase 1) expose this
calibration via the CLI: `--pseudocount-reads`, `--read-length`,
`--input-scale {raw,cpm}`, and `--total-reads`.  When
`--pseudocount-reads` is set, the helper computes the scaled value and
the legacy `--count-pseudocount` flag is ignored.

### `log((c_b + pc) / (c_a + pc))` losses — data-derived noise floor

For log-fold-change losses such as `DifferentialCountLoss`, the
pseudocount acts as an empirical-Bayes shrinkage prior.  The right
value depends on what "low coverage" means *for this dataset*; the
helper picks it from the training fold's per-channel quantile:

```python
from cerberus import resolve_noise_floor_pseudocount

# Datamodule must already be set up.
delta_count_pseudocount = resolve_noise_floor_pseudocount(
    datamodule,
    quantile=0.10,          # 10th percentile per channel
    seed=42,                # reproducible across runs
)
```

The helper takes the per-channel quantile and then the **max** across
channels so the deeper-coverage channel's noise floor is still shrunk.

For losses that do not use a pseudocount (Poisson / NB), set
`count_pseudocount=0.0`.

## Freezing Parameters

`ModelConfig.freeze` is a list of `FreezeSpec` rules applied once
after the model is built and pretrained weights (if any) are
loaded.  Each rule selects a module or parameter by exact path and
sets `requires_grad=False`; module matches additionally put the
subtree in `.eval()` mode (unless `eval_mode=False`).

```python
from cerberus import FreezeSpec

class FreezeSpec(BaseModel):
    # Exact path into the model.
    # - Matches a module: "bias_model", "res_layers.0", "encoder.block.conv"
    # - Matches a parameter: "iconv.weight"
    pattern: str

    # If True (default), call .eval() on matched module roots so Dropout
    # becomes identity and BatchNorm stops updating running stats.
    # Ignored for parameter-only matches.
    eval_mode: bool = True
```

**Pattern semantics.** Patterns are exact paths — not globs. A
pattern must equal a name in `named_modules()` (subtree freeze) or
`named_parameters()` (single-parameter freeze).  A spec that
matches neither raises at `apply_freeze` time so typos can't
silently become no-ops.  Overlapping specs are idempotent.

**Interaction with DDP.** A freeze that matches parameters promotes
`ddp_find_unused_parameters_false` to `ddp_find_unused_parameters_true`.
In Phase 2, both differential trainers also enable unused-parameter
detection for a multi-device `auto` strategy. Their count-only loss leaves
the profile head unused even without a freeze. Single-device `auto` and
other explicit strategies are unchanged.

**Examples.**

```python
from cerberus import ModelConfig, FreezeSpec

# Freeze a whole sub-model (Dalmatian bias branch).
ModelConfig(..., freeze=[FreezeSpec(pattern="bias_model")])

# Freeze BPNet's trunk + profile head, fine-tune only count_dense.
ModelConfig(..., freeze=[
    FreezeSpec(pattern="iconv"),
    FreezeSpec(pattern="res_layers"),
    FreezeSpec(pattern="profile_conv"),
])

# Freeze a single parameter.
ModelConfig(..., freeze=[FreezeSpec(pattern="iconv.weight")])
```

See `docs/models.md` for the `named_children()` of each shipped
architecture.

### Scope: static freezing only

`FreezeSpec` is deliberately limited to *static* freezing of a subtree
or a single parameter (no scheduled freeze/unfreeze epochs, no
"freeze everything **except** X" inversion). Freezing all of a branch
except one head — e.g. ChromBPNet differential fine-tuning that trains
only `accessibility_model.count_dense` — is the inverse operation and is
handled by a dedicated **training callback**, not the config schema:
`tools/train_chrombpnet_multitask_differential.py --accessibility-count-head-only`
installs an `AccessibilityCountHeadOnly` callback that freezes the
branch and re-enables just the count head at `fit` time. Use `FreezeSpec`
for "freeze this pretrained subtree" (e.g. `bias_model`); use a callback
for selective unfreezing or any per-epoch schedule.

## DataModule Runtime Arguments

Arguments passed to `CerberusDataModule.__init__` for hardware optimization:

- **pin_memory** (`bool`, default: `True`):
  - Whether to pin memory in DataLoaders (recommended for GPU training).
  - *Note: Automatically disabled on MPS devices.*

- **persistent_workers** (`bool`, default: `True`):
  - Whether to keep workers alive between epochs.
  - Improves performance when `num_workers > 0`.

- **multiprocessing_context** (`str | None`, default: `None`):
  - Explicitly set the multiprocessing start method (e.g., `'spawn'`, `'fork'`, `'forkserver'`).
  - Useful for MPS/macOS stability if default behaviors cause crashes.

### Sampler Arguments

*   **Interval Sampler**:
    ```python
    {
        "intervals_path": "/path/to/peaks.bed"
    }
    ```

*   **Sliding Window Sampler**:
    ```python
    {
        "stride": 50  # Step size for the sliding window
    }
    ```

*   **Random Sampler**:
    ```python
    {
        "num_intervals": 10000 # Number of random intervals to generate
    }
    ```
    *Note: Intervals are regenerated with a new random seed at the beginning of each epoch.*

*   **Complexity Matched Sampler**:
    ```python
    {
        "target_sampler": {
            "type": "interval",
            "args": {"intervals_path": "peaks.bed"}
        },
        "candidate_sampler": {
            "type": "random",
            "args": {"num_intervals": 100000}
        },
        "bins": 100,            # Number of complexity bins (default: 100)
        "candidate_ratio": 1.0, # Ratio of candidates to targets (default: 1.0)
        "metrics": ["gc", "dust", "cpg"] # Metrics to match (default: ["gc", "dust", "cpg"])
    }
    ```

*   **Peak Sampler**:
    ```python
    {
        "intervals_path": "peaks.bed",
        "background_ratio": 1.0,  # Ratio of complexity-matched negatives to peaks (default: 1.0)
        "min_candidates": 10000,  # Minimum number of candidates for background pool (default: 10000)
        "candidate_oversample_factor": 20.0 # Factor to oversample candidates relative to peaks (default: 20.0)
    }
    ```
    *Note: `PeakSampler` automatically creates a complexity-matched background set using a `RandomSampler` as the candidate pool, excluding the peaks themselves. Set `background_ratio=0.0` to disable background sampling.*
