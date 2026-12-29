# Configuration

Single-task and multitask experiments share [five files](usage.md#shared-training-files)
in `examples/configs/`. Choose the model in `model.yaml`, set the window and
folds in `data.yaml`, and set sampling, optimization and runtime options in
`sampler.yaml`, `train.yaml` and `run.yaml`. The reference and target files
in `inputs/` contain paths only. Supply one target for `single` or two or
more for `multitask`. See [training settings by model](training_settings.md)
to reproduce an older experiment.

## Model configuration

Choose a model in [`examples/configs/model.yaml`](https://github.com/mctp/cerberus/blob/main/examples/configs/model.yaml).
Every built-in predictor uses the same five settings. You can leave the last two on
`auto` and change just the backbone when the data and task structure are compatible.

```yaml
model_config:
  backbone: pomeranian
  task_structure: multitask
  bias: none
  objective: auto
  metrics: auto
```

The protocol supplies the target names, input length, output length, bin size and
target scale. Use DNA input (`use_sequence: true`, `inputs: {}`). The recipe supplies
the optimizer, schedule and checkpoint monitor. Choosing a backbone leaves these
settings unchanged. Adjust the protocol explicitly when the new model needs it.

For example, after setting the paths in `inputs/`, preview Gopher on the
same targets with 4 bp bins. The final comments in the preview show the resolved
model, loss and metrics. Remove `--dry-run` to train.

```bash
cfg=examples/configs
python tools/run_experiment.py "$cfg"/{data,sampler,model,train,run}.yaml \
    "$cfg/inputs/hg38.yaml" "$cfg/inputs/atac_multitask.yaml" \
    --set model_config.backbone=gopher \
    --set data_config.input_len=2048 --set data_config.output_len=1024 \
    --set data_config.output_bin_size=4 --set run.dir=runs/gopher --dry-run
```

### Backbones and automatic choices

The runner matches the loss and metrics to the model's output **after** merging files,
applying overrides and reading the targets. It uses the exact output type so a linear
signal and a log count cannot be confused. The table gives the selector values you
can also write explicitly.

| `backbone` | Prediction | `objective: auto` | `metrics: auto` | Window with default layers, in bp |
|---|---|---|---|---|
| `bpnet` | Profile and count | `profile_count` | `bpnet` | 2114 → 1000 or at least 1114 bp of extra input |
| `bpnet_1024` | Profile and count | `profile_count` | `bpnet` | 2112 → 1024 or at least 1088 extra bp |
| `pomeranian`, `pomeranian_k5` | Profile and count | `profile_count` | `bpnet` | 2112 → 1024 or at least 1088 extra bp |
| `cherimoya` | Profile and count | `profile_count` | `bpnet` | Symmetric trimming, bin 1, ACGT order |
| `biasnet` | Bias profile and count | `mse_multinomial` | `pomeranian` | 1128 → 1024, exactly 104 extra bp, bin 1 |
| `dalmatian` | Combined, signal and bias profiles and counts | `dalmatian` | `pomeranian` | 2112 → 1024, exactly 1088 extra bp, bin 1 |
| `gopher` | Log rates per bin | `poisson` | `default` | e.g. 2048 → 1024, bin 4. Input ≥ 128 |
| `asap` | Log rates per bin | `poisson` | `default` | Equal input and output, even bin size ≥ 2, e.g. 2048 → 2048, bin 4 |
| `alphagenome` | Log count per task | `log_count_softmax_kl` | `log_count` | Input multiple of 2048, ACGT order |
| `deeppbmc` | Linear mean signal per task | `cosine_mse_log` | `deeppbmc` | Input > 1020, e.g. 2114 → 1000 |

Set `output_len` no larger than `input_len` and divisible by `output_bin_size`.
Allow room for jitter in `sampler_config.padded_size`. Gopher and ASAP accept raw
or `log_transform: true` targets. Both their loss and metrics undo the log1p
transform when enabled. Use `log_transform: false` for the other models.

Only the selected entry in `backbone_args` reaches the model. For example,
`--set model_config.backbone_args.gopher.bottleneck_channels=16` tunes Gopher.
For AlphaGenome fine-tuning, install the optional `cerberus[alphagenome]`
dependency, use the [fine-tuning settings](training_settings.md#alphagenome-fine-tuning)
and set `model_config.backbone_args.alphagenome.weights`
to a local file. **A null weights path starts from random initialization.**

### Task structure, bias and weights

| `task_structure` | Targets | Compatible choices |
|---|---|---|
| `single` | Exactly one | All backbones |
| `multitask` | At least two, sorted by name | All backbones, one output per task |
| `film` | At least two | BPNet, Pomeranian, their variants and Cherimoya. The task conditions a shared trunk. |
| `stranded` | Exactly two strands of one signal | Standalone BPNet or BPNet1024. Both strands share a total count. `auto` selects `mse_multinomial`. |

For stranded BPNet, set `data_config.reverse_complement_target_channel_pairs`
to e.g. `[[plus, minus]]` when using reverse complementation. For FiLM, the runner
chooses [conditioning sites](models.md#multitaskfilm-the-task-as-an-input) by backbone.
Override them with `film_sites: {bpnet: [res_layers]}` and set `film_embedding_dim` (16).

`bias` controls an **external** BPNet branch. The five FiLM-compatible backbones
also support this branch with `single`, `multitask` or `film`. For example, to
use ChromBPNet with a frozen background model, set these fields in `model.yaml`.

```yaml
model_config:
  backbone: bpnet
  task_structure: multitask
  bias: frozen
  bias_weights: runs/bias/fold_0/model.pt
  bias_count_mode: profile_and_counts
  objective: auto
  metrics: auto
```

- `none` skips the external branch and ignores its weights. Use this for all other families.
- `frozen` requires a matching BPNet checkpoint. The [background training example](usage.md#calibrate-a-pretrained-bias-branch) reuses `bias_args`. Match the training split too.
- `trainable` learns both branches. Use `bias_weights: null` to start from scratch.
- `bias_count_mode: profile_only` excludes bias counts, skips calibration and freezes
  the unused count head. With `profile_and_counts`, set `bias_logcount_offset`
  to a number or `adaptive` for [calibration](models.md#bias_logcount_offset-calibration).
  Adaptive calibration needs `peak`, `peak_fixed_background` or `negative_peak`
  sampling. `bias_calibration_max_batches` optionally limits the background sample.

Dalmatian has its own BiasNet. Configure it through
`backbone_args.dalmatian.bias_args`, `signal_args` and `shared_bias`.
Its bias model learns only from background examples. With the peak sampler use
`sampler_config.sampler_args.background_ratio: 1.0` or another positive value.
A trainable branch needs positive `loss_args.bias_weight`. The `interval` and
`sliding_window` samplers supply no background labels after splitting.
To reuse a trained branch, use the same `pretrained` and `freeze` lists available
to every backbone. For example, load a standalone BiasNet and freeze it in Dalmatian.

```yaml
model_config:
  backbone: dalmatian
  task_structure: single
  bias: none
  pretrained:
    - {weights_path: runs/biasnet/fold_0/model.pt, source: null, target: bias_model}
  freeze:
    - {pattern: bias_model, eval_mode: true}
```

Set `target: null` to load the entire model. See [freezing parameters](#freezing-parameters)
for exact module paths. Weight and module checks run when the model is built.

### Override the objective or metrics

Each selector can stay on `auto` while you override the other. For example,
`--set model_config.objective=softmax_kl --set model_config.metrics=pomeranian`
works with multitask Pomeranian. A profile loss on AlphaGenome, DeepPBMC metrics
on log counts or an external bias wrapper on Dalmatian fails during configuration.
Checks that depend on a future training hand-off run after that file is available.

| Objective | When to use it | Active `loss_args` |
|---|---|---|
| `profile_count` | Single or per-task profile/count heads, including BiasNet | `alpha` weights count loss, `beta` weights profile loss |
| `softmax_kl`, `cosine`, `one_vs_rest`, `composed` | Profile/count heads with `multitask` or `film` | Same weights plus `classification_weight` and `temperature`, `cosine_weight`, `differential_weight` and `huber_delta`, or a nonempty [`terms` list](models.md#cross-task-terms-from-the-configuration-composedloss), respectively |
| `mse_multinomial`, `poisson_multinomial`, `negative_binomial` | Profile/count heads, including stranded BPNet | `alpha`, `beta`, plus `total_count` for negative binomial |
| `profile_jsd` | Standalone single-target BPNet bias training | Use `metrics: auto` or `default`. The runner freezes the unused count head and reports only shape Pearson and MSE. |
| `poisson` | Gopher or ASAP | The protocol supplies the target transform |
| `dalmatian` | Dalmatian | `base_loss` (`mse_multinomial` or `poisson_multinomial`), `bias_weight` |
| `log_count_softmax_kl` | AlphaGenome | `classification_weight` (0 for MSE alone), `temperature` |
| `cosine_mse_log` | DeepPBMC | `max_weight`, `multiplier` shared with its metrics |

The runner passes only the active objective's arguments. With `alpha: adaptive`,
the training fold's median total count divided by ten supplies the count weight.
`count_pseudocount` defaults to 1 in scaled units. For BPNet losses and their
cross-task variants, `loss_args.noise_floor: {quantile: 0.1, n_samples: 2000}`
estimates it from the training fold. See [choosing a pseudocount](#choosing-count_pseudocount).

For profile/count and factorized predictions, `bpnet` and `pomeranian` measure
reconstructed profiles. `default` measures profile probabilities and also accepts
log rates. `log_count` reports AlphaGenome log-count statistics and adds per-task
correlation for multiple targets. `deeppbmc` compares linear peak predictions
with the mean target signal. Stranded metrics normalize both strands together
to match the shared count head. For Poisson and negative binomial objectives the
runner adds the same pseudocount to predictions and observations for log-count
metrics. A positive value keeps zero observations finite.

Review [readout support](experiment_components.md#output-contracts)
separately when changing what an evaluation or interpretation step reads.

### Migrating existing experiments

The shared files replace the old per-model recipes. Move your reference and
dataset paths to `inputs/`, keeping the original exclusion intervals and splits.
The [single-task reference](training_settings.md#single-task-reference) gives
the former window, sampler, runtime and optimizer settings. For a frozen run,
keep the matching `bias_weights`. Existing run records can still be replayed
without the original example files.

| Previous input | Shared configuration |
|---|---|
| Multitask ATAC protocol | `data.yaml`, `sampler.yaml`, `inputs/hg38.yaml` and `inputs/atac_multitask.yaml`. Keep the original exclusions. |
| Single-task common settings and per-model files | Use the [shared single-task arguments](training_settings.md#shared-single-task-arguments) with one target and the relevant model settings. |
| Adam recipe and GPU runtime | `train.yaml` and `run.yaml`. Augmentation is in `data.yaml`. Select `run.train.accelerator=gpu` to require a GPU. |
| Per-task tracks JSON | [`preprocess_tracks.yaml`](preprocessing.md#multi-task-bigwigs-and-peak-sets) supplies the dataset. |
| AlphaGenome recipe | [Fine-tuning settings](training_settings.md#alphagenome-fine-tuning) |

| Former file | Settings in `model_config` |
|---|---|
| `model_bias.yaml` | Use [single-task BPNet on background regions](usage.md#calibrate-a-pretrained-bias-branch) with the same `bias_args` |
| `model_bpnet.yaml` | `backbone: bpnet`, `bias: none`, `backbone_args.bpnet.residual_architecture: residual_pre-activation_conv` |
| `model_chrombpnet.yaml` | `backbone: bpnet`, `bias: frozen` |
| `model_pomeranian_bias.yaml` | `backbone: pomeranian`, `bias: frozen` |
| `model_pomeranian_film.yaml` | `backbone: pomeranian`, `task_structure: film`, `bias: frozen` |
| `objective_softmax_kl.yaml` | `objective: softmax_kl` |
| `objective_composed.yaml` | `objective: composed` |

BPNet in the short form uses 512 filters and `residual_post-activation_conv`
with or without a bias branch. The old standalone example used pre-activation.
To reproduce it, pass `--set model_config.backbone_args.bpnet.residual_architecture=residual_pre-activation_conv`.

### Saved runs and custom Python classes

`<run.dir>/train.yaml` retains the selectors and overrides. Each fold's `hparams.yaml` records
the resolved classes and active arguments. Existing class-path configurations
and checkpoints remain readable. For a custom implementation, replace the selector
block with the complete class-path block from a saved run. It supplies `name`,
`model_cls`, `model_args`, `loss_cls`, `loss_args`, `metrics_cls`, `metrics_args`
and optional `count_pseudocount`, `pretrained` and `freeze`. Mixing the two forms
in one block is an error.

For Python callers, `ModelSelection` validates the same YAML options.
`for_data(data_config, sampler_config)` returns the resolved `ModelConfig`
used by the trainer. The runner does this automatically. To inspect the class
choices alone, use `expand(targets, log_transform=False)` with the protocol's
target transform. This skips window and sampler checks.

```python
from pathlib import Path

from cerberus import experiment_config, load_experiment, resolve_references

cfg = Path("examples/configs")
files = [cfg / f"{part}.yaml" for part in ("data", "sampler", "model", "train", "run")]
# Set the indexed FASTA, BigWig and BED paths in the input files first.
files += [cfg / "inputs/hg38.yaml", cfg / "inputs/atac_multitask.yaml"]
config = experiment_config(resolve_references(load_experiment(files)))
model = config.model_config_
print(model.model_cls, model.loss_cls, model.metrics_cls)
```

`compare_runs` compares requested settings between two selector files, including
inactive options. It expands the selection when comparing it with a class-path
record. Use the fold's `hparams.yaml` to compare resolved per-fold settings.

## Experiment components

Use the [workflow map](workflow_map.html) to choose components and the
[output contracts](experiment_components.md#output-contracts) to check compatibility.

To compare two runs, pass nested dictionaries to `cerberus.components`. These can be
experiment configurations, saved `hparams.yaml` or `*_config.json` contents, or normalized
run configurations with `"schema": "cerberus.run_config/0"`.

```python
from cerberus.components import describe, diff, label, unmapped

a = {"model_config": {"loss_args": {"alpha": 1.0}}}
b = {"model_config": {"loss_args": {"alpha": 2.0}}}

assert unmapped(a) == []
describe(a)["objective"]  # {'model_config.loss_args.alpha': 1.0}
label(diff(a, b))         # 'single component: objective'
```

`describe` and `diff` reject unmapped keys and ignore `record` metadata such as log paths.
They track `protocol` changes such as different targets or splits separately. A key can
affect several choices. For example, changing `model_config.model_cls` counts as a change
to architecture, task structure and Tn5 bias, so `label` reports a confounded comparison.

In a normalized run, `score_config` records the readout and attribution method.

```json
{
  "score_config": {
    "readout": {
      "quantity": {"output": "log_counts", "branch": "accessibility"},
      "basis": {"kind": "one_vs_rest", "row": "B_cell_vs_rest"}
    },
    "attribution": {"method": "expected_ig"}
  }
}
```

The [quantity](interpret.md#quantities) selects a value per task and the
[contrast basis](interpret.md#contrast-bases) combines tasks. Changing both gives
`confounded: readout.quantity + readout.basis`. `Quantity.to_dict()` writes the quantity
block. `TARGET_REDUCTION_READOUT` maps each `AttributionTarget` reduction to its output
and basis, such as `delta_profile_window_sum` to `profile_window_sum` and `pairwise`.

Check what each model predicts before comparing branches. A model without a bias branch
predicts accessibility as its total. A bias-factorized model includes bias in its total,
so equal `branch: total` settings can refer to different signals.

## Python configuration reference

The runner validates the five training blocks with frozen Pydantic models. In
Python, read `config.model_config_` with the trailing underscore because
Pydantic reserves `model_config`. YAML always uses `model_config`.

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

Poisson and negative binomial losses use raw log counts. A positive
`count_pseudocount` still protects their log-count metrics at zero coverage.

## Freezing Parameters

`model_config.freeze` is a list of `FreezeSpec` rules applied once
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

To tune only BPNet's count head, freeze its trunk and profile head.

```yaml
model_config:
  backbone: bpnet
  task_structure: single
  freeze:
    - {pattern: iconv}
    - {pattern: res_layers}
    - {pattern: profile_conv}
```

A rule such as `{pattern: iconv.weight}` freezes just one parameter.
See [Models](models.md) for the module paths of each architecture.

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
