# Configuration

Start with the [shared YAML files](usage.md#shared-training-files) in
`examples/configs/`. Set your reference and dataset paths in `inputs/`.
Supply one target for `single` or at least two for `multitask`.

| To change | Training block | File |
|---|---|---|
| [Model and objective](#model-configuration) | `model_config` | `model.yaml` |
| [Reference genome and folds](#reference-genome-and-folds) | `genome_config` | `data.yaml` |
| [Tracks and windows](#tracks-and-windows) | `data_config` | `data.yaml` |
| [Sampling regions](#sampling-regions) | `sampler_config` | `sampler.yaml` |
| [Optimizer and schedule](#training-settings) | `train_config` | `train.yaml` |

Set the output directory and [runtime options](#runtime-settings) in `run.yaml`.
The examples below show the blocks after merging the files. To reproduce an
older experiment, see [training settings by model](training_settings.md).
For notebooks and scripts, see the [Python API](#python-api).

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

Use DNA input (`use_sequence: true`, `inputs: {}`). Changing the backbone
leaves the target names, windows, bin size, target scale and optimizer settings
unchanged. Check the [model requirements](#backbones-and-automatic-choices)
before switching.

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

`compare_runs` compares requested settings between two selector files, including
inactive options. It expands the selection when comparing it with a class-path
record. Use the fold's `hparams.yaml` to compare resolved per-fold settings.

## Reference genome and folds

Set the assembly name and the path to the indexed FASTA. Keep its `.fai`
file beside it. Use `exclude_intervals` to name BED files of regions to skip.

```yaml
genome_config:
  name: hg38
  fasta_path: /path/to/hg38.fa
  species: human
  exclude_intervals: {blacklist: /path/to/blacklist.bed}
  fold_type: chrom_partition
  fold_args: {k: 5, test_fold: 0, val_fold: 1}
```

With `species: human` or `species: mouse`, the runner reads chromosome sizes
from the index and uses the autosomes, X and Y by default. Set `allowed_chroms`
to restrict that list. For another species, omit `species` and supply
`allowed_chroms`, `chrom_sizes` and `exclude_intervals` explicitly.

### Fold strategies

`fold_args.k` sets the number of folds. An example belongs to the fold that
contains its centre. A single run defaults to test fold 0 and validation fold
`(test_fold + 1) % k`. With multiple folds, choose distinct test and validation
folds. Set `run.multi: true` to use each fold once for testing, with the next
fold for validation. Prediction uses the split saved with each model.

- `chrom_partition` distributes whole chromosomes among folds, balancing
  their total lengths. Each chromosome belongs to one fold.
- `bed_partition` takes a four-column BED file with `chrom`, `start`, `end`
  and `fold_id`. Use IDs from `0` to `k - 1` or Borzoi labels such as `fold3`.
  The file can be gzip-compressed.

```yaml
genome_config:
  fold_type: bed_partition
  fold_args: {k: 8, path: /path/to/folds.bed.gz, test_fold: 3, val_fold: 4}
```

Regions in the same fold may overlap. Regions in different folds must be
disjoint. Unassigned centres drop out of all splits. To prevent overlapping
sequence windows across folds, leave a gap of at least
`input_len + 2 * max_jitter` bp. The [Python API](#use-the-bundled-folds)
shows how to locate the bundled human and mouse BED files.

## Tracks and windows

Use `inputs: {}` and `use_sequence: true` for DNA-only input. Give each target
a unique name. Cerberus sorts these names to determine output channel order.
The example below uses two targets for a multitask model.

```yaml
data_config:
  inputs: {}
  targets: {B_cell: /path/to/B_cell.bw, T_cell: /path/to/T_cell.bw}
  use_sequence: true
  encoding: ACGT
  input_len: 2114
  output_len: 1000
  output_bin_size: 1
  max_jitter: 256
  reverse_complement: true
  log_transform: false
  target_scale: 1.0
```

| Setting | How to choose it |
|---|---|
| `inputs`, `targets` | Map names to BigWig files for continuous signal, or BigBed, BED or gzipped BED files for binary intervals. |
| `input_len`, `output_len` | Set the input and target window lengths in bp to match the model. |
| `output_bin_size` | Use `1` for base resolution or a larger bin size to pool the target signal. |
| `max_jitter` | Set the largest training shift in bp in either direction. Use `0` to disable it. |
| `target_scale`, `log_transform` | Multiply targets by `target_scale` before the optional `log(1 + x)` transform. Use `1.0` for no scaling. |
| `target_fit`, `target_fit_id` | Keep the metadata path and ID supplied with fitted tracks. Training checks the fit against the selected tracks and split. Omit both for raw tracks. |

### Reverse-complement channel swaps for stranded tracks

With `reverse_complement: true`, the default `reverse_complement_mode: random`
samples one orientation per region each epoch. Use `paired` to include both
orientations and double only the training split.

For stranded targets, reverse positions and swap channels. Replace the
target mapping above and declare the pair as shown below.

```yaml
data_config:
  targets: {plus: /path/to/plus.bw, minus: /path/to/minus.bw}
  reverse_complement: true
  reverse_complement_target_channel_pairs: [[plus, minus]]
```

Use `reverse_complement_input_channel_pairs` for stranded input tracks.
Each name may appear in only one pair. Pair order is symmetric. DNA channels
are handled automatically.

## Sampling regions

Set `padded_size` to at least `input_len + 2 * max_jitter`. For the windows
above, that is `2114 + 2 × 256 = 2626` bp.

```yaml
sampler_config:
  sampler_type: peak
  padded_size: 2626
  sampler_args:
    intervals_path: /path/to/peaks.bed
    background_ratio: 0.0
```

### Sampler arguments

| `sampler_type` | What to put in `sampler_args` |
|---|---|
| `peak` | Set `intervals_path` to the peaks BED file. Set `background_ratio` to `0.0` for peaks alone or `1.0` for one complexity-matched background per peak. |
| `negative_peak` | Supply the same keys as `peak` and a positive ratio to sample only background regions. |
| `peak_fixed_background` | Supply `intervals_path` and `background_intervals_path` for separate peak and background BED files. |
| `interval` | Supply `intervals_path` for a fixed list of regions. |
| `sliding_window` | Set `stride` to the distance in bp between windows, for example `50`. |
| `random` | Set `num_intervals` to the number of regions to draw, for example `10000`. |

See [Samplers and randomness](samplers.md) for resampling and
[custom complexity matching](samplers.md#complexitymatchedsampler).

## Training settings

Set the batch size, optimizer, schedule and stopping criteria in `train_config`.
These example values give Adam a fixed learning rate and select the checkpoint
with the lowest validation loss.

```yaml
train_config:
  batch_size: 32
  max_epochs: 50
  patience: 10
  optimizer: adam
  learning_rate: 1.0e-3
  weight_decay: 0.0
  adam_eps: 1.0e-7
  filter_bias_and_bn: true
  scheduler_type: default
  scheduler_args: {}
  reload_dataloaders_every_n_epochs: 0
  checkpoint_monitor: val_loss
  checkpoint_mode: min
```

| Setting | How to choose it |
|---|---|
| `optimizer`, `optimizer_args` | Choose a timm optimizer or `muon_adamw`. For Muon, supply `muon_lr` and `muon_weight_decay`. Optional `muon_momentum` and `muon_exclude` control momentum and which modules stay on AdamW. |
| `adam_eps`, `filter_bias_and_bn` | Set Adam's epsilon explicitly. Use `1.0e-7` to match Keras Adam. Enable filtering to exclude biases and batch normalization parameters from weight decay. |
| `scheduler_type`, `scheduler_args` | `default` keeps the learning rate fixed. Choose a timm schedule or `warmup_cosine` with `warmup_epochs`, `start_factor`, `min_lr` and `constant_groups`. |
| `gradient_clip_val`, `ema_decay` | Both default to `null`. Set a positive clipping threshold or a decay between 0 and 1 to use moving-average weights for validation, checkpoints and export. |
| `reload_dataloaders_every_n_epochs` | Use `0` to keep the loaders or a positive epoch interval to reload them. |
| `patience`, `checkpoint_monitor`, `checkpoint_mode` | Set how many validation checks to wait for improvement. Defaults for checkpoint selection are `val_loss` and `min`. Use `max` for a correlation. The latest complete epoch is saved separately in `last.ckpt`. |

For a trainable loss, set `loss_lr`, `loss_momentum` and `loss_weight_decay`
in `optimizer_args` for its separate SGD optimizer. See [Cherimoya](models.md#cherimoya-native)
for an example.

## Runtime settings

Use `run.train` for hardware and data loading. You can also set
`matmul_precision`, `compile` and `run_test` here.

```yaml
run:
  dir: runs/example
  multi: false
  train:
    devices: 1
    precision: full
    num_workers: 8
    in_memory: false
```

### Loading data into memory

Leave `in_memory: false` for quick checks or when the data exceeds available
RAM. Set it to `true` for longer runs that fit in memory. The following
benchmark illustrates the trade-off. Actual times depend on the data and hardware.

| Mode | Setup time | Throughput (examples/s) |
|---|---|---|
| Disk-based | ~0.2 s | ~2,000 |
| In-memory | ~100 s | ~16,000 |

## Choosing `count_pseudocount`

Set `model_config.count_pseudocount` in scaled units, after multiplying
coverage by `data_config.target_scale`. A value of `1.0` with `target_scale: 1.0`
gives `log(1 + count)` for an absolute log-count loss. For a value equivalent
to one read, use the [Python helper](#calculate-pseudocounts) with your read
length, bin size and coverage units.

In legacy training tools such as `tools/train_bpnet.py`, `--pseudocount-reads`
takes precedence over `--count-pseudocount`. Specify `--read-length` and
`--input-scale` (`raw` or `cpm`). CPM also requires `--total-reads`.

For log-fold changes, a pseudocount pulls low-coverage ratios toward one.
To estimate a noise floor from the training fold, add `noise_floor` to the
`loss_args` of a compatible objective.

```yaml
model_config:
  loss_args:
    noise_floor: {quantile: 0.1, n_samples: 2000}
```

Cerberus takes the largest per-channel quantile of scaled counts. Omit
`noise_floor` to keep a fixed value. An explicit `delta_count_pseudocount`
stays independent. Poisson and negative binomial losses use raw log counts.
A positive pseudocount still protects their log-count metrics at zero coverage.

## Freezing Parameters

List exact module or parameter paths in `model_config.freeze`. Cerberus applies
the rules once after loading any pretrained weights. A module path freezes the
whole subtree. By default, it also disables dropout and stops batch normalization
updates there. Set `eval_mode: false` on that rule to keep training behavior.
A parameter path freezes just that parameter. Unknown paths raise an error.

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

**Interaction with DDP.** A freeze that matches parameters promotes
`ddp_find_unused_parameters_false` to `ddp_find_unused_parameters_true`.
In Phase 2, both differential trainers also enable unused-parameter
detection for a multi-device `auto` strategy. Their count-only loss leaves
the profile head unused even without a freeze. Single-device `auto` and
other explicit strategies are unchanged.

### Static freezing

Use a training callback for scheduled unfreezing or to train only one part of
a frozen branch. For example, `--accessibility-count-head-only` in
`tools/train_chrombpnet_multitask_differential.py` re-enables the accessibility
count head when fitting starts.

## Python API

### Load a training configuration

Set the paths in the example files first. Load the YAML files in the same
order as on the command line, resolve references and read the training blocks.
Use `config.model_config_` in Python and `model_config` in YAML.

```python
from pathlib import Path

from cerberus import experiment_config, load_experiment, resolve_references

cfg = Path("examples/configs")
files = [cfg / f"{part}.yaml" for part in ("data", "sampler", "model", "train", "run")]
# Set the indexed FASTA, BigWig and BED paths in the input files first.
files += [cfg / "inputs/hg38.yaml", cfg / "inputs/atac_multitask.yaml"]
experiment = resolve_references(load_experiment(files))
config = experiment_config(experiment)
model = config.model_config_
print(model.model_cls, model.loss_cls, model.metrics_cls)
```

The runner resolves the short model form automatically. To resolve it
yourself, use `ModelSelection` with the same data and sampler settings.

```python
from cerberus import ModelSelection

selection = ModelSelection.model_validate(experiment["model_config"])
resolved = selection.for_data(config.data_config, config.sampler_config)
```

To inspect just the class choices, call
`selection.expand(config.data_config.targets, log_transform=config.data_config.log_transform)`.
This skips the window and sampler checks.

### Copy, validate and serialize

Read fields as attributes. Use `model_copy` for trusted changes. Copy the
nested block first, then replace it in a copy of the parent configuration.

```python
train = config.train_config.model_copy(update={"learning_rate": 1e-4})
updated = config.model_copy(update={"train_config": train})
print(updated.train_config.learning_rate)
```

`model_copy` skips validation of updates. For edited or external values,
validate the complete mapping. Use `by_alias=True` to preserve the YAML key
`model_config` when exporting the five resolved blocks.

```python
from cerberus import CerberusConfig

settings = updated.model_dump(mode="json", by_alias=True)
settings["data_config"]["max_jitter"] = 0
checked = CerberusConfig.model_validate(settings)
```

For the schema and validation rules, see the [architecture plan](experiment_components.md#configuration-schema-and-validation).

### Set freeze rules in Python

Import the configuration classes directly from `cerberus`. For example,
to freeze the first convolution and profile head of a single-task BPNet,
use the resolved BPNet model settings with these rules.

```python
from cerberus import FreezeSpec, ModelConfig

def freeze_bpnet_layers(bpnet: ModelConfig) -> ModelConfig:
    rules = [FreezeSpec(pattern="iconv"), FreezeSpec(pattern="profile_conv")]
    return bpnet.model_copy(update={"freeze": rules})
```

### Use the bundled folds

Use `fold_bed_path` to locate the bundled human or mouse Borzoi eight-fold
definitions (196,608 bp windows). The example assumes an indexed `hg38.fa`.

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

Use `cerberus.standard_chrom_sizes(chrom_sizes, species)` to select the same
standard chromosomes from a BigWig header without opening the FASTA.

### Calculate pseudocounts

For an absolute count loss, convert reads to scaled coverage. For CPM tracks,
use `input_scale="cpm"` and supply `total_reads`.

```python
from cerberus import resolve_read_coverage_pseudocount

count_pseudocount = resolve_read_coverage_pseudocount(
    reads_equiv=1.0,
    read_length=150,
    bin_size=1,
    target_scale=1.0,
    input_scale="raw",      # "cpm" requires total_reads
)
```

For a log-fold-change loss, estimate the noise floor with a `datamodule`
that has already been set up for training.

```python
from cerberus import resolve_noise_floor_pseudocount

delta_count_pseudocount = resolve_noise_floor_pseudocount(
    datamodule,
    quantile=0.10,          # 10th percentile per channel
    seed=42,                # reproducible across runs
)
```

### Build a custom sampler

For `complexity_matched`, pass two `SamplerConfig` instances as the target
and candidate samplers. Choose the matching metrics and candidate ratio
in `sampler_args`.

```python
from cerberus import SamplerConfig

size = config.sampler_config.padded_size
matched = SamplerConfig(
    sampler_type="complexity_matched",
    padded_size=size,
    sampler_args={
        "target_sampler": SamplerConfig(
            sampler_type="interval", padded_size=size,
            sampler_args={"intervals_path": "peaks.bed"},
        ),
        "candidate_sampler": SamplerConfig(
            sampler_type="random", padded_size=size,
            sampler_args={"num_intervals": 100000},
        ),
        "bins": 100,
        "candidate_ratio": 1.0,
        "metrics": ["gc", "dust", "cpg"],
    },
)
```

### Data loading and prediction

Pass these options when constructing `CerberusDataModule`.

| Argument | Default | Effect |
|---|---|---|
| `pin_memory` | `True` | Pins DataLoader memory for GPU transfers. Disabled automatically on MPS. |
| `persistent_workers` | `True` | Keeps workers between epochs when `num_workers > 0`. |
| `multiprocessing_context` | `None` | Selects a process start method, such as `"spawn"`, `"fork"` or `"forkserver"`. |

For prediction, pass `use_folds` (for example, `["test"]`) and `stride` to
`predict_to_bigwig`. For `ModelEnsemble.predict_intervals`, choose
`aggregation="model"` (default) or `"interval+model"`.
See [Prediction](prediction.md) for complete examples.

### Experiment components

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
