# Usage

## Shared training files

Use the same files in [`examples/configs/`](https://github.com/mctp/cerberus/tree/main/examples/configs)
for single-task and multitask training. Run the commands below in Bash from the
repository root. The shorthand `"$cfg"/{data,sampler,model,train,run}.yaml`
expands to the five files in this table.

| File | What to set |
|---|---|
| `data.yaml` | Genome and folds, input and output lengths, bin size, scaling and augmentation |
| `sampler.yaml` | Sampling method, padding and background ratio |
| `model.yaml` | Backbone, task structure, bias, objective and metrics |
| `train.yaml` | Optimizer, learning rate, schedule and checkpoint selection |
| `run.yaml` | Output directory, seed, fold rotation, devices, precision and workers |

Choose **one reference and one dataset** under `inputs/`. Edit their paths or
pass your own files. The reference supplies an indexed FASTA and optional exclusion
tracks. The dataset supplies `data_config.targets` and the peaks used by the
sampler. The configuration files merge by key, so passing two datasets can
combine their targets. To replace existing targets in one step, use
`--set 'data_config.targets={signal: /data/signal.bw}'`.

| Input file | Contents |
|---|---|
| `inputs/hg38.yaml` | Reference FASTA, blacklist and gaps. Remove unused exclusions. |
| `inputs/atac_multitask.yaml` | Three example targets and one shared BED |
| `inputs/atac_k562.yaml` | K562 ATAC signal and peaks |
| `inputs/chip_ar_mdapca2b.yaml` | MDA-PCA-2b AR signal and peaks |
| `inputs/chip_prox1_tc32.yaml` | TC32 PROX1 signal and peaks |
| `inputs/scatac_kidney.yaml` | Kidney pseudobulk signal and peaks |

The runner reads existing files. Relative paths start at the working directory.
For a JSON mapping of task names to tracks and peak sets, use [`preprocess_tracks.yaml`](preprocessing.md#multi-task-bigwigs-and-peak-sets)
in place of the dataset file.

To populate the example paths for the human reference and one dataset, use
the corresponding download helpers. The reference download is large. Skip it
when you already have the files.

```python
from cerberus.download import download_dataset, download_human_reference

download_human_reference("tests/data/genome", name="hg38")
download_dataset("tests/data", name="k562_chrombpnet")
# For inputs/chip_ar_mdapca2b.yaml, use this dataset instead.
# download_dataset("tests/data/dataset", name="mdapca2b_ar")
```

## Single-task training

Choose one target and set `model_config.task_structure=single`. This example
uses Pomeranian and the shared training defaults.

```bash
cfg=examples/configs
python tools/run_experiment.py "$cfg"/{data,sampler,model,train,run}.yaml \
    "$cfg/inputs/hg38.yaml" "$cfg/inputs/atac_k562.yaml" \
    --set model_config.task_structure=single --set run.dir=runs/pomeranian_single
```

To use local paths directly, replace both `inputs/` files with the corresponding
overrides. For example, supply your own FASTA with its adjacent `.fai` index.

```bash
cfg=examples/configs
python tools/run_experiment.py "$cfg"/{data,sampler,model,train,run}.yaml \
    --set genome_config.fasta_path=/data/hg38.fa \
    --set data_config.targets.signal=/data/signal.bw \
    --set sampler_config.sampler_args.intervals_path=/data/peaks.bed \
    --set model_config.task_structure=single --set run.dir=runs/local_single \
    --dry-run
```

## Multitask training

Choose two or more named targets and use `task_structure: multitask`, the
default in `model.yaml`. This example adds a cross-task objective.

```bash
cfg=examples/configs
python tools/run_experiment.py "$cfg"/{data,sampler,model,train,run}.yaml \
    "$cfg/inputs/hg38.yaml" "$cfg/inputs/atac_multitask.yaml" \
    --set model_config.objective=composed --set run.dir=runs/pomeranian_composed
```

Append `--dry-run` to check a command without training. The preview includes the
resolved model, loss and metrics when the training inputs are available.
Use a fresh `run.dir` for each experiment. `run.multi=true` rotates through all
folds for either task structure. Each fold gets its own `fold_<i>` directory.

The example `examples/configs/train.yaml` holds optimizer and training settings.
The **saved** `<run.dir>/train.yaml` contains the whole merged experiment and
can be replayed. For example, use the previous multitask run to fit a BPNet with FiLM.

```bash
python tools/run_experiment.py runs/pomeranian_composed/train.yaml \
    --set model_config.backbone=bpnet --set model_config.task_structure=film \
    --set run.stages=train --set run.dir=runs/bpnet_film
```

Choose a [compatible model and objective](configuration.md#model-configuration).
To reproduce an older run, see [training settings by model](training_settings.md)
for windows, sampling, optimizer defaults, variants and command examples.
Changing the backbone leaves those settings in your control.

To compare two objectives on fixed test regions, use
[`evaluate_contrasts.yaml`](prediction.md#condition-specific-ablation).
It exports standard and contrast scores without requiring a previous run.

Add evaluation and interpretation steps once the required inputs exist.
For example, `evaluate_metrics.yaml` includes a comparison that requires a
baseline at `runs/pomeranian_nokl`. Set the baseline path to an existing run
or omit that step for standalone scores. Check [output contracts](experiment_components.md#output-contracts)
before selecting a readout.

## Calibrate a pretrained bias branch

First train a small BPNet on one background track. Use a bulk signal and
matching regions for your dataset. Single quotes keep Bash from expanding the
reference to `bias_args`. The runner resolves it after applying overrides.

```bash
cfg=examples/configs
python tools/run_experiment.py "$cfg"/{data,sampler,model,train,run}.yaml \
    "$cfg/inputs/hg38.yaml" "$cfg/inputs/atac_multitask.yaml" \
    --set 'data_config.targets={bulk: /path/to/bulk.bw}' \
    --set model_config.backbone=bpnet --set model_config.task_structure=single \
    --set 'model_config.backbone_args.bpnet=${model_config.bias_args}' \
    --set sampler_config.sampler_type=negative_peak \
    --set sampler_config.sampler_args.background_ratio=1.0 --set run.dir=runs/bias
```

Then set `bias_weights` to the resulting checkpoint.

```bash
cfg=examples/configs
python tools/run_experiment.py "$cfg"/{data,sampler,model,train,run}.yaml \
    "$cfg/inputs/hg38.yaml" "$cfg/inputs/atac_multitask.yaml" \
    --set model_config.bias=frozen \
    --set model_config.bias_weights=runs/bias/fold_0/model.pt \
    --set model_config.bias_logcount_offset=adaptive \
    --set run.dir=runs/pomeranian_calibrated
```

For BPNet or Cherimoya, set `model_config.backbone` to `bpnet` or `cherimoya`.
Use input and output lengths supported by both branches. Omit the offset to skip
calibration, or use `--set model_config.bias_logcount_offset=-0.35` for a fixed shift.
See [how the scalar is fitted](models.md#bias_logcount_offset-calibration).

**Match the pretrained split.** `run.multi` refits the shift for each fold but
uses the same `bias_weights` path for all folds. If the bias model was trained
on this dataset, run each fold separately with the matching test and validation
split and its own `fold_k/model.pt`. A single external checkpoint is appropriate
when its training data are independent of the held-out regions.

## 1. Setup Configuration

Define your genome, data, and sampling strategy. This example assumes you have run `cerberus.download.download_human_reference("tests/data")` and `cerberus.download.download_dataset("tests/data", "mdapca2b_ar")`.

```python
from pathlib import Path
from cerberus.genome import create_genome_config

# Paths (based on download_human_reference and download_dataset defaults)
data_dir = Path("tests/data")
fasta_path = data_dir / "hg38/hg38.fa"
peaks_path = data_dir / "mdapca2b_ar/mdapca2b-ar.narrowPeak.gz"
signal_path = data_dir / "mdapca2b_ar/mdapca2b-ar.bigwig"
blacklist_path = data_dir / "hg38/blacklist.bed"

# 1. Genome Configuration
genome_config = create_genome_config(
    name="hg38",
    fasta_path=fasta_path,
    species="human",
    # Exclude blacklist regions
    exclude_intervals={"blacklist": blacklist_path},
    fold_type="chrom_partition",
    fold_args={"k": 5, "test_fold": 0, "val_fold": 1}
)

# 2. Data Configuration
from cerberus import DataConfig, SamplerConfig, TrainConfig, ModelConfig

data_config = DataConfig(
    inputs={},  # Only sequence input. Can add {"Track": "path.bw" or "path.bed"}
    targets={"AR": signal_path},  # BigWig signal
    input_len=2114,
    output_len=1000,
    output_bin_size=1,
    encoding="ACGT",
    max_jitter=128,
    log_transform=True,
    reverse_complement=True,
    reverse_complement_mode="random",  # use "paired" for explicit forward + RC examples
    use_sequence=True,
    target_scale=1.0,  # Multiplicative scale applied to targets before log transform
)

# 3. Sampler Configuration (Peaks + Negatives)
sampler_config = SamplerConfig(
    sampler_type="peak",
    padded_size=2114,
    sampler_args={
        "intervals_path": peaks_path,
        "background_ratio": 1.0,  # 1:1 ratio of peaks to complexity-matched background
    },
)
```

## 2. Instantiate DataModule

Create the `CerberusDataModule`. This handles multiprocessing and data splitting.

```python
from cerberus import CerberusDataModule

data_module = CerberusDataModule(
    genome_config=genome_config,
    data_config=data_config,
    sampler_config=sampler_config,
    pin_memory=True,            # Auto-disabled on MPS
    persistent_workers=True,    # Faster worker initialization
    multiprocessing_context=None, # e.g. 'spawn' for MPS stability
    seed=42                     # Optional seed for deterministic sampler initialization
)

# Setup datasets (split into train/val/test)
# You can set the batch size and num_workers here
data_module.setup(batch_size=256, num_workers=8)
```

## 3. Train with PyTorch Lightning

You can use the `cerberus.train` module to instantiate the model and start training easily.

```python
import torch.nn as nn
from cerberus import train_single, train_multi
from cerberus.loss import MSEMultinomialLoss
from torchmetrics import MetricCollection, PearsonCorrCoef, MeanSquaredError

# 4. Train Configuration
train_config = TrainConfig(
    batch_size=256,
    max_epochs=100,
    learning_rate=1e-3,
    weight_decay=1e-4,
    patience=10,
    optimizer="adamw",
    scheduler_type="cosine",
    scheduler_args={"warmup_epochs": 5},
    filter_bias_and_bn=True,
    reload_dataloaders_every_n_epochs=0,
    adam_eps=1e-8,           # Use 1e-7 for BPNet-style models (matches TF/Keras default)
    gradient_clip_val=None,  # Set to e.g. 1.0 to clip gradients; None = disabled
)

# 5. Model Configuration
# Uses standard models from cerberus.models or your own importable class path.
# "model_cls", "loss_cls", and "metrics_cls" must be fully-qualified class strings.
# input_len, output_len, output_bin_size are automatically passed from DataConfig.

model_config = ModelConfig(
    name="my_bpnet",
    model_cls="cerberus.models.bpnet.BPNet",
    loss_cls="cerberus.models.bpnet.BPNetLoss",
    # Set alpha="adaptive" to compute the counts loss weight from the training set
    # automatically (alpha = median_total_counts / 10). This balances the profile
    # and counts loss terms at the correct scale for the dataset depth.
    loss_args={"alpha": "adaptive"},
    metrics_cls="cerberus.models.bpnet.BPNetMetricCollection",
    metrics_args={},
    model_args={
        "n_dilated_layers": 8,
        "output_channels": ["AR"],
    },
    count_pseudocount=1.0,  # Additive offset before log-transforming count targets (scaled units)
)

# Option A: Train a Single Model (Single Split)
# Uses the high-level API to handle instantiation and output structure (creates fold_0)
# (test_fold and val_fold are read from fold_args, or can be overridden here)
trainer = train_single(
    genome_config=genome_config,
    data_config=data_config,
    sampler_config=sampler_config,
    model_config=model_config,
    train_config=train_config,
    num_workers=8,
    in_memory=False,
    precision="16-mixed",      # Enable Mixed Precision
    matmul_precision="high",   # TensorFloat-32 on Ampere+
    root_dir="logs/single_run",
    run_test=True,             # Evaluate on test fold after training (uses best ckpt)
    accelerator="gpu",
    devices=1
)

# Option B: Cross-Validation Training (Multi-Fold)
# Trains k models (where k is defined in genome_config), each with a different test fold.
trainers = train_multi(
    genome_config=genome_config,
    data_config=data_config,
    sampler_config=sampler_config,
    model_config=model_config,
    train_config=train_config,
    num_workers=8,
    precision="16-mixed",
    matmul_precision="high",
    root_dir="logs/cross_val", # Models saved in logs/cross_val/fold_0, fold_1, etc.
    run_test=True,             # Evaluate on test fold after each fold's training
    accelerator="gpu",
    devices=1
)
```

### Output Files

After training, each fold directory (`fold_0/`, `fold_1/`, …) contains:

| File | Description |
|------|-------------|
| `model.pt` | Best checkpoint weights as a plain `state_dict` — load without PyTorch Lightning |
| `last.ckpt` | Last epoch checkpoint (useful for inspecting final weights) |
| `checkpoint-epoch=XX-val_loss=Y.ckpt` | Best checkpoint (lowest `val_loss`) |
| `plots/val_count_scatter_epoch_NNN.png` | Per-epoch scatter of predicted vs. true log-counts |
| `lightning_logs/version_0/hparams.yaml` | All configs (model, data, genome, sampler, train) as YAML |
| `lightning_logs/version_0/metrics.csv` | Per-step and per-epoch scalar metrics |

To load `model.pt` for inference without Lightning:
```python
import torch
from cerberus.models.bpnet import BPNet

model = BPNet(...)
model.load_state_dict(torch.load("logs/single_run/fold_0/model.pt", map_location="cpu"))
model.eval()
```

### Logging

Cerberus automatically logs all configurations (`genome_config`, `data_config`, `sampler_config`, `model_config`, `train_config`) to `lightning_logs/version_{#}/hparams.yaml` via Lightning's `save_hyperparameters`. This is the authoritative config file used by `ModelEnsemble` for inference.

### Multitask correlation scopes

For scalar multitask predictions arranged as `(regions, tasks)`, Cerberus
provides separate metrics for within-task and pooled evaluation:

```python
import torch
from cerberus import FlattenedPearsonCorrCoef, PerTaskPearsonCorrCoef

predictions = torch.rand(100, 7)
targets = torch.rand(100, 7)

per_task_metric = PerTaskPearsonCorrCoef(
    num_tasks=7,
    log1p_multiplier=1000.0,
)
flattened_metric = FlattenedPearsonCorrCoef(log1p_multiplier=1000.0)

per_task_metric.update(predictions, targets)
flattened_metric.update(predictions, targets)

per_task_r = per_task_metric.compute()       # shape: (7,)
mean_per_task_r = torch.nanmean(per_task_r)  # one equally weighted summary
flattened_r = flattened_metric.compute()     # one correlation over 100 * 7 pairs
```

`PerTaskPearsonCorrCoef` measures region ranking independently within each
task. `FlattenedPearsonCorrCoef` also reflects between-task scale differences,
so it can be much higher than the mean per-task correlation; report both when
comparing multitask models. `FlattenedConcordanceCorrCoef` provides the same
pooled scope for concordance correlation. All three metrics stream across
batches, synchronize their states under distributed evaluation, and return
`NaN` for a constant task or an undefined pooled correlation.

The per-task result is a vector whose entries retain input-column order. When
logging it through Lightning, expand it into task-named scalar entries rather
than passing the vector directly to `log_dict`.

## Manual Usage (PyTorch Dataset)

If you aren't using Lightning, you can use `CerberusDataset` directly.

```python
from cerberus import CerberusDataset
from torch.utils.data import DataLoader

dataset = CerberusDataset(
    genome_config=genome_config,
    data_config=data_config,
    sampler_config=sampler_config,
    seed=42  # Optional seed for deterministic interval selection
)

# Access a single item
item = dataset[0]
print(item['inputs'].shape)   # (4, 2114) -> Sequence (one-hot)
print(item['targets'].shape)  # (1, 1000) -> Signal
print(item['intervals'])      # "chr1:1000-3114(+)" -> genomic interval string
print(item['interval_source']) # e.g. "IntervalSampler" (peak) or "ComplexityMatchedSampler" (background)

# Create DataLoader
loader = DataLoader(dataset, batch_size=32, shuffle=True)
```

## Reproducibility and Seeding

Ensuring reproducibility in training runs involves two levels of randomness control:

1.  **Global Randomness (Model & Shuffling)**:
    Use `pl.seed_everything(seed)` at the start of your script. This sets the seed for:
    -   Model weight initialization (`torch`).
    -   Data shuffling order in DataLoaders (`random`, `numpy`).
    -   Transformations in workers (`CerberusDataModule` handles worker seeding).

    ```python
    import pytorch_lightning as pl
    pl.seed_everything(42)
    ```

2.  **Dataset Composition (Samplers)**:
    Some samplers, specifically `RandomSampler` and `ComplexityMatchedSampler`, perform random selection logic (e.g., choosing 10,000 random intervals from the whole genome). To ensure that the **same set of intervals** is selected across different runs, you must provide a seed to the `CerberusDataModule` or `CerberusDataset` at run-time.

    ```python
    # Ensure the sampler picks the same random intervals every time
    data_module = CerberusDataModule(..., seed=42)
    ```

    This seed is passed down to `create_sampler`, which initializes the samplers deterministically. For complex samplers like `MultiSampler`, the seed is propagated to all sub-samplers (e.g., seed, seed+1, seed+2) to ensure the entire sampling tree is deterministic.

## Examples

The `examples/` directory contains ready-to-run shell scripts covering all model × dataset combinations. Each script defines dataset-specific variables at the top and forwards any extra arguments to the underlying tool.

| Script | Model | Dataset |
|---|---|---|
| `examples/chip_ar_mdapca2b_bpnet.sh` | BPNet | MDA-PCA-2b AR (auto-downloaded) |
| `examples/chip_ar_mdapca2b_pomeranian.sh` | Pomeranian | MDA-PCA-2b AR (auto-downloaded) |
| `examples/chip_ar_mdapca2b_gopher.sh` | Gopher | MDA-PCA-2b AR (auto-downloaded) |
| `examples/chip_prox1_tc32_bpnet.sh` | BPNet | TC32 PROX1 (local paths) |
| `examples/chip_prox1_tc32_pomeranian.sh` | Pomeranian | TC32 PROX1 (local paths) |
| `examples/chip_prox1_tc32_gopher.sh` | Gopher | TC32 PROX1 (local paths) |
| `examples/scatac_kidney_pseudobulk.sh` | — | Kidney scATAC-seq pseudobulk BigWigs + peaks |
| `examples/scatac_kidney_dalmatian.sh` | Dalmatian | Kidney scATAC-seq pseudobulk (bulk, all cell types) |

```bash
# Run single-fold training (default)
bash examples/chip_ar_mdapca2b_bpnet.sh

# Run multi-fold cross-validation
bash examples/chip_ar_mdapca2b_pomeranian.sh --multi

# Use PomeranianK5 variant
bash examples/chip_ar_mdapca2b_pomeranian.sh --k5
```

The `notebooks/` directory contains lower-level walkthroughs:

*   `notebooks/cerberus_basics.py`: A step-by-step walkthrough of the library components (Configuration, Samplers, Datasets, Transforms).
*   `notebooks/baseline_cnn_train.py`: A complete training example using the `GlobalProfileCNN` model to predict BigWig tracks from DNA sequence.

## The model-specific training scripts

The entry at the top of this page runs an experiment from one configuration, and it is the
path to use. The model-specific scripts in `tools/` came first: one per model, each with its
own flags, and they still work for quick training on custom data. All accept any BigWig
signal and BED/narrowPeak file and share the same CLI structure. What a configuration gives
that they do not: the record of what was asked (`<stage>.yaml`), the component comparison
(`cerberus.components`, `tools/compare_runs.py`), the preprocess, evaluate and interpret
stages around training, and the checks the entry runs before anything starts.

### Selecting and resuming folds

`cerberus.fold_pairs(k)` returns the test and validation indices used by
`run.multi`. With three folds these are `(0, 1)`, `(1, 2)` and `(2, 0)`.
ChromBPNet computes its optional bias offset on the negative training
regions of each split. Each differential trainer reads the matching
Phase 1 checkpoint for that split. A single `--phase1-model` cannot be
shared across a multi-fold run.

Differential BPNet checks the weights it will actually use. With
`--skip-phase1` it checks Phase 1 before fitting Phase 2. With
`--skip-phase2 --interpret` it checks Phase 2 before interpretation.
Every requested test fold, validation fold and partition must match before
the first fold runs. Multi-fold reuse requires metadata for every model.
A standalone single-fold model without metadata requires both condition
names and the original architecture settings. Its split cannot be verified.
The tool warns about this before using the weights.
Older hparams can identify partition settings but cannot prove the
original contents of a BED that was subsequently replaced.

Use `--set run.train.resume=true` to continue from the newest `last.ckpt`
of each interrupted fold. A fresh fold can start from scratch. A completed
fold with its checkpoint is skipped when its recorded epoch budget covers
the current request. Each new `model.pt` has a sibling `model.json`
recording the completed Lightning version and genome partition. If a run
finished at 10 epochs, was extended to 50 and stopped at 20, the old
export does not mark the new version as complete. A completed early stop
at the requested budget remains complete. For older runs without a
version record the exporter timestamp is checked against `last.ckpt`.
A directory containing only `model.pt` cannot resume.
Restore the Lightning checkpoint or choose another `run.dir`. The run
lists a fold in `ensemble_metadata.yaml` after its weights are exported.

With the default checkpoint policy, each completed epoch updates
`last.ckpt`, including epochs with a worse validation score. Resume starts
at the next epoch. Keep the fold's earlier checkpoint directories with the
run. A new log version can still point to the best checkpoint of an earlier
version. Both `run_test` and `model.pt` use the best score across the
continuation, according to `checkpoint_monitor` and `checkpoint_mode`.
For example, if the minimum loss was at epoch 0 and training stopped after
epoch 2, resume starts at epoch 3 and keeps epoch 0 until the loss improves.
If the final checkpoint was saved just before an interruption, a retry
can publish the weights without running another epoch. The completion
record keeps the version that wrote the checkpoint, so another resume
skips the completed fold. A user-supplied Lightning `ModelCheckpoint`
controls its own save policy. If it saves only the best checkpoint,
pass that path explicitly to resume. `fast_dev_run` skips checkpoint writes.

Before skipping or continuing a fold, the runner and Python training API call
`cerberus.check_resume_config(path, config, seed, *, accumulate_grad_batches=1)`.
The same checks apply to automatic resume and explicit checkpoints. Keep the
split, seed, model, optimizer, gradient accumulation, targets and sampler fixed.
To change these, start a new run with `model_config.pretrained`.

Each new Lightning checkpoint stores the partition fingerprint and original
settings in `cerberus_resume`, even before the first export. Training inputs,
including target tracks and sampler BEDs, are checked with
`cerberus.input_revisions(paths)` by resolved path, size and modification
time in nanoseconds. This detects ordinary in-place edits
but cannot distinguish replacements preserving all three values. The fold
BED is checked by content. A separate `--regions` BED can change at evaluation.

You can increase `train_config.max_epochs`. For a timm cosine schedule whose
`scheduler_args.num_epochs` follows that budget, the first resumed update
uses the learning rate at the restored epoch or step on the **new** curve.
Completed epochs are left intact. With an unchanged budget the saved
scheduler state is restored. Keep other scheduler arguments fixed.

For older checkpoints, a matching `model.json` can establish the partition
for its Lightning version. Chromosome partitions can also be reconstructed
from saved chromosome sizes and fold settings. Resume refuses an old BED
partition without evidence of the original file. Older checkpoints cannot
independently establish missing input revisions, seed or unresolved model settings.

Use `cerberus.load_fold_config(Path("runs/demo/fold_0"))` to read the
configuration of the exported weights during an extension. The runner
reads each stage's new hand-offs with `cerberus.read_experiment_files`,
merges them into the in-memory record and reapplies CLI overrides.
An earlier hand-off can be moved after it was consumed without changing
later stages. The runner still checks the task names, run settings and seed.

### Choosing the fold partition

Every `tools/train_*.py` script that builds its folds from the command line
takes the same fold-partition flags, with the same names and defaults as
`tools/scatac_normalize_pseudobulk.py`: the single-task tools (`train_bpnet.py`,
`train_asap.py`, `train_gopher.py`, `train_biasnet.py`, `train_dalmatian.py`,
`train_pomeranian.py`, `train_chrombpnet.py`, `train_chrombpnet_bias.py`) and the
multi-task ones (`train_chrombpnet_multitask.py`, `train_dalmatian_multitask.py`,
`train_multitask_differential_bpnet.py`,
`train_chrombpnet_multitask_differential_parallel.py`). These tools share
`tools/_fold_cli.py`. `train_chrombpnet_multitask_differential.py` reads its
folds from the Phase 1 run it fine-tunes.

| Flag | Default | Meaning |
|---|---|---|
| `--fold-type` | `chrom_partition` | `chrom_partition` (whole chromosomes) or `bed_partition` (region-level) |
| `--num-folds` | 5 | Number of folds |
| `--fold-bed` | none | 4-column fold BED for `bed_partition` (e.g. `cerberus.fold_bed_path("human")`) |
| `--test-fold` / `--val-fold` | 0 / next after test | Held-out folds. Validation wraps to 0. |

Training and training-only normalization use `cerberus.resolve_folds`. With three folds, `--test-fold 1`
selects validation fold 2. Passing `--val-fold 0` explicitly selects fold 0.
With more than one fold, equal test and validation indices are rejected
before training or interpretation. Multi-fold mode rotates all pairs.
Phase 2 plots read only the log version that published the fold's weights.
Shared post-training files are written by global rank zero.

Region-level folds (AlphaGenome FOLD_1, Borzoi) need `bed_partition`:

```bash
python tools/train_chrombpnet_multitask.py \
    --targets-json targets.json \
    --pretrained-bias models/chrombpnet_bias/single-fold/fold_0/model.pt \
    --fold-type bed_partition --fold-bed sequences_human.bed.gz \
    --num-folds 8 --val-fold 3 --test-fold 4 \
    --output-dir models/chrombpnet_multitask
```

Pass the same fold arguments to the normalizer and the trainer. After a
normalization overwrite, use the new [training fragment](preprocessing.md)
or rerun `prepare_multitask`. A saved training configuration keeps the
original fit ID. Changing the target scale does not change that ID.

A single-fold run trains with `--test-fold` and `--val-fold` held out. With
`--multi` the tool trains one model per fold (`--num-folds` of them), each with
its own test and validation fold, so the two flags do not choose the folds that
are trained.

*   `tools/train_bpnet.py`: Train a BPNet model.
    ```bash
    # Standard BPNet (2114bp -> 1000bp, canonical chrombpnet-pytorch settings)
    python tools/train_bpnet.py --bigwig signal.bw --peaks regions.bed --output-dir models/my_bpnet

    # BPNet1024 variant (2112bp -> 1024bp, comparable I/O to Pomeranian)
    python tools/train_bpnet.py --bigwig signal.bw --peaks regions.bed --output-dir models/my_bpnet --1024

    # Standalone ChromBPNet accessibility-sized BPNet
    python tools/train_bpnet.py --bigwig signal.bw --peaks regions.bed --output-dir models/my_bpnet \
        --filters 512 --n-layers 8 --conv-kernel-size 21 --dil-kernel-size 3 \
        --profile-kernel-size 75 --residual-architecture residual_post-activation_conv

    # Multi-fold cross-validation
    python tools/train_bpnet.py --bigwig signal.bw --peaks regions.bed --output-dir models/my_bpnet --multi
    ```

*   `tools/train_pomeranian.py`: Train a Pomeranian model (2112bp → 1024bp).
    ```bash
    # Default Pomeranian (Kernel=9)
    python tools/train_pomeranian.py --bigwig signal.bw --peaks regions.bed --output-dir models/my_pomeranian

    # PomeranianK5 variant (Kernel=5)
    python tools/train_pomeranian.py --bigwig signal.bw --peaks regions.bed --output-dir models/my_pomeranian --k5

    # Customized training
    python tools/train_pomeranian.py --bigwig signal.bw --peaks regions.bed --output-dir models/my_pomeranian \
        --learning-rate 0.001 --patience 15 --background-ratio 2.0
    ```

*   `tools/train_gopher.py`: Train a Gopher (GlobalProfileCNN) model (2048bp → 1024bp at 4bp resolution).
    ```bash
    # Standard Gopher
    python tools/train_gopher.py --bigwig signal.bw --peaks regions.bed --output-dir models/my_gopher

    # Custom bottleneck size
    python tools/train_gopher.py --bigwig signal.bw --peaks regions.bed --output-dir models/my_gopher \
        --bottleneck-channels 16

    # Multi-fold cross-validation
    python tools/train_gopher.py --bigwig signal.bw --peaks regions.bed --output-dir models/my_gopher --multi
    ```

*   `tools/train_dalmatian.py`: Train a Dalmatian model (2112bp → 1024bp, bias-factorized).
    ```bash
    # Default Dalmatian (MSE base loss)
    python tools/train_dalmatian.py --bigwig signal.bw --peaks regions.bed --output-dir models/my_dalmatian

    # Poisson base loss
    python tools/train_dalmatian.py --bigwig signal.bw --peaks regions.bed --output-dir models/my_dalmatian --base-loss poisson

    # Customized training
    python tools/train_dalmatian.py --bigwig signal.bw --peaks regions.bed --output-dir models/my_dalmatian \
        --signal-filters 128 --bias-weight 2.0
    ```

*   `tools/train_asap.py`: Train an ASAP (ConvNeXtDCNN) model (2048bp → 512 bins at 4bp resolution).
    ```bash
    python tools/train_asap.py --bigwig signal.bw --peaks regions.bed --output-dir models/my_asap

    python tools/train_asap.py --bigwig signal.bw --peaks regions.bed --output-dir models/my_asap --multi
    ```

*   `tools/train_biasnet.py`: Train a standalone BiasNet (lightweight Conv1d + ReLU stack, fully DeepLIFT/DeepSHAP compatible) on non-peak regions for Tn5 enzymatic bias modelling.
    ```bash
    python tools/train_biasnet.py --bigwig signal.bw --peaks regions.bed --output-dir models/my_bias_model
    ```

*   `tools/train_dalmatian_multitask.py`: Train a multi-task Dalmatian on multiple BigWig targets via a `targets.json` mapping channel names to `{bigwig, peaks}` pairs (e.g. cell-type pseudobulk tracks). `--shared-bias` gives BiasNet a single sequence-bias channel shared across all targets.
    ```bash
    python tools/train_dalmatian_multitask.py \
        --targets-json targets.json --peaks merged_peaks.bed \
        --output-dir models/multitask --shared-bias \
        --pretrained-bias bias_model.pt --freeze-bias
    ```

*   `tools/train_chrombpnet_bias.py`: ChromBPNet stage 1 — train the small BPNet bias branch on non-peak background regions. See [ChromBPNet](models.md#chrombpnet) for the architecture and reference-equivalent settings.
    ```bash
    python tools/train_chrombpnet_bias.py --bigwig signal.bw --peaks regions.bed --output-dir models/chrombpnet_bias
    ```

*   `tools/train_chrombpnet.py` loads and freezes the stage-1 bias checkpoint. `--adjust-bias-logcounts` uses the same training-fold estimator as `bias_logcount_offset: adaptive`. `--adjust-bias-max-batches` limits the pass. Training exports an accessibility-only `chrombpnet_wo_bias.pt` next to each `model.pt`.
    ```bash
    python tools/train_chrombpnet.py \
        --bigwig signal.bw --peaks regions.bed \
        --pretrained-bias models/chrombpnet_bias/single-fold/fold_0/model.pt \
        --adjust-bias-logcounts --output-dir models/chrombpnet
    ```

*   `tools/train_chrombpnet_multitask.py`: Multi-task ChromBPNet stage 2 — loads a single-channel ChromBPNet bias checkpoint and broadcasts it across N task-specific accessibility heads via [MultitaskChromBPNet](models.md#multitaskchrombpnet). Per-task BigWig and peak paths come from `targets.json`. The [multi-task input step](preprocessing.md#multi-task-bigwigs-and-peak-sets) merges peaks once for sampling. Pass `--peaks` to reuse a shared BED.
    ```bash
    python tools/train_chrombpnet_multitask.py \
        --targets-json targets.json \
        --pretrained-bias models/chrombpnet_bias/single-fold/fold_0/model.pt \
        --output-dir models/chrombpnet_multitask
    ```
    Architecture/training-contract ablations are independent flags: use
    `--accessibility-batch-norm --accessibility-stem-activation gelu` for the
    normalization/stem-activation condition,
    `--accessibility-stem-dropout 0.1 --accessibility-dropout 0.1 --accessibility-l2 1e-5`
    for dropout plus convolution-only L2, or
    `--reverse-complement-mode paired` for explicit two-strand presentation.
    Run those conditions separately when attributing an effect.
    With the default multinomial-MSE objective, add
    `--cosine-weight VALUE` to supervise the direction of the per-task linear
    count vector. A value of zero preserves the original objective exactly;
    positive values select `MultitaskBPNetCosineLoss` and log
    `train_cosine_loss` / `val_cosine_loss`.
    To couple direction supervision to the current weighted count error, use
    `--dynamic-cosine-scale VALUE`. With the default
    `--count-anchor-weight 1`, this trains
    `profile + alpha*count_MSE + VALUE*alpha*count_MSE*(1-cosine)`.
    Set `--count-anchor-weight 0` for the DeepPBMC-style product
    `profile + VALUE*alpha*count_MSE*(1-cosine)`. These dynamic options select
    `MultitaskBPNetDynamicCosineLoss` and log the weighted count loss, dynamic
    cosine coefficient, and weighted dynamic cosine term separately.
    The cosine term reads linear counts back through `exp(log_counts)`,
    whose exponent is capped at `MAX_COUNT_LOG_EXPONENT = 30` so that a
    count head overshooting early in training cannot overflow float32 into
    NaN. Pass `--gradient-clip-val VALUE` to additionally cap the gradient
    norm; omitting it leaves gradients unclipped, which is the default
    contract.
    For Method 1, pass `--one-vs-rest-differential` together with a relative
    `--differential-weight` (and optionally
    `--differential-huber-delta`). This preserves the absolute objective,
    computes OVR contrasts within the loss, and leaves the model output and
    `model.pt` schema unchanged. OVR evaluation and attribution do not require
    this training option.
    To train a soft condition-classification target instead, pass
    `--softmax-kl-weight VALUE` and optionally
    `--softmax-temperature TEMPERATURE`. This keeps the same absolute
    profile/count objective and applies KL divergence between softmax-normalized
    observed and predicted log-counts across tasks. Temperature one learns the
    pseudocount-adjusted condition proportions directly. The KL weight is
    relative to `alpha`, and this objective is mutually exclusive with cosine
    and one-versus-rest auxiliary losses.
    To remove profile supervision and use CREsted's exact peak-regression
    objective on the model's mean-count predictions, pass
    `--loss crested-cosine-mse --crested-max-weight VALUE`. The default `100`
    matches CREsted-style specificity fine-tuning; use `1` for base training.

*   `tools/train_chrombpnet_multitask_differential.py`: Phase-2 differential fine-tuning for an existing multi-task ChromBPNet. Reloads the phase-1 accessibility branch as trainable, keeps the bias frozen, and supervises the `delta_count_pseudocount`-shrunk predicted log fold-change between `cond_b` and `cond_a` against the inline-derived per-peak target log fold-change, using `DifferentialCountLoss`. Pseudocount is derived from training data by default (data-driven noise floor); override with `--phase2-pseudocount-override`.
    ```bash
    python tools/train_chrombpnet_multitask_differential.py \
        --phase1-checkpoint-dir models/chrombpnet_multitask/single-fold \
        --cond-a-idx 0 --cond-b-idx 1 \
        --output-dir models/chrombpnet_multitask_diff
    ```

*   `tools/train_chrombpnet_multitask_differential_parallel.py`: From-scratch multi-task ChromBPNet training that keeps the absolute per-channel profile/count objective and adds a parallel differential log-count term (via `MultitaskBPNetJointDifferentialLoss` / `JointBPNetMetricCollection`). The counterpart to the phase-2-only `train_chrombpnet_multitask_differential.py`.

*   `tools/train_multitask_differential_bpnet.py`: Two-phase shared-trunk training for two-condition differential accessibility. See the [Two-phase multitask-differential training](#two-phase-multitask-differential-training) section below for the workflow.
    ```bash
    python tools/train_multitask_differential_bpnet.py \
        --bigwig-a LNCAP.rpm.bw --peaks-a LNCAP-macs2.bed.gz \
        --bigwig-b 22Rv1.rpm.bw --peaks-b 22Rv1-macs2.bed.gz \
        --name-a LNCAP --name-b 22Rv1 \
        --output-dir models/foxa1_differential --stable --interpret
    ```

All tools support `--multi` (cross-validation), `--seed` (sampler seed), `--precision` (`bf16`/`mps`/`full`), `--accelerator`, `--devices`, and `--fasta`/`--blacklist`/`--gaps` for custom genome references. Key default differences reflect each model's canonical training recipe:

| Flag | `train_bpnet.py` | `train_pomeranian.py` | `train_dalmatian.py` | `train_gopher.py` | `train_asap.py` |
|---|---|---|---|---|---|
| `--optimizer` | `adam` | `adamw` | `adamw` | `adamw` | `adamw` |
| `--learning-rate` | `1e-3` | `5e-4` | `1e-3` | `1e-3` | `1e-3` |
| `--weight-decay` | `0.0` | `0.01` | `1e-4` | `0.01` | `0.01` |
| `--scheduler-type` | `default` (constant) | `cosine` | `default` (constant) | `cosine` | `cosine` |
| `--precision` | `full` | `bf16` | `bf16` | `bf16` | `bf16` |
| `--input-len` | `2114` | `2112` | `2112` | `2048` | `2048` |
| `--output-len` | `1000` | `1024` | `1024` | `1024` | `2048` |
| `--output-bin-size` | `1` | `1` | `1` | `4` | `4` |
| Loss | `adaptive` (BPNetLoss) | `adaptive` (BPNetLoss) | `mse` (DalmatianLoss) | — (ProfilePoissonNLLLoss) | — (ProfilePoissonNLLLoss) |

## Two-phase multitask-differential training

`tools/train_multitask_differential_bpnet.py` trains a [MultitaskBPNet](models.md#multitaskbpnet) on two conditions in two phases, following the recipe from bpAI-TAC (Chandra et al. 2025) and Naqvi et al. 2025:

- **Phase 1 — multi-task absolute model.** Jointly trains a shared BPNet trunk on condition A and condition B with `MultitaskBPNetLoss` (per-condition profile + count heads). The trunk learns sequence features that matter for *both* conditions, not the confound of separately-trained solo models.
- **Phase 2 — differential fine-tuning.** Reloads the Phase 1 checkpoint via `ModelConfig.pretrained=[PretrainedConfig(...)]` and fine-tunes with `DifferentialCountLoss`, which supervises the `delta_count_pseudocount`-shrunk predicted fold-change against the per-peak natural-log fold-change derived inline from the two-channel targets tensor. No offline precompute, no external log-fold-change table.
- **Optional interpretation.** With `--interpret`, runs DeepLIFTSHAP on the fine-tuned model through `AttributionTarget(reduction="delta_log_counts", channels=(a_idx, b_idx))` and pipes the result into TF-MoDISco.

Both phases run on the standard `train_single` / `train_multi` pipeline. The companion library primitives are [MultitaskBPNet](models.md#multitaskbpnet), [MultitaskBPNetLoss](models.md#loss-multitaskbpnetloss), and [DifferentialCountLoss](models.md#differentialcountloss).

Both phases and interpretation read the same regions. Give `--peaks-a` and
`--peaks-b` to build a [consensus with summit positions](preprocessing.md#multi-task-bigwigs-and-peak-sets),
or `--peaks shared.bed` to reuse an existing set unchanged.

Signal tracks are sorted by name. For `--name-a LNCAP --name-b 22Rv1`
the channel order is `[22Rv1, LNCAP]`. Loss, metrics and attribution all
use channel 0 minus channel 1. In multi-fold mode, interpretation reads
the test peaks of each model and writes `interpretation/fold_<i>/`.

The original DeepLIFT-SHAP reference (`--dls-reference blocks`) permutes
non-overlapping two-base blocks. Use `--dls-reference dinucleotide` to
preserve the counts of all adjacent pairs with the shared reference generator.

Phase 2 logs differential metrics via `DifferentialBPNetMetricCollection`: `mse_delta_log_counts`, `rmse_delta_log_counts`, and `pearson_delta_log_counts`. These score predictions in the same space `DifferentialCountLoss` optimises (the per-peak log fold-change), not the absolute log-counts. The val-end scatter is emitted as `val_delta_log_counts_scatter_epoch_NNN.png` accordingly.

Both differential trainers use the same B minus A channel indices for loss
and metrics. By default each fold estimates its own pseudocount from the
training split. `--phase2-pseudocount-quantile` (default `0.10`) and
`--phase2-pseudocount-samples` (default `2000`) control that estimate.
`--phase2-pseudocount-override` sets a fixed value in scaled units.
An explicit `0` skips estimation too.

For `--skip-phase2 --interpret`, the saved Phase 2 model determines its
architecture, window sizes and default contrast. If A was `LNCAP` and B
was `22Rv1`, omitting the names still reads `22Rv1 − LNCAP`, even though
the saved channels are sorted. Supply both saved labels in reverse order
to reverse the contrast. Unknown labels and inconsistent directions across
folds stop the run before interpretation. Reusing Phase 1 alone infers
omitted names from the original BigWig paths. If the paths changed, give
both names explicitly and keep each track paired with its label.
A known Phase 1 file cannot be assigned to the other head. To reverse
the Phase 2 training contrast, swap both names and their input tracks.

```bash
# Single-fold two-condition training + interpretation in one call.
python tools/train_multitask_differential_bpnet.py \
    --bigwig-a LNCAP.rpm.bw --peaks-a LNCAP-macs2.bed.gz \
    --bigwig-b 22Rv1.rpm.bw --peaks-b 22Rv1-macs2.bed.gz \
    --name-a LNCAP --name-b 22Rv1 \
    --output-dir models/foxa1_differential \
    --stable --interpret
```

Output layout:
```
models/foxa1_differential/
├── merged_peaks.<hash>.narrowPeak.bed  # or .bed for plain BED inputs, omitted with --peaks
├── phase1/single-fold/         # standard train_single output
│   └── fold_.../model.pt       # Phase 1 weights
├── phase2/single-fold/         # standard train_single output
│   └── fold_.../model.pt       # Phase 2 fine-tuned weights
└── interpretation/             # only with --interpret
    ├── ohe.npz, attr.npz
    ├── modisco_results.h5
    └── report/
```

Key flags (see `--help` for the full list):

| Flag | Purpose |
|---|---|
| `--peaks` | Shared BED or narrowPeak, takes precedence over both per-condition files |
| `--bigwig-a` / `--peaks-a` / `--name-a` | Condition A inputs and label |
| `--bigwig-b` / `--peaks-b` / `--name-b` | Condition B inputs and label |
| `--stable` | Phase 1 stable-mode overrides (AdamW + cosine + weight-norm + GELU) |
| `--multi` | Use each Phase 1 fold for its matching Phase 2 fit and interpretation |
| `--skip-phase1 --phase1-dir <path>` | Reuse an existing Phase 1 output |
| `--skip-phase2` | Train Phase 1 only. With `--interpret`, read the existing Phase 2 model without retraining either phase. |
| `--count-pseudocount` / `--pseudocount-reads` | Phase 1 pseudocount for `MultitaskBPNetLoss` (`log(count + pc)`-style offset, scaled units). Phase 2 derives its own noise-floor pseudocount from training data — see `--phase2-pseudocount-quantile` / `--phase2-pseudocount-override` |
| `--phase2-pseudocount-override` | Bypass the data-derived Phase 2 noise-floor and pass an explicit scaled pseudocount to `DifferentialCountLoss` |
| `--interpret` | Run DeepLIFTSHAP + TF-MoDISco on the Phase 2 model |

The Phase 2 loss derives the per-peak log fold-change inline from the `(B, N, L)` targets tensor, so no `--diff-pseudocount` or external log-fold-change file is required — for external-labels support see `docs/internal/differential_workflow_redesign.md` §13.

## scATAC-seq Pseudobulk Tools

The `tools/scatac_pseudobulk.py` script generates per-cell-type pseudobulk BigWig coverage tracks and calls peaks from scATAC-seq fragment files using SnapATAC2. The output BigWig and narrowPeak files can be used directly as cerberus training targets and peak-based sampler intervals.

```bash
# Basic: per-cell-type BigWigs
python tools/scatac_pseudobulk.py \
    fragments.tsv.bgz gene_activity.h5ad output_dir/ \
    --genome hg38 --groupby cell_type

# Full pipeline: BigWigs + peaks + merged peak set
python tools/scatac_pseudobulk.py \
    fragments.tsv.bgz gene_activity.h5ad output_dir/ \
    --genome hg38 --groupby cell_type \
    --call-peaks --n-jobs 8

# Several samples, cell labels in a table, blacklisted regions left out
python tools/scatac_pseudobulk.py \
    sampleA.fragments.tsv.gz sampleB.fragments.tsv.gz cells.tsv output_dir/ \
    --genome hg38 --groupby cell_type \
    --blacklist hg38-blacklist.bed \
    --barcode-format "{barcode}___sampleA" "{barcode}___sampleB"
```

**Cell metadata.** The second argument is an AnnData `.h5ad` (cell IDs in
`obs_names`) or a tab-separated table with a header and the cell IDs in the
first column (`.csv` for commas, `.gz` allowed). `--groupby` names the column
with the group label.

**Several fragment files.** Give one fragment file per sample or run before the
metadata argument. The same barcode string can name different cells in
different files, so `--barcode-format` says how a barcode in each file appears
as a cell ID in the metadata, with a `{barcode}` placeholder: one format for
all files, or one per file in the same order. Each file is imported with only
the metadata cells that fit its format, and cells are pooled across files by
group label. The default `{barcode}` uses the barcode itself as the cell ID.

**Blacklist.** `--blacklist` takes a BED file of regions to leave out when the
BigWigs are written and when peaks are called. With `insertion` counting each
cut site inside a blacklisted region is dropped and the rest of the fragment is
kept; with `fragment` counting SnapATAC2 drops every fragment that overlaps a
blacklisted region. Doing this at track-building time keeps blacklist
artifacts out of the BigWig totals that `tools/scatac_normalize_pseudobulk.py`
uses as library sizes. Training also skips windows that overlap excluded
intervals, so this option changes the tracks and their totals, not which
windows are trained on.

**Tn5 shift.** 10x-style fragment files are already shifted +4/−5. The default
`--shift-right 1` moves the right cut site one base so that both cuts of a
Tn5 insertion fall on the same base (+4/−4); `--no-shift` keeps the file's
coordinates.

**Reruns.** Without `--overwrite`, a rerun skips the stages whose outputs
already exist and reuses the fragments imported by an earlier run
(`_snap_fragments.h5ad` for one fragment file whose barcodes are the cell IDs,
otherwise `_snap_fragments.h5ads` and `_snap_fragments/`). The cells are
labelled from the metadata given to each run, so a new `--groupby` column or
edited labels need no new import. A rerun stops with an error if the reused
fragments hold cells that the metadata no longer lists. Changes to what is
imported (fragment files, `--barcode-format`, shifts, `--min-num-fragments`)
need `--overwrite`.

Key options:

| Flag | Description |
|---|---|
| `--genome` | Built-in genome (hg38, hg19, mm10, mm39) or use `--chrom-sizes` for custom |
| `--groupby` | obs column to group cells by (default: `cell_type`) |
| `--barcode-format` | Cell ID of a fragment-file barcode, e.g. `{barcode}___sampleA`; one for all files or one per file (default: `{barcode}`) |
| `--blacklist` | BED of regions to leave out of the BigWigs and of peak calling (default: none) |
| `--shift-left` / `--shift-right` / `--no-shift` | Extra Tn5 shift on top of the fragment file's own (default: right +1) |
| `--call-peaks` | Call peaks with MACS3 after BigWig generation |
| `--bulk-peaks` | Also call bulk (all-cells) peaks with MACS3 (slow, off by default) |
| `--no-merge` | Disable merging per-group peaks into `bulk_merge.narrowPeak.bed.gz` |
| `--overwrite` | Import the fragments again and re-generate all outputs even if they already exist |
| `--counting-strategy` | `insertion` (Tn5 cut sites), `fragment`, or `paired-insertion` |
| `--normalization` | `raw`, `CPM`, `RPKM`, or `BPM` |
| `--n-jobs` | Total concurrent thread/process budget (default: max(4, cpu_count//2)) |
| `--sequential` | Disable parallel stage overlap |

Output layout (all files in `output_dir/`):

```
cell_type_A.bw                       # per-group BigWig
cell_type_A.narrowPeak.bed.gz        # per-group peaks (with --call-peaks)
cell_type_A.narrowPeak.bed.gz.tbi
...
bulk.bw                              # bulk (all-cells) BigWig (always)
bulk_call.narrowPeak.bed.gz          # with --bulk-peaks --call-peaks
bulk_merge.narrowPeak.bed.gz         # consensus of the selected groups (with --call-peaks)
bulk_merge.inputs.json               # peak files and revisions used for that consensus
```

See `examples/scatac_kidney_pseudobulk.sh` for a complete example using the kidney scATAC-seq dataset.

## Visualization Tools

### Training Curves

`tools/plot_training_results.py` parses Lightning CSVLogger `metrics.csv` files and generates training curve plots.

```bash
python tools/plot_training_results.py path/to/run_dir
```

Automatically generates plots for all available metrics: loss, profile Pearson, profile MSE, log counts MSE, log counts Pearson, profile loss, count loss, and Dalmatian-specific recon/bias loss. Outputs PNG files (300 dpi) to a `plots/` subdirectory next to each `metrics.csv`.

### BiasNet ISM

`tools/plot_biasnet_ism.py` computes in-silico mutagenesis (ISM) for BiasNet models and generates IC logo + heatmap plots revealing learned sequence motifs.

```bash
python tools/plot_biasnet_ism.py path/to/biasnet_model --n-seqs 1000 --ism-window 31
```

Works with both standalone BiasNet and Dalmatian models (extracts the bias subnetwork automatically). Outputs `{prefix}_biasnet_ism.png` and `{prefix}_biasnet_ism.csv`.

### BiasNet Pairwise ISM

`tools/plot_biasnet_pairwise_ism.py` computes pairwise ISM to measure epistatic interactions between positions.

```bash
python tools/plot_biasnet_pairwise_ism.py path/to/biasnet_model --n-seqs 200 --detail-pair 11 19
```

Outputs a 4-panel plot (IC logo, epistasis heatmap, interaction profile, 4×4 detail) and a long-format CSV. Computationally intensive (~850K forward passes for default settings).

### Model Architecture Inspector

`tools/print_model_dims.py` prints layer-by-layer tensor shapes for any Cerberus model by running a dummy forward pass with hooks.

```bash
python tools/print_model_dims.py Pomeranian
python tools/print_model_dims.py BPNet --input-len 2114 --output-len 1000
python tools/print_model_dims.py BiasNet
```

Supports case-insensitive model name matching and automatically infers default dimensions from the model class.

## Model Interpretation (TF-MoDISco)

Use a two-step workflow:

1. `tools/export_tfmodisco_inputs.py` to export attribution inputs (`ohe.npz` + attribution NPZ).
2. `tools/run_tfmodisco.py` to run TF-MoDISco motifs/report on any compatible NPZ inputs.

What the export script does:

1. Loads model weights from `model.pt` (or best `.ckpt`) and matching `hparams.yaml`.
2. Rebuilds the matching `CerberusDataModule` and split (`train` / `val` / `test`).
3. Exports:
   - `ohe.npz` (DNA one-hot sequence; shape `(N, 4, L)`)
   - `shap.npz` (attribution scores; shape `(N, 4, L)`)
   - `intervals.tsv` (one row/example aligned to NPZ order)
   - `attribution_meta.json` (method/target/export provenance)

What the TF-MoDISco runner script does:

1. Validates `ohe` and attribution NPZ inputs (expects key `arr_0`, shape `(N, 4, L)`).
2. Runs `modisco motifs`.
3. Optionally runs `modisco report`.

Prerequisites:

```bash
pip install modisco-lite
# Optional (only if export uses --attribution-method integrated_gradients):
pip install captum

# Or install all cerberus extras:
pip install -e ".[extras]"
```

Step 1: export attribution NPZ files:

```bash
python tools/export_tfmodisco_inputs.py \
    --run-dir models/my_pomeranian/single-fold \
    --fold 0 \
    --split test \
    --n-examples 2000 \
    --seed 42 \
    --output-dir models/my_pomeranian/single-fold/tfmodisco \
    --target-mode log_counts
```

Export with ISM attribution:

```bash
python tools/export_tfmodisco_inputs.py \
    --run-dir models/my_pomeranian/single-fold \
    --fold 0 \
    --output-dir models/my_pomeranian/single-fold/tfmodisco \
    --attribution-method ism \
    --ism-start 800 \
    --ism-end 1200
```

Export with Taylor-approximated ISM (first-order, one forward + one backward
pass per batch — typically ~100× faster than exact ISM at peak widths, and
bit-identical on linear models; see Sasse et al. 2024 *iScience*):

```bash
python tools/export_tfmodisco_inputs.py \
    --run-dir models/my_pomeranian/single-fold \
    --fold 0 \
    --output-dir models/my_pomeranian/single-fold/tfmodisco \
    --attribution-method taylor_ism \
    --ism-start 800 \
    --ism-end 1200
```

The `--ism-start` / `--ism-end` window applies to both `ism` and `taylor_ism`;
positions outside the window are zero in the output. The exported
`ohe.npz` / `shap.npz` shapes are identical across methods, so downstream
`run_tfmodisco.py` needs no flag changes.

Step 2: run TF-MoDISco motifs on exported NPZ files:

```bash
python tools/run_tfmodisco.py \
    --ohe-path models/my_pomeranian/single-fold/tfmodisco/ohe.npz \
    --attr-path models/my_pomeranian/single-fold/tfmodisco/shap.npz \
    --modisco-output models/my_pomeranian/single-fold/tfmodisco/modisco_results.h5
```

Optional: export attributions to IGV/UCSC BigWig (chrombpnet-style projected SHAP):

```bash
python tools/export_attribution_bigwig.py \
    --ohe-path models/my_pomeranian/single-fold/tfmodisco/ohe.npz \
    --attr-path models/my_pomeranian/single-fold/tfmodisco/shap.npz \
    --intervals-tsv models/my_pomeranian/single-fold/tfmodisco/intervals.tsv \
    --chrom-sizes data/genome/chrom.sizes \
    --output-bw models/my_pomeranian/single-fold/tfmodisco/shap.bw
```

Notes for BigWig export:
- Coordinates come from exported `intervals.tsv` (realized examples), not the raw peaks BED.
- Overlap resolution is fixed nearest-center midpoint splitting (chrombpnet-style).
- The written track is `projected = (ohe * attr).sum(axis=1)` (one scalar per genomic base).

Generate HTML report after motifs:

```bash
python tools/run_tfmodisco.py \
    --ohe-path models/my_pomeranian/single-fold/tfmodisco/ohe.npz \
    --attr-path models/my_pomeranian/single-fold/tfmodisco/shap.npz \
    --modisco-output models/my_pomeranian/single-fold/tfmodisco/modisco_results.h5 \
    --run-report \
    --meme-db motifs.meme
```

TF-MoDISco recommended motif database for human data:

- Each pattern produced by TF-MoDISco is compared against a motif database using TOMTOM.
- A good default for human analyses is `MotifCompendium-Database-Human.meme.txt` from MotifCompendium.
- Source recommendation: https://github.com/kundajelab/tfmodisco?tab=readme-ov-file#generating-reports

```bash
mkdir -p data/motifs
curl -L \
  -o data/motifs/MotifCompendium-Database-Human.meme.txt \
  https://raw.githubusercontent.com/kundajelab/MotifCompendium/refs/heads/main/pipeline/data/MotifCompendium-Database-Human.meme.txt

python tools/export_tfmodisco_inputs.py \
    --run-dir models/my_pomeranian/single-fold \
    --fold 0 \
    --output-dir models/my_pomeranian/single-fold/tfmodisco \
    --target-mode log_counts

python tools/run_tfmodisco.py \
    --ohe-path models/my_pomeranian/single-fold/tfmodisco/ohe.npz \
    --attr-path models/my_pomeranian/single-fold/tfmodisco/shap.npz \
    --modisco-output models/my_pomeranian/single-fold/tfmodisco/modisco_results.h5 \
    --run-report \
    --meme-db data/motifs/MotifCompendium-Database-Human.meme.txt
```

Common interpretation target modes (`--target-mode`):

| Mode | Meaning |
|---|---|
| `log_counts` | Attribution to predicted log total counts (default) |
| `profile_bin` | Attribution to one profile-logit bin (`--bin-index`) |
| `profile_window_sum` | Attribution to summed profile logits in `[start:end)` (`--window-start`, `--window-end`) |
| `pred_count_bin` | Attribution to one predicted count bin (softmax(logits) × exp(log_counts)) |
| `pred_count_window_sum` | Attribution to summed predicted counts in a window |
| `profile_shape` | Attribution to the shape of the predicted profile (BPNet / ChromBPNet profile target), independent of total counts |
| `one_vs_rest_log_counts` | Attribution to one task's log count minus the mean of all other task log counts |

The same readouts by name, with tasks named instead of counted: `--quantity`
(`log_counts`, `profile_window_sum`, `pred_count_window_sum`, `profile_shape`),
`--basis` (`absolute`, `one_vs_rest`, `pairwise`, or the file of a saved
`ContrastBasis`) and `--basis-row` (`B_cell`, `B_cell_vs_rest`,
`B_cell_minus_T_cell`). See
[Export attribution arrays](prediction.md#export-attribution-arrays).

`tools/export_tfmodisco_inputs.py` drives the seven single-channel modes,
including `one_vs_rest_log_counts`. The two delta modes — `delta_log_counts`
and `delta_profile_window_sum` — are also accepted directly and are produced
by `tools/train_multitask_differential_bpnet.py --interpret` for
multi-condition models; see [Scalar attribution targets](#scalar-attribution-targets)
below for direct library-level use.

### Scalar attribution targets

All cerberus attribution paths (Captum IG / DeepLIFTSHAP, exact ISM, Taylor-ISM, TPCAV) require a scalar-output `nn.Module` to differentiate. `cerberus.interpret.AttributionTarget` is the wrapper that reduces a cerberus model's multi-channel / multi-bin output to one scalar per batch element. It moved from `cerberus.attribution`, which still re-exports it.

One class, nine reductions. `channels` is an `int` for the seven single-channel reductions and a `(cond_a_idx, cond_b_idx)` pair for the two delta reductions; arity is validated at construction time.

The three log-count reductions (`log_counts`, `one_vs_rest_log_counts`, `delta_log_counts`) also take a model whose scalar head predicts one log count per task and returns `LogCountOutput`, such as `AlphaGenomeFinetune`. Such a model has no profile, so the six reductions that read `logits` raise a `ValueError`. A model returning a plain `PeakRegressionOutput` (DeepPBMC, linear signal) is not accepted.

| Reduction | `channels` | Extra fields | Output |
|---|---|---|---|
| `log_counts` | `int` | — | `log_counts[:, channels]` |
| `profile_bin` | `int` | `bin_index` *(defaults to center)* | `logits[:, channels, bin_index]` |
| `profile_window_sum` | `int` | `window_start` / `window_end` *(default full)* | `logits[:, channels, start:end].sum(-1)` |
| `pred_count_bin` | `int` | `bin_index` | softmax(logits) × exp(log_counts), one bin |
| `pred_count_window_sum` | `int` | `window_start` / `window_end` | softmax(logits) × exp(log_counts), summed over window |
| `profile_shape` | `int` | — | `sum_l softmax(z)_l × (z_l − mean(z))` over every bin of `logits[:, channels]`, softmax detached |
| `one_vs_rest_log_counts` | `int` | — | `log_counts[:, channels]` minus the mean over every other channel |
| `delta_log_counts` | `(int, int)` | — | `log_counts[:, b] − log_counts[:, a]` |
| `delta_profile_window_sum` | `(int, int)` | `window_start` / `window_end` | `(logits[:, b] − logits[:, a])[:, start:end].sum(-1)` |

```python
from cerberus.interpret import AttributionTarget

# Single-channel: total log-counts of channel 0 (the default BPNet target).
target = AttributionTarget(model=model, reduction="log_counts", channels=0)

# Method 1: channel 0 versus the mean of every other log-count head.
ovr_target = AttributionTarget(
    model=multitask_model,
    reduction="one_vs_rest_log_counts",
    channels=0,
)

# Delta: log_counts_B − log_counts_A of a MultitaskBPNet.
delta_target = AttributionTarget(
    model=multitask_model,
    reduction="delta_log_counts",
    channels=(0, 1),          # (cond_a_idx, cond_b_idx)
)
```

The delta reductions are required for **nonlinear** attribution (DeepLIFT / DeepLIFTSHAP) on a difference target, where `attr(f_B) − attr(f_A) ≠ attr(f_B − f_A)`. For linear methods (ISM, TISM, plain gradients) the two coincide, so the delta wrapper is a convenience rather than a correctness requirement.

Notes:

1. Use the same `--seed` as training for comparable sampler behavior (`tools/train_*.py` defaults to `42`).
2. For `peak` samplers, the script defaults to positive intervals only (`IntervalSampler` source).
3. Attribution method is configurable via `--attribution-method`:
   - `integrated_gradients` (default, requires `captum`)
   - `ism` (forward-pass mutation deltas; can be expensive over full input length)
4. `tools/run_tfmodisco.py` can consume any compatible attribution NPZ, not just outputs from `tools/export_tfmodisco_inputs.py`.
5. `modisco motifs` expects NPZ key `arr_0`; export scripts should write NPZ in that format.

### Interpretation metrics and estimators

`cerberus.interpret` calls Captum (gradients, Integrated Gradients) and
tangermeme (DeepLIFT-SHAP, ISM, dinucleotide shuffles) on a condition or
contrast readout. It adds the checks a map must pass (completeness, step and
reference convergence, sign offset) and edit-panel metrics that separate model
selectivity (occlusion) from gradient readability. See
[Interpretation](interpret.md).

## Model Interpretation (TPCAV)

`tools/run_tpcav.py` is a thin Cerberus adapter around the upstream
[`tpcav`](https://github.com/seqcode/TPCAV) package.

The current MVP intentionally supports only:

- single-task `BPNet`
- sequence-only concepts (motif files)
- scalar targets wrapped through `AttributionTarget`

What the script does:

1. Loads the checkpoint via `ModelEnsemble(fold=args.fold)` (same layout as
   every other Cerberus inference tool).
2. Pulls the fold-specific model out of the ensemble.
3. Wraps it in `AttributionTarget` so upstream TPCAV sees a scalar-output `nn.Module`.
4. Resolves Cerberus-friendly probe-layer aliases such as `tower_out`.
5. Delegates concept construction, PCA fitting, CAV training, and HTML reporting to the upstream `tpcav` package.

Prerequisites:

```bash
pip install -e ".[tpcav]"
```

Inspect available probe layers for a checkpoint:

```bash
python tools/run_tpcav.py \
    --run-dir models/my_bpnet/single-fold \
    --fold 0 \
    --list-layers
```

Default BPNet probe-layer aliases:

| Alias | Meaning |
|---|---|
| `initial_conv` | Initial sequence convolution (`iconv`) |
| `tower_block_0`, `tower_block_1`, ... | Individual dilated residual blocks |
| `tower_out` | Final shared tower representation before the heads |
| `profile_head` | Profile readout convolution |
| `count_head` | Count readout dense layer |

For BPNet, `tower_out` is the recommended default:

- `residual_pre-activation_conv` and `activated_residual_pre-activation_conv`:
  `final_tower_relu`
- `residual_post-activation_conv`:
  the last residual block output (`res_layers.<last>`)

Run TPCAV on motif concepts:

```bash
python tools/run_tpcav.py \
    --run-dir models/my_bpnet/single-fold \
    --fold 0 \
    --motif-file data/motifs/my_concepts.meme \
    --motif-file-fmt meme \
    --layer tower_out \
    --target-mode log_counts \
    --num-motif-insertions 4 8 16 \
    --num-samples-for-pca 10 \
    --num-samples-for-cav 1000 \
    --output-dir models/my_bpnet/single-fold/tpcav
```

Outputs:

- `run_config.json`: Cerberus-side run metadata
- `motif_auc_fscores.tsv`: saved when upstream TPCAV returns motif AUC/F-score summary
- upstream `cav_trainer.pt` artifacts (optional)
- upstream `report.html` (optional)

Notes:

1. `tools/run_tpcav.py` requires the upstream `tpcav` Python package in the active environment.
2. The script is deliberately thin: it does not reimplement concept generation or TCAV scoring.
3. Large motif databases can create very long-running jobs because upstream TPCAV trains one CAV per motif concept.

## Next Steps

Once you have trained a model, you can use the prediction tools to evaluate it or generate genome-wide tracks.
See [Prediction (Inference)](prediction.md) for details on `ModelEnsemble`, `predict_intervals_batched`, and CLI tools like `tools/export_predictions.py`.
