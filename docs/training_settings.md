# Training settings by model

Use the [same five configuration files](usage.md) for one or many targets.
The tables record the starting values from the former examples and
`tools/train_*.py` defaults. They are useful for reproducing a run. Changing
`backbone` alone keeps the shared window, sampler, optimizer and hardware
settings. Use [the compatibility table](configuration.md#backbones-and-automatic-choices)
to check which settings can stay fixed in a comparison.

## Single-task reference

The seven original single-task examples used seed 42, five chromosome folds
(test 0, validation 1), batches of 32 for training and 128 for validation,
50 epochs, patience 10, random reverse complementation, jitter 256 bp and
`target_scale: 1.0`. They used one background example per peak. With
`negative_peak`, only background examples reach the model.

| Model or training goal | Input → output (bp) | Bin (bp) | Padded size | Sampler | log1p targets | Count pseudocount |
|---|---|---|---|---|---|---|
| BPNet | 2114 → 1000 | 1 | 2626 | `peak` | No | 150 |
| Pomeranian | 2112 → 1024 | 1 | 2624 | `peak` | No | 150 |
| Gopher | 2048 → 1024 | 4 | 2560 | `peak` | Yes | 1 |
| ASAP | 2048 → 2048 | 4 | 2560 | `peak` | Yes | 1 |
| BiasNet | 1128 → 1024 | 1 | 1640 | `negative_peak` | No | 1 |
| ChromBPNet bias pretraining | 2114 → 1000 | 1 | 2626 | `negative_peak` | No | 1 |
| Dalmatian | 2112 → 1024 | 1 | 2624 | `peak` | No | 1 |

| Model or training goal | Optimizer | Learning rate | Weight decay | Adam ε | Scheduler | Warmup epochs | Min LR | Precision |
|---|---|---|---|---|---|---|---|---|
| BPNet, ChromBPNet bias | Adam | 0.001 | 0 | 1e-7 | default | 0 | 1e-6 | full |
| Pomeranian | AdamW | 0.0005 | 0.01 | 1e-8 | cosine | 10 | 5e-6 | bf16 |
| Gopher, ASAP | AdamW | 0.001 | 0.01 | 1e-8 | cosine | 10 | 1e-5 | bf16 |
| BiasNet, Dalmatian | AdamW | 0.001 | 0.0001 | 1e-8 | default | 0 | 5e-6 | bf16 |

By default BPNet, Pomeranian and the background BPNet use `profile_count`.
BiasNet uses `mse_multinomial`, Dalmatian uses `dalmatian` with an MSE base,
and Gopher and ASAP use `poisson`. Pomeranian is the only single-task example
that overrides `metrics: auto`. See the [automatic choices](configuration.md#backbones-and-automatic-choices).

The `default` schedule keeps the learning rate constant. Its warmup and minimum
LR values are recorded for parity with older runs. All seven use
`filter_bias_and_bn: true`, no gradient clipping and `val_loss` minimization.
For Gopher and ASAP, the shared runner accounts for log1p targets in both the
loss and metrics. See [metric conventions](configuration.md#override-the-objective-or-metrics)
before comparing historical scores.

## Reproduce a run

### Shared single-task arguments

Run this block once in Bash from the repository root. Choose a reference and
one dataset from `examples/configs/inputs/` and check their paths first.
Then run **one** of the commands below. Append `--dry-run` to preview the
merged settings. You can also put the values directly in the shared files.

```bash
cfg=examples/configs
single=(
    "$cfg"/{data,sampler,model,train,run}.yaml
    "$cfg/inputs/hg38.yaml" "$cfg/inputs/atac_k562.yaml"
    --set model_config.task_structure=single
    --set sampler_config.sampler_args.background_ratio=1.0
    --set 'train_config.scheduler_args.num_epochs=${train_config.max_epochs}'
    --set train_config.scheduler_args.warmup_epochs=0
    --set train_config.scheduler_args.min_lr=1.0e-6
    --set run.train.devices=auto --set run.train.in_memory=false
    --set run.train.enable_checkpointing=true --set run.train.enable_progress_bar=true
    --set run.train.log_every_n_steps=10 --set run.train.val_batch_size=128
)
```

`devices=auto` follows the original tools and may select multiple GPUs. To
use one CPU, append `--set run.train.accelerator=cpu --set run.train.devices=1 --set run.train.precision=full --set run.train.num_workers=0` to the model command.

### BPNet

The single-task example used 64 filters and pre-activation. The shared BPNet
entry uses 512 filters and post-activation.

```bash
python tools/run_experiment.py "${single[@]}" --set run.dir=runs/bpnet \
    --set model_config.backbone=bpnet --set model_config.count_pseudocount=150 \
    --set model_config.backbone_args.bpnet.filters=64 \
    --set model_config.backbone_args.bpnet.residual_architecture=residual_pre-activation_conv
```

### Pomeranian

The original run used RMS normalization and Pomeranian metrics.

```bash
python tools/run_experiment.py "${single[@]}" --set run.dir=runs/pomeranian \
    --set model_config.backbone=pomeranian --set model_config.count_pseudocount=150 \
    --set model_config.backbone_args.pomeranian.norm=rms --set model_config.metrics=pomeranian \
    --set data_config.input_len=2112 --set data_config.output_len=1024 \
    --set sampler_config.padded_size=2624 --set run.train.precision=bf16 \
    --set train_config.optimizer=adamw --set train_config.learning_rate=0.0005 \
    --set train_config.weight_decay=0.01 --set train_config.adam_eps=1.0e-8 \
    --set train_config.scheduler_type=cosine --set train_config.scheduler_args.warmup_epochs=10 \
    --set train_config.scheduler_args.min_lr=5.0e-6
```

### Gopher

```bash
python tools/run_experiment.py "${single[@]}" --set run.dir=runs/gopher \
    --set model_config.backbone=gopher \
    --set data_config.input_len=2048 --set data_config.output_len=1024 \
    --set data_config.output_bin_size=4 --set data_config.log_transform=true \
    --set sampler_config.padded_size=2560 --set run.train.precision=bf16 \
    --set train_config.optimizer=adamw --set train_config.weight_decay=0.01 \
    --set train_config.adam_eps=1.0e-8 --set train_config.scheduler_type=cosine \
    --set train_config.scheduler_args.warmup_epochs=10 --set train_config.scheduler_args.min_lr=1.0e-5
```

### ASAP

```bash
python tools/run_experiment.py "${single[@]}" --set run.dir=runs/asap \
    --set model_config.backbone=asap \
    --set data_config.input_len=2048 --set data_config.output_len=2048 \
    --set data_config.output_bin_size=4 --set data_config.log_transform=true \
    --set sampler_config.padded_size=2560 --set run.train.precision=bf16 \
    --set train_config.optimizer=adamw --set train_config.weight_decay=0.01 \
    --set train_config.adam_eps=1.0e-8 --set train_config.scheduler_type=cosine \
    --set train_config.scheduler_args.warmup_epochs=10 --set train_config.scheduler_args.min_lr=1.0e-5
```

### BiasNet

For the K562 warm start, append
`--set 'model_config.pretrained=[{weights_path: pretrained/biasnet/scatac_kidney.pt, source: null, target: null}]'`
when that file is available.

```bash
python tools/run_experiment.py "${single[@]}" --set run.dir=runs/biasnet \
    --set model_config.backbone=biasnet --set sampler_config.sampler_type=negative_peak \
    --set data_config.input_len=1128 --set data_config.output_len=1024 \
    --set sampler_config.padded_size=1640 --set run.train.precision=bf16 --set run.train.strategy=auto \
    --set train_config.optimizer=adamw --set train_config.weight_decay=0.0001 \
    --set train_config.adam_eps=1.0e-8 --set train_config.scheduler_args.min_lr=5.0e-6
```

### ChromBPNet bias pretraining

The quoted reference copies the four-layer BPNet settings from `bias_args`.
Use the same split and branch settings for [calibration](usage.md#calibrate-a-pretrained-bias-branch).

```bash
python tools/run_experiment.py "${single[@]}" --set run.dir=runs/bias \
    --set model_config.backbone=bpnet --set sampler_config.sampler_type=negative_peak \
    --set 'model_config.backbone_args.bpnet=${model_config.bias_args}'
```

### Dalmatian

Its internal BiasNet learns from background intervals. Keep the positive
background ratio in the shared single-task arguments for this run.

```bash
python tools/run_experiment.py "${single[@]}" --set run.dir=runs/dalmatian \
    --set model_config.backbone=dalmatian \
    --set data_config.input_len=2112 --set data_config.output_len=1024 \
    --set sampler_config.padded_size=2624 --set run.train.precision=bf16 \
    --set train_config.optimizer=adamw --set train_config.weight_decay=0.0001 \
    --set train_config.adam_eps=1.0e-8 --set train_config.scheduler_args.min_lr=5.0e-6
```

## Variants

Append the overrides to the indicated command, using a fresh `run.dir`.
Later `--set` values take precedence.

### BPNet 1024

For `--1024`, append these arguments to BPNet. The `bpnet_1024` entry uses
77 filters and a 49 bp profile kernel.

```bash
--set model_config.backbone=bpnet_1024 \
--set data_config.input_len=2112 --set data_config.output_len=1024 \
--set sampler_config.padded_size=2624
```

### Stable BPNet

For `--stable`, append these arguments to either BPNet command. Only the
selected backbone's settings reach the model.

```bash
--set model_config.backbone_args.bpnet.activation=gelu \
--set model_config.backbone_args.bpnet.weight_norm=true \
--set model_config.backbone_args.bpnet_1024.activation=gelu \
--set model_config.backbone_args.bpnet_1024.weight_norm=true \
--set train_config.optimizer=adamw --set train_config.weight_decay=0.01 \
--set train_config.scheduler_type=cosine --set train_config.scheduler_args.warmup_epochs=5 \
--set train_config.scheduler_args.min_lr=1.0e-5
```

### Pomeranian K5

For `--k5`, append this argument to Pomeranian. The window stays at 2112 → 1024 bp.

```bash
--set model_config.backbone=pomeranian_k5
```

## Multitask settings

The former multitask ATAC example used 2114 → 1000 bp at bin 1, no log1p,
jitter 256, peak sampling without added background, Adam at 0.001, ε = 1e-7,
zero weight decay and the default schedule. These are the shared defaults.
Set `run.train.accelerator=gpu` for the previous one-GPU runtime. To preserve
the exact old split exclusions, supply the original blacklist and omit `gaps`
if it was unused. For a frozen ChromBPNet, supply the matching branch weights
and select `bias: frozen`. See [model migration](configuration.md#migrating-existing-experiments).

Cherimoya and DeepPBMC had no separate single-task recipes. Use the shared
training settings as a starting point and check their
[window and output requirements](configuration.md#backbones-and-automatic-choices).

### AlphaGenome fine-tuning

This reproduces the former fine-tuning example. Supply local weights and the
optional `cerberus[alphagenome]` dependency. A null weight path initializes
randomly. Use the shared files directly, without the single-task arguments.
The original runner used automatic device selection and zero data loader
workers. Keep the original reference exclusions when replaying an experiment.

```bash
cfg=examples/configs
python tools/run_experiment.py "$cfg"/{data,sampler,model,train,run}.yaml \
    "$cfg/inputs/hg38.yaml" "$cfg/inputs/atac_multitask.yaml" \
    --set model_config.backbone=alphagenome --set run.dir=runs/alphagenome \
    --set run.train.devices=auto --set run.train.num_workers=0 \
    --set model_config.backbone_args.alphagenome.weights=/path/to/model.safetensors \
    --set data_config.input_len=2048 --set data_config.max_jitter=0 \
    --set train_config.max_epochs=20 --set train_config.patience=4 \
    --set train_config.optimizer=adamw --set train_config.learning_rate=1.0e-5 \
    --set train_config.weight_decay=0.0001 --set train_config.adam_eps=1.0e-8 \
    --set train_config.gradient_clip_val=1.0 --set train_config.filter_bias_and_bn=false \
    --set train_config.checkpoint_monitor=val_count_loss
```

## Move the flags into YAML or --set

| Legacy flag | Key or operation |
|---|---|
| `--genome`, `--species`, `--fasta` | `genome_config.name`, `.species`, `.fasta_path` |
| `--blacklist`, `--gaps` | `genome_config.exclude_intervals.blacklist`, `.gaps` |
| `--bigwig`, `--peaks` | `data_config.targets.signal`, `sampler_config.sampler_args.intervals_path` |
| `--fold-type`, `--num-folds`, `--fold-bed` | `genome_config.fold_type`, `genome_config.fold_args.k` and `.path` for `bed_partition` |
| `--test-fold`, `--val-fold` | `genome_config.fold_args.test_fold` and `.val_fold`. Set both for a single fold. |
| `--output-dir`, `--multi` | Set `run.dir=ROOT/single-fold`. For all folds use `run.multi=true` and `run.dir=ROOT/multi-fold`. Fold `i` validates on `(i+1) % k`. |
| `--seed`, `--silent` | `seed`, `run.train.enable_progress_bar=false` |
| `--num-workers`, `--precision`, `--devices`, `--accelerator` | `run.train` with underscores. Use a numeric device count. On Apple Silicon set `accelerator=mps` explicitly to match the old auto-detection. BiasNet keeps `strategy: auto` on multiple GPUs. |
| `--learning-rate`, `--weight-decay`, `--optimizer`, `--patience`, `--scheduler-type` | `train_config` with underscores |
| `--warmup-epochs`, `--min-lr` | `train_config.scheduler_args.warmup_epochs` and `.min_lr` |
| `--max-epochs` | `train_config.max_epochs`. The single-task arguments reference this value for the scheduler. |
| `--batch-size` | `train_config.batch_size` and `run.train.val_batch_size` = 4 × batch size |
| `--input-len`, `--output-len`, `--output-bin-size`, `--jitter` | `data_config.input_len`, `.output_len`, `.output_bin_size`, `.max_jitter`. Set `sampler_config.padded_size` = input length + 2 × jitter. |
| `--sampler-type`, `--background-ratio` | `sampler_config.sampler_type` and `sampler_config.sampler_args.background_ratio` |
| `--target-scale`, `--count-pseudocount` | `data_config.target_scale` and `model_config.count_pseudocount` = raw pseudocount × scale. Raw default is 150 for BPNet and Pomeranian, 1 elsewhere. Profile JSD uses zero. |
| `--pseudocount-reads`, `--read-length`, `--input-scale`, `--total-reads` | Use `cerberus.pseudocount.resolve_read_coverage_pseudocount` and set its result as `model_config.count_pseudocount`. It replaces the raw calculation. |
| `--pretrained` | `model_config.pretrained=[{weights_path: model.pt, source: null, target: null}]` |

The old tools calculate some settings together. YAML references copy a value without
arithmetic. When changing the batch size, jitter, window, scaling or BiasNet kernels,
update the dependent values in the same overlay. Example for 2 reads of length 100,
1 bp bins, target scale 2 and a CPM track normalized over 10 million reads:

```python
from cerberus.pseudocount import resolve_read_coverage_pseudocount

pc = resolve_read_coverage_pseudocount(
    reads_equiv=2, read_length=100, bin_size=1, target_scale=2,
    input_scale="cpm", total_reads=10_000_000,
)  # 40.0, or 10.0 for 4 bp bins
```

### Model-specific settings

Set arguments under `model_config.backbone_args.<backbone>`. For example,
`--set model_config.backbone_args.gopher.bottleneck_channels=16` changes only Gopher.

- **ASAP** uses `residual_blocks`, `filters0`, `filters1` and `dropout`.
- **BPNet** uses `filters`, `n_dilated_layers`, `conv_kernel_size`, `dil_kernel_size`,
  `profile_kernel_size` and `residual_architecture`. See [variants](#variants) for
  `--1024`, `--stable` and Pomeranian's `--k5`.
- **ChromBPNet bias** takes its BPNet parameters from `model_config.bias_args` so the
  external branch and the standalone background run use the same architecture.
- **BiasNet** uses `filters`, `n_layers`, `dilations`, `conv_kernel_size`,
  `dil_kernel_size`, `profile_kernel_size`, `dropout`, `residual` and `linear_head`.
  Derive `input_len` as `output_len + sum(k - 1 for k in conv_kernel_size)
  + sum(dilations) * (dil_kernel_size - 1) + profile_kernel_size - 1`.
- **Dalmatian** uses `model_config.backbone_args.dalmatian.signal_preset`,
  `signal_args` and `bias_args`. Set `model_config.loss_args.bias_weight` and
  `.base_loss` (`mse_multinomial` or `poisson_multinomial`). For
  `--pretrained-bias … --freeze-bias`, use
  `--set 'model_config.pretrained=[{weights_path: bias.pt, source: null, target: bias_model}]' --set 'model_config.freeze=[{pattern: bias_model, eval_mode: true}]'`.

### Replace an objective or use stranded BPNet

For BPNet and Pomeranian, reproduce `--loss nb --alpha 0.2 --total-count 5` with

```bash
--set model_config.objective=negative_binomial \
--set model_config.loss_args.alpha=0.2 --set model_config.loss_args.total_count=5
```

Use `profile_count` for BPNet loss, `poisson_multinomial` for Poisson count loss
or `mse_multinomial` for BiasNet's default. For the ChromBPNet background run,
`--set model_config.objective=profile_jsd --set model_config.count_pseudocount=0`
trains only the profile and freezes the unused count head.

For `--plus-bigwig` and `--minus-bigwig`, replace the signal, pair the strands
on reverse complement and use one shared count head.

```bash
--set 'data_config.targets={minus: minus.bw, plus: plus.bw}' \
--set 'data_config.reverse_complement_target_channel_pairs=[[plus, minus]]' \
--set model_config.task_structure=stranded
```

With `data_config.reverse_complement=false`, leave the pairs empty. Stranded BPNet
defaults to `mse_multinomial` and also accepts `poisson_multinomial` or `negative_binomial`.

### Reproducibility

The unified runner seeds Python, NumPy and torch before training. The original tools pass
the seed to the sampler and inherit the process RNG state for model initialization.
Match that state before comparing weights. The runner also checks for completed folds
and writes a replayable `train.yaml`. Use a fresh `run.dir` for comparisons.
