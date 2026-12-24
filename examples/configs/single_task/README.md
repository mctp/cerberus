# Single-task training with run_experiment.py

From the repository root, load [common.yaml](common.yaml), **one** model preset and your
input paths. Later YAML files merge into earlier files. Each `--set` replaces the whole
value at its key, including a mapping. Use `--dry-run` to check a command before training.

```bash
cfg=examples/configs/single_task
python tools/run_experiment.py "$cfg/common.yaml" "$cfg/bpnet.yaml" \
    --set genome_config.fasta_path=/data/hg38.fa \
    --set data_config.targets.signal=/data/signal.bw \
    --set sampler_config.sampler_args.intervals_path=/data/peaks.bed \
    --set genome_config.fold_args.test_fold=2 --set genome_config.fold_args.val_fold=3 \
    --set run.dir=runs/bpnet/single-fold
```

This writes `runs/bpnet/single-fold/train.yaml` and, after a successful fit,
`runs/bpnet/single-fold/fold_2/model.pt`. The FASTA needs a matching `.fai` index.
For a local dataset, put the three input keys in a YAML file and pass it after the model.

| Legacy tool under `tools/` | Preset | Input → output (bp) | Sampling | Default objective | Precision |
|---|---|---|---|---|---|
| `train_asap.py` | [asap](asap.yaml) | 2048 → 2048, 4 bp bins | peaks + background | Profile Poisson, log1p targets | bf16 |
| `train_gopher.py` | [gopher](gopher.yaml) | 2048 → 1024, 4 bp bins | peaks + background | Profile Poisson, log1p targets | bf16 |
| `train_bpnet.py` | [bpnet](bpnet.yaml) | 2114 → 1000 | peaks + background | BPNetLoss | full |
| `train_pomeranian.py` | [pomeranian](pomeranian.yaml) | 2112 → 1024 | peaks + background | BPNetLoss | bf16 |
| `train_biasnet.py` | [biasnet](biasnet.yaml) | 1128 → 1024 | negative peaks | MSEMultinomialLoss | bf16 |
| `train_chrombpnet_bias.py` | [chrombpnet_bias](chrombpnet_bias.yaml) | 2114 → 1000 | negative peaks | BPNetLoss, 4-layer BPNet | full |
| `train_dalmatian.py` | [dalmatian](dalmatian.yaml) | 2112 → 1024 | peaks + background | DalmatianLoss with MSE | bf16 |

All seven presets use 5 folds, test fold 0, validation fold 1, seed 42, batch size 32,
validation batch size 128, 50 epochs and jitter 256. The model files set the optimizer,
learning rate, schedule, architecture and loss. For a local CPU run, append
`--set run.train.accelerator=cpu --set run.train.devices=1 --set run.train.precision=full --set run.train.num_workers=0`.

## Reuse an example dataset

The original shell scripts and Python tools still accept their old flags. To use the same
files through the unified entry, first prepare the data. With the original default cache,
the two downloads for the MDA-PCA-2b example are:

```bash
python -c 'from cerberus.download import download_human_reference; download_human_reference("tests/data/genome", name="hg38")'
python -c 'from pathlib import Path; from cerberus.download import download_dataset; download_dataset(Path("tests/data/dataset"), name="mdapca2b_ar")'
cfg=examples/configs/single_task
python tools/run_experiment.py "$cfg/common.yaml" "$cfg/pomeranian.yaml" \
    "$cfg/inputs/hg38.yaml" "$cfg/inputs/chip_ar_mdapca2b.yaml" \
    "$cfg/variants/pomeranian_k5.yaml" --set run.dir=runs/ar_k5/single-fold
```

[inputs/hg38.yaml](inputs/hg38.yaml) includes the original blacklist and gaps. When supplying
your own `--fasta` equivalent, omit that file and set exclusions explicitly if needed. The
runner reads existing files. It does not download them or use `--data-dir` as a cache.
Relative paths are relative to the working directory. Use absolute paths to replay elsewhere.

| Example data | Overlay after the reference | Models used by the shell examples |
|---|---|---|
| MDA-PCA-2b AR | [chip_ar_mdapca2b](inputs/chip_ar_mdapca2b.yaml) | ASAP, Gopher, BPNet, Pomeranian |
| TC32 PROX1, local files | [chip_prox1_tc32](inputs/chip_prox1_tc32.yaml) | ASAP, Gopher, BPNet, Pomeranian |
| K562 ATAC | [atac_k562](inputs/atac_k562.yaml) | BiasNet, BiasNet warm start, Dalmatian |
| Kidney pseudobulk | [scatac_kidney](inputs/scatac_kidney.yaml) | BiasNet, ChromBPNet bias, Dalmatian |

For the K562 warm start, append
`--set 'model_config.pretrained=[{weights_path: pretrained/biasnet/scatac_kidney.pt, source: null, target: null}]'`.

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
| `--max-epochs` | `train_config.max_epochs`. The shared scheduler refers to this value. |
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

- **ASAP** uses `model_config.model_args` for `residual_blocks`, `filters0`, `filters1`,
  `dropout`. **Gopher** uses `bottleneck_channels` there.
- **BPNet** and **ChromBPNet bias** use `filters`, `n_dilated_layers` (`--n-layers`),
  `conv_kernel_size`, `dil_kernel_size`, `profile_kernel_size` and `residual_architecture`
  under `model_config.model_args`. For BPNet, add [--1024](variants/bpnet_1024.yaml)
  and/or [--stable](variants/bpnet_stable.yaml). For **Pomeranian**, add
  [--k5](variants/pomeranian_k5.yaml). Pass these after the model. Explicit `--set` values
  win even when they match a former default.
- **BiasNet** uses `model_config.model_args` with `filters`, `n_layers`, `dilations`,
  `conv_kernel_size` (a list), `dil_kernel_size`, `profile_kernel_size` and `dropout`.
  `--no-residual` gives `residual=false`. `--linear-head` and `--no-linear-head` set
  `linear_head`. Derive `input_len` as `output_len + sum(k - 1 for k in conv_kernel_size)
  + sum(dilations) * (dil_kernel_size - 1) + profile_kernel_size - 1`.
- **Dalmatian** uses `model_config.model_args.signal_preset`, `signal_args.{filters,dropout}`
  and `bias_args.{filters,dropout}`. Set `model_config.loss_args.bias_weight` and
  `.base_loss_cls` (MSE or Poisson multinomial). For `--pretrained-bias … --freeze-bias`
  use `--set 'model_config.pretrained=[{weights_path: bias.pt, source: null, target: bias_model}]' --set 'model_config.freeze=[{pattern: bias_model, eval_mode: true}]'`.
  Freezing without loading weights would freeze a random branch.

### Replace an objective or use stranded BPNet

Change the class and replace the **entire** `model_config.loss_args` mapping with `--set`.
A YAML overlay merges mappings and can leave arguments from a previous loss in place.
For example, these overrides reproduce `--loss nb --alpha 0.2 --total-count 5` for BPNet
or Pomeranian:

```bash
--set model_config.loss_cls=cerberus.loss.NegativeBinomialMultinomialLoss \
--set 'model_config.loss_args={count_weight: 0.2, total_count: 5}'
```

| Choice | `model_config.loss_cls` | `model_config.loss_args` |
|---|---|---|
| BPNet / Pomeranian / BiasNet, BPNet loss | `cerberus.models.bpnet.BPNetLoss` | `{alpha: adaptive}`, optionally numeric. BiasNet calls this flag `--count-weight`. ChromBPNet bias also has `beta: 1.0`. |
| Poisson | `cerberus.loss.PoissonMultinomialLoss` | `{count_weight: adaptive}`, or the value of `--alpha` / `--count-weight` |
| BiasNet MSE | `cerberus.loss.MSEMultinomialLoss` | `{count_per_channel: true, count_weight: adaptive}` |
| ChromBPNet bias `--loss profile-jsd` | `cerberus.loss.ProfileJSDLoss` | `{flatten_channels: false, average_channels: true}`. Set `model_config.count_pseudocount=0` and `model_config.name=ChromBPNetBiasBPNet_ProfileJSD`. |

For `--plus-bigwig` and `--minus-bigwig`, replace the single signal and swap the strand
channels on reverse complement. Append the following to the BPNet command:

```bash
--set 'data_config.targets={minus: minus.bw, plus: plus.bw}' \
--set 'data_config.reverse_complement_target_channel_pairs=[[plus, minus]]' \
--set model_config.loss_cls=cerberus.loss.MSEMultinomialLoss \
--set 'model_config.loss_args={count_weight: adaptive, profile_weight: 1.0, flatten_channels: true, count_per_channel: false}'
```

With `--no-reverse-complement` set `data_config.reverse_complement=false` and leave the pairs
empty. For stranded Poisson or negative binomial, add `flatten_channels: true` and
`count_per_channel: false` to the corresponding arguments and omit `profile_weight`.

### Reproducibility

The unified runner seeds Python, NumPy and torch before training. The original tools pass
the seed to the sampler and inherit the process RNG state for model initialization.
Match that state before comparing weights. The runner also checks for completed folds
and writes a replayable `train.yaml`. Use a fresh `run.dir` for comparisons.
