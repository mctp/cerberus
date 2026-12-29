# Models

Select any built-in model through [`model.yaml`](configuration.md#model-configuration).
The compatibility table lists its training window, output type, automatic objective
and metrics. This page describes the implementations and their Python parameters.

For CREsted-compatible scalar peak regression, see
[DeepPBMC peak regression](deeppbmc.md).

## Pretrained Models

Ready-to-use models are shipped in the `pretrained/` directory:

| Model | Path | Dataset | Architecture |
|---|---|---|---|
| BPNet (AR ChIP-seq) | `pretrained/chip_ar_mdapca2b_bpnet/` | MDA-PCA-2b AR (hg38) | BPNet (kernel 21, 8 dilated layers, 64 filters) |
| Pomeranian (AR ChIP-seq) | `pretrained/chip_ar_mdapca2b_pomeranian/` | MDA-PCA-2b AR (hg38) | Pomeranian (ConvNeXtV2 stem, 8 PGC layers, 64 filters) |

Load with `ModelEnsemble`:

```python
from cerberus.model_ensemble import ModelEnsemble
ensemble = ModelEnsemble("pretrained/chip_ar_mdapca2b_bpnet", device="cuda")
```

See [Prediction](prediction.md) for inference examples.

## Pomeranian

**Implementation**: `cerberus.models.Pomeranian` (Default) / `PomeranianK5`  
**Source**: `src/cerberus/models/pomeranian.py`

A lightweight, efficient model (~150k params) mirroring BPNet's valid-padding paradigm but utilizing modern components (ConvNeXtV2 Stem, PGC Body).

### Key Features
*   **Valid Padding**: Ensures no zero-padding artifacts; strictly maps input to output geometrically (2112bp -> 1024bp).
*   **Factorized Stem**: Uses a 2-layer stem (`[11, 11]`) with dense and depthwise convolutions for efficient initial feature extraction.
*   **PGC Body**: Stack of 8 Pointwise-Gated Convolution (PGC) blocks.
*   **Depthwise-Only Mode** (`expansion=0`): When `expansion=0`, the PGC tower uses depthwise-only blocks — no pointwise projections or gating. Each block becomes `RMSNorm → Depthwise Conv → Dropout → Residual`. Geometry (input/output lengths) is unchanged. Useful for lightweight baselines and ablation studies testing whether inter-channel mixing matters.
*   **Gate and normalization switches**: each can be ablated on its own, with geometry unchanged and defaults reproducing existing checkpoints.
    *   `gate=False` replaces the PGC product `x * v` with `GELU(x)` and drops the value half of the input projection. Channel mixing and the depthwise convolution are kept.
    *   `norm` selects the normalization in every PGC block: `"rms"` (default, one scale per position), `"group"` (one `GroupNorm` group, so one scale per example over the whole sequence, as in `CheriBlock`) or `"none"`.
    *   `stem_norm` selects the ConvNeXtV2 stem's normalization (default: same as `norm`); `stem_grn=False` removes the stem's GRN.
    *   Gating without per-position normalization can grow multiplicatively with depth, so check training stability for `gate=True, norm="group"` or `"none"`.

    ```python
    from cerberus.models import Pomeranian

    # Gated tower, but one normalization scale per sequence instead of per position
    model = Pomeranian(filters=128, expansion=2, norm="group")
    # Ungated tower with per-sequence normalization
    model = Pomeranian(filters=128, expansion=2, gate=False, norm="group")
    ```

    The same keys work in `model_args` and in Dalmatian's `signal_args`. `cerberus.layers.make_channel_norm` and `apply_channel_norm` build and apply these normalizations for other `(B, C, L)` blocks. Behind a shared frozen bias, use `ChromBPNet(accessibility_cls="cerberus.models.pomeranian.Pomeranian", accessibility_args={...})` ([details](#other-accessibility-architectures)). [Interpretation](interpret.md) shows how to measure what each switch does to condition-specific attribution.
*   **Variants**:
    *   **Pomeranian** (Default): Uses Kernel=9 and Dilation=64 (max). Best for hardware efficiency and modeling large motifs.
    *   **PomeranianK5**: Uses Kernel=5 and Dilation=128 (max). Traditional small-kernel approach.

## BPNet

**Implementation**: `cerberus.models.BPNet` (Standard) / `BPNet1024`
**Source**: `src/cerberus/models/bpnet.py`

An implementation of the BPNet architecture (Avsec et al., 2021) for base-resolution profile prediction. The default residual formulation is pre-activation (`x + conv(act(x))`), matching BasePairNet/bpnet-refactor. All activations are `nn.Module`-based (no `F.relu`) for full compatibility with hook-based attribution methods (Captum DeepLiftShap). Weights are initialized with Xavier uniform (Glorot) to match the TensorFlow/Keras defaults used by the original BPNet and chrombpnet-pytorch.

### Key Features
*   **Valid Padding**: Uses `'valid'` padding throughout; excess length is center-cropped at the profile head.
*   **Dual Heads**:
    *   **Profile Head**: Conv1D over the tower output → logits for the profile distribution.
    *   **Count Head**: Global average pool → Linear → log(total counts).
*   **Dilated Residual Tower**: 8 blocks with exponentially increasing dilations (2¹..2⁸).
*   **Binning**: Optional output binning via average pooling (`output_bin_size > 1`).
*   **Variants**:
    *   **BPNet** (Default): Canonical dimensions (2114bp → 1000bp), 64 filters, `profile_kernel_size=75`.
    *   **ChromBPNet accessibility-sized standalone BPNet**: A bias-free baseline that pairs the canonical ChromBPNet accessibility branch (filters=512, 8 dilated layers) with the standalone BPNet trainer. Useful for ablating the bias-correction step on the same architecture, or for training when a paired bias model is unavailable. Configure with `--filters 512 --n-layers 8 --conv-kernel-size 21 --dil-kernel-size 3 --profile-kernel-size 75 --residual-architecture residual_post-activation_conv`.
    *   **BPNet1024**: Tuned for 2112bp → 1024bp with no center-cropping; 77 filters, `profile_kernel_size=49`. Receptive-field shrinkage is exactly 1088bp (20 + 1020 + 48).

### Recommended Training Settings

#### Baseline (chrombpnet-compatible)
BPNet has no normalization layers in its default configuration, so weight decay directly shrinks convolutional activations. Use plain Adam with no weight decay and a constant learning rate (matching chrombpnet-pytorch):

| Parameter | Value |
|---|---|
| Optimizer | `adam` |
| Learning rate | `1e-3` |
| Weight decay | `0` |
| Adam ε | `1e-7` |
| Scheduler | `default` (constant) |

#### Stable Training Mode
For improved training stability with AdamW and cosine LR scheduling, enable `weight_norm=True` and `activation="gelu"` via the `--stable` flag or model arguments. These changes are **fully compatible with DeepLIFT/DeepSHAP via captum**:

- **Weight normalization** (`weight_norm=True`): Reparameterizes Conv1d weights as `weight = weight_g / ‖weight_v‖ × weight_v`. This is applied at the parameter level, not the activation level — captum's DeepLIFT still treats Conv1d as a linear passthrough. The decoupling of magnitude and direction stabilises gradient norms across the deep dilated tower and enables effective AdamW weight decay.
- **GELU activation** (`activation="gelu"`): Smooth gradients at zero prevent dying neurons in deep dilated stacks and work better with the low-LR phase of cosine schedules. captum has a registered rule for GELU.

| Parameter | Stable Mode |
|---|---|
| `weight_norm` | `True` |
| `activation` | `"gelu"` |
| Optimizer | `adamw` |
| Learning rate | `1e-3` |
| Weight decay | `0.01` |
| Adam ε | `1e-7` |
| Scheduler | `cosine` |
| Warmup epochs | `5` |
| Min LR | `1e-5` |

From the training script:
```bash
python tools/train_bpnet.py --stable --bigwig signal.bw --peaks peaks.bed --output-dir models/my_model
```

From Python:
```python
model = BPNet(
    input_len=2114, output_len=1000, filters=64, n_dilated_layers=8,
    input_channels=["A", "C", "G", "T"], output_channels=["signal"],
    activation="gelu",
    weight_norm=True,
)
```

### Residual Architecture Variants

The `residual_architecture` parameter controls the residual block formulation in the dilated tower:

| Variant | Formula | Description |
|---|---|---|
| `residual_post-activation_conv` | `x + act(conv(x))` | Current Cerberus/BPNet-lite style. Initial conv output is activated before the tower. |
| `residual_pre-activation_conv` (default) | `x + conv(act(x))` | BasePairNet/bpnet-refactor pre-activation style. Initial conv is *not* activated before the tower; a final ReLU is applied after the tower. |
| `activated_residual_pre-activation_conv` | `act(x) + conv(act(x))` | bpnet-refactor post-activation style. Both the residual and conv branch are activated. Final ReLU after the tower. |

The default is `residual_pre-activation_conv`. To override it from the training script:
```bash
python tools/train_bpnet.py --residual-architecture residual_pre-activation_conv \
    --bigwig signal.bw --peaks peaks.bed --output-dir models/my_model
```

### Loss: BPNetLoss

`BPNetLoss` computes the sum of a multinomial profile loss and a counts MSE loss:

```
L = L_profile + alpha * L_counts
```

The `alpha` parameter balances the two terms. Because the multinomial NLL scales linearly with total signal depth N while the counts MSE scales as `(log N)²`, a fixed alpha cannot stay balanced as dataset depth varies.

**Recommended**: set `alpha="adaptive"` in `ModelConfig.loss_args`. Cerberus will compute `alpha = median_total_counts / 10` from the training set before the module is instantiated, automatically matching the dataset depth:

```python
from cerberus.config import ModelConfig

model_config = ModelConfig(
    name="BPNet_AR",
    model_cls="cerberus.models.bpnet.BPNet",
    loss_cls="cerberus.models.bpnet.BPNetLoss",
    loss_args={"alpha": "adaptive"},  # resolved from training data at fit time
    metrics_cls="cerberus.models.bpnet.BPNetMetricCollection",
    metrics_args={},
    model_args={"n_dilated_layers": 8, "output_channels": ["signal"]},
)
```

See `docs/internal/adaptive_counts_loss_weight.md` for the full mathematical derivation.

### Usage
```python
from cerberus.models import BPNet, BPNet1024

# Standard BPNet: 2114bp -> 1000bp
model = BPNet(
    input_len=2114,
    output_len=1000,
    filters=64,
    n_dilated_layers=8,
    input_channels=["A", "C", "G", "T"],
    output_channels=["signal"],
)

# BPNet1024: 2112bp -> 1024bp (no center-cropping, comparable to Pomeranian)
model = BPNet1024(
    input_channels=["A", "C", "G", "T"],
    output_channels=["signal"],
)
# Both return ProfileCountOutput(logits=..., log_counts=...)
```

## MultitaskBPNet

**Implementation**: `cerberus.models.bpnet.MultitaskBPNet`
**Source**: `src/cerberus/models/bpnet.py`

Shared-trunk BPNet with one profile + count output per condition. Architecturally identical to [BPNet](#bpnet) with `predict_total_count=False` enforced, so each condition produces an independent per-channel scalar count head. Used as the multi-task absolute-signal model in the [Two-phase multitask-differential training](usage.md#two-phase-multitask-differential-training) recipe described in `docs/usage.md`.

The split pays off when you want to compare two or more steady-state conditions on the same sequences: a joint shared-trunk model sees both conditions during training, so the trunk encodes cross-condition sequence grammar rather than whatever each condition's solo-trained model happened to pick up. This is the architectural principle of bpAI-TAC (Chandra et al. 2025) and the starting point for Naqvi et al. 2025's differential fine-tuning recipe.

### Key Features
* **One profile + count head per condition**: `output_channels=[name_a, name_b, ...]` defines the condition names. Must contain at least 2 entries.
* **`predict_total_count=False` enforced**: each condition gets its own scalar count-head output. Downstream [DifferentialCountLoss](#differentialcountloss) fine-tuning supervises the *difference* of two of those scalars, so per-channel counts are a hard requirement.
* **Same trunk as BPNet**: all trunk knobs (`filters`, `n_dilated_layers`, `residual_architecture`, `activation`, `weight_norm`, …) behave identically to BPNet.

### Loss: MultitaskBPNetLoss

Wraps `MSEMultinomialLoss` with the four settings multi-task absolute-signal training requires: `count_per_channel=True`, `average_channels=True`, `flatten_channels=False`, `log1p_targets=False`. Profile loss is averaged across conditions (bpAI-TAC convention); count loss is per-channel MSE. Overriding any pinned parameter emits a warning and is ignored.

Parameters `alpha` and `beta` map to `count_weight` and `profile_weight` respectively, matching the [BPNetLoss](#loss-bpnetloss) convention. `alpha="adaptive"` is supported the same way as BPNetLoss.

```python
from cerberus.config import ModelConfig

model_config = ModelConfig(
    name="MultitaskBPNet",
    model_cls="cerberus.models.bpnet.MultitaskBPNet",
    loss_cls="cerberus.models.bpnet.MultitaskBPNetLoss",
    loss_args={"alpha": "adaptive", "beta": 1.0},
    metrics_cls="cerberus.models.bpnet.BPNetMetricCollection",
    metrics_args={},
    model_args={"output_channels": ["LNCAP", "22Rv1"], "n_dilated_layers": 8},
)
```

### Optional cross-condition cosine loss

`MultitaskBPNetCosineLoss` retains the complete `MultitaskBPNetLoss` objective
and adds an independently weighted cosine distance across the per-condition
linear total-count vector for each region:

```text
L = beta * profile_MNLL + alpha * log_count_MSE
    + cosine_weight * mean(1 - cosine(predicted_counts, observed_counts))
```

Predicted linear counts are recovered as
`exp(log_counts) - count_pseudocount`, with the exponent capped at
`MAX_COUNT_LOG_EXPONENT = 30` so that a count head overshooting early in
training cannot overflow float32 and turn the loss into NaN; observed counts
are summed over the profile length. The cosine component supervises the relative condition
direction without replacing absolute count calibration. It is invariant to a
common scaling of every observed condition for a region.
`cosine_weight=0` uses the original class and preserves the prior training
configuration exactly.

The multi-task ChromBPNet trainer exposes this as `--cosine-weight` for the
default `multinomial-mse` loss. Because profile MNLL and adaptive weighted
count MSE can be hundreds of loss units while cosine distance is bounded,
the coefficient should be calibrated from gradient magnitudes or a controlled
validation pilot rather than assumed to be 1.

`MultitaskBPNetDynamicCosineLoss` instead weights cosine distance by the
current weighted count error. With `A = alpha * log_count_MSE` and
`D = mean(1 - cosine)`, its objective is:

```text
L = beta * profile_MNLL + count_anchor_weight * A
    + dynamic_cosine_scale * A * D
```

The trainer selects this loss with `--dynamic-cosine-scale VALUE`. The default
`--count-anchor-weight 1` gives `P + A + VALUE*A*D`; setting the anchor to zero
gives the DeepPBMC-style product `P + VALUE*A*D` while retaining independent
profile supervision. The count-derived cosine coefficient is not detached, so
the product differentiates through both count MSE and cosine distance.
`--dynamic-cosine-scale` is mutually exclusive with `--cosine-weight` and the
one-versus-rest differential objective.

CREsted 1.4's `CosineMSELogLoss` similarly combines log-scale MSE with
cross-output cosine similarity. Its coefficient is dynamic—clipped between
1 and the configured `max_weight` (100 in the released DeepPBMC checkpoint).
Cerberus intentionally exposes an independent fixed coefficient because its
objective also contains profile MNLL and an adaptively weighted count loss;
the numeric coefficient is therefore not transferable between the two loss
scales.

For a count-only architecture ablation, `MultitaskBPNetCosineMSELogLoss`
applies CREsted's exact dynamic cosine + log-MSE objective to a BPNet or
ChromBPNet model's reconstructed per-task mean counts and ignores profile
logits. The multi-task trainer selects it with
`--loss crested-cosine-mse`. Its default `--crested-max-weight 100` matches
the released specificity fine-tuning checkpoint; use `1` explicitly for
CREsted-style base training.

To isolate count-head parameterization without removing profile supervision,
`MultitaskChromBPNet(accessibility_count_mode="softplus_mean",
bias_count_mode="profile_only")` interprets each accessibility count-head
scalar as a direct positive mean via softplus. It converts that mean to
`log(mean * output_len + count_pseudocount)` only to preserve the existing
profile/count loss, metric, and prediction interfaces. The multitask trainer
exposes this as `--accessibility-count-mode softplus_mean`; its default
`log_counts` mode is unchanged.

Controlled DeepPBMC-style architecture ablations can be applied only to the
accessibility branch while the frozen bias/profile correction remains intact.
`BPNet` accepts separate stem and tower activations, optional BatchNorm after
the stem and each dilated convolution, and separate stem/residual dropout.
The multitask trainer exposes these as
`--accessibility-stem-activation`, `--accessibility-tower-activation`,
`--accessibility-batch-norm`, `--accessibility-stem-dropout`, and
`--accessibility-dropout`. `--accessibility-l2` adds an explicit
convolution-kernel L2 term over only the accessibility stem and dilated tower;
it does not regularize the profile/count heads or use optimizer-wide weight
decay. Every option defaults to the original ChromBPNet behavior.

`DataConfig(reverse_complement_mode="paired")` explicitly presents a forward
and reverse-complement example for every training region, instead of sampling
one random orientation. Validation/test sets and interval manifests remain
unduplicated. The multitask trainer selects this contract with
`--reverse-complement-mode paired`; its default is `random`.

For hardware-matched reruns on fewer devices, the same trainer accepts
`--accumulate-grad-batches`; for example, batch size 128 with two accumulated
batches preserves the effective batch of a two-device, 128-per-device run.
`--val-batch-size` can pin validation memory use independently when a larger
single-device training batch is used.

### Usage

```python
from cerberus.models.bpnet import MultitaskBPNet

# Two-condition FOXA1 ChIP-seq example (LNCaP vs 22Rv1).
model = MultitaskBPNet(
    output_channels=["LNCAP", "22Rv1"],
    input_len=2114,
    output_len=1000,
    filters=64,
    n_dilated_layers=8,
)
# Returns ProfileCountOutput(logits=..., log_counts=...)
# logits:     (batch, 2, 1000)
# log_counts: (batch, 2)
```

For the companion differential loss see [DifferentialCountLoss](#differentialcountloss) below; for the end-to-end two-phase CLI that pairs both see [Two-phase multitask-differential training](usage.md#two-phase-multitask-differential-training).

### DifferentialCountLoss

**Implementation**: `cerberus.loss.DifferentialCountLoss`

Differential count-head fine-tuning loss. Supervises a pseudocount-shrunk predicted natural-log fold-change against the matching per-peak fold-change derived inline from the two-channel `(B, N, L)` targets tensor:

```
pred_delta = log((exp(log_counts[:, B]) + delta_count_pseudocount) /
                 (exp(log_counts[:, A]) + delta_count_pseudocount))
target_delta = log((sum_B + delta_count_pseudocount) /
                   (sum_A + delta_count_pseudocount))
```

where `sum_A` / `sum_B` are the length-sums of channels A / B and `delta_count_pseudocount` is on *linear* scale — same units as the length-summed signal, not a log-space offset. It is an empirical-Bayes shrinkage prior; the recommended value comes from `cerberus.pseudocount.resolve_noise_floor_pseudocount` (training-fold per-channel quantile, max across channels). Profile loss is disabled following Naqvi et al. 2025 — only the count heads are retargeted.

Single path: `forward(outputs, targets)` returns one MSE scalar. No kwargs, no shape branches, no optional regularizer. Targets must be `(B, N, L)` with `N >= max(cond_a_idx, cond_b_idx) + 1`.

```python
from cerberus.config import ModelConfig, PretrainedConfig

# Differential fine-tuning ModelConfig: same MultitaskBPNet architecture
# as the pretrained absolute-signal model, DifferentialCountLoss in place
# of MultitaskBPNetLoss, and the pretrained checkpoint listed under
# pretrained=[...].
model_config = ModelConfig(
    name="MultitaskBPNet_differential",
    model_cls="cerberus.models.bpnet.MultitaskBPNet",
    loss_cls="cerberus.loss.DifferentialCountLoss",
    loss_args={
        "cond_a_idx": 0,
        "cond_b_idx": 1,
        "delta_count_pseudocount": 150.0,
    },
    metrics_cls="cerberus.models.bpnet.DifferentialBPNetMetricCollection",
    metrics_args={"cond_a_idx": 0, "cond_b_idx": 1},
    model_args={"output_channels": ["LNCAP", "22Rv1"], "n_dilated_layers": 8},
    pretrained=[
        PretrainedConfig(
            weights_path="models/foxa1/phase1/single-fold/fold_0/model.pt",
            source=None, target=None,
        )
    ],
    count_pseudocount=150.0,  # stored for shared pseudocount/output metadata
)
```

`DifferentialCountLoss` is exported from `cerberus.loss`. The companion `DifferentialBPNetMetricCollection` (in `cerberus.models.bpnet`) exposes three keys scoring the same quantity the loss optimises:

- `mse_delta_log_counts` — MSE on the per-example delta log-counts.
- `rmse_delta_log_counts` — `sqrt(MSE)`, clamped at zero.
- `pearson_delta_log_counts` — Pearson correlation of predicted vs. target delta accumulated across the epoch.

All three derive `target_delta = log((sum_b + pc) / (sum_a + pc))` inline from the same `(B, N, L)` targets tensor the loss reads and compare it against `pred_delta = log((exp(log_counts[:, b]) + pc) / (exp(log_counts[:, a]) + pc))`. Its constructor kwargs are exactly the ones it uses — `cond_a_idx`, `cond_b_idx`, `delta_count_pseudocount`, `log1p_targets`. `instantiate_metrics_and_loss` injects `delta_count_pseudocount` (defaulting to the model's `count_pseudocount`) because the collection declares it; it passes no `count_pseudocount`/`log_counts_include_pseudocount` here, since the differential metrics have no absolute-count term.

For differential *attribution* on the fine-tuned model, pair it with `AttributionTarget(reduction="delta_log_counts", channels=(0, 1))` — see [Scalar attribution targets](usage.md#scalar-attribution-targets).

### Joint absolute + differential objective

`DifferentialCountLoss` above retargets a pretrained model's count heads to the log-fold-change *only* (profile loss disabled). When you instead want to train from scratch on the standard per-channel absolute profile/count objective **and** add the differential term, use:

- **`MultitaskBPNetJointDifferentialLoss`** (`cerberus.models.MultitaskBPNetJointDifferentialLoss`) — `MultitaskBPNetLoss` plus a delta-log-count MSE term between `cond_a_idx` and `cond_b_idx`. The delta term defaults to the same weight as the absolute count term (`alpha`); override via `delta_weight`. It uses two distinct pseudocounts: `count_pseudocount` for the absolute count loss and `delta_count_pseudocount` for the differential term (defaulting to `count_pseudocount` when unset).
- **`JointBPNetMetricCollection`** (`cerberus.models.JointBPNetMetricCollection`) — reports the absolute `BPNetMetricCollection` metrics together with the three differential metrics from `DifferentialBPNetMetricCollection`.

The end-to-end trainer is `tools/train_chrombpnet_multitask_differential_parallel.py` (the from-scratch counterpart to the phase-2-only `train_chrombpnet_multitask_differential.py`).

### Soft cross-condition classification objective

`MultitaskBPNetSoftmaxKLLoss` treats the existing per-task log-count outputs as
condition-class logits, without adding a separate learned classifier. For each
region, observed totals and predictions are converted to soft distributions
over tasks using the same temperature:

```text
target_p = softmax(log(observed_count + pseudocount) / temperature)
pred_q   = softmax(predicted_log_count / temperature)

L = beta * profile_MNLL
    + alpha * (absolute_log_count_MSE
               + classification_weight * temperature^2 * KL(target_p || pred_q))
```

At the default `temperature=1`, `target_p` is exactly the observed
`count + pseudocount` composition normalized across tasks. Lower temperatures
sharpen the winning task; higher temperatures retain more probability on
secondary tasks. The `temperature^2` factor approximately preserves the KL
gradient scale as both distributions are softened and is neutral at
temperature one.

The KL term is invariant to adding a common offset to every predicted
log-count for one region. It therefore trains cross-condition composition while
the unchanged absolute count MSE continues to determine the common count
scale. `classification_weight` is relative to `alpha`; setting it to zero is
exactly equivalent to `MultitaskBPNetLoss`.

The multitask ChromBPNet trainer selects this loss with:

```bash
python tools/train_chrombpnet_multitask.py \
    --targets-json targets.json \
    --pretrained-bias bias.pt \
    --peaks consensus_peaks.bed \
    --softmax-kl-weight 0.1 \
    --softmax-temperature 1 \
    --output-dir models/softmax_kl
```

The softmax-KL objective is supported with `--loss multinomial-mse` and is
mutually exclusive with fixed/dynamic cosine and one-versus-rest Huber
objectives. Its raw and temperature-scaled components are logged as
`softmax_kl_loss` and `temperature_scaled_softmax_kl_loss`.

### N-task one-versus-rest differential objective

For two or more tasks, `MultitaskBPNetOneVsRestLoss` keeps every absolute
profile/count target while adding a robust differential target for each task
against the mean of all remaining tasks. The stateless
`cerberus.one_vs_rest_contrast(values)` function subtracts the other tasks'
mean along the last dimension, for both predicted and observed
`log(count + pseudocount)`. It retains gradients, dtype and device and stores
no matrix or other checkpoint state:

```text
L = beta * profile_MNLL
    + alpha * (absolute_log_count_MSE
               + differential_weight * OVR_log_count_Huber)
```

`differential_weight` is therefore a ratio to the absolute count term, not an
independent raw coefficient. Setting it to zero is exactly equivalent to
`MultitaskBPNetLoss`. `huber_delta` controls the Huber transition point and
defaults to `1.0`.

```python
from cerberus.config import ModelConfig

model_config = ModelConfig(
    name="MultitaskBPNet_method1",
    model_cls="cerberus.models.bpnet.MultitaskBPNet",
    loss_cls="cerberus.models.bpnet.MultitaskBPNetOneVsRestLoss",
    loss_args={
        "alpha": "adaptive",
        "beta": 1.0,
        "num_tasks": 7,
        "differential_weight": 0.1,
        "huber_delta": 1.0,
    },
    metrics_cls="cerberus.models.bpnet.OneVsRestBPNetMetricCollection",
    metrics_args={"num_tasks": 7},
    model_args={
        "output_channels": [
            "task_0", "task_1", "task_2", "task_3",
            "task_4", "task_5", "task_6",
        ],
    },
)
```

### Cross-task terms from the configuration (`ComposedLoss`)

Each of the objectives above is a class that adds exactly one cross-task term, so two terms
at once needed a new class, and a term on a lineage or PCA basis had none.
`cerberus.loss.ComposedLoss` writes the objective in the configuration instead: a per-task
loss (`base_loss_cls`) plus any number of `terms`, each one three choices.

| Choice | Values | What it decides |
|---|---|---|
| `basis` | `absolute`, `one_vs_rest`, `pairwise`, or the path of a basis saved with `ContrastBasis.save` | how the tasks are combined; the basis is built for the number of tasks the model predicts, so no `num_tasks` is needed |
| `space` | `log` (default), `linear` | `log(count + pseudocount)`, where a term reads a difference between tasks, or counts, where `cosine` makes it invariant to a common scale (`linear` is for `absolute`) |
| `distance` | `huber` (`huber_delta`), `mse`, `l1`, `kl` (`temperature`), `cosine` | how the predicted and the observed vector are compared |
| `weight`, `scale` | a number; `count` (default) or `absolute` | `count` is relative to the count term, as `differential_weight` is above; `absolute` adds `weight * term` as it is, as `cosine_weight` does |

The classes above are the named combinations:

| Class | Term |
|---|---|
| `MultitaskBPNetOneVsRestLoss(differential_weight=w)` | `{basis: one_vs_rest, distance: huber, weight: w}` |
| `MultitaskBPNetSoftmaxKLLoss(classification_weight=w, temperature=T)` | `{basis: absolute, distance: kl, weight: w, temperature: T}` |
| `MultitaskBPNetCosineLoss(cosine_weight=w)` | `{basis: absolute, space: linear, distance: cosine, weight: w, scale: absolute}` |

`tests/losses/test_composed_loss.py` holds the composed objective to each class's number. In
[`examples/configs/model.yaml`](configuration.md#model-configuration), select `objective: composed`
and edit `loss_args.terms`. The equivalent full loss configuration is

```yaml
model_config:
  loss_cls: cerberus.loss.ComposedLoss
  loss_args:
    base_loss_cls: cerberus.models.bpnet.MultitaskBPNetLoss
    terms:
      - {basis: absolute, distance: kl, weight: 10.0}
      - {basis: one_vs_rest, distance: huber, weight: 1.0}
```

`alpha` and `beta` of the model file are kept: any argument that is not `base_loss_cls`,
`base_loss_args`, `terms` or `count_pseudocount` goes to the base loss, so `alpha: adaptive`
still resolves from the training fold. Each term's loss is logged under its name
(`absolute_kl_loss`, `one_vs_rest_huber_loss`), next to the components of the base loss.

The base loss must read its log counts as `log(count + pseudocount)` (the MSE-multinomial
family); a Poisson or negative-binomial objective is refused, because the terms would
compare values on another scale.

Two limits worth knowing. A saved basis is checked against the number of tasks the model
predicts, not against their names: a lineage or PCA basis saved in another task order would
train on the wrong contrasts, so save it from the sorted names of `data_config.targets`. And
`alpha: adaptive` belongs next to `base_loss_cls`, not inside `base_loss_args`: the training
code resolves the sentinel in the top level of `loss_args` only, and a composed objective
refuses it inside `base_loss_args` rather than letting the string reach the base loss.

### Independent one-versus-rest evaluation and attribution

`cerberus.one_vs_rest_contrast(values)` subtracts the mean of the other tasks
along the final dimension. It preserves floating-point dtype, device and
gradients without parameters or checkpoint state. Evaluation and attribution
derive contrasts from ordinary log-count outputs independently of training.

```python
from cerberus.models import OneVsRestBPNetMetricCollection

metrics = OneVsRestBPNetMetricCollection(
    num_tasks=7,
    count_pseudocount=1.0,
    log_counts_include_pseudocount=True,
    log1p_targets=False,
)
metrics.update(predictions, observed_profiles)
values = metrics.compute()
```

Set these conventions to match the actual predictions and targets: the input
above is `log(total + 1)` and the targets are linear per-base profiles. Do not
infer them from the loss name. The training module still injects its known
pseudocount convention when constructing training-time metrics.

The collection contains an atomic `OneVsRestLogCountsMetrics` metric. It
converts OVR inputs once per update (or batch-level call), then uses standard
tensor MSE/MAE and the shared streaming per-task Pearson metric.
Pearson is the `nanmean` across tasks, not a flattened correlation; undefined
task correlations are omitted, and an entirely undefined set returns `NaN`.
Its constant/near-zero variance handling now follows `PerTaskPearsonCorrCoef`
(TorchMetrics), replacing the prototype's absolute denominator cutoff of
`1e-8`. Very small nonconstant contrasts can therefore yield different results
from the prototype. OVR Pearson keeps only per-task statistics, not all region
predictions. Automatic metric state grouping is disabled: identical first-batch
values do not make absolute-profile and contrast metrics interchangeable.

The former uncommitted individual OVR MSE, MAE and Pearson wrappers have been
removed. Use this collection for combined absolute/contrast evaluation, or
use the atomic metric directly when only OVR evaluation is needed:

```python
from cerberus import OneVsRestLogCountsMetrics
from cerberus.models import OneVsRestBPNetMetricCollection
from torchmetrics import MetricCollection

ovr = OneVsRestLogCountsMetrics(num_tasks=7, count_pseudocount=1.0)
ovr_values = ovr(predictions, observed_profiles)

# Nesting does not discard the OVR input transformation.
combined = MetricCollection([OneVsRestBPNetMetricCollection(num_tasks=7)])
combined.update(predictions, observed_profiles)
values = combined.compute()
```

`compute()` and batch-level calls retain the three OVR result names. For
direct metric access, `combined["ovr_log_counts"]` is the atomic metric, and
its `.metrics` collection contains the three tensor metrics. Those inner
metrics accept normalized contrast tensors, not model-output objects.
The atomic wrapper delegates caching, accumulation and synchronization to
TorchMetrics child metrics, so computing between updates, reset and clone
retain their normal behavior. Alternatively, apply `one_vs_rest_contrast`
to normalized tensors and use ordinary tensor metrics directly.

The uncommitted experimental `emit_one_vs_rest_log_counts` option and
model-owned OVR state were removed on 2026-09-08. Previously saved configs
containing that option (including `False`) and OVR model checkpoints are not
supported by this API; no automatic migration or permissive loading is added.
The old implementation is recorded in the internal OVR refactor history.

The metric collection retains the standard absolute BPNet metrics and adds
`mse_ovr_log_counts`, `mae_ovr_log_counts`, and
`pearson_ovr_log_counts`; Pearson is computed per OVR coordinate across
regions and then macro-averaged across tasks.

For target-free interpretation of task `c`, use
`AttributionTarget(model, reduction="one_vs_rest_log_counts", channels=c)`.
The existing TF-MoDISco exporter exposes the same reduction through
`--target-mode one_vs_rest_log_counts --target-channel c`.

### References
- bpAI-TAC: Chandra et al. (2025). *Refining sequence-to-activity models by increasing model resolution.* bioRxiv 2025.01.24.634804.
- Naqvi et al. (2025). *Transfer learning reveals sequence determinants of the quantitative response to transcription factor dosage.* Cell Genomics. PMC11160683.

## ConvNeXtDCNN (ASAP)

**Implementation**: `cerberus.models.ConvNeXtDCNN`
**Source**: `src/cerberus/models/asap.py`

A large-capacity architecture combining a ConvNeXtV2 stem with a Basenji-style dilated residual tower (DCNN). Designed for high-resolution profile prediction over a wide genomic context.

### Key Features
*   **ConvNeXtV2 Stem**: Modern CNN building block with LayerScale and Global Response Normalization (GRN) for initial feature extraction.
*   **MaxPool Downsampling**: 2× stride after the stem to halve the spatial resolution before the residual tower.
*   **Basenji Dilated Residual Tower**: Stack of residual blocks with exponentially increasing dilations (`rate_mult=1.5`), each consisting of a dilated convolution followed by a pointwise convolution with a zero-initialized BN gamma (enabling smooth residual learning from initialization).
*   **Configurable Depth and Width**: `residual_blocks` (default 11), `filters0` (default 256), `filters1` (default 128).
*   **Output**: Returns `ProfileLogRates(log_rates=...)` consumed by `ProfilePoissonNLLLoss`.
*   **I/O**: Default 2048bp → 512 bins at 4bp resolution (2048bp coverage). Output bins = `input_len / output_bin_size`.

### Recommended Training Settings

| Parameter | Value |
|---|---|
| Optimizer | `adamw` |
| Learning rate | `1e-3` |
| Weight decay | `0.01` |
| Scheduler | `cosine` with 10 warmup epochs |
| Min LR | `1e-5` |
| Loss | `ProfilePoissonNLLLoss(log_input=True, log1p_targets=True)` |

### Loss: ProfilePoissonNLLLoss

In [`model.yaml`](configuration.md#model-configuration), select `backbone: asap`
with `objective: auto` and `metrics: auto`. The following protocol settings
reproduce the example window. The loss and metrics convert the targets back to
linear units before comparing them with the predicted rates.

```yaml
data_config:
  input_len: 2048
  output_len: 2048
  output_bin_size: 4
  log_transform: true
```

### Usage
```python
from cerberus.models.asap import ConvNeXtDCNN

# Default: 2048bp -> 512 bins (2048bp at 4bp resolution)
model = ConvNeXtDCNN(
    input_len=2048,
    output_len=2048,
    output_bin_size=4,
    input_channels=["A", "C", "G", "T"],
    output_channels=["signal"],
)
# Returns ProfileLogRates(log_rates=...)  shape: (batch, output_channels, 512)
```

## BiasNet

**Implementation**: `cerberus.models.BiasNet`
**Source**: `src/cerberus/models/biasnet.py`

A lightweight bias model for Tn5 enzymatic sequence preference. Uses a plain Conv1d + ReLU stack with residual connections and valid padding. Designed for ChromBPNet-style bias factorization in the Dalmatian model.

All operations are `nn.Module`-based (no `F.relu`) for full DeepLIFT/DeepSHAP compatibility via captum.

### Architecture

- **Stem**: 2-layer `[11, 11]` Conv1d + ReLU (valid padding)
- **Body**: 5 × SimpleResidualBlock (Conv1d + ReLU + Dropout + Residual, k=9, dilation=1)
- **Head**: Single linear Conv1d(f, 1, 45) spatial conv (valid padding)
- **Count**: GlobalAvgPool → Linear → ReLU → Linear

Default configuration: 12 filters, 105bp RF, ~9.3K params.

### Key Features
*   **DeepLIFT/DeepSHAP compatible**: Only Conv1d, ReLU, and residual add — all have well-defined captum propagation rules.
*   **Linear profile head**: A single spatial convolution (no pointwise + ReLU) maximizes interpretability for attribution methods.
*   **Valid padding**: Ensures no zero-padding artifacts; strictly maps input to output geometrically.
*   **Residual connections**: Enable gradient flow through the 5-layer tower without normalization layers.

### Recommended Training Settings

| Parameter | Value |
|---|---|
| Optimizer | `adamw` |
| Learning rate | `1e-3` |
| Weight decay | `1e-4` |
| Adam ε | `1e-8` |
| Scheduler | `default` (constant) |
| Loss | `MSEMultinomialLoss` (`count_weight="adaptive"`) |
| Sampler | `negative_peak` (background regions only) |

### Training Tool

Use `tools/train_biasnet.py` for command-line training:

```bash
# Train on negative peaks (default — bias-only training)
python tools/train_biasnet.py \
    --bigwig path/to/signal.bw \
    --peaks path/to/peaks.narrowPeak \
    --output-dir models/my_bias_model

# Train on peaks + background (like Pomeranian)
python tools/train_biasnet.py \
    --bigwig path/to/signal.bw \
    --peaks path/to/peaks.narrowPeak \
    --output-dir models/my_bias_model \
    --sampler-type peak

# Cosine schedule with warmup
python tools/train_biasnet.py \
    --bigwig path/to/signal.bw \
    --peaks path/to/peaks.narrowPeak \
    --output-dir models/my_bias_model \
    --scheduler-type cosine --warmup-epochs 10
```

### Usage
```python
from cerberus.models import BiasNet

model = BiasNet(
    input_len=1128,
    output_len=1024,
    filters=12,
    n_layers=5,
)
# Returns ProfileCountOutput(logits=..., log_counts=...)
```

## Dalmatian

**Implementation**: `cerberus.models.Dalmatian`
**Source**: `src/cerberus/models/dalmatian.py`

An end-to-end bias-factorized sequence-to-function model for ATAC-seq data. Replaces ChromBPNet's two-stage training (freeze bias, then train signal) with joint training of a BiasNet and a Pomeranian SignalNet, using architectural constraints, gradient separation, and a peak-conditioned loss to separate Tn5 enzyme bias from regulatory signal.

The name "Dalmatian" follows the dog-breed naming convention (BPNet, Pomeranian) and alludes to the two-component spotted pattern.

### Architecture

Dalmatian composes two sub-networks:

- **BiasNet** (~9.3K params): Lightweight Conv1d+ReLU stack with short receptive field (~105bp) to capture local Tn5 sequence bias. Uses 12 filters, 5 residual tower layers (all dilation=1), kernel size 9, two-layer stem `[11,11]`, linear profile head (k=45). Fully DeepLIFT/DeepSHAP compatible.
- **SignalNet** (~2-3M params): Full Pomeranian with long receptive field (~1089bp) to capture regulatory grammar (TF footprints, nucleosome positioning). Uses 256 filters, 8 dilated layers `[1,1,2,4,8,16,32,64]`, kernel size 9, two-layer stem `[11,11]`, profile kernel 45.

Their outputs are combined:
- **Profile**: logit addition (`combined_logits = bias_logits + signal_logits`)
- **Counts**: log-space addition via logsumexp (`combined_log_counts = logsumexp(bias_log_counts, signal_log_counts)`)

### Key Features
*   **Gradient separation**: Bias outputs are `.detach()`-ed before combining with signal outputs, so the combined reconstruction loss (L_recon) trains only SignalNet. BiasNet receives gradients exclusively from L_bias (background reconstruction). This replicates ChromBPNet's freeze-bias design without requiring a two-stage training procedure.
*   **Signal presets**: `signal_preset="large"` (f=256, expansion=2, ~3.9M params) or `signal_preset="standard"` (default, f=64, expansion=1, ~150K params — matches standalone Pomeranian K9). Individual `signal_args` entries override the preset. Experiments (exp20) show the 24x parameter difference buys <0.01 profile Pearson.
*   **Sub-model configuration via `bias_args`/`signal_args`**: Forwarding dicts that use native sub-model parameter names (e.g. `bias_args={"filters": 24}` instead of `bias_filters=24`). Shared params (`input_len`, `output_len`, etc.) are injected automatically.
*   **Shared bias** (`shared_bias=False`): When `True`, BiasNet has a single output channel (`["bias"]`) while SignalNet has N channels. This enables multi-task training where Tn5 bias is sequence-dependent (shared across cell types) but regulatory signal is cell-type-specific.
*   **Per-channel counts**: Both sub-models use `predict_total_count=False` because ATAC-seq channels represent independent samples (not forward/reverse strands).
*   **Clean geometry**: SignalNet shrinkage exactly maps `input_len` to `output_len` with no excess cropping. BiasNet receives a center-cropped input sized to its own receptive field needs. Both sub-models own their geometry via `compute_shrinkage()` staticmethods.
*   **Input validation**: Rejects configurations where SignalNet shrinkage doesn't produce the exact `output_len`.
*   **DeepLIFT-compatible bias model**: BiasNet uses only Conv1d + ReLU + residual add, all with well-defined captum propagation rules.

### Output: FactorizedProfileCountOutput

Returns a `FactorizedProfileCountOutput` (extends `ProfileCountOutput`) containing both the combined predictions and the decomposed bias/signal components:

```python
@dataclass
class FactorizedProfileCountOutput(ProfileCountOutput):
    bias_logits: torch.Tensor       # (B, C, L)
    bias_log_counts: torch.Tensor   # (B, C)
    signal_logits: torch.Tensor     # (B, C, L)
    signal_log_counts: torch.Tensor # (B, C)
```

This is fully compatible with existing losses and metrics that expect `ProfileCountOutput` (they see `logits` and `log_counts`), while the decomposed fields enable the peak-conditioned `DalmatianLoss`.

### Loss: DalmatianLoss

`DalmatianLoss` wraps any profile+count base loss (e.g., `MSEMultinomialLoss`) and adds a peak-conditioned bias term:

```
L = L_recon(combined, target)                          # all examples
  + bias_weight * L_bias(bias_only, target)            # background only
```

- **L_recon**: Standard reconstruction loss on the combined output (all examples). Gradients flow only to SignalNet (bias outputs are detached before combining).
- **L_bias**: Reconstruction loss using only the bias component (background/non-peak examples only). This is the sole gradient source for BiasNet, forcing it to learn Tn5 bias rather than TF footprints.
- **`interval_source`**: A per-example string identifying the sub-sampler that produced each interval (e.g. `"IntervalSampler"` for peaks, `"ComplexityMatchedSampler"` for background). Passed as batch context via `**kwargs` — `CerberusModule._shared_step` automatically forwards all non-input/target batch fields as keyword arguments. `DalmatianLoss` converts this to a peak mask internally.

No explicit signal suppression term is needed — gradient detach already prevents SignalNet from activating on background (verified in exp21: removing the L1 penalty had zero measurable effect).

```python
from cerberus.config import ModelConfig

# Single-task Dalmatian
model_config = ModelConfig(
    name="Dalmatian",
    model_cls="cerberus.models.dalmatian.Dalmatian",
    loss_cls="cerberus.loss.DalmatianLoss",
    loss_args={
        "base_loss_cls": "cerberus.loss.MSEMultinomialLoss",
        "base_loss_args": {"count_per_channel": True},
        "bias_weight": 1.0,
    },
    metrics_cls="cerberus.models.pomeranian.PomeranianMetricCollection",
    metrics_args={},
    model_args={
        "input_channels": ["A", "C", "G", "T"],
        "output_channels": ["signal"],
        "signal_preset": "standard",
        "bias_args": {"filters": 12, "dropout": 0.1},
        "signal_args": {"dropout": 0.1},
    },
)

# Multi-task Dalmatian with shared bias (scATAC-seq)
model_config_multitask = ModelConfig(
    name="Dalmatian",
    model_cls="cerberus.models.dalmatian.Dalmatian",
    loss_cls="cerberus.loss.DalmatianLoss",
    loss_args={
        "base_loss_cls": "cerberus.loss.MSEMultinomialLoss",
        "base_loss_args": {"count_per_channel": True},
        "bias_weight": 0.0,  # frozen bias, no L_bias needed
    },
    metrics_cls="cerberus.models.pomeranian.PomeranianMetricCollection",
    metrics_args={},
    model_args={
        "input_channels": ["A", "C", "G", "T"],
        "output_channels": ["cell_type_1", "cell_type_2", "cell_type_3"],
        "signal_preset": "standard",
        "shared_bias": True,  # 1-channel BiasNet, N-channel SignalNet
    },
)
```

### Usage
```python
from cerberus.models import Dalmatian
from cerberus.loss import DalmatianLoss

# Single-task: 2112bp -> 1024bp
model = Dalmatian(
    input_len=2112,
    output_len=1024,
    input_channels=["A", "C", "G", "T"],
    output_channels=["signal"],
)

# Multi-task with shared bias (e.g. 14 scATAC-seq cell types)
model_mt = Dalmatian(
    output_channels=["ct1", "ct2", "ct3"],
    shared_bias=True,  # 1-channel BiasNet, 3-channel SignalNet
    bias_args={"filters": 12},
    signal_args={"dropout": 0.1},
)

loss = DalmatianLoss(
    base_loss_cls="cerberus.loss.MSEMultinomialLoss",
    bias_weight=1.0,
)

# Returns FactorizedProfileCountOutput with combined + decomposed fields
out = model(torch.randn(2, 4, 2112))
# out.logits, out.log_counts       -- combined
# out.bias_logits, out.bias_log_counts    -- bias component
# out.signal_logits, out.signal_log_counts -- signal component
```

### Training Tool

Use `tools/train_dalmatian.py` for command-line training:

```bash
# Bulk pseudobulk (all cell types merged)
python tools/train_dalmatian.py \
    --bigwig "tests/data/scatac_kidney_pseudobulk/bulk.bw" \
    --peaks "tests/data/scatac_kidney_pseudobulk/bulk_merge.narrowPeak.bed.gz" \
    --output-dir models/kidney_dalmatian

# Or use the example script
bash examples/scatac_kidney_dalmatian.sh
```

### Multi-Task Training

Use `tools/train_dalmatian_multitask.py` for multi-task training on multiple BigWig targets (e.g. scATAC-seq cell-type pseudobulk). Targets are specified via a JSON file:

```json
{
  "cell_type_1": {"bigwig": "path/to/ct1.bw", "peaks": "path/to/ct1.bed"},
  "cell_type_2": {"bigwig": "path/to/ct2.bw", "peaks": "path/to/ct2.bed"}
}
```

The [shared consensus](preprocessing.md#multi-task-bigwigs-and-peak-sets)
merges overlapping peaks across tasks. Pass `--peaks shared.bed` to use
an existing region set unchanged.

```bash
python tools/train_dalmatian_multitask.py \
    --targets-json targets.json \
    --shared-bias \
    --pretrained-bias bias_model.pt --freeze-bias \
    --bias-weight 0.0 \
    --output-dir models/multitask

# Or use the example script
bash examples/scatac_kidney_dalmatian_multitask.sh
```

### Pretrained Bias Loading

Load a pre-trained BiasNet to skip bias re-training. This is equivalent to ChromBPNet's two-stage approach (freeze bias, train signal) but in a single training run:

```bash
# Frozen pre-trained bias (ChromBPNet-equivalent)
python tools/train_dalmatian.py \
    --bigwig signal.bw --peaks peaks.bed \
    --pretrained-bias pretrained/biasnet/atac_k562.pt \
    --freeze-bias \
    --output-dir models/dalmatian_frozen_bias

# Warm-start bias (fine-tune both sub-models)
python tools/train_dalmatian.py \
    --bigwig signal.bw --peaks peaks.bed \
    --pretrained-bias pretrained/biasnet/atac_k562.pt \
    --output-dir models/dalmatian_finetuned
```

The pretrained weight loading system is generic — any training tool supports `--pretrained` for whole-model warm-starting (e.g., `python tools/train_pomeranian.py --pretrained model.pt ...`).

Internally, pretrained configs use `source` and `target` fields to support flexible weight mapping:

| Use case | source | target |
|----------|--------|--------|
| Standalone BiasNet → Dalmatian bias | None | "bias_model" |
| Full Dalmatian checkpoint → Dalmatian bias | "bias_model" | "bias_model" |
| Full Dalmatian checkpoint → whole Dalmatian | None | None |
| Standalone Pomeranian → Dalmatian signal | None | "signal_model" |

## Cherimoya (native)

**Implementation**: `cerberus.models.CherimoyaNative`, built from
`cerberus.layers.CheriBlock`. Plain PyTorch; the upstream package is not
required.

The architecture matches upstream Cherimoya with unstranded outputs and no
control tracks: a kernel-21 stem with tanh GELU, `n_layers` Cheri blocks
with dilations `1, 2, ..., 2**(n_layers-1)`, a kernel-75 profile head, and a
count head on the mean of the trimmed trunk features. Each `CheriBlock`
applies a 3-tap dilated depthwise convolution, a per-example normalization
over the whole `(channels, length)` plane (`group_norm` with one group,
eps `1e-3`), a bias-free `C -> expansion*C -> C` MLP with tanh GELU, and a
residual scaled by `residual_scale`.

- Parameter names, shapes and the seeded initialization order match
  upstream, so `random_state=42` gives upstream's initial weights.
- `CherimoyaNative.from_upstream_checkpoint(path, output_channels)` loads
  an upstream `.torch` checkpoint (dropping its loss weights).
- Counts predict `log(total + 1)`; use `count_pseudocount=1.0`.
- Tests check initialization, outputs and input gradients against values
  recorded from upstream `cherimoya==0.2.1`; the upstream package is not a
  dependency.
- Not reproduced: upstream's Triton kernels, control tracks, and stranded
  (joint-multinomial) signal groups. On an A100, eager training steps take
  about 1.4x upstream's fused-kernel time.

### The upstream recipe as independent switches

Each piece of upstream's training recipe is a separate Cerberus option, so
any one can be turned on or off without the others:

| Piece | Cerberus option |
|---|---|
| Learned profile/count loss weights | `loss_cls="cerberus.loss.UncertaintyWeightedLoss"` |
| Muon for block projections, AdamW otherwise | `optimizer="muon_adamw"` + `optimizer_args` |
| SGD with momentum for the loss weights | `optimizer_args` `loss_lr`, `loss_momentum` |
| Linear warmup then cosine decay, per step | `scheduler_type="warmup_cosine"` |
| EMA weights for validation and checkpoints | `ema_decay=0.999` |
| Select by validation count Pearson | `checkpoint_monitor="val_pearson_log_counts"`, `checkpoint_mode="max"` |

`UncertaintyWeightedLoss` wraps a profile/count loss and learns one scale
`sigma_k` per component: `sum_k L_k / (2 sigma_k^2) + sum_k log(sigma_k)^2`
(upstream's squared-log variant of Kendall et al. 2018). Once the profile
scale's gradient magnitude from the last training step falls below
`freeze_grad_threshold` at an epoch end, the scales stop learning and the
regularizer is dropped. With one output channel this equals upstream's
per-group weighting; with several channels it learns one scale per loss
component, not per channel.

The configuration below reproduces upstream's single-track recipe
(muon_lr 0.025, AdamW lr 1e-3, two warmup epochs from 1% of the LR, cosine
to 1e-5, EMA 0.999). On seven PBMC single-task models it matched the
upstream run within 0.001-0.005 Pearson r on held-out OCRs (one seed each).

```python
from cerberus.config import ModelConfig, TrainConfig

model_config = ModelConfig(
    name="CherimoyaNative",
    model_cls="cerberus.models.cherimoya_native.CherimoyaNative",
    model_args={"output_channels": ["B_cell"], "random_state": 42},
    loss_cls="cerberus.loss.UncertaintyWeightedLoss",
    loss_args={
        "base_loss_cls": "cerberus.models.bpnet.BPNetLoss",
        "base_loss_args": {"alpha": 1.0, "beta": 1.0},
    },
    metrics_cls="cerberus.models.bpnet.BPNetMetricCollection",
    metrics_args={},
    pretrained=[],
    count_pseudocount=1.0,
)
train_config = TrainConfig(
    batch_size=64, max_epochs=20, patience=20,
    optimizer="muon_adamw", learning_rate=1e-3, weight_decay=0.0, adam_eps=1e-8,
    optimizer_args={"muon_lr": 0.025, "muon_weight_decay": 0.03,
                    "muon_exclude": ["linear"], "loss_lr": 1e-3, "loss_momentum": 0.9},
    scheduler_type="warmup_cosine",
    scheduler_args={"warmup_epochs": 2, "start_factor": 0.01, "min_lr": 1e-5,
                    "constant_groups": ["loss_weights"]},
    ema_decay=0.999,
    checkpoint_monitor="val_pearson_log_counts", checkpoint_mode="max",
    filter_bias_and_bn=False, reload_dataloaders_every_n_epochs=0,
)
```

Train with `matmul_precision="high"` to match upstream's TF32 setting.
`muon_exclude=["linear"]` keeps the count head on AdamW, as upstream does.
The switches are model-agnostic: `muon_adamw` routes every `nn.Linear`
weight not excluded, and `UncertaintyWeightedLoss` wraps any loss of the
BPNet/MSE-multinomial family.

## AlphaGenome fine-tuning (AlphaGenomeFinetune)

**Implementation**: `cerberus.models.AlphaGenomeFinetune`, a wrapper around the
[alphagenome-pytorch](https://github.com/genomicsxai/alphagenome-pytorch) port
of AlphaGenome 1. The architecture is imported, not re-implemented. Install the
pinned port with `pip install 'cerberus[alphagenome]'`
(`alphagenome-pytorch==0.3.1`). The weights are not shipped with cerberus:
download e.g. `model_fold_1.safetensors` from the port's Hugging Face page
(`gtca/alphagenome_pytorch`, which has `model_all_folds` and `model_fold_0` to
`model_fold_3`). They remain under Google DeepMind's AlphaGenome model terms.
Pick the fold whose held-out chromosomes match your test split. `all_folds`
was trained on every chromosome.

The model keeps only the path to the 128 bp embeddings: sequence encoder,
organism embedding, the 9-block Transformer tower (with pair updates) and the
128 bp output embedder. The 1 bp decoder, pair output embedder and the released
assay heads are dropped. The 128 bp embeddings `(B, L/128, 3072)` are flattened
bin-major and a linear head maps them to one value per output channel, plus a
fixed per-channel `offset` buffer. The output is a
`LogCountOutput(predictions=(B, n_outputs))`, e.g. natural-log1p counts: a
`PeakRegressionOutput` that states its values are log counts.

| Argument | Meaning |
|---|---|
| `input_len` | input length in bp, a multiple of 2048 (2048 bp -> 16 bins) |
| `output_len`, `output_bin_size` | accepted and stored for the shared model interface; the output is one value per channel, so they do not change the model |
| `input_channels` | must be `["A", "C", "G", "T"]` (the default); extra input tracks are rejected, since the pretrained encoder reads one-hot DNA only |
| `output_channels` | one output per name |
| `weights` | released `.safetensors`/`.pth` file of the full port model; `None` = random init |
| `precision` | `"bf16"` (default) or `"fp32"`, see below |
| `organism_index` | 0 human, 1 mouse |
| `gradient_checkpointing` | recompute encoder and Transformer blocks in backward |

**Precision** belongs to the trunk. `"bf16"` is AlphaGenome's own policy:
parameters float32, computation and embeddings bfloat16, as the port does it
(explicit casts inside `torch.autocast`). `"fp32"` computes in float32
throughout. The head always runs in float32. `model.compute_dtype` reports the
trunk's arithmetic dtype; record it with any attribution result, since a
numerical tolerance means something different in bf16 (epsilon 2^-8) and fp32.
Keep a Lightning trainer at `precision="32-true"` when using this model. An
outer `bf16-mixed` autocast would also run the head in bfloat16.

Pretrained RMS batch-norm variances are buffers and stay fixed in training;
their scale and offset train. The port has no dropout, so `train()` and
`eval()` compute the same function.

```python
from cerberus.models import AlphaGenomeFinetune

model = AlphaGenomeFinetune(
    output_channels=["B_cell", "CD4_T_cell"],
    input_len=2048,
    weights="model_fold_1.safetensors",
    precision="bf16",
)
out = model(onehot)            # onehot: (B, 4, 2048), A/C/G/T
out.predictions                # (B, 2) float32
model.trunk_parameters()       # everything but the head
```

For the experiment runner use `backbone: alphagenome` and set
`backbone_args.alphagenome.weights` in [`model.yaml`](configuration.md#model-configuration).
`auto` derives both the loss and the per-task metric count from the final targets.

The constructor takes the shared `input_len`/`output_len`/`output_bin_size`/
`input_channels`/`output_channels` arguments first, like the other Cerberus
models, so `ModelConfig.model_cls="cerberus.models.AlphaGenomeFinetune"` names
it and `instantiate_model` builds it from `model_args` such as:

```python
model_args={
    "input_channels": ["A", "C", "G", "T"],
    "output_channels": ["B_cell", "CD4_T_cell"],
    "weights": "model_fold_1.safetensors",
    "precision": "bf16",
}
```

The head's outputs are per-task log counts, so train it with
`loss_cls="cerberus.loss.LogCountSoftmaxKLLoss"` (log-count MSE plus an
optional cross-task softmax KL; `classification_weight=10` is the AlphaGenome
S3 `kl10` objective) and
`metrics_cls="cerberus.metrics.LogCountRegressionMetricCollection"`, with
`count_pseudocount=1.0`. `CosineMSELogLoss` also accepts a
`PeakRegressionOutput` but treats it as linear signal (DeepPBMC's convention),
which does not match this head. Keep the Lightning precision at `32-true`
and, to select checkpoints on the log-count MSE as the JAX recipe did, set
`checkpoint_monitor="val_count_loss"`.

The log counts are read for scoring and attribution through the same
[`Quantity`](interpret.md#quantities) as a profile + count model:
`Quantity("log_counts").readout(model)` and `LogCountsReadout(model)` return
`predictions` (the output's `log_counts`), and `ContrastReadout` or
`AttributionTarget(model, "one_vs_rest_log_counts", c)` put a contrast on them.
The model has no profile, so the profile quantities raise.

The released weight matrices are stored in bfloat16 (286.2 of the 286.6 M trunk
parameters). The wrapper loads them into float32 parameters, so optimizer
updates are not rounded to the bfloat16 grid.

## ChromBPNet

**Implementation**: `cerberus.models.ChromBPNet`
**Source**: `src/cerberus/models/chrombpnet.py`

Bias-factorized ATAC model composed of two `BPNet` sub-networks following the chrombpnet-pytorch architecture (the accessibility branch can be another architecture; see [below](#other-accessibility-architectures)). Returns a plain `ProfileCountOutput` so it plugs into the standard Cerberus loss / metric / prediction infrastructure (unlike `Dalmatian`, which uses the decomposed `FactorizedProfileCountOutput` for gradient routing).

### Key Features

- **Accessibility branch** (`accessibility_model`): large `BPNet` — `filters=512`, `n_dilated_layers=8`. Learns regulatory grammar.
- **Bias branch** (`bias_model`): smaller `BPNet` — `filters=128`, `n_dilated_layers=4`. Captures Tn5 enzymatic sequence preference; typically loaded pre-trained on background regions and frozen during stage-2 training (via `ModelConfig.freeze`). Train the bias-branch checkpoint with `tools/train_chrombpnet_bias.py` (sampler defaults to `negative_peak` so the model fits on background regions).
- **Profile combination**: raw logit addition (`acc.logits + bias.logits`).
- **Count combination** (`bias_count_mode`): controls how the bias branch contributes to count predictions.
    - `"profile_and_counts"` (default, reference behaviour): `torch.logaddexp(acc.log_counts, bias.log_counts + bias_logcount_offset)` — numerically stable form of `log(exp(acc) + exp(bias_offset))`.
    - `"profile_only"`: bias contributes only to profile logits; the final log-counts come entirely from the accessibility branch. Matches bpAI-TAC's treatment of Tn5 bias as a local profile-shape effect rather than a count signal. `bias_logcount_offset` becomes a no-op in this mode; the trainer logs a warning and skips offset estimation if `--adjust-bias-logcounts` is also set.
- **`bias_logcount_offset`**: non-trainable scalar buffer added to the bias branch's log-count predictions before `logaddexp` combination (only when `bias_count_mode="profile_and_counts"`). Mirrors the chrombpnet-pytorch bias-count calibration step. Update in place via `model.bias_logcount_offset.fill_(value)`.
- **`accessibility_log_counts(x)`**: the accessibility branch's per-task log counts alone (after the `accessibility_count_mode` conversion), so attributions can exclude the Tn5 bias branch (see [`LogCountsReadout`](interpret.md#what-is-attributed)).
- **`accessibility_log_counts_from_raw(raw_counts)`** converts an existing accessibility head output to log totals. Joint evaluation uses it to read the same branch without a second forward pass.
- **`accessibility_output(x)`**: the accessibility branch's profile logits together with those log counts, as one `ProfileCountOutput`; this is what a [`Quantity`](interpret.md#quantities) with `branch="accessibility"` reads for the profile outputs.

### Other accessibility architectures

`accessibility_cls` selects the accessibility branch's class, as a dotted path (config-friendly) or the class itself; the default is `"cerberus.models.bpnet.BPNet"`. Any Cerberus profile/count model whose constructor takes the shared `input_len`/`output_len`/`output_bin_size`/`input_channels`/`output_channels` arguments works, for example `Pomeranian` or `CherimoyaNative`. This puts a different accessibility architecture behind the *same* frozen bias, count composition and data, so an architecture comparison changes one component only.

- `accessibility_args` are that class's own constructor arguments. The BPNet defaults (`filters=512`, `n_dilated_layers=8`, ...) are applied only to a BPNet branch.
- `MultitaskChromBPNet` pins `predict_total_count=False` only for classes that take it; `CherimoyaNative` always predicts one count per task.
- `accessibility_l2` penalizes BPNet convolutions and is rejected for other classes.
- State-dict keys are `accessibility_model.<branch keys>`, `bias_model.*` and `bias_logcount_offset`, so a model built by assigning a Pomeranian to `accessibility_model` after construction loads unchanged.

```python
model_config = ModelConfig(
    name="BiasPomeranian_A1",
    model_cls="cerberus.models.chrombpnet.MultitaskChromBPNet",
    model_args={
        "input_len": 2114,
        "output_len": 1000,
        "output_channels": ["B_cell", "CD14_monocyte", "CD4_T_cell"],
        "accessibility_cls": "cerberus.models.pomeranian.Pomeranian",
        # Gated PGC tower with one GroupNorm scale per sequence (the A1 arm).
        "accessibility_args": {"filters": 128, "expansion": 2, "norm": "group"},
        "bias_args": {"filters": 128, "n_dilated_layers": 4},
    },
    # ... loss/metrics as for MultitaskChromBPNet; load and freeze the shared bias:
    pretrained=[PretrainedConfig(weights_path="bias/model.pt", source=None, target="bias_model")],
    freeze=[FreezeSpec(pattern="bias_model", eval_mode=True)],
    count_pseudocount=1.0,
)
```

### Reference-equivalent training settings

`chrombpnet-pytorch` uses `log1p(counts)` as the count-head target, i.e. an additive pseudocount of 1.0 on raw counts. To reproduce that in Cerberus:

| Setting | Value |
|---|---|
| `ModelConfig.count_pseudocount` | `1.0` |
| `DataConfig.target_scale` | `1.0` |
| `accessibility_args["activation"]` | `"relu"` (default) |
| `bias_args["activation"]` | `"relu"` (default) |
| `accessibility_args["weight_norm"]` | `False` (default) |
| `bias_args["weight_norm"]` | `False` (default) |
| `accessibility_args["residual_architecture"]` | `"residual_post-activation_conv"` (default) |
| `bias_args["residual_architecture"]` | `"residual_post-activation_conv"` (default) |

Both sub-BPNets apply Xavier/Glorot uniform initialisation (`BPNet._tf_style_reinit`) matching the reference's `tf_style_reinit`, so initialisation is on the same distribution.

### `bias_logcount_offset` calibration

In [`model.yaml`](configuration.md#model-configuration) use `model_config.bias_logcount_offset`.
The full form below applies to `ChromBPNet` and `MultitaskChromBPNet`. It belongs to the
wrapper, so changing `accessibility_cls` between BPNet, Pomeranian, CherimoyaNative
and compatible FiLM trunks keeps the calibration rule. A standalone trunk has no
bias contribution to calibrate.

| `model_config.model_args.bias_logcount_offset` | Effect at the start of a new fit |
|---|---|
| Omitted | No calibration. A new wrapper starts at zero. Loading an entire pretrained wrapper preserves its stored shift. |
| `none` or `0` | Explicitly use zero, including after loading a whole wrapper. |
| A number such as `-0.35` | Set that fixed shift in natural-log units. |
| `adaptive` | Estimate one scalar from this fold's training background after loading the bias branch. |

Only `profile_and_counts` uses the shift. `profile_only` skips the fit.
The shift changes the bias term in `logaddexp` and leaves the pretrained
parameters, profile logits and accessibility readout untouched. Freeze a
pretrained bias branch to keep its parameters fixed during optimization.

The offset is the mean of `log(observed count + pseudocount) - predicted bias log count`
over the training background, including the final partial batch. The loader uses
linear counts before any log1p transform and applies `target_scale` once.
The count loss determines the units. For a loss without `count_per_channel`,
the accessibility head supplies the default. A scalar bias can serve either case.

| Count target | Observations for a window with scaled counts 1, 4 and 9 |
|---|---|
| Total, e.g. `BPNetLoss` | Sum the tracks first. Compare one prediction with `log(14 + pc)`. |
| Per task, e.g. `MultitaskBPNetLoss` | Compare with `log(1 + pc)`, `log(4 + pc)` and `log(9 + pc)` separately. A shared prediction is used three times. |

Here `pc` is the base loss's effective `count_pseudocount`, including an explicit
override inside nested `ComposedLoss` or `UncertaintyWeightedLoss`. Raw log-count
losses such as Poisson use zero. With a zero pseudocount, a zero observed count
makes the log undefined and training stops before the first step.

`CerberusDataModule.train_background_dataloader()` uses centered windows once
per sampled region, without jitter or reverse-complement augmentation.
`peak_fixed_background` uses the supplied negatives in the training split.
`peak` reuses sampled negatives when present. For a peaks-only sampler it
draws a separate 1:1 matched background using `negative_peak`, leaving training
unchanged. A `negative_peak` sampler already contains only background. Other
samplers and empty background sets cannot supply an adaptive estimate.
Set `model_args.bias_calibration_max_batches` to a positive integer to limit
the pass, or omit it for the full background. DDP rank zero estimates once
and broadcasts the result.

The requested setting stays in `train.yaml`. The fitted number is in the
fold's `hparams.yaml` and the `bias_logcount_offset` buffer in its checkpoint
and `model.pt`. Resume and inference reuse the buffer. A new fit with
`adaptive` replaces any inherited offset. The original pretrained file is
unchanged.

For manual calibration with linear, scaled targets, the wrapper uses the
accessibility head's `predict_total_count` setting. Trunks without that switch
default to per-task counts. Pass `per_task` explicitly for a custom head.

```python
delta = chrombpnet.estimate_bias_offset(background_dataloader, count_pseudocount=1.0)
chrombpnet.bias_logcount_offset.fill_(delta)
```

The standalone `cerberus.models.chrombpnet.estimate_bias_logcount_offset` only
receives the bias branch. Its original default compares one total per window,
using `logsumexp` across predicted channels. Pass `per_task=True` to compare
each task separately.

In `chrombpnet-pytorch` the offset is applied by mutating `bias.linear.bias` directly. Cerberus stores it as a separate buffer on the parent `ChromBPNet`, so the loaded bias `state_dict` is preserved intact and the calibration participates in `ChromBPNet.state_dict()` round-trips. The forward math is identical.

### Usage

```python
from cerberus.config import ModelConfig
from cerberus.models import ChromBPNet

model_config = ModelConfig(
    name="ChromBPNet_K562",
    model_cls="cerberus.models.chrombpnet.ChromBPNet",
    loss_cls="cerberus.models.bpnet.BPNetLoss",
    loss_args={"alpha": "adaptive"},
    metrics_cls="cerberus.models.bpnet.BPNetMetricCollection",
    metrics_args={},
    model_args={
        "input_len": 2114,
        "output_len": 1000,
        "output_channels": ["signal"],
        # Pass per-branch overrides via accessibility_args / bias_args.
    },
    pretrained=[],          # populate in stage 2 with the trained bias model
    count_pseudocount=1.0,  # reference equivalence (paired with target_scale=1.0)
)
```

### Training tools

The ChromBPNet workflow ships as two scripts that share the architecture defaults from `_ACCESSIBILITY_DEFAULTS` / `_BIAS_DEFAULTS` on the model module.

**Stage 1 — bias-branch BPNet** (`tools/train_chrombpnet_bias.py`).  Trains the small BPNet on non-peak background regions (`--sampler-type negative_peak` by default, `--background-ratio 1.0`).  Defaults match the reference bias-branch shape (`--filters 128 --n-layers 4`, `--count-pseudocount 1.0`, `--target-scale 1.0`).  The exported `model.pt` is loaded into `ChromBPNet.bias_model` in stage 2.  See `examples/scatac_kidney_chrombpnet_bias.sh`.

**Stage 2 — full ChromBPNet** (`tools/train_chrombpnet.py`).  Loads the stage-1 bias checkpoint via `--pretrained-bias`, freezes the bias subtree by default through `ModelConfig.freeze=[FreezeSpec(pattern="bias_model", eval_mode=True)]` (use `--no-freeze-bias` to keep both branches trainable), optionally runs `--adjust-bias-logcounts` to calibrate the scalar `ChromBPNet.bias_logcount_offset` on non-peak training regions, then trains the full model on peaks.  On rank 0 the post-training pass exports an accessibility-only `chrombpnet_wo_bias.pt` next to each `model.pt`, plots training curves, and runs a held-out prediction evaluation on the test fold:

```bash
python tools/train_chrombpnet.py \
    --bigwig signal.bw --peaks peaks.bed.gz \
    --pretrained-bias models/bias/single-fold/fold_0/model.pt \
    --adjust-bias-logcounts \
    --output-dir models/chrombpnet
```

See `examples/scatac_kidney_chrombpnet.sh` for the complete invocation.

CLI naming note: the stage-1 trainer's `--filters` / `--n-layers` / etc. configure the *bias* model, while the stage-2 trainer's `--filters` / `--n-layers` configure the *accessibility* model and the bias-branch flags are prefixed `--bias-filters` / `--bias-layers` / etc.  Custom stage-1 architecture must be mirrored under the prefixed names in stage 2 or the loaded bias `state_dict` will mismatch shapes.

### MultitaskChromBPNet

**Implementation**: `cerberus.models.chrombpnet.MultitaskChromBPNet`

Multi-condition ChromBPNet with a reusable single-channel bias branch. The accessibility branch predicts one profile + one count scalar per task (`predict_total_count=False`, mirroring [MultitaskBPNet](#multitaskbpnet)'s per-channel count contract); the bias branch stays one channel and broadcasts across tasks at forward time. The convention is that the Tn5 bias model is dataset-wide, so one stage-1 bias BPNet can be frozen and reused across every task from the same normalised assay (the chrombpnet-pytorch convention).

Architecturally identical to `ChromBPNet(shared_bias=True, accessibility_args={"predict_total_count": False}, bias_args={"predict_total_count": True}, ...)`; the subclass pins the two `predict_total_count` flags (warning on caller override) and validates that `len(output_channels) >= 2`. The low-level `shared_bias=True` path on `ChromBPNet` itself is also available for callers who need to tune the count modes directly.

Forward output is the standard `ProfileCountOutput` with `(B, N, L)` logits and `(B, N)` log_counts. Pairs with `MultitaskBPNetLoss` for absolute-counts training and with `DifferentialCountLoss` for differential fine-tuning across two of the task channels. OVR losses, evaluation metrics and attribution derive contrasts independently from these ordinary count outputs; the model stores no OVR matrix.

When `accessibility_l2 > 0`, the same output also carries a keyword-only
`regularization_loss` tensor. The standard multinomial/count loss and its fixed
cosine extension add that term to the data objective, as does the count-only
`MultitaskBPNetCosineMSELogLoss` adapter. With the default zero coefficient the
field is `None`, state-dict keys are unchanged, and existing checkpoints load
strictly. The field is training-only metadata: model ensembling and interval
aggregation discard it instead of treating the scalar penalty as a genomic
prediction, so aggregated inference outputs expose `regularization_loss=None`.

```python
from cerberus.config import ModelConfig
from cerberus.models import MultitaskChromBPNet

model_config = ModelConfig(
    name="MultitaskChromBPNet_kidney",
    model_cls="cerberus.models.chrombpnet.MultitaskChromBPNet",
    loss_cls="cerberus.models.bpnet.MultitaskBPNetLoss",
    loss_args={"alpha": "adaptive"},
    metrics_cls="cerberus.models.bpnet.BPNetMetricCollection",
    metrics_args={},
    model_args={
        "output_channels": ["cell_type_a", "cell_type_b", "cell_type_c"],
    },
    pretrained=[],          # populate with the stage-1 bias checkpoint at fit time
    count_pseudocount=1.0,
)
```

Stage-1 bias checkpoints from `tools/train_chrombpnet_bias.py` (one output channel: `"signal"`) load directly into `bias_model` via `load_pretrained_weights(..., PretrainedConfig(target="bias_model"))` — the one-channel `state_dict` shape is identical and the broadcast happens at forward time, not at load time. Freeze the loaded bias subtree with `ModelConfig.freeze=[FreezeSpec(pattern="bias_model", eval_mode=True)]` to match the stage-2 ChromBPNet recipe.

### References

- chrombpnet-pytorch: <https://github.com/jsxlei/chrombpnet-pytorch> (Lei Xiong, after Schreiber).
- Original ChromBPNet (TensorFlow): Avsec et al. 2021 / Pampari et al. 2024.

## MultitaskFiLM (the task as an input)

**Implementation**: `cerberus.models.film.MultitaskFiLM`

A task structure, not a new trunk. A multi-task model usually shares a trunk and gives each task
an output channel of the heads. `MultitaskFiLM` shares everything: one trunk with a single output
channel runs once per task, and a learned task embedding scales and shifts its residual stream
(feature-wise linear modulation, Perez et al. 2018).

### Key Features

- **Any profile + count trunk.** `trunk_cls` and `trunk_args` name the trunk as
  `accessibility_cls` and `accessibility_args` name the accessibility branch of ChromBPNet:
  `BPNet`, `Pomeranian`, `PomeranianK5`, `CherimoyaNative`. The trunk is built with one output
  channel and its class's own defaults, and is otherwise unchanged: its parameters keep their
  names under `trunk.`, so the weights of a trained one-task trunk load into it.
- **Sites.** `sites` lists the sub-modules of the trunk whose output is conditioned, by the
  path `named_modules()` gives them (the paths `freeze` and `pretrained` take). At each site
  the stream `y` becomes `y * (1 + gamma) + beta`, with one `(gamma, beta)` pair per task and
  channel, read from the task embedding by one linear layer per site. A path that names an
  `nn.ModuleList` stands for each of its members. A site must return the `(B, C, L)` stream
  and run once per forward pass, and the first site to run must take the stream as its one
  argument; the model checks these when it is built.
- **Same output as a multi-task model.** `ProfileCountOutput` with `(B, T, L)` logits and
  `(B, T)` log counts, so the Tn5 bias wrapper, every loss, the metric collections and the
  attribution code take it without change. Gradient, integrated gradients and DeepLIFT-SHAP
  of one task equal those of the one-task trunk with that task's scale and shift.
- **Unconditioned at initialization.** The layers that give `gamma` and `beta` start at zero:
  every task gets the prediction of the one-task trunk, and the tasks separate as training
  moves them.
- **Cost.** At the first site one row per sequence becomes one row per (sequence, task). What
  runs before that site runs once per sequence, and the site and what follows once per task,
  so a forward pass costs about `T` passes of the trunk from the first site on, in training,
  prediction and attribution alike. Sites late in the trunk cost less. The rows are added to
  the input of the first site, so every module of the trunk returns as many rows as it
  receives.
- **Tasks are learned.** The embedding has one row per task of the run. A task that was not
  trained has no row.

| Trunk | Sites that condition the stream from the stem on |
|---|---|
| `Pomeranian`, `PomeranianK5` (two-layer stem) | `[stem.0, stem.1, layers]` |
| `BPNet` | `[iconv_dropout, res_layers]` |
| `CherimoyaNative` | `[igelu, blocks]` |

### Usage

Set `task_structure: film` in [`model.yaml`](configuration.md#model-configuration).
To use a frozen branch, set `bias: frozen` and supply `bias_weights`.
For Pomeranian the expanded model arguments look like this.

```yaml
model_config:
  model_cls: cerberus.models.chrombpnet.MultitaskChromBPNet
  model_args:
    accessibility_cls: cerberus.models.film.MultitaskFiLM
    accessibility_args:
      trunk_cls: cerberus.models.pomeranian.Pomeranian
      trunk_args: {norm: group, gate: true}
      sites: [stem.0, stem.1, layers]
      embedding_dim: 16
    bias_args: {filters: 128, n_dilated_layers: 4}
```

```python
from cerberus.models import MultitaskFiLM

model = MultitaskFiLM(
    input_len=2114,
    output_len=1000,
    output_channels=["B_cell", "Monocyte", "T_cell"],
    trunk_cls="cerberus.models.pomeranian.Pomeranian",
    trunk_args={"norm": "group"},
    sites=["stem.0", "stem.1", "layers"],
)
output = model(x)                 # logits (B, 3, 1000), log_counts (B, 3)
gamma, beta = model.modulations()[0]   # (3, C) each, at the first site
```

In `cerberus.components` the sites and `embedding_dim` are the task structure, and `trunk_cls`
and `trunk_args` are the architecture. Changing only `task_structure` in the short form
is labelled as one change. Comparing the expanded classes can also flag architecture.

## PWMBiasModel (experimental)

**Location**: `debug/pwm_model/pwm_bias.py` (not part of cerberus public API)

A structured bias model that learns `n_motifs` position-weight matrix (PWM) filters of fixed `motif_width` and combines them via linear mixing. Designed for capturing enzymatic sequence bias (e.g., Tn5 transposase preference in ATAC-seq), where the bias is a short motif (~21bp) with low information content (~2 bits total).

Self-contained in `debug/pwm_model/` with its own output type (`RegularizedProfileCountOutput`), loss wrapper (`RegularizedMSEMultinomialLoss`), and tests. Compatible with cerberus training infrastructure via `import_class`.

### Key Features
*   **Learnable PWM filters**: `Conv1d(4, n_motifs, motif_width, valid)` — each filter is a learnable PWM that can be extracted and visualized as a sequence logo.
*   **Linear mixing**: `Conv1d(n_motifs, n_output_channels, 1)` — pointwise linear combination of filter activations. With linear mixing, multiple filters are mathematically equivalent to a single effective filter (provably via einsum folding).
*   **Non-negative mixing** (`nonneg_mixing=True`): Applies softplus to mixing weights, preventing filter cancellation where filters learn opposing patterns.
*   **ReLU activation** (`relu_activation=True`): Adds ReLU between PWM conv and profile mixing, breaking linear equivalence so each filter fires independently.
*   **Decorrelation penalty** (`decorrelation_weight`): Cosine similarity penalty between flattened PWM filters, encouraging distinct motif patterns. Used with `RegularizedMSEMultinomialLoss`.
*   **Exact geometry**: `input_len = output_len + motif_width - 1` (no cropping). Validates at construction time.
*   **Count head**: `GlobalAvgPool → Linear → GELU → Linear` for log count prediction.
*   **Output**: Returns `RegularizedProfileCountOutput(logits=..., log_counts=..., reg_loss=...)`, compatible with `MSEMultinomialLoss` and `RegularizedMSEMultinomialLoss`.

### Architecture Parameters
| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_motifs` | 2 | Number of learnable PWM filters |
| `motif_width` | 21 | Width of each filter in bp |
| `nonneg_mixing` | False | Softplus on mixing weights (prevents cancellation) |
| `relu_activation` | False | ReLU between PWM conv and mixing (breaks linear equivalence) |
| `decorrelation_weight` | 0.0 | Cosine similarity penalty weight (0=disabled) |
| `predict_total_count` | True | Single total count vs per-channel counts |

### Usage
```python
# Add debug/ to sys.path first
from pwm_model.pwm_bias import PWMBiasModel

model = PWMBiasModel(
    input_len=1044, output_len=1024,
    n_motifs=2, motif_width=21,
    nonneg_mixing=True, relu_activation=True,
    decorrelation_weight=0.1,
)

# After training, extract filters for visualization:
pwm_weights = model.get_pwm_weights()   # (n_motifs, 4, motif_width)
mixing = model.get_mixing_weights()      # (n_output_channels, n_motifs, 1)
```

## GlobalProfileCNN (Gopher)

**Implementation**: `cerberus.models.GlobalProfileCNN`
**Source**: `src/cerberus/models/gopher.py`

A baseline architecture corresponding to the "Baseline CNN" from the Gopher manuscript (`conv_profile_all_base`). It uses a standard convolutional body followed by a global dense bottleneck that compresses the full sequence into a fixed-size representation, then projects back to a spatial grid.

### Key Features
*   **3 Convolutional Blocks**: Conv1D → BatchNorm → ReLU → MaxPool (pooling factors: 8×, 4×, 4× = 128× total), with increasing filter counts (192, 256, 512).
*   **Global Dense Bottleneck**: Flattens the pooled feature map into a single vector (Dense → BN → ReLU → Dropout).
*   **Global Projection**: Projects the bottleneck to `output_bins × bottleneck_channels`, then reshapes back to a spatial feature map.
*   **Final Conv Head**: Conv1D(256) → Conv1D(output_channels) producing log-rate logits.
*   **Output**: Returns `ProfileLogRates(log_rates=...)` — log rates consumed by `ProfilePoissonNLLLoss`.
*   **I/O**: 2048bp → 1024bp at 4bp resolution (256 prediction bins). Input length must be divisible by 128.

### Recommended Training Settings

| Parameter | Value |
|---|---|
| Optimizer | `adamw` |
| Learning rate | `1e-3` |
| Weight decay | `0.01` |
| Scheduler | `cosine` with 10 warmup epochs |
| Min LR | `1e-5` |
| Loss | `ProfilePoissonNLLLoss(log_input=True, log1p_targets=True)` |

### Loss: ProfilePoissonNLLLoss

In [`model.yaml`](configuration.md#model-configuration), select `backbone: gopher`
with `objective: auto` and `metrics: auto`. The following protocol settings
reproduce the example window. The loss and metrics convert the targets back to
linear units before comparing them with the predicted rates.

```yaml
data_config:
  input_len: 2048
  output_len: 1024
  output_bin_size: 4
  log_transform: true
```

### Usage
```python
from cerberus.models import GlobalProfileCNN

# Default: 2048bp -> 256 bins (1024bp at 4bp resolution)
model = GlobalProfileCNN(
    input_len=2048,
    output_len=1024,
    output_bin_size=4,
    input_channels=["A", "C", "G", "T"],
    output_channels=["signal"],
    bottleneck_channels=8,
)
# Returns ProfileLogRates(log_rates=...)  shape: (batch, output_channels, 256)
```

## Named submodules reference

Top-level child names (`model.named_children()`) for every shipped
architecture.  These are the paths that are valid as
`FreezeSpec(pattern=...)` targets (see
[configuration.md § Freezing Parameters](configuration.md#freezing-parameters)).
Nested paths like `res_layers.0` are also valid — any name
returned by `model.named_modules()` works.

| Architecture | Top-level children |
|---|---|
| `BPNet` / `MultitaskBPNet` | `iconv`, `iconv_act`, `res_layers`, `final_tower_relu`, `profile_conv`, `count_dense` |
| `Pomeranian` | `stem`, `layers`, `profile_pointwise`, `profile_act`, `profile_spatial`, `count_mlp` |
| `BiasNet` | `stem`, `layers`, `profile_spatial`, `count_mlp` |
| `Dalmatian` | `bias_model`, `signal_model` |
| `ConvNeXtDCNN` (ASAP) | `init_conv`, `init_pool`, `core` |
| `GlobalProfileCNN` (Gopher) | see `src/cerberus/models/gopher.py` |
| `AlphaGenomeFinetune` | `encoder`, `organism_embed`, `tower`, `embedder_128bp`, `head` |

For composite models such as Dalmatian, patterns can address the
sub-model directly (`"bias_model"`) or any nested path
(`"signal_model.stem"`, `"signal_model.layers.3"`).
