# DeepPBMC peak regression

`cerberus.models.DeepPBMC` is a PyTorch implementation of CREsted 1.4's
released DeepPBMC architecture. It predicts one non-negative scalar per cell
type from a 2,114 bp one-hot sequence.

Select `backbone: deeppbmc` in [`model.yaml`](configuration.md#model-configuration).
With `objective: auto` and `metrics: auto`, the runner sets up `CosineMSELogLoss`
and `DeepPBMCMetricCollection` with the same `loss_args.multiplier`. Keep
`data_config.log_transform: false` for these linear targets.

## Architecture

For the released seven-cell-type model, the network is:

1. A same-padded, bias-free 1D convolution with 512 filters and kernel size 5.
2. Batch normalization (`epsilon=0.001`, PyTorch `momentum=0.1`), exact GELU,
   and dropout 0.1.
3. Eight bias-free, valid-padding residual convolutions with 512 filters,
   kernel size 3, and dilations 2, 4, 8, ..., 256. Each branch applies batch
   normalization, ReLU, residual addition after symmetric cropping, and
   dropout 0.1.
4. Global average pooling over the resulting 1,094 positions.
5. A seven-unit dense layer with a softplus output.

The receptive field of each final spatial feature is 1,025 bp; global pooling
lets their union use the entire input. The model has 6,314,503 trainable
parameters. The often-reported approximately 18.9 million Keras archive
values include two Adam optimizer slots for every trainable parameter, not
18.9 million model parameters.

The implementation also matches the Keras initializers (truncated
variance-corrected He normal for convolution kernels and Glorot uniform for
the dense head), batch-normalization settings, and L2 penalties on convolution
kernels only.

## Loss

`cerberus.loss.CosineMSELogLoss` reproduces CREsted's loss math:

```text
log_mse = mean((signed_log1p(multiplier * prediction)
                - log1p(multiplier * target))^2)
weight = min(max(abs(log_mse), 1), max_weight)
loss = log_mse - weight * mean(cosine(target, prediction)) + conv_L2
```

Cerberus defaults to `max_weight=100`, matching the released DeepPBMC
fine-tuned checkpoint, and `multiplier=1000`. CREsted's base mean-coverage
configuration used `max_weight=1`; select that value explicitly when
reproducing base training. The cosine term is negative cosine similarity, not
`1 - cosine`; this differs only by a constant for a fixed weight, but CREsted's
weight is dynamically derived from the batch-global MSE.

The convolutional L2 value travels on `PeakRegressionOutput` so the training
criterion can add it to the data loss. It is training-only metadata: model
ensembling and interval aggregation discard it, and aggregated inference
outputs therefore expose `regularization_loss=None`.

`DeepPBMCMetricCollection` also reproduces the seven CREsted 1.4 metrics:
MAE, MSE, cosine similarity, flattened Pearson correlation, concordance
correlation, log-space Pearson correlation, and the zero-target penalty. The
collection unwraps `PeakRegressionOutput` and mean-reduces base-resolution
targets once before passing matching `(batch, task)` tensors to every metric.
The shared normalization is implemented by
`cerberus.output.reduce_peak_regression_tensors`, rather than by either the
loss or metric layer. Flattened Pearson and concordance use the reusable,
numerically stable `cerberus.metrics.FlattenedPearsonCorrCoef` and
`FlattenedConcordanceCorrCoef` implementations. Cosine similarity uses
TorchMetrics' standard `CosineSimilarity(reduction="mean")`; unlike Keras,
that implementation returns `NaN` if a complete task vector is exactly zero.

The seven-metric collection intentionally remains scalar for CREsted and
Lightning logging compatibility. To evaluate how well regions are ranked
within every cell type, use `cerberus.metrics.PerTaskPearsonCorrCoef` on the
same `(region, task)` tensors and report its task-level vector and
`torch.nanmean` separately from the flattened correlation. These scopes are
not interchangeable: the flattened value also captures differences in scale
between cell types.

The zero-target penalty is retained solely for the historical seven-metric
CREsted 1.4 contract. CREsted 1.9 still ships `ZeroPenaltyMetric`, but removed
it from the default peak-regression metric collections. The diagnostic is a
mean of per-batch sums, so its magnitude depends on batching and should not be
treated as a normalized model-quality score.

When passed base-resolution targets shaped `(batch, task, length)`, the loss
averages over length. This corresponds to CREsted's `target="mean"` import
over the central 1,000 bp.

## Cerberus configuration

```python
from cerberus.config import ModelConfig

model_config = ModelConfig(
    name="DeepPBMC",
    model_cls="cerberus.models.DeepPBMC",
    loss_cls="cerberus.loss.CosineMSELogLoss",
    loss_args={"multiplier": 1000.0},  # max_weight defaults to 100
    metrics_cls="cerberus.models.DeepPBMCMetricCollection",
    metrics_args={"multiplier": 1000.0},
    model_args={
        "input_channels": ["A", "C", "G", "T"],
        "output_channels": [
            "B_cell",
            "CD14_monocyte",
            "CD16_monocyte",
            "CD4_T_cell",
            "Cytotoxic_T_cell",
            "Dendritic_cell",
            "Natural_killer_cell",
        ],
    },
    count_pseudocount=0.0,
)
```

For a faithful DeepPBMC reproduction, scalar targets must remain fixed when
the input sequence is shifted, and every training interval must be presented
in both forward and reverse-complement orientation. Those data semantics
differ from profile-prediction augmentation, where sequence and target
profiles are shifted together.
