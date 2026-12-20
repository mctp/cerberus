"""PyTorch implementation of CREsted's DeepPBMC dilated CNN."""

from __future__ import annotations

import math
from typing import ClassVar, cast

import torch
import torch.nn as nn
from torchmetrics import MeanAbsoluteError, MeanSquaredError, Metric, MetricCollection
from torchmetrics.regression import CosineSimilarity

from cerberus.layers import DilatedResidualBlock
from cerberus.loss import _signed_log1p
from cerberus.metrics import FlattenedConcordanceCorrCoef, FlattenedPearsonCorrCoef
from cerberus.output import PeakRegressionOutput, reduce_peak_regression_tensors


def _keras_he_normal_(tensor: torch.Tensor) -> None:
    """Initialize a tensor like Keras ``HeNormal``.

    Keras uses a variance-corrected normal distribution truncated at two
    standard deviations. PyTorch's ``kaiming_normal_`` is untruncated, so use
    ``trunc_normal_`` explicitly for checkpoint-independent training parity.
    """

    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(tensor)
    target_std = math.sqrt(2.0 / fan_in)
    truncation_std_correction = 0.87962566103423978
    sampling_std = target_std / truncation_std_correction
    nn.init.trunc_normal_(
        tensor,
        mean=0.0,
        std=sampling_std,
        a=-2.0 * sampling_std,
        b=2.0 * sampling_std,
    )


class DeepPBMC(nn.Module):
    """CREsted DeepPBMC peak-regression architecture.

    The defaults reproduce CREsted 1.4's released DeepPBMC model: a
    512-filter, kernel-5 stem followed by eight kernel-3 residual convolutions
    with dilations 2 through 256, global average pooling, and a seven-task
    softplus head. Batch-normalization and dropout placement, Keras
    initialization, and convolution-only L2 regularization are matched.

    ``output_len`` and ``output_bin_size`` are accepted for compatibility with
    Cerberus model construction. This is a scalar peak-regression model, so
    they do not change its output geometry.
    """

    def __init__(
        self,
        input_len: int = 2114,
        output_len: int = 1000,
        output_bin_size: int = 1,
        input_channels: list[str] | None = None,
        output_channels: list[str] | None = None,
        first_conv_filters: int = 512,
        first_conv_filter_size: int = 5,
        first_conv_activation: str = "gelu",
        first_conv_l2: float = 1e-5,
        first_conv_dropout: float = 0.1,
        n_dilated_layers: int = 8,
        filters: int = 512,
        dilated_filter_size: int = 3,
        l2: float = 1e-5,
        dropout: float = 0.1,
        batch_norm: bool = True,
        dense_bias: bool = True,
        batch_norm_momentum: float = 0.1,
        batch_norm_epsilon: float = 1e-3,
    ) -> None:
        super().__init__()
        if input_channels is None:
            input_channels = ["A", "C", "G", "T"]
        if output_channels is None:
            output_channels = ["signal"]
        if first_conv_filters != filters:
            raise ValueError(
                "DeepPBMC residual additions require first_conv_filters == filters"
            )
        if first_conv_filter_size % 2 == 0:
            raise ValueError("DeepPBMC first_conv_filter_size must be odd")
        if dilated_filter_size % 2 == 0:
            raise ValueError("DeepPBMC dilated_filter_size must be odd")
        if first_conv_activation != "gelu":
            raise ValueError(
                "DeepPBMC equivalence requires first_conv_activation='gelu'"
            )
        if min(first_conv_l2, l2) < 0:
            raise ValueError("L2 coefficients must be >= 0")
        # Dropout probabilities are range-checked by nn.Dropout itself.

        self.input_len = input_len
        self.output_len = output_len
        self.output_bin_size = output_bin_size
        self.input_channels = list(input_channels)
        self.output_channels = list(output_channels)
        self.first_conv_l2 = float(first_conv_l2)
        self.l2 = float(l2)

        dilations = [2**i for i in range(1, n_dilated_layers + 1)]
        shrinkage = sum(d * (dilated_filter_size - 1) for d in dilations)
        self.latent_length = input_len - shrinkage
        self.receptive_field = 1 + shrinkage + (first_conv_filter_size - 1)
        if self.latent_length < 1:
            raise ValueError(
                f"input_len={input_len} is too short for residual shrinkage {shrinkage}"
            )

        self.stem_conv = nn.Conv1d(
            len(input_channels),
            first_conv_filters,
            kernel_size=first_conv_filter_size,
            padding=first_conv_filter_size // 2,
            bias=False,
        )
        self.stem_batch_norm = nn.BatchNorm1d(
            first_conv_filters,
            eps=batch_norm_epsilon,
            momentum=batch_norm_momentum,
        )
        self.stem_activation = nn.GELU(approximate="none")
        self.stem_dropout = nn.Dropout(first_conv_dropout)

        # CREsted's dilated_cnn block is exactly Cerberus's post-activation
        # residual block: dropout(crop(x) + relu(bn(conv(x)))). Reusing it keeps
        # DeepPBMC and the ChromBPNet batch-norm ablation on one implementation.
        # ``dilated_filter_size`` is odd, so the shared center crop is symmetric.
        self.dilated_blocks = nn.ModuleList(
            [
                DilatedResidualBlock(
                    filters=filters,
                    kernel_size=dilated_filter_size,
                    dilation=dilation,
                    activation="relu",
                    weight_norm=False,
                    residual_architecture="residual_post-activation_conv",
                    batch_norm=batch_norm,
                    batch_norm_momentum=batch_norm_momentum,
                    batch_norm_epsilon=batch_norm_epsilon,
                    dropout=dropout,
                )
                for dilation in dilations
            ]
        )
        self.output_dense = nn.Linear(filters, len(output_channels), bias=dense_bias)
        self.output_activation = nn.Softplus()

        _keras_he_normal_(self.stem_conv.weight)
        for block in self._dilated_convs():
            _keras_he_normal_(block.weight)
        nn.init.xavier_uniform_(self.output_dense.weight)
        if self.output_dense.bias is not None:
            nn.init.zeros_(self.output_dense.bias)

    def _dilated_convs(self) -> list[nn.Conv1d]:
        """Return the dilated tower's convolutions.

        ``nn.ModuleList`` iteration is typed as ``Module``; the cast reaches the
        block's ``conv`` attribute for initialization and regularization.
        """

        return [cast(DilatedResidualBlock, block).conv for block in self.dilated_blocks]

    def regularization_loss(self) -> torch.Tensor:
        """Return Keras-equivalent convolution-kernel L2 penalty."""

        penalty = self.first_conv_l2 * self.stem_conv.weight.square().sum()
        for conv in self._dilated_convs():
            penalty = penalty + self.l2 * conv.weight.square().sum()
        return penalty

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the globally pooled 512-dimensional sequence embedding."""

        if x.shape[-1] > self.input_len:
            crop = (x.shape[-1] - self.input_len) // 2
            x = x[..., crop : crop + self.input_len]
        elif x.shape[-1] < self.input_len:
            raise ValueError(
                f"Input length {x.shape[-1]} is shorter than required {self.input_len}"
            )

        x = self.stem_dropout(
            self.stem_activation(self.stem_batch_norm(self.stem_conv(x)))
        )
        for block in self.dilated_blocks:
            x = block(x)
        return x.mean(dim=-1)

    def forward_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """Return only the positive task predictions, useful for attribution."""

        return self.output_activation(self.output_dense(self.forward_features(x)))

    def forward(self, x: torch.Tensor) -> PeakRegressionOutput:
        predictions = self.forward_tensor(x)
        regularization = self.regularization_loss().expand(predictions.shape[0])
        return PeakRegressionOutput(
            predictions=predictions,
            regularization_loss=regularization,
        )


class _ZeroPenalty(Metric):
    """CREsted's batch-averaged signed-log prediction at zero targets."""

    full_state_update: bool | None = False
    penalty_sum: torch.Tensor
    batch_count: torch.Tensor

    def __init__(self, multiplier: float = 1000.0) -> None:
        super().__init__()
        self.multiplier = multiplier
        self.add_state("penalty_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state(
            "batch_count",
            default=torch.tensor(0, dtype=torch.long),
            dist_reduce_fx="sum",
        )

    def update(self, predictions: torch.Tensor, targets: torch.Tensor) -> None:
        log_predictions = _signed_log1p(predictions, self.multiplier)
        self.penalty_sum += (
            (targets == 0).to(log_predictions.dtype) * log_predictions.abs()
        ).sum()
        self.batch_count += 1

    def compute(self) -> torch.Tensor:
        return self.penalty_sum / self.batch_count.clamp_min(1)


class DeepPBMCMetricCollection(MetricCollection):
    """CREsted metrics for scalar DeepPBMC peak-regression outputs.

    The collection unwraps :class:`PeakRegressionOutput` and mean-reduces
    base-resolution ``(B, C, L)`` targets once before dispatching matching
    ``(B, C)`` tensors to every metric.
    """

    #: Output types this collection reads (``cerberus.output.check_output_contract``).
    accepts: ClassVar[tuple[type, ...]] = (PeakRegressionOutput,)

    def __init__(self, multiplier: float = 1000.0) -> None:
        if multiplier <= 0:
            raise ValueError("multiplier must be positive")
        super().__init__(
            {
                "mean_absolute_error": MeanAbsoluteError(),
                "mean_squared_error": MeanSquaredError(),
                "cosine_similarity": CosineSimilarity(reduction="mean"),
                "pearson_correlation": FlattenedPearsonCorrCoef(),
                "concordance_correlation_coefficient": FlattenedConcordanceCorrCoef(),
                "pearson_correlation_log": FlattenedPearsonCorrCoef(
                    log1p_multiplier=multiplier
                ),
                "zero_penalty_metric": _ZeroPenalty(multiplier=multiplier),
            },
            compute_groups=False,
        )

    def update(
        self,
        outputs: PeakRegressionOutput | torch.Tensor,
        targets: torch.Tensor,
    ) -> None:
        """Accumulate metrics after normalizing DeepPBMC inputs."""
        predictions, targets = reduce_peak_regression_tensors(outputs, targets)
        super().update(predictions, targets)

    def forward(
        self,
        outputs: PeakRegressionOutput | torch.Tensor,
        targets: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return batch metrics after normalizing DeepPBMC inputs."""
        predictions, targets = reduce_peak_regression_tensors(outputs, targets)
        return super().forward(predictions, targets)
