"""Tests for the CREsted-compatible DeepPBMC implementation."""

from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F
from torchmetrics import MeanAbsoluteError, MeanSquaredError
from torchmetrics.regression import CosineSimilarity

from cerberus.interpret import AttributionTarget, LogCountsReadout
from cerberus.loss import CosineMSELogLoss
from cerberus.models import DeepPBMC, DeepPBMCMetricCollection
from cerberus.output import (
    LogCountOutput,
    PeakRegressionOutput,
    reduce_peak_regression_tensors,
)


def _small_model() -> DeepPBMC:
    return DeepPBMC(
        input_len=32,
        output_channels=["a", "b", "c"],
        first_conv_filters=8,
        filters=8,
        n_dilated_layers=2,
    )


def test_released_deeppbmc_geometry_and_parameter_count():
    model = DeepPBMC(output_channels=[f"task_{i}" for i in range(7)])

    assert model.latent_length == 1094
    assert model.receptive_field == 1025
    assert sum(parameter.numel() for parameter in model.parameters()) == 6_314_503
    assert model.stem_conv.bias is None
    # nn.ModuleList iteration is typed as Module; cast to reach block.conv.
    blocks = [cast(Any, block) for block in model.dilated_blocks]
    assert all(block.conv.bias is None for block in blocks)
    assert [block.conv.dilation[0] for block in blocks] == [
        2,
        4,
        8,
        16,
        32,
        64,
        128,
        256,
    ]


def test_deeppbmc_forward_and_regularization():
    model = _small_model()
    sequence = torch.randn(2, 4, 32)

    output = model(sequence)

    assert isinstance(output, PeakRegressionOutput)
    assert output.predictions.shape == (2, 3)
    assert (output.predictions >= 0).all()
    assert output.regularization_loss is not None
    assert output.regularization_loss.shape == (2,)
    torch.testing.assert_close(
        output.regularization_loss,
        model.regularization_loss().expand(2),
    )


def test_deeppbmc_signal_is_not_read_as_log_counts():
    """The softplus head predicts linear signal, so the output is not a LogCountOutput and the
    log-count readouts refuse it."""
    model = _small_model().eval()
    sequence = torch.randn(2, 4, 32)
    assert not isinstance(model(sequence), LogCountOutput)
    with pytest.raises(AttributeError, match="log_counts"):
        LogCountsReadout(model)(sequence)
    with pytest.raises(AttributeError, match="log_counts"):
        AttributionTarget(model, "delta_log_counts", (0, 1))(sequence)


def test_deeppbmc_center_crops_long_inputs_and_rejects_short_inputs():
    model = _small_model().eval()
    centered = torch.randn(2, 4, 32)
    padded = F.pad(centered, (5, 5))

    with torch.no_grad():
        torch.testing.assert_close(
            model(centered).predictions,
            model(padded).predictions,
        )

    try:
        model(torch.randn(2, 4, 31))
    except ValueError as error:
        assert "shorter" in str(error)
    else:
        raise AssertionError("DeepPBMC accepted an input shorter than input_len")


def test_cosine_mse_log_loss_matches_crested_formula():
    predictions = torch.tensor([[0.2, -0.1, 0.3], [1.5, 0.4, -0.2]], requires_grad=True)
    targets = torch.tensor([[0.1, 0.2, 0.4], [0.7, 0.3, 0.1]])
    loss_fn = CosineMSELogLoss(max_weight=100.0, multiplier=1000.0)

    observed_components = loss_fn.loss_components(predictions, targets)
    normalized_targets = F.normalize(targets, dim=-1)
    normalized_predictions = F.normalize(predictions, dim=-1)
    log_predictions = torch.log1p(1000.0 * predictions.clamp_min(0.0))
    log_predictions -= torch.log1p((1000.0 * predictions.clamp_max(0.0)).abs())
    log_targets = torch.log1p(1000.0 * targets)
    expected_mse = (log_predictions - log_targets).square().mean()
    expected_weight = torch.minimum(
        torch.maximum(expected_mse.abs(), torch.tensor(1.0)),
        torch.tensor(100.0),
    )
    expected_cosine = (normalized_targets * normalized_predictions).sum(-1).mean()
    expected_loss = expected_mse - expected_weight * expected_cosine

    torch.testing.assert_close(observed_components["log_mse_loss"], expected_mse)
    torch.testing.assert_close(observed_components["cosine_weight"], expected_weight)
    torch.testing.assert_close(
        observed_components["cosine_similarity"], expected_cosine
    )
    torch.testing.assert_close(loss_fn(predictions, targets), expected_loss)
    loss_fn(predictions, targets).backward()
    assert predictions.grad is not None
    assert torch.isfinite(predictions.grad).all()


def test_cosine_mse_log_defaults_and_profile_target_mean():
    predictions = torch.tensor([[0.5, 1.0], [1.5, 2.0]])
    scalar_targets = predictions.clone()
    profile_targets = scalar_targets.unsqueeze(-1).expand(-1, -1, 5)
    loss_fn = CosineMSELogLoss()

    assert loss_fn.max_weight == 100.0
    assert loss_fn.multiplier == 1000.0
    assert loss_fn.uses_count_pseudocount is False
    torch.testing.assert_close(
        loss_fn(predictions, profile_targets),
        loss_fn(predictions, scalar_targets),
    )
    # CREsted uses negative cosine similarity rather than cosine distance.
    torch.testing.assert_close(loss_fn(predictions, scalar_targets), torch.tensor(-1.0))


def test_reduce_peak_regression_tensors_unwraps_and_reduces_targets():
    predictions = torch.tensor([[0.5, 1.0], [1.5, 2.0]])
    profile_targets = predictions.unsqueeze(-1).expand(-1, -1, 5)

    reduced_predictions, reduced_targets = reduce_peak_regression_tensors(
        PeakRegressionOutput(predictions=predictions), profile_targets
    )

    torch.testing.assert_close(reduced_predictions, predictions)
    torch.testing.assert_close(reduced_targets, predictions)


def test_cosine_mse_log_adds_model_regularization():
    predictions = torch.tensor([[0.5, 1.0], [1.5, 2.0]])
    regularization = torch.tensor([0.25, 0.25])
    output = PeakRegressionOutput(
        predictions=predictions,
        regularization_loss=regularization,
    )
    loss_fn = CosineMSELogLoss()

    tensor_loss = loss_fn(predictions, predictions)
    output_loss = loss_fn(output, predictions)
    torch.testing.assert_close(output_loss, tensor_loss + 0.25)


def test_deeppbmc_metrics_are_one_for_perfect_nonconstant_predictions():
    predictions = torch.tensor([[0.1, 0.4, 0.7], [0.2, 0.8, 1.5]], dtype=torch.float32)
    profile_targets = predictions.unsqueeze(-1).expand(-1, -1, 5)
    output = PeakRegressionOutput(predictions=predictions)
    metrics = DeepPBMCMetricCollection()

    assert isinstance(metrics["mean_absolute_error"], MeanAbsoluteError)
    assert isinstance(metrics["mean_squared_error"], MeanSquaredError)
    assert isinstance(metrics["cosine_similarity"], CosineSimilarity)

    metrics.update(output, profile_targets)
    values = metrics.compute()

    torch.testing.assert_close(values["mean_absolute_error"], torch.tensor(0.0))
    torch.testing.assert_close(values["mean_squared_error"], torch.tensor(0.0))
    torch.testing.assert_close(values["zero_penalty_metric"], torch.tensor(0.0))
    for name in (
        "cosine_similarity",
        "pearson_correlation",
        "concordance_correlation_coefficient",
        "pearson_correlation_log",
    ):
        torch.testing.assert_close(values[name], torch.tensor(1.0))


def test_deeppbmc_metric_collection_callable_reduces_profile_targets():
    predictions = torch.tensor([[0.1, 0.4, 0.7], [0.2, 0.8, 1.5]])
    profile_targets = predictions.unsqueeze(-1).expand(-1, -1, 3)
    metrics = DeepPBMCMetricCollection()

    values = metrics(PeakRegressionOutput(predictions=predictions), profile_targets)

    torch.testing.assert_close(values["mean_absolute_error"], torch.tensor(0.0))
    torch.testing.assert_close(values["mean_squared_error"], torch.tensor(0.0))


def test_deeppbmc_metrics_keep_raw_and_log_moments_independent():
    metrics = DeepPBMCMetricCollection()
    metrics.update(torch.zeros(1, 3), torch.zeros(1, 3))
    metrics.update(
        torch.tensor([[0.0, 1.0, 4.0]]),
        torch.tensor([[0.0, 2.0, 3.0]]),
    )

    values = metrics.compute()

    assert not torch.isclose(
        values["pearson_correlation"], values["pearson_correlation_log"]
    )


def test_deeppbmc_metrics_reject_nonpositive_multiplier():
    for multiplier in (0.0, -1.0):
        try:
            DeepPBMCMetricCollection(multiplier=multiplier)
        except ValueError as error:
            assert "multiplier must be positive" in str(error)
        else:
            raise AssertionError(f"Accepted multiplier={multiplier}")
