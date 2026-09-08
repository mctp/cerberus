"""Tests for fixed N-task one-versus-rest differential supervision."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F
from pytorch_lightning.callbacks import ModelCheckpoint
from torchmetrics import MetricCollection

from cerberus.config import DataConfig, ModelConfig
from cerberus.layers import one_vs_rest_contrast
from cerberus.metrics import OneVsRestLogCountsMetrics, PerTaskPearsonCorrCoef
from cerberus.models import (
    MultitaskBPNet,
    MultitaskBPNetLoss,
    MultitaskBPNetOneVsRestLoss,
    MultitaskChromBPNet,
    OneVsRestBPNetMetricCollection,
)
from cerberus.module import instantiate_metrics_and_loss, instantiate_model
from cerberus.output import ProfileCountOutput
from cerberus.train import _save_model_pt


def _targets_from_counts(counts: torch.Tensor, output_len: int = 5) -> torch.Tensor:
    return counts.unsqueeze(-1).expand(-1, -1, output_len) / output_len


def _output(log_counts: torch.Tensor, output_len: int = 5) -> ProfileCountOutput:
    return ProfileCountOutput(
        logits=torch.zeros(*log_counts.shape, output_len),
        log_counts=log_counts,
    )


@pytest.mark.parametrize("num_tasks", [2, 3, 7])
def test_stateless_ovr_formula_dtype_and_gradient(num_tasks):
    values = (
        torch.arange(2 * num_tasks, dtype=torch.float64)
        .reshape(2, num_tasks)
        .requires_grad_()
    )
    actual = one_vs_rest_contrast(values)
    expected = torch.stack(
        [
            values[:, i]
            - torch.cat((values[:, :i], values[:, i + 1 :]), dim=-1).mean(-1)
            for i in range(num_tasks)
        ],
        dim=-1,
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(one_vs_rest_contrast(values + 12), actual)
    assert actual.dtype == values.dtype and actual.device == values.device
    actual[:, 0].sum().backward()
    assert values.grad is not None and torch.all(values.grad != 0)


@pytest.mark.parametrize("shape", [(), (2, 1), (2, 0)])
def test_stateless_ovr_rejects_insufficient_tasks(shape):
    with pytest.raises(ValueError, match="at least two tasks"):
        one_vs_rest_contrast(torch.zeros(shape))


@pytest.mark.parametrize("num_tasks", [True, 1, 2.5])
def test_ovr_loss_rejects_invalid_task_count(num_tasks):
    with pytest.raises(ValueError, match="integer of at least 2"):
        MultitaskBPNetOneVsRestLoss(num_tasks=num_tasks)


def test_ovr_loss_zero_weight_is_exact_absolute_loss_including_regularization():
    counts = torch.tensor([[1.0, 3.0, 8.0], [5.0, 2.0, 4.0]])
    targets = _targets_from_counts(counts)
    output = _output(torch.log(counts + 1.0))
    output.regularization_loss = torch.full((2,), 0.25)
    absolute = MultitaskBPNetLoss(alpha=2.0, beta=0.5, count_pseudocount=1.0)
    method1 = MultitaskBPNetOneVsRestLoss(
        alpha=2.0,
        beta=0.5,
        num_tasks=3,
        differential_weight=0.0,
        count_pseudocount=1.0,
    )

    torch.testing.assert_close(method1(output, targets), absolute(output, targets))


def test_ovr_loss_matches_huber_and_relative_count_weight_formula():
    counts = torch.tensor([[1.0, 3.0, 8.0], [5.0, 2.0, 4.0]])
    targets = _targets_from_counts(counts)
    target_logs = torch.log(counts + 1.0)
    errors = torch.tensor([[0.2, -0.5, 1.5], [-1.2, 0.4, 0.1]])
    output = _output(target_logs + errors)
    output.regularization_loss = torch.full((2,), 0.25)
    loss_fn = MultitaskBPNetOneVsRestLoss(
        alpha=2.0,
        beta=0.5,
        num_tasks=3,
        differential_weight=0.3,
        huber_delta=1.0,
        count_pseudocount=1.0,
    )

    components = loss_fn.loss_components(output, targets)
    expected_differential = F.huber_loss(
        one_vs_rest_contrast(output.log_counts),
        one_vs_rest_contrast(target_logs),
        delta=1.0,
        reduction="mean",
    )
    expected_total = (
        0.5 * components["profile_loss"]
        + 2.0 * (components["count_loss"] + 0.3 * components["differential_loss"])
        + 0.25
    )

    torch.testing.assert_close(components["differential_loss"], expected_differential)
    torch.testing.assert_close(loss_fn(output, targets), expected_total)


def test_ovr_loss_uses_plain_counts_without_checkpoint_state():
    counts = torch.tensor([[1.0, 3.0, 8.0], [5.0, 2.0, 4.0]])
    output = _output(torch.log(counts + 1) + 2)
    loss_fn = MultitaskBPNetOneVsRestLoss(num_tasks=3, differential_weight=1)
    value = loss_fn.loss_components(output, _targets_from_counts(counts))[
        "differential_loss"
    ]
    torch.testing.assert_close(value, torch.tensor(0.0), atol=1e-12, rtol=0)
    assert not loss_fn.state_dict()


def test_ovr_loss_backpropagates_to_every_log_count_head():
    counts = torch.tensor([[1.0, 3.0, 8.0], [5.0, 2.0, 4.0]])
    targets = _targets_from_counts(counts)
    log_counts = torch.zeros(2, 3, requires_grad=True)
    output = _output(log_counts)
    loss_fn = MultitaskBPNetOneVsRestLoss(
        num_tasks=3,
        differential_weight=1.0,
    )

    loss_fn.loss_components(output, targets)["differential_loss"].backward()

    assert log_counts.grad is not None
    assert torch.all(log_counts.grad != 0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"differential_weight": -0.1}, "non-negative"),
        ({"huber_delta": 0.0}, "positive"),
    ],
)
def test_ovr_loss_rejects_invalid_hyperparameters(
    kwargs: dict[str, float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        MultitaskBPNetOneVsRestLoss(num_tasks=3, **kwargs)


def test_ovr_metric_collection_reports_perfect_macro_metrics():
    counts = torch.tensor(
        [
            [1.0, 4.0, 9.0],
            [2.0, 8.0, 3.0],
            [5.0, 2.0, 7.0],
            [9.0, 6.0, 1.0],
        ]
    )
    targets = _targets_from_counts(counts)
    output = _output(torch.log(counts + 1.0))
    metrics = OneVsRestBPNetMetricCollection(
        num_tasks=3,
        count_pseudocount=1.0,
        log_counts_include_pseudocount=True,
    )

    metrics.update(output, targets)
    values = metrics.compute()

    torch.testing.assert_close(values["mse_ovr_log_counts"], torch.tensor(0.0))
    torch.testing.assert_close(values["mae_ovr_log_counts"], torch.tensor(0.0))
    torch.testing.assert_close(values["pearson_ovr_log_counts"], torch.tensor(1.0))


@pytest.mark.parametrize("includes_pseudocount", [False, True])
@pytest.mark.parametrize("log1p_targets", [False, True])
def test_ovr_metrics_use_plain_counts_with_explicit_conventions(
    includes_pseudocount, log1p_targets
):
    counts = torch.tensor([[1.0, 4.0, 9.0], [2.0, 8.0, 3.0], [5.0, 2.0, 7.0]])
    targets = _targets_from_counts(counts)
    if log1p_targets:
        targets = torch.log1p(targets)
    output = _output(torch.log(counts + (7.5 if includes_pseudocount else 0)))
    metrics = OneVsRestBPNetMetricCollection(
        num_tasks=3,
        count_pseudocount=7.5,
        log1p_targets=log1p_targets,
        log_counts_include_pseudocount=includes_pseudocount,
    )
    metrics.update(output, targets)
    values = metrics.compute()
    torch.testing.assert_close(
        values["mse_ovr_log_counts"], torch.tensor(0.0), atol=1e-12, rtol=0
    )
    torch.testing.assert_close(values["pearson_ovr_log_counts"], torch.tensor(1.0))


def test_ovr_pearson_is_macro_average_across_tasks():
    counts = torch.tensor(
        [
            [1.0, 4.0, 9.0],
            [2.0, 8.0, 3.0],
            [5.0, 2.0, 7.0],
            [9.0, 6.0, 1.0],
            [3.0, 10.0, 4.0],
            [12.0, 1.0, 6.0],
        ]
    )
    targets = _targets_from_counts(counts)
    target_logs = torch.log(counts + 1.0)
    errors = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, -1.0],
            [0.0, -1.0, 1.0],
            [0.0, 2.0, -2.0],
            [0.0, -2.0, 2.0],
            [0.0, 0.5, -0.5],
        ]
    )
    predicted_logs = target_logs + errors
    metrics = OneVsRestBPNetMetricCollection(
        num_tasks=3,
        count_pseudocount=1.0,
        log_counts_include_pseudocount=True,
    )

    metrics.update(_output(predicted_logs), targets)

    contrast = one_vs_rest_contrast
    predicted_contrasts = contrast(predicted_logs)
    target_contrasts = contrast(target_logs)
    expected = torch.stack(
        [
            torch.corrcoef(
                torch.stack([predicted_contrasts[:, task], target_contrasts[:, task]])
            )[0, 1]
            for task in range(3)
        ]
    ).mean()
    flattened = torch.corrcoef(
        torch.stack([predicted_contrasts.flatten(), target_contrasts.flatten()])
    )[0, 1]
    observed = metrics.compute()["pearson_ovr_log_counts"]

    torch.testing.assert_close(observed, expected)
    assert not torch.isclose(observed, flattened, atol=1e-2)


@pytest.mark.parametrize("use_forward", [False, True])
def test_ovr_metrics_keep_distinct_states_after_zero_first_batch(use_forward):
    metrics = OneVsRestBPNetMetricCollection(num_tasks=3).clone(prefix="val_")
    ovr = metrics["ovr_log_counts"]
    assert isinstance(ovr, OneVsRestLogCountsMetrics)
    predicted_logs = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [3.0, 1.0, 2.0]]
    )
    counts = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 2.0, 7.0], [3.0, 5.0, 2.0]]
    )
    for batch in (slice(0, 2), slice(2, 4)):
        outputs = _output(predicted_logs[batch], output_len=1)
        targets = _targets_from_counts(counts[batch], output_len=1)
        with patch.object(ovr, "_ovr_inputs", wraps=ovr._ovr_inputs) as prepare:
            if use_forward:
                batch_values = metrics(outputs, targets)
                assert "val_mse_ovr_log_counts" in batch_values
            else:
                metrics.update(outputs, targets)
            assert prepare.call_count == 1
    predicted = one_vs_rest_contrast(predicted_logs)
    target = one_vs_rest_contrast(torch.log1p(counts))
    values = metrics.compute()
    torch.testing.assert_close(
        values["val_mse_ovr_log_counts"], F.mse_loss(predicted, target)
    )
    torch.testing.assert_close(
        values["val_mae_ovr_log_counts"], F.l1_loss(predicted, target)
    )
    expected_pearson = torch.stack(
        [
            torch.corrcoef(torch.stack([predicted[:, i], target[:, i]]))[0, 1]
            for i in range(3)
        ]
    ).nanmean()
    torch.testing.assert_close(values["val_pearson_ovr_log_counts"], expected_pearson)
    pearson = ovr.metrics["pearson_ovr_log_counts"]
    assert isinstance(pearson, PerTaskPearsonCorrCoef)
    assert all(
        isinstance(state, torch.Tensor) and state.numel() == 3
        for state in pearson.metric_state.values()
    )
    metrics.reset()
    assert pearson.n_total.sum() == 0


@pytest.mark.parametrize("depth", [0, 1, 2])
@pytest.mark.parametrize("use_forward", [False, True])
@pytest.mark.parametrize("compute_groups", [False, True])
def test_nested_ovr_collections_match_direct_and_reset(
    depth, use_forward, compute_groups
):
    direct = OneVsRestBPNetMetricCollection(3, count_pseudocount=7.5)
    nested = direct.clone()
    for _ in range(depth):
        nested = MetricCollection([nested], compute_groups=compute_groups)
    nested = nested.clone(prefix="val_", postfix="_test")
    ovr = nested["ovr_log_counts"]
    assert isinstance(ovr, OneVsRestLogCountsMetrics)
    logs = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [3.0, 1.0, 2.0]]
    )
    counts = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 2.0, 7.0], [3.0, 5.0, 2.0]]
    )
    for batch in (slice(0, 2), slice(2, 4)):
        outputs = _output(logs[batch], output_len=1)
        targets = counts[batch].unsqueeze(-1)
        with patch.object(ovr, "_ovr_inputs", wraps=ovr._ovr_inputs) as prepare:
            if use_forward:
                expected_batch = direct(outputs, targets)
                actual_batch = nested(outputs, targets)
                torch.testing.assert_close(
                    actual_batch,
                    {f"val_{key}_test": value for key, value in expected_batch.items()},
                    equal_nan=True,
                )
            else:
                direct.update(outputs, targets)
                nested.update(outputs, targets)
            assert prepare.call_count == 1
        # Compute between updates also exercises cache invalidation.
        torch.testing.assert_close(
            nested.compute(),
            {f"val_{key}_test": value for key, value in direct.compute().items()},
            equal_nan=True,
        )
    clone = nested.clone()
    nested.reset()
    pearson = ovr.metrics["pearson_ovr_log_counts"]
    assert isinstance(pearson, PerTaskPearsonCorrCoef)
    assert pearson.n_total.sum() == 0
    clone_ovr = clone["ovr_log_counts"]
    assert isinstance(clone_ovr, OneVsRestLogCountsMetrics)
    clone_pearson = clone_ovr.metrics["pearson_ovr_log_counts"]
    assert isinstance(clone_pearson, PerTaskPearsonCorrCoef)
    assert clone_pearson.n_total.sum() > 0
    outputs = _output(logs[2:], output_len=1)
    targets = counts[2:].unsqueeze(-1)
    nested.update(outputs, targets)
    fresh = OneVsRestBPNetMetricCollection(3, count_pseudocount=7.5)
    fresh.update(outputs, targets)
    torch.testing.assert_close(
        nested.compute(),
        {f"val_{key}_test": value for key, value in fresh.compute().items()},
        equal_nan=True,
    )


def test_atomic_ovr_metric_is_public_and_composes_in_a_dictionary():
    from cerberus import OneVsRestLogCountsMetrics as PublicOVR

    assert PublicOVR is OneVsRestLogCountsMetrics
    atomic = PublicOVR(3)
    composed = MetricCollection({"contrast": atomic})
    logs = torch.tensor([[1.0, 2.0, 3.0], [3.0, 1.0, 2.0]])
    outputs = _output(logs, output_len=1)
    targets = torch.tensor([[[1.0], [2.0], [7.0]], [[3.0], [5.0], [2.0]]])
    expected = PublicOVR(3)(outputs, targets)
    composed.update(outputs, targets)
    torch.testing.assert_close(composed.compute(), expected, equal_nan=True)


@pytest.mark.parametrize("scale", [1.0, 1e-6])
def test_ovr_pearson_matches_shared_policy_for_constant_and_small_columns(scale):
    # First task is constant after OVR; the other two have nonzero variance.
    logs = scale * torch.tensor([[0.0, 1.0, -1.0], [0.0, 2.0, -2.0], [0.0, 4.0, -4.0]])
    targets = torch.expm1(logs + 1).unsqueeze(-1)
    metrics = OneVsRestBPNetMetricCollection(num_tasks=3)
    shared = PerTaskPearsonCorrCoef(num_tasks=3)
    for batch in (slice(0, 1), slice(1, 3)):
        metrics.update(_output(logs[batch] + 1, output_len=1), targets[batch])
        shared.update(
            one_vs_rest_contrast(logs[batch] + 1),
            one_vs_rest_contrast(torch.log1p(targets[batch].sum(-1))),
        )
    expected = shared.compute().nanmean()
    torch.testing.assert_close(
        metrics.compute()["pearson_ovr_log_counts"], expected, equal_nan=True
    )


def test_ovr_pearson_undefined_for_all_constant_tasks():
    metrics = OneVsRestBPNetMetricCollection(num_tasks=3)
    metrics.update(_output(torch.zeros(3, 3)), torch.zeros(3, 3, 5))
    assert torch.isnan(metrics.compute()["pearson_ovr_log_counts"])


def _small_bpnet_args(filters: int) -> dict[str, object]:
    return {
        "filters": filters,
        "n_dilated_layers": 1,
        "conv_kernel_size": 5,
        "dil_kernel_size": 3,
        "profile_kernel_size": 5,
        "activation": "relu",
        "weight_norm": False,
        "residual_architecture": "residual_post-activation_conv",
    }


def test_multitask_bpnet_has_no_ovr_output_or_state():
    kwargs: dict[str, Any] = dict(
        output_channels=["a", "b", "c"],
        input_len=64,
        output_len=32,
        **_small_bpnet_args(5),
    )
    model = MultitaskBPNet(**kwargs)
    output = model(torch.randn(2, 4, 64))
    assert isinstance(output, ProfileCountOutput)
    assert not hasattr(output, "one_vs_rest_log_counts")
    assert not any("contrast" in key for key in model.state_dict())
    obsolete_kwargs = {**kwargs, "emit_one_vs_rest_log_counts": True}
    with pytest.raises(TypeError, match="emit_one_vs_rest_log_counts"):
        MultitaskBPNet(**obsolete_kwargs)


def test_method1_config_and_model_pt_round_trip_preserve_plain_outputs(
    tmp_path: Path,
) -> None:
    pseudocount = 7.5
    config = ModelConfig(
        name="method1_round_trip",
        model_cls="cerberus.models.chrombpnet.MultitaskChromBPNet",
        loss_cls="cerberus.models.bpnet.MultitaskBPNetOneVsRestLoss",
        loss_args={
            "alpha": 2.0,
            "beta": 1.0,
            "num_tasks": 3,
            "differential_weight": 0.1,
            "huber_delta": 1.0,
        },
        metrics_cls="cerberus.models.bpnet.OneVsRestBPNetMetricCollection",
        metrics_args={"num_tasks": 3},
        model_args={
            "input_channels": ["A", "C", "G", "T"],
            "output_channels": ["a", "b", "c"],
            "bias_count_mode": "profile_only",
            "count_pseudocount": pseudocount,
            "accessibility_args": _small_bpnet_args(5),
            "bias_args": _small_bpnet_args(4),
        },
        count_pseudocount=pseudocount,
    )
    restored_config = ModelConfig.model_validate_json(config.model_dump_json())
    data_config = DataConfig.model_construct(
        inputs={},
        targets={},
        input_len=64,
        output_len=32,
        max_jitter=0,
        output_bin_size=1,
        encoding="ACGT",
        log_transform=False,
        reverse_complement=False,
        use_sequence=True,
        target_scale=1.0,
    )

    model = instantiate_model(restored_config, data_config)
    assert isinstance(model, MultitaskChromBPNet)
    assert model.count_pseudocount == pseudocount
    assert not any("contrast" in key for key in model.state_dict())

    metrics, criterion = instantiate_metrics_and_loss(restored_config)
    assert isinstance(criterion, MultitaskBPNetOneVsRestLoss)
    assert criterion.count_pseudocount == pseudocount
    assert metrics["ovr_log_counts"].count_pseudocount == pseudocount
    assert metrics["ovr_log_counts"].log_counts_include_pseudocount is True

    inputs = torch.randn(2, 4, 64)
    model.eval()
    output = model(inputs)
    assert not hasattr(output, "one_vs_rest_log_counts")
    assert not output.detach().log_counts.requires_grad

    checkpoint_path = tmp_path / "best.ckpt"
    checkpoint_state = {
        f"model.{key}": value.clone() for key, value in model.state_dict().items()
    }
    torch.save({"state_dict": checkpoint_state}, checkpoint_path)
    checkpoint_callback = MagicMock(spec=ModelCheckpoint)
    checkpoint_callback.best_model_path = str(checkpoint_path)
    trainer = MagicMock()
    trainer.checkpoint_callback = checkpoint_callback

    _save_model_pt(trainer, tmp_path)

    saved_state = torch.load(
        tmp_path / "model.pt", map_location="cpu", weights_only=True
    )
    assert not any("contrast" in key for key in saved_state)
    fresh = instantiate_model(restored_config, data_config)
    fresh.load_state_dict(saved_state, strict=True)
    fresh.eval()
    restored_output = fresh(inputs)
    torch.testing.assert_close(restored_output.log_counts, output.log_counts)
    torch.testing.assert_close(
        one_vs_rest_contrast(restored_output.log_counts),
        one_vs_rest_contrast(output.log_counts),
    )


def test_ovr_classes_are_exported_from_public_packages():
    from cerberus import models
    from cerberus import one_vs_rest_contrast as public_contrast

    assert public_contrast is one_vs_rest_contrast
    assert models.MultitaskBPNetOneVsRestLoss is MultitaskBPNetOneVsRestLoss
    assert models.OneVsRestBPNetMetricCollection is OneVsRestBPNetMetricCollection
