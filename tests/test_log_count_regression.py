"""LogCountSoftmaxKLLoss and LogCountRegressionMetricCollection on scalar log-count outputs."""

import pytest
import torch

from cerberus.config import ModelConfig
from cerberus.loss import LogCountSoftmaxKLLoss
from cerberus.metrics import LogCountRegressionMetricCollection
from cerberus.module import instantiate_metrics_and_loss
from cerberus.output import PeakRegressionOutput, ProfileCountOutput


def _batch(seed: int = 0, batch: int = 6, tasks: int = 4, length: int = 50):
    g = torch.Generator().manual_seed(seed)
    targets = torch.rand(batch, tasks, length, generator=g) * 3.0
    observed = torch.log(targets.sum(-1) + 1.0)
    predicted = observed + 0.4 * torch.randn(batch, tasks, generator=g)
    return targets, observed, predicted


def test_loss_is_log_count_mse_plus_weighted_kl() -> None:
    targets, observed, predicted = _batch()
    loss = LogCountSoftmaxKLLoss(classification_weight=10.0, temperature=2.0)
    value = loss(PeakRegressionOutput(predictions=predicted), targets)

    mse = (predicted - observed).square().mean()
    q = torch.softmax(observed / 2.0, -1)
    kl = (q * (q.log() - torch.log_softmax(predicted / 2.0, -1))).sum(-1).mean()
    torch.testing.assert_close(value, mse + 10.0 * 4.0 * kl)

    components = loss.loss_components(PeakRegressionOutput(predictions=predicted), targets)
    torch.testing.assert_close(components["count_loss"], mse)
    torch.testing.assert_close(components["softmax_kl_loss"], kl)


def test_zero_weight_is_plain_mse_and_kl_ignores_a_common_offset() -> None:
    targets, observed, predicted = _batch(seed=1)
    plain = LogCountSoftmaxKLLoss()
    torch.testing.assert_close(
        plain(PeakRegressionOutput(predictions=predicted), targets), (predicted - observed).square().mean()
    )
    shifted = LogCountSoftmaxKLLoss(classification_weight=1.0).loss_components(
        PeakRegressionOutput(predictions=observed + 3.0), targets
    )
    torch.testing.assert_close(shifted["softmax_kl_loss"], torch.tensor(0.0), atol=1e-6, rtol=0)


def test_regularization_is_added_when_the_model_supplies_it() -> None:
    targets, _, predicted = _batch(seed=2)
    loss = LogCountSoftmaxKLLoss()
    base = loss(PeakRegressionOutput(predictions=predicted), targets)
    penalty = torch.full((predicted.shape[0],), 0.25)
    with_penalty = loss(PeakRegressionOutput(predictions=predicted, regularization_loss=penalty), targets)
    torch.testing.assert_close(with_penalty, base + 0.25)


def test_loss_rejects_other_outputs_and_shapes() -> None:
    targets, _, predicted = _batch(seed=3)
    loss = LogCountSoftmaxKLLoss()
    profile = ProfileCountOutput(logits=torch.zeros(6, 4, 50), log_counts=predicted)
    with pytest.raises(TypeError, match="PeakRegressionOutput"):
        loss(profile, targets)
    with pytest.raises(ValueError, match="do not match"):
        loss(PeakRegressionOutput(predictions=predicted[:, :3]), targets)
    with pytest.raises(ValueError, match="non-negative"):
        LogCountSoftmaxKLLoss(classification_weight=-1.0)
    with pytest.raises(ValueError, match="positive"):
        LogCountSoftmaxKLLoss(temperature=0.0)


def test_pseudocount_injection_marks_predictions_as_log_count_plus_pseudocount() -> None:
    config = ModelConfig.model_construct(
        name="m",
        model_cls="unused.Model",
        loss_cls="cerberus.loss.LogCountSoftmaxKLLoss",
        loss_args={"classification_weight": 10.0},
        metrics_cls="cerberus.metrics.LogCountRegressionMetricCollection",
        metrics_args={"num_tasks": 4},
        model_args={},
        pretrained=[],
        freeze=[],
        count_pseudocount=2.0,
    )
    metrics, criterion = instantiate_metrics_and_loss(config)
    assert isinstance(criterion, LogCountSoftmaxKLLoss) and isinstance(metrics, LogCountRegressionMetricCollection)
    assert criterion.count_pseudocount == 2.0 and criterion.classification_weight == 10.0
    assert metrics.count_pseudocount == 2.0 and metrics.log_counts_include_pseudocount is True


def _pearson(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x, y = x - x.mean(), y - y.mean()
    return (x * y).sum() / (x.norm() * y.norm())


def test_metric_collection_values() -> None:
    targets, observed, predicted = _batch(seed=4, batch=40)
    metrics = LogCountRegressionMetricCollection(num_tasks=4).clone(prefix="val_")
    half = 20
    metrics.update(PeakRegressionOutput(predictions=predicted[:half]), targets[:half])
    metrics.update(predicted[half:], targets[half:])                       # bare tensors are accepted
    values = metrics.compute()
    torch.testing.assert_close(values["val_mse_log_counts"], (predicted - observed).square().mean())
    torch.testing.assert_close(values["val_pearson_log_counts"], _pearson(predicted.flatten(), observed.flatten()))
    per_task = torch.stack([_pearson(predicted[:, j], observed[:, j]) for j in range(4)]).mean()
    torch.testing.assert_close(values["val_per_task_pearson_log_counts"], per_task)
    assert "pearson_log_counts" in metrics and hasattr(metrics["pearson_log_counts"], "preds_list")


def test_metric_collection_without_num_tasks_and_log_count_predictions() -> None:
    targets, observed, predicted = _batch(seed=5)
    metrics = LogCountRegressionMetricCollection(log_counts_include_pseudocount=False)
    assert set(metrics.keys()) == {"mse_log_counts", "pearson_log_counts"}
    log_count = torch.log(torch.expm1(predicted.clamp_min(0.1)))       # log(count), pseudocount not included
    metrics.update(PeakRegressionOutput(predictions=log_count), targets)
    expected = torch.log(log_count.exp() + 1.0)
    torch.testing.assert_close(metrics.compute()["mse_log_counts"], (expected - observed).square().mean())
    with pytest.raises(TypeError, match="PeakRegressionOutput or a Tensor"):
        metrics.update([predicted], targets)  # pyright: ignore[reportArgumentType]
