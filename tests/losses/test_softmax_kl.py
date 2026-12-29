"""Tests for soft-target cross-condition classification supervision."""

import pytest
import torch
import torch.nn.functional as F

from cerberus.models import (
    MultitaskBPNetLoss,
    MultitaskBPNetSoftmaxKLLoss,
)
from cerberus.output import ProfileCountOutput


def _targets_from_counts(counts: torch.Tensor, output_len: int = 5) -> torch.Tensor:
    return counts.unsqueeze(-1).expand(-1, -1, output_len) / output_len


def _output(log_counts: torch.Tensor, output_len: int = 5) -> ProfileCountOutput:
    return ProfileCountOutput(
        logits=torch.zeros(*log_counts.shape, output_len),
        log_counts=log_counts,
    )


def test_zero_classification_weight_is_exact_absolute_loss() -> None:
    counts = torch.tensor([[1.0, 3.0, 8.0], [5.0, 2.0, 4.0]])
    targets = _targets_from_counts(counts)
    output = _output(torch.log(counts + 1.0) + 0.2)
    output.regularization_loss = torch.full((2,), 0.25)
    absolute = MultitaskBPNetLoss(
        alpha=2.0,
        beta=0.5,
        count_pseudocount=1.0,
    )
    softmax_kl = MultitaskBPNetSoftmaxKLLoss(
        alpha=2.0,
        beta=0.5,
        classification_weight=0.0,
        count_pseudocount=1.0,
    )

    torch.testing.assert_close(softmax_kl(output, targets), absolute(output, targets))


def test_temperature_one_kl_matches_count_proportions_and_total_formula() -> None:
    counts = torch.tensor([[1.0, 3.0, 8.0], [5.0, 2.0, 4.0]])
    targets = _targets_from_counts(counts)
    predicted_log_counts = torch.tensor(
        [[0.3, 1.7, 2.0], [2.1, 0.4, 1.5]],
        requires_grad=True,
    )
    output = _output(predicted_log_counts)
    output.regularization_loss = torch.full((2,), 0.25)
    loss_fn = MultitaskBPNetSoftmaxKLLoss(
        alpha=2.0,
        beta=0.5,
        classification_weight=0.3,
        temperature=1.0,
        count_pseudocount=1.0,
    )

    components = loss_fn.loss_components(output, targets)
    target_probabilities = (counts + 1.0) / (counts + 1.0).sum(
        dim=-1,
        keepdim=True,
    )
    expected_kl = (
        F.kl_div(
            F.log_softmax(predicted_log_counts, dim=-1),
            target_probabilities,
            reduction="none",
        )
        .sum(dim=-1)
        .mean()
    )
    expected_total = (
        0.5 * components["profile_loss"]
        + 2.0 * (components["count_loss"] + 0.3 * expected_kl)
        + 0.25
    )

    torch.testing.assert_close(components["softmax_kl_loss"], expected_kl)
    torch.testing.assert_close(
        components["temperature_scaled_softmax_kl_loss"],
        expected_kl,
    )
    torch.testing.assert_close(loss_fn(output, targets), expected_total)


def test_temperature_squared_scales_softened_kl_component() -> None:
    counts = torch.tensor([[1.0, 3.0, 8.0], [5.0, 2.0, 4.0]])
    targets = _targets_from_counts(counts)
    predicted_log_counts = torch.tensor([[0.3, 1.7, 2.0], [2.1, 0.4, 1.5]])
    loss_fn = MultitaskBPNetSoftmaxKLLoss(
        classification_weight=1.0,
        temperature=2.0,
        count_pseudocount=1.0,
    )

    components = loss_fn.loss_components(_output(predicted_log_counts), targets)

    torch.testing.assert_close(
        components["temperature_scaled_softmax_kl_loss"],
        4.0 * components["softmax_kl_loss"],
    )


def test_softmax_kl_ignores_per_example_common_log_count_offset() -> None:
    counts = torch.tensor([[1.0, 3.0, 8.0], [5.0, 2.0, 4.0]])
    targets = _targets_from_counts(counts)
    target_log_counts = torch.log(counts + 1.0)
    common_offsets = torch.tensor([[4.0], [-2.0]])
    loss_fn = MultitaskBPNetSoftmaxKLLoss(
        classification_weight=1.0,
        temperature=1.0,
        count_pseudocount=1.0,
    )

    observed = loss_fn.loss_components(
        _output(target_log_counts + common_offsets),
        targets,
    )["softmax_kl_loss"]

    torch.testing.assert_close(observed, torch.tensor(0.0), atol=2e-7, rtol=0.0)


def test_softmax_kl_gradient_reaches_all_tasks_and_is_zero_sum() -> None:
    counts = torch.tensor([[1.0, 3.0, 8.0], [5.0, 2.0, 4.0]])
    targets = _targets_from_counts(counts)
    predicted_log_counts = torch.zeros(2, 3, requires_grad=True)
    loss_fn = MultitaskBPNetSoftmaxKLLoss(
        classification_weight=1.0,
        temperature=1.0,
    )

    loss_fn.loss_components(_output(predicted_log_counts), targets)[
        "softmax_kl_loss"
    ].backward()

    assert predicted_log_counts.grad is not None
    assert torch.all(predicted_log_counts.grad != 0)
    torch.testing.assert_close(
        predicted_log_counts.grad.sum(dim=-1),
        torch.zeros(2),
        atol=1e-7,
        rtol=0.0,
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"classification_weight": -0.1}, "non-negative"),
        ({"temperature": 0.0}, "positive"),
    ],
)
def test_softmax_kl_rejects_invalid_hyperparameters(
    kwargs: dict[str, float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        MultitaskBPNetSoftmaxKLLoss(**kwargs)


def test_softmax_kl_is_exported_from_models_package() -> None:
    from cerberus import models

    assert models.MultitaskBPNetSoftmaxKLLoss is MultitaskBPNetSoftmaxKLLoss
