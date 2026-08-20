"""Tests for reusable region-by-task correlation metrics."""

import pytest
import torch
from torchmetrics.regression import ConcordanceCorrCoef

from cerberus import (
    FlattenedConcordanceCorrCoef,
    FlattenedPearsonCorrCoef,
    PerTaskPearsonCorrCoef,
)


def test_per_task_pearson_preserves_tasks_across_batches():
    predictions = torch.tensor(
        [
            [1.0, 4.0, 2.0],
            [2.0, 3.0, 2.0],
            [3.0, 2.0, 2.0],
            [4.0, 1.0, 2.0],
        ]
    )
    targets = torch.tensor(
        [
            [2.0, 1.0, 1.0],
            [4.0, 2.0, 2.0],
            [6.0, 3.0, 3.0],
            [8.0, 4.0, 4.0],
        ]
    )
    metric = PerTaskPearsonCorrCoef(num_tasks=3)

    metric.update(predictions[:1], targets[:1])
    metric.update(predictions[1:], targets[1:])
    result = metric.compute()

    torch.testing.assert_close(result[:2], torch.tensor([1.0, -1.0]))
    assert torch.isnan(result[2])


def test_per_task_and_flattened_pearson_are_distinct_scopes():
    targets = torch.tensor([[0.0, 100.0], [1.0, 101.0], [2.0, 102.0], [3.0, 103.0]])
    predictions = torch.tensor([[0.0, 103.0], [1.0, 102.0], [2.0, 101.0], [3.0, 100.0]])
    per_task = PerTaskPearsonCorrCoef(num_tasks=2)
    flattened = FlattenedPearsonCorrCoef()

    per_task.update(predictions, targets)
    flattened.update(predictions, targets)

    task_values = per_task.compute()
    flattened_value = flattened.compute()
    expected_flattened = torch.corrcoef(
        torch.stack([predictions.flatten(), targets.flatten()])
    )[0, 1]
    torch.testing.assert_close(task_values, torch.tensor([1.0, -1.0]))
    torch.testing.assert_close(torch.nanmean(task_values), torch.tensor(0.0))
    torch.testing.assert_close(flattened_value, expected_flattened)
    assert flattened_value > 0.99


def test_log1p_per_task_pearson_matches_explicit_transformation():
    predictions = torch.tensor([[0.0, 0.5], [0.1, 1.5], [0.7, 2.0], [2.0, 8.0]])
    targets = torch.tensor([[0.0, 0.2], [0.2, 1.0], [0.5, 3.0], [3.0, 5.0]])
    multiplier = 1000.0
    metric = PerTaskPearsonCorrCoef(num_tasks=2, log1p_multiplier=multiplier)

    metric.update(predictions, targets)
    result = metric.compute()

    transformed_predictions = torch.log1p(multiplier * predictions)
    transformed_targets = torch.log1p(multiplier * targets)
    expected = torch.stack(
        [
            torch.corrcoef(
                torch.stack(
                    [transformed_predictions[:, task], transformed_targets[:, task]]
                )
            )[0, 1]
            for task in range(predictions.shape[1])
        ]
    )
    torch.testing.assert_close(result, expected)


def test_flattened_concordance_matches_torchmetrics_on_flat_vectors():
    predictions = torch.tensor([[0.5, 1.0], [2.0, 5.0], [3.0, 7.0]])
    targets = torch.tensor([[0.0, 1.0], [3.0, 4.0], [4.0, 8.0]])
    metric = FlattenedConcordanceCorrCoef()
    expected_metric = ConcordanceCorrCoef()

    metric.update(predictions, targets)
    expected_metric.update(predictions.flatten(), targets.flatten())

    torch.testing.assert_close(metric.compute(), expected_metric.compute())


def test_flattened_pearson_is_stable_for_large_offsets():
    generator = torch.Generator().manual_seed(7)
    targets = 10_000.0 + torch.randn(20_000, 2, generator=generator)
    predictions = targets + 0.1 * torch.randn(20_000, 2, generator=generator)
    metric = FlattenedPearsonCorrCoef()

    metric.update(predictions[:13_000], targets[:13_000])
    metric.update(predictions[13_000:], targets[13_000:])

    expected = torch.corrcoef(
        torch.stack([predictions.double().flatten(), targets.double().flatten()])
    )[0, 1]
    torch.testing.assert_close(
        metric.compute().double(), expected, atol=1e-4, rtol=1e-4
    )


@pytest.mark.parametrize(
    "metric_factory",
    [
        lambda: PerTaskPearsonCorrCoef(num_tasks=2),
        FlattenedPearsonCorrCoef,
        FlattenedConcordanceCorrCoef,
    ],
)
def test_multitask_correlations_reject_non_matrix_or_mismatched_inputs(
    metric_factory,
):
    metric = metric_factory()
    with pytest.raises(ValueError, match="same shape"):
        metric.update(torch.zeros(3, 2), torch.zeros(3, 1))
    with pytest.raises(ValueError, match="regions, tasks"):
        metric.update(torch.zeros(6), torch.zeros(6))


@pytest.mark.parametrize(
    "metric_factory",
    [
        lambda multiplier: PerTaskPearsonCorrCoef(
            num_tasks=2, log1p_multiplier=multiplier
        ),
        lambda multiplier: FlattenedPearsonCorrCoef(log1p_multiplier=multiplier),
        lambda multiplier: FlattenedConcordanceCorrCoef(log1p_multiplier=multiplier),
    ],
)
@pytest.mark.parametrize("multiplier", [0.0, -1.0])
def test_multitask_correlations_reject_nonpositive_log_multiplier(
    metric_factory, multiplier
):
    with pytest.raises(ValueError, match="log1p_multiplier must be positive"):
        metric_factory(multiplier)


def test_per_task_pearson_rejects_wrong_number_of_tasks():
    metric = PerTaskPearsonCorrCoef(num_tasks=3)
    with pytest.raises(ValueError, match="expected 3 tasks, got 2"):
        metric.update(torch.zeros(4, 2), torch.zeros(4, 2))


def test_per_task_pearson_requires_multiple_tasks():
    with pytest.raises(ValueError, match="num_tasks must be at least 2"):
        PerTaskPearsonCorrCoef(num_tasks=1)
