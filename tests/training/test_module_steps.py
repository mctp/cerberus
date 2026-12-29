import tempfile
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from cerberus.config import TrainConfig
from cerberus.loss import ProfilePoissonNLLLoss
from cerberus.metrics import DefaultMetricCollection
from cerberus.module import CerberusModule
from cerberus.output import ProfileLogRates


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(10, 1)

    def forward(self, x):
        # Output (Batch, 1, 1) to match (Batch, Channels, Length) expectation
        logits = torch.abs(self.layer(x)).unsqueeze(-1)
        return ProfileLogRates(log_rates=logits)


@pytest.fixture
def base_config():
    return TrainConfig.model_construct(
        batch_size=10,
        max_epochs=5,
        learning_rate=1e-3,
        weight_decay=1e-4,
        patience=2,
        optimizer="adamw",
        scheduler_type="default",
        scheduler_args={},
        filter_bias_and_bn=True,
        adam_eps=1e-8,
        gradient_clip_val=None,
        reload_dataloaders_every_n_epochs=0,
    )


def test_training_step(base_config):
    model = DummyModel()
    module = CerberusModule(
        model,
        criterion=ProfilePoissonNLLLoss(log_input=True, full=False),
        metrics=DefaultMetricCollection(),
        train_config=base_config,
    )
    module.log = MagicMock()

    # Batch: inputs (B, 10), targets (B, 1, 1)
    # Poisson loss requires non-negative targets
    batch = {
        "inputs": torch.randn(5, 10),
        "targets": torch.abs(torch.randn(5, 1)).unsqueeze(-1),
    }

    loss = module.training_step(batch, 0)

    assert isinstance(loss, torch.Tensor)
    module.log.assert_any_call(
        "train_loss", loss, prog_bar=True, batch_size=5, sync_dist=False
    )


def test_validation_step(base_config):
    model = DummyModel()
    module = CerberusModule(
        model,
        criterion=ProfilePoissonNLLLoss(log_input=True, full=False),
        metrics=DefaultMetricCollection(),
        train_config=base_config,
    )
    module.log = MagicMock()
    mock_trainer = MagicMock()
    mock_trainer.is_global_zero = True
    module._trainer = mock_trainer  # attach a mock trainer so self.trainer resolves

    batch = {
        "inputs": torch.randn(5, 10),
        "targets": torch.abs(torch.randn(5, 1)).unsqueeze(-1),
    }

    loss = module.validation_step(batch, 0)

    assert isinstance(loss, torch.Tensor)
    module.log.assert_any_call(
        "val_loss", loss, prog_bar=True, batch_size=5, sync_dist=True
    )


def test_on_validation_epoch_end(base_config):
    model = DummyModel()
    module = CerberusModule(
        model,
        criterion=ProfilePoissonNLLLoss(log_input=True, full=False),
        metrics=DefaultMetricCollection(),
        train_config=base_config,
    )
    module.log_dict = MagicMock()
    mock_trainer = MagicMock()
    mock_trainer.is_global_zero = True
    mock_trainer.sanity_checking = False
    mock_trainer.current_epoch = 0
    module._trainer = mock_trainer

    # Simulate some updates
    preds = torch.randn(10, 1, 10)
    targets = torch.abs(torch.randn(10, 1, 10))
    module.val_metrics.update(ProfileLogRates(log_rates=preds), targets)

    with tempfile.TemporaryDirectory() as tmp_dir:
        mock_trainer.logger.log_dir = tmp_dir
        module.on_validation_epoch_end()

    module.log_dict.assert_called()

    # Check arguments
    args, kwargs = module.log_dict.call_args
    metrics_arg = args[0]
    assert "val_pearson" in metrics_arg
    assert "val_mse_profile" in metrics_arg
    assert "val_mse_log_counts" in metrics_arg
    assert kwargs.get("sync_dist") is True


def test_test_step_and_epoch_end(base_config):
    """The test fold is scored as the validation fold is, under ``test_`` and with a metric
    collection of its own, so a test pass does not move the validation metrics."""
    module = CerberusModule(
        DummyModel(),
        criterion=ProfilePoissonNLLLoss(log_input=True, full=False),
        metrics=DefaultMetricCollection(),
        train_config=base_config,
    )
    module.log = MagicMock()
    module.log_dict = MagicMock()
    batch = {
        "inputs": torch.randn(5, 10),
        "targets": torch.abs(torch.randn(5, 1)).unsqueeze(-1),
    }

    torch.manual_seed(0)
    expected = module.validation_step(batch, 0)
    module.val_metrics.reset()
    loss = module.test_step(batch, 0)

    assert torch.equal(loss, expected)
    module.log.assert_any_call(
        "test_loss", loss, prog_bar=True, batch_size=5, sync_dist=True
    )
    # Only the test collection saw the batch.
    assert module.test_metrics["pearson"].update_count == 1  # type: ignore[union-attr]
    assert module.val_metrics["pearson"].update_count == 0  # type: ignore[union-attr]

    module.on_test_epoch_end()
    (logged,), kwargs = module.log_dict.call_args
    assert {"test_pearson", "test_mse_profile", "test_mse_log_counts"} <= set(logged)
    assert kwargs.get("sync_dist") is True
    assert module.test_metrics["pearson"].update_count == 0  # type: ignore[union-attr]


def test_test_metrics_add_nothing_to_the_state_dict(base_config):
    """A checkpoint written before ``test_step`` existed still loads strictly: the metric
    collections hold no parameter and no persistent buffer."""
    module = CerberusModule(
        DummyModel(),
        criterion=ProfilePoissonNLLLoss(log_input=True, full=False),
        metrics=DefaultMetricCollection(),
        train_config=base_config,
    )
    assert set(module.state_dict()) == {"model.layer.weight", "model.layer.bias"}
