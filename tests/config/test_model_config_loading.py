from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from pydantic import ValidationError

from cerberus.config import DataConfig, ModelConfig
from cerberus.module import instantiate_model
from cerberus.utils import import_class


def test_model_dump_json_paths(tmp_path):
    """Test that model_dump(mode='json') converts Path objects to strings."""
    cons = tmp_path / "cons.bw"
    cons.touch()
    cfg = DataConfig(
        inputs={"cons": cons},
        targets={},
        input_len=100,
        output_len=50,
        max_jitter=0,
        output_bin_size=1,
        encoding="ACGT",
        log_transform=False,
        reverse_complement=False,
        use_sequence=True,
        target_scale=1.0,
    )
    sanitized = cfg.model_dump(mode="json")
    assert sanitized["inputs"]["cons"] == str(cons)
    assert isinstance(sanitized["inputs"]["cons"], str)
    assert sanitized["input_len"] == 100


def test_model_dump_json_scalars():
    """Test that model_dump(mode='json') preserves scalars."""
    cfg = ModelConfig(
        name="test_model",
        model_cls="cerberus.models.bpnet.BPNet",
        loss_cls="cerberus.loss.PoissonMultinomialLoss",
        loss_args={},
        metrics_cls="torchmetrics.MetricCollection",
        metrics_args={},
        model_args={
            "input_channels": ["seq"],
            "output_channels": ["out"],
        },
        pretrained=[],
    )
    sanitized = cfg.model_dump(mode="json")
    assert sanitized["model_cls"] == "cerberus.models.bpnet.BPNet"
    assert sanitized["name"] == "test_model"
    assert isinstance(sanitized["name"], str)


def test_model_config_validation_valid():
    """Test construction of ModelConfig with valid string class names."""
    cfg = ModelConfig(
        name="test_model",
        model_cls="cerberus.models.bpnet.BPNet",
        loss_cls="cerberus.loss.PoissonMultinomialLoss",
        loss_args={},
        metrics_cls="torchmetrics.MetricCollection",
        metrics_args={},
        model_args={
            "input_channels": ["seq"],
            "output_channels": ["out"],
        },
        pretrained=[],
    )
    assert cfg.model_cls == "cerberus.models.bpnet.BPNet"


def test_model_config_validation_extra_field_rejected():
    """Test that extra fields are rejected by Pydantic (extra='forbid')."""
    with pytest.raises(ValidationError):
        ModelConfig(
            name="test_model",
            model_cls="cerberus.models.bpnet.BPNet",
            loss_cls="cerberus.loss.PoissonMultinomialLoss",
            loss_args={},
            metrics_cls="torchmetrics.MetricCollection",
            metrics_args={},
            model_args={},
            pretrained=[],
            unexpected_field="bad",  # type: ignore[call-arg]
        )


def test_import_class_success():
    """Test dynamic import of a known class."""
    cls = import_class("pathlib.Path")
    assert cls is Path

    cls = import_class("cerberus.config.ModelConfig")
    assert cls is ModelConfig


def test_import_class_failure():
    """Test dynamic import failure cases."""
    with pytest.raises(ImportError):
        import_class("nonexistent.module.Class")

    with pytest.raises(ImportError):
        import_class("cerberus.config.NonExistentClass")

    with pytest.raises(ImportError):
        import_class(123)  # type: ignore


class DummyModel(torch.nn.Module):
    def __init__(self, input_len, output_len, output_bin_size, **kwargs):
        super().__init__()
        self.input_len = input_len
        self.output_len = output_len
        self.output_bin_size = output_bin_size
        self.kwargs = kwargs


def test_instantiate_model_with_pydantic_configs():
    """Test instantiate_model using Pydantic config objects."""

    with patch("cerberus.module.import_class") as mock_import:
        mock_import.return_value = DummyModel

        model_cfg = ModelConfig(
            name="test",
            model_cls="dummy.DummyModel",
            loss_cls="dummy.Loss",
            loss_args={},
            metrics_cls="dummy.Metrics",
            metrics_args={},
            model_args={"hidden_dim": 64},
            pretrained=[],
        )

        data_cfg = DataConfig.model_construct(
            inputs={},
            targets={},
            input_len=1000,
            output_len=200,
            output_bin_size=1,
            encoding="ACGT",
            max_jitter=0,
            log_transform=False,
            reverse_complement=False,
            target_scale=1.0,
            use_sequence=True,
        )

        model = instantiate_model(model_cfg, data_cfg)

        assert isinstance(model, DummyModel)
        assert model.input_len == 1000
        assert model.kwargs["hidden_dim"] == 64

        mock_import.assert_called_with("dummy.DummyModel")
