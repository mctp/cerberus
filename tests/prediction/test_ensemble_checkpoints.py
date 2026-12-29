from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
import yaml

from cerberus.model_ensemble import ModelEnsemble


@pytest.fixture
def mock_checkpoint_dir(tmp_path):
    """Creates a mock experiment directory structure."""
    root = tmp_path / "experiment"
    root.mkdir()

    # Metadata
    metadata = {"folds": [0, 1]}
    with open(root / "ensemble_metadata.yaml", "w") as f:
        yaml.dump(metadata, f)

    # Fold 0
    (root / "fold_0").mkdir()
    (root / "fold_0" / "best-val_loss=0.1.ckpt").touch()

    # Fold 1
    (root / "fold_1").mkdir()
    (root / "fold_1" / "best-val_loss=0.2.ckpt").touch()

    # hparams.yaml (needed for config parsing if not provided)
    hparams = {
        "model_config": {"name": "test"},
        "data_config": {"output_len": 100, "output_bin_size": 1},
        "genome_config": {
            "fold_type": "chrom_partition",
            "chrom_sizes": {},
            "fold_args": {},
        },
    }
    with open(root / "fold_0" / "hparams.yaml", "w") as f:
        yaml.dump(hparams, f)

    return root


def _mock_cerberus_config():
    """Return a MagicMock that behaves like a CerberusConfig for ensemble tests."""
    mock_cfg = MagicMock()
    mock_cfg.model_config_ = MagicMock()
    mock_cfg.data_config = MagicMock()
    mock_cfg.data_config.output_len = 100
    mock_cfg.data_config.output_bin_size = 1
    mock_cfg.data_config.input_len = 1000
    mock_cfg.genome_config = MagicMock(fold_args={"k": 2})
    mock_cfg.model_copy.return_value = mock_cfg
    return mock_cfg


def test_model_ensemble_init_missing_metadata(tmp_path):
    """Test initialization fails without ensemble_metadata.yaml."""
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="ensemble_metadata.yaml"):
        with (
            patch(
                "cerberus.model_ensemble.find_latest_hparams",
                return_value=Path("hparams.yaml"),
            ),
            patch(
                "cerberus.model_ensemble.parse_hparams_config",
                return_value=_mock_cerberus_config(),
            ),
        ):
            ModelEnsemble(
                checkpoint_path=empty_dir,
                model_config={},  # type: ignore
                data_config={"output_len": 100, "output_bin_size": 1},  # type: ignore
                genome_config={"fold_type": "x", "chrom_sizes": {}, "fold_args": {}},  # type: ignore
            )


def test_model_ensemble_init_success(mock_checkpoint_dir):
    """Test successful initialization with mocked models."""

    with (
        patch(
            "cerberus.model_ensemble._ModelManager._load_model_from_fold"
        ) as mock_load,
        patch(
            "cerberus.model_ensemble.find_latest_hparams",
            return_value=Path("hparams.yaml"),
        ),
        patch(
            "cerberus.model_ensemble.parse_hparams_config",
            return_value=_mock_cerberus_config(),
        ),
    ):
        mock_load.return_value = torch.nn.Linear(1, 1)

        with patch("cerberus.model_ensemble.create_genome_folds") as mock_folds:
            mock_folds.return_value = [{}, {}]

            ensemble = ModelEnsemble(
                checkpoint_path=mock_checkpoint_dir,
                model_config={},  # type: ignore
                data_config={"output_len": 100, "output_bin_size": 1},  # type: ignore
                genome_config={"fold_type": "x", "chrom_sizes": {}, "fold_args": {}},  # type: ignore
            )

            assert len(ensemble) == 2  # 2 folds
            assert "0" in ensemble
            assert "1" in ensemble


def test_model_ensemble_predict_empty_intervals(mock_checkpoint_dir):
    """Test predict_intervals with empty input."""
    with (
        patch(
            "cerberus.model_ensemble._ModelManager._load_model_from_fold"
        ) as mock_load,
        patch("cerberus.model_ensemble.create_genome_folds") as mock_folds,
        patch(
            "cerberus.model_ensemble.find_latest_hparams",
            return_value=Path("hparams.yaml"),
        ),
        patch(
            "cerberus.model_ensemble.parse_hparams_config",
            return_value=_mock_cerberus_config(),
        ),
    ):
        mock_load.return_value = torch.nn.Linear(1, 1)
        mock_folds.return_value = [{}, {}]

        ensemble = ModelEnsemble(
            checkpoint_path=mock_checkpoint_dir,
            model_config={},  # type: ignore
            data_config={"output_len": 100, "output_bin_size": 1},  # type: ignore
            genome_config={"fold_type": "x", "chrom_sizes": {}, "fold_args": {}},  # type: ignore
        )

        dataset = MagicMock()
        mock_data_config = MagicMock()
        mock_data_config.input_len = 100
        mock_data_config.output_len = 100
        mock_data_config.output_bin_size = 1
        dataset.data_config = mock_data_config

        with pytest.raises(RuntimeError, match="No results generated"):
            ensemble.predict_intervals([], dataset)


def test_model_ensemble_predict_output_intervals_empty(mock_checkpoint_dir):
    """Test predict_output_intervals with empty input."""
    with (
        patch(
            "cerberus.model_ensemble._ModelManager._load_model_from_fold"
        ) as mock_load,
        patch("cerberus.model_ensemble.create_genome_folds") as mock_folds,
        patch(
            "cerberus.model_ensemble.find_latest_hparams",
            return_value=Path("hparams.yaml"),
        ),
        patch(
            "cerberus.model_ensemble.parse_hparams_config",
            return_value=_mock_cerberus_config(),
        ),
    ):
        mock_load.return_value = torch.nn.Linear(1, 1)
        mock_folds.return_value = [{}, {}]

        ensemble = ModelEnsemble(
            checkpoint_path=mock_checkpoint_dir,
            model_config={},  # type: ignore
            data_config={"output_len": 100, "output_bin_size": 1, "input_len": 1000},  # type: ignore
            genome_config={"fold_type": "x", "chrom_sizes": {}, "fold_args": {}},  # type: ignore
        )

        dataset = MagicMock()
        mock_data_config = MagicMock()
        mock_data_config.input_len = 1000
        mock_data_config.output_len = 100
        mock_data_config.output_bin_size = 1
        dataset.data_config = mock_data_config

        results = ensemble.predict_output_intervals([], dataset)
        assert results == []


def test_select_best_checkpoint():
    """Test select_best_checkpoint logic."""
    from cerberus.model_ensemble import select_best_checkpoint

    ckpts = [
        Path("ckpt-val_loss=0.5.ckpt"),
        Path("ckpt-val_loss=0.1.ckpt"),  # Best
        Path("ckpt-val_loss=0.3.ckpt"),
        Path("ckpt-no_loss_info.ckpt"),  # inf
    ]

    best = select_best_checkpoint(ckpts)
    assert best.name == "ckpt-val_loss=0.1.ckpt"


def test_select_best_checkpoint_tiebreaker():
    """Test tie-breaking by name for deterministic selection."""
    from cerberus.model_ensemble import select_best_checkpoint

    ckpts = [
        Path("b-val_loss=0.1.ckpt"),
        Path("a-val_loss=0.1.ckpt"),  # Should win by name
    ]

    best = select_best_checkpoint(ckpts)
    assert best.name == "a-val_loss=0.1.ckpt"


def test_extract_backbone_state_dict_strips_prefix():
    """Test that _extract_backbone_state_dict_from_lightning strips prefixes."""
    from cerberus.model_ensemble import _extract_backbone_state_dict_from_lightning

    state_dict = {
        "model.layer1.weight": torch.tensor([1.0]),
        "model.layer1.bias": torch.tensor([0.0]),
        "other_param": torch.tensor([2.0]),
    }

    result = _extract_backbone_state_dict_from_lightning(state_dict)

    assert "layer1.weight" in result
    assert "layer1.bias" in result
    assert "model.layer1.weight" not in result
    assert "other_param" not in result


def test_find_hparams_newest(tmp_path):
    """Test find_latest_hparams selects the most recently modified file."""
    import time

    from cerberus.model_ensemble import find_latest_hparams

    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()

    old_hparams = tmp_path / "old" / "hparams.yaml"
    old_hparams.touch()

    time.sleep(0.01)

    new_hparams = tmp_path / "new" / "hparams.yaml"
    new_hparams.touch()

    found = find_latest_hparams(tmp_path)
    assert found.resolve() == new_hparams.resolve()


def test_find_hparams_missing(tmp_path):
    from cerberus.model_ensemble import find_latest_hparams

    with pytest.raises(FileNotFoundError, match="No hparams.yaml found"):
        find_latest_hparams(tmp_path)
