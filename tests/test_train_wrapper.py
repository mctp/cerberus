import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)

from cerberus.config import (
    DataConfig,
    GenomeConfig,
    ModelConfig,
    SamplerConfig,
    TrainConfig,
)
from cerberus.train import _save_model_pt, resolve_folds, train_single
from cerberus.train import _train as train


def _make_train_config() -> TrainConfig:
    return TrainConfig(
        batch_size=32,
        max_epochs=10,
        learning_rate=1e-3,
        weight_decay=0.01,
        patience=5,
        optimizer="adamw",
        scheduler_type="default",
        scheduler_args={},
        filter_bias_and_bn=True,
        reload_dataloaders_every_n_epochs=0,
        adam_eps=1e-8,
        gradient_clip_val=None,
    )


def _make_model_config(loss_args: dict | None = None) -> ModelConfig:
    return ModelConfig(
        name="TestModel",
        model_cls="cerberus.models.bpnet.BPNet",
        loss_cls="cerberus.models.bpnet.BPNetLoss",
        loss_args=loss_args if loss_args is not None else {"alpha": 1.0},
        metrics_cls="cerberus.models.bpnet.BPNetMetricCollection",
        metrics_args={},
        model_args={
            "input_channels": ["A", "C", "G", "T"],
            "output_channels": ["signal"],
        },
        pretrained=[],
    )


def _make_data_config() -> DataConfig:
    """Create a minimal DataConfig for testing.

    Uses MagicMock because DataConfig validators require real file paths.
    The mock supports attribute access for all fields used in _train.
    """
    dc = MagicMock(spec=DataConfig)
    dc.input_len = 2114
    dc.output_len = 1000
    dc.output_bin_size = 1
    dc.targets = {}
    dc.inputs = {}
    dc.use_sequence = True
    dc.target_scale = 1.0
    dc.max_jitter = 0
    dc.encoding = "ACGT"
    dc.log_transform = False
    dc.reverse_complement = False
    dc.model_dump.return_value = {
        "input_len": 2114,
        "output_len": 1000,
        "output_bin_size": 1,
        "targets": {},
        "inputs": {},
        "use_sequence": True,
        "target_scale": 1.0,
        "max_jitter": 0,
        "encoding": "ACGT",
        "log_transform": False,
        "reverse_complement": False,
    }
    return dc


def _make_genome_config(k: int = 3) -> MagicMock:
    """Create a MagicMock GenomeConfig with fold_args as a plain dict."""
    gc = MagicMock(spec=GenomeConfig)
    gc.fold_args = {"k": k, "test_fold": None, "val_fold": None}
    gc.model_copy = lambda update: gc  # fold_args override returns self-like mock
    gc.model_dump.return_value = {"fold_args": {"k": k}}
    return gc


def test_train_wrapper_calls_trainer_fit():
    mock_module = MagicMock(spec=pl.LightningModule)
    datamodule = MagicMock()
    model_config = _make_model_config()
    data_config = _make_data_config()
    train_config = _make_train_config()

    with (
        patch("pytorch_lightning.Trainer") as mock_trainer_cls,
        patch(
            "cerberus.train.instantiate", return_value=mock_module
        ) as mock_instantiate,
        patch(
            "cerberus.train.resolve_adaptive_loss_args",
            side_effect=lambda mc, dm, **kw: mc,
        ),
    ):
        mock_trainer_instance = mock_trainer_cls.return_value

        train(
            model_config=model_config,
            data_config=data_config,
            datamodule=datamodule,
            train_config=train_config,
            num_workers=2,
            in_memory=False,
            accelerator="cpu",
        )

        # Verify Trainer init
        mock_trainer_cls.assert_called_once()
        call_kwargs = mock_trainer_cls.call_args[1]
        assert call_kwargs["max_epochs"] == 10
        assert call_kwargs["accelerator"] == "cpu"

        # Verify default callbacks
        callbacks = call_kwargs["callbacks"]
        assert len(callbacks) >= 3
        callback_types = [type(cb) for cb in callbacks]
        assert LearningRateMonitor in callback_types
        assert ModelCheckpoint in callback_types
        assert EarlyStopping in callback_types

        # Verify fit called with the mock module
        # ckpt_path is what an interrupted run continues from; None trains from scratch.
        mock_trainer_instance.fit.assert_called_once_with(
            mock_module, datamodule=datamodule, ckpt_path=None
        )

        # Verify datamodule setup called with runtime params
        datamodule.setup.assert_called_once_with(
            batch_size=32,
            val_batch_size=None,
            num_workers=2,
            in_memory=False,
        )

        # Verify instantiate was called with the resolved model_config
        mock_instantiate.assert_called_once()


def test_save_model_pt_strips_prefix():
    """_save_model_pt writes model.pt with 'model.' prefix stripped."""
    fake_state = {
        "model.conv.weight": torch.zeros(4, 4),
        "model.conv.bias": torch.zeros(4),
        "criterion.weight": torch.ones(1),  # non-model key — should be excluded
    }
    fake_ckpt = {"state_dict": fake_state}

    ckpt_callback = MagicMock(spec=ModelCheckpoint)
    ckpt_callback.best_model_path = "/fake/path/best.ckpt"

    trainer = MagicMock(spec=pl.Trainer)
    trainer.checkpoint_callback = ckpt_callback

    with tempfile.TemporaryDirectory() as tmp_dir:
        with (
            patch("cerberus.train.torch.load", return_value=fake_ckpt),
            patch("cerberus.train.torch.save") as mock_save,
        ):
            _save_model_pt(trainer, tmp_dir)

        mock_save.assert_called_once()
        saved_sd, saved_path = mock_save.call_args[0]
        assert saved_path == Path(tmp_dir) / "model.pt"
        assert set(saved_sd.keys()) == {"conv.weight", "conv.bias"}


def test_save_model_pt_strips_compile_prefix():
    """_save_model_pt strips _orig_mod. prefix when model was torch.compiled."""
    fake_state = {
        "model._orig_mod.layer.weight": torch.zeros(2, 2),
        "model._orig_mod.layer.bias": torch.zeros(2),
    }
    fake_ckpt = {"state_dict": fake_state}

    ckpt_callback = MagicMock(spec=ModelCheckpoint)
    ckpt_callback.best_model_path = "/fake/path/best.ckpt"

    trainer = MagicMock(spec=pl.Trainer)
    trainer.checkpoint_callback = ckpt_callback

    with tempfile.TemporaryDirectory() as tmp_dir:
        with (
            patch("cerberus.train.torch.load", return_value=fake_ckpt),
            patch("cerberus.train.torch.save") as mock_save,
        ):
            _save_model_pt(trainer, tmp_dir)

        saved_sd, _ = mock_save.call_args[0]
        assert set(saved_sd.keys()) == {"layer.weight", "layer.bias"}


def test_save_model_pt_skips_when_no_checkpoint():
    """_save_model_pt logs a warning and exits when best_model_path is empty."""
    ckpt_callback = MagicMock(spec=ModelCheckpoint)
    ckpt_callback.best_model_path = ""

    trainer = MagicMock(spec=pl.Trainer)
    trainer.checkpoint_callback = ckpt_callback

    with patch("cerberus.train.torch.save") as mock_save:
        _save_model_pt(trainer, "/some/dir")
        mock_save.assert_not_called()


def test_train_wrapper_custom_callbacks():
    mock_module = MagicMock(spec=pl.LightningModule)
    datamodule = MagicMock()
    model_config = _make_model_config()
    data_config = _make_data_config()
    train_config = _make_train_config()
    custom_cb = MagicMock(spec=pl.Callback)

    with (
        patch("pytorch_lightning.Trainer") as mock_trainer_cls,
        patch("cerberus.train.instantiate", return_value=mock_module),
        patch(
            "cerberus.train.resolve_adaptive_loss_args",
            side_effect=lambda mc, dm, **kw: mc,
        ),
    ):
        train(
            model_config=model_config,
            data_config=data_config,
            datamodule=datamodule,
            train_config=train_config,
            num_workers=2,
            in_memory=False,
            callbacks=[custom_cb],
        )

        call_kwargs = mock_trainer_cls.call_args[1]
        assert custom_cb in call_kwargs["callbacks"]


def _make_mock_module_with_real_model() -> MagicMock:
    """MagicMock whose ``.model`` is a real nn.Module — needed for
    apply_freeze(module.model, specs) in freeze integration tests."""

    import torch.nn as nn

    class _TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bias_model = nn.Linear(4, 4)
            self.signal_model = nn.Linear(4, 1)

    m = MagicMock(spec=pl.LightningModule)
    m.model = _TinyModel()
    return m


def test_train_applies_freeze_specs_from_model_config():
    """apply_freeze runs on module.model with the specs from model_config.freeze."""
    from cerberus.config import FreezeSpec

    mock_module = _make_mock_module_with_real_model()
    datamodule = MagicMock()
    model_config = _make_model_config().model_copy(
        update={"freeze": [FreezeSpec(pattern="bias_model")]}
    )

    with (
        patch("pytorch_lightning.Trainer"),
        patch("cerberus.train.instantiate", return_value=mock_module),
        patch(
            "cerberus.train.resolve_adaptive_loss_args",
            side_effect=lambda mc, dm, **kw: mc,
        ),
    ):
        train(
            model_config=model_config,
            data_config=_make_data_config(),
            datamodule=datamodule,
            train_config=_make_train_config(),
            num_workers=0,
            in_memory=False,
            accelerator="cpu",
        )

    for p in mock_module.model.bias_model.parameters():
        assert p.requires_grad is False
    for p in mock_module.model.signal_model.parameters():
        assert p.requires_grad is True


def test_train_promotes_ddp_strategy_when_frozen():
    """strategy ddp_find_unused_parameters_false -> _true when any param is frozen."""
    from cerberus.config import FreezeSpec

    mock_module = _make_mock_module_with_real_model()
    datamodule = MagicMock()
    model_config = _make_model_config().model_copy(
        update={"freeze": [FreezeSpec(pattern="bias_model")]}
    )

    with (
        patch("pytorch_lightning.Trainer") as mock_trainer_cls,
        patch("cerberus.train.instantiate", return_value=mock_module),
        patch(
            "cerberus.train.resolve_adaptive_loss_args",
            side_effect=lambda mc, dm, **kw: mc,
        ),
    ):
        train(
            model_config=model_config,
            data_config=_make_data_config(),
            datamodule=datamodule,
            train_config=_make_train_config(),
            num_workers=0,
            in_memory=False,
            accelerator="gpu",
            devices=4,
            strategy="ddp_find_unused_parameters_false",
        )

    call_kwargs = mock_trainer_cls.call_args[1]
    assert call_kwargs["strategy"] == "ddp_find_unused_parameters_true"


def test_train_does_not_promote_strategy_without_freeze():
    """With freeze=[] the strategy passes through unchanged."""
    mock_module = _make_mock_module_with_real_model()
    datamodule = MagicMock()

    with (
        patch("pytorch_lightning.Trainer") as mock_trainer_cls,
        patch("cerberus.train.instantiate", return_value=mock_module),
        patch(
            "cerberus.train.resolve_adaptive_loss_args",
            side_effect=lambda mc, dm, **kw: mc,
        ),
    ):
        train(
            model_config=_make_model_config(),
            data_config=_make_data_config(),
            datamodule=datamodule,
            train_config=_make_train_config(),
            num_workers=0,
            in_memory=False,
            accelerator="gpu",
            devices=4,
            strategy="ddp_find_unused_parameters_false",
        )

    call_kwargs = mock_trainer_cls.call_args[1]
    assert call_kwargs["strategy"] == "ddp_find_unused_parameters_false"


def test_train_single_run_test_false():
    """run_test=False (default) must NOT call trainer.test()."""
    with (
        patch("cerberus.train._train") as mock_train,
        patch("cerberus.train.CerberusDataModule"),
        patch("cerberus.train.update_ensemble_metadata"),
    ):
        mock_trainer = MagicMock(spec=pl.Trainer)
        mock_train.return_value = mock_trainer

        with tempfile.TemporaryDirectory() as tmp_dir:
            train_single(
                genome_config=_make_genome_config(k=3),
                data_config=_make_data_config(),
                sampler_config=MagicMock(spec=SamplerConfig),
                model_config=_make_model_config(),
                train_config=_make_train_config(),
                test_fold=0,
                root_dir=tmp_dir,
                run_test=False,
            )

        mock_trainer.test.assert_not_called()


def test_train_single_folds_default_to_genome_config():
    """Without fold arguments the folds of ``genome_config.fold_args`` are trained; without
    those, fold 0 is held out for testing and the fold after the test fold for validation.
    An argument wins. A fold outside the partition leaves nothing behind."""

    def folds_used(fold_args: dict, test_fold: int | None = None) -> tuple[int, int]:
        genome_config = _make_genome_config(k=5)
        genome_config.fold_args = fold_args
        with (
            patch("cerberus.train._train", return_value=MagicMock(spec=pl.Trainer)),
            patch("cerberus.train.CerberusDataModule") as datamodule,
            patch("cerberus.train.update_ensemble_metadata"),
            tempfile.TemporaryDirectory() as tmp_dir,
        ):
            train_single(
                genome_config=genome_config,
                data_config=_make_data_config(),
                sampler_config=MagicMock(spec=SamplerConfig),
                model_config=_make_model_config(),
                train_config=_make_train_config(),
                root_dir=tmp_dir,
                test_fold=test_fold,
            )
            assert (
                Path(tmp_dir) / f"fold_{datamodule.call_args.kwargs['test_fold']}"
            ).is_dir()
        return datamodule.call_args.kwargs["test_fold"], datamodule.call_args.kwargs[
            "val_fold"
        ]

    assert folds_used({"k": 5, "test_fold": 4, "val_fold": 3}) == (4, 3)
    assert folds_used({"k": 5}) == (0, 1)
    assert folds_used({"k": 5, "test_fold": None, "val_fold": None}) == (0, 1)
    assert folds_used({"k": 5, "test_fold": 4, "val_fold": 3}, test_fold=2) == (2, 3)
    # The validation fold follows the test fold, so the two never coincide by default.
    assert folds_used({"k": 5, "test_fold": 1}) == (1, 2)
    assert folds_used({"k": 5}, test_fold=4) == (4, 0)

    genome_config = _make_genome_config(k=5)
    assert resolve_folds(genome_config, val_fold=3) == (0, 3)
    # fold_args is a free-form mapping: a missing k or an index that is not an integer
    # is a configuration error, not a fold that matches nothing.
    for fold_args, message in (
        ({"test_fold": 1}, "needs k"),
        ({"k": "5"}, "needs k"),
        ({"k": 5, "test_fold": 1.5}, "test_fold=1.5 is not one of the 5 folds"),
        ({"k": 5, "test_fold": True}, "test_fold=True is not one of the 5 folds"),
        ({"k": 5, "val_fold": "two"}, "val_fold='two' is not one of the 5 folds"),
    ):
        genome_config.fold_args = fold_args
        with pytest.raises(ValueError, match=message):
            resolve_folds(genome_config)
    genome_config.fold_args = {"k": 5}
    with (
        patch("cerberus.train.update_ensemble_metadata") as metadata,
        tempfile.TemporaryDirectory() as tmp_dir,
        pytest.raises(ValueError, match="test_fold=5 is not one of the 5 folds"),
    ):
        train_single(
            genome_config=genome_config,
            data_config=_make_data_config(),
            sampler_config=MagicMock(spec=SamplerConfig),
            model_config=_make_model_config(),
            train_config=_make_train_config(),
            root_dir=Path(tmp_dir) / "run",
            test_fold=5,
        )
    metadata.assert_not_called()


def test_train_single_run_test_true():
    """run_test=True calls trainer.test(datamodule=..., ckpt_path='best') when a best checkpoint exists."""
    with (
        patch("cerberus.train._train") as mock_train,
        patch("cerberus.train.CerberusDataModule") as mock_dm_cls,
        patch("cerberus.train.update_ensemble_metadata"),
    ):
        mock_trainer = MagicMock(spec=pl.Trainer)
        # Simulate a ModelCheckpoint callback with a valid best path
        mock_ckpt_cb = MagicMock(spec=ModelCheckpoint)
        mock_ckpt_cb.best_model_path = "/path/to/best.ckpt"
        mock_trainer.checkpoint_callback = mock_ckpt_cb
        mock_train.return_value = mock_trainer
        mock_datamodule = mock_dm_cls.return_value

        with tempfile.TemporaryDirectory() as tmp_dir:
            train_single(
                genome_config=_make_genome_config(k=3),
                data_config=_make_data_config(),
                sampler_config=MagicMock(spec=SamplerConfig),
                model_config=_make_model_config(),
                train_config=_make_train_config(),
                test_fold=0,
                root_dir=tmp_dir,
                run_test=True,
            )

        mock_trainer.test.assert_called_once_with(
            datamodule=mock_datamodule, ckpt_path="best"
        )


def test_train_single_run_test_skips_when_no_checkpoint():
    """run_test=True with no best checkpoint logs a warning and does not call trainer.test()."""
    with (
        patch("cerberus.train._train") as mock_train,
        patch("cerberus.train.CerberusDataModule"),
        patch("cerberus.train.update_ensemble_metadata"),
    ):
        mock_trainer = MagicMock(spec=pl.Trainer)
        # Simulate no ModelCheckpoint (e.g. enable_checkpointing=False)
        mock_trainer.checkpoint_callback = None
        mock_train.return_value = mock_trainer

        with tempfile.TemporaryDirectory() as tmp_dir:
            train_single(
                genome_config=_make_genome_config(k=3),
                data_config=_make_data_config(),
                sampler_config=MagicMock(spec=SamplerConfig),
                model_config=_make_model_config(),
                train_config=_make_train_config(),
                test_fold=0,
                root_dir=tmp_dir,
                run_test=True,
            )

        mock_trainer.test.assert_not_called()


# ---------------------------------------------------------------------------
# Rank-zero gate for update_ensemble_metadata
# ---------------------------------------------------------------------------


def _run_train_single_with_rank(rank: int) -> MagicMock:
    """Invoke train_single with rank_zero_only.rank patched to *rank*.

    Returns the mocked update_ensemble_metadata so the caller can assert on
    call count.
    """
    with (
        patch("cerberus.train._train") as mock_train,
        patch("cerberus.train.CerberusDataModule"),
        patch("cerberus.train.update_ensemble_metadata") as mock_update,
        patch("cerberus.train.rank_zero_only") as mock_rank_zero,
    ):
        mock_rank_zero.rank = rank
        mock_train.return_value = MagicMock(spec=pl.Trainer)

        with tempfile.TemporaryDirectory() as tmp_dir:
            train_single(
                genome_config=_make_genome_config(k=3),
                data_config=_make_data_config(),
                sampler_config=MagicMock(spec=SamplerConfig),
                model_config=_make_model_config(),
                train_config=_make_train_config(),
                test_fold=0,
                root_dir=tmp_dir,
                run_test=False,
            )

        return mock_update


def test_train_single_rank_zero_updates_metadata():
    """Global rank 0 must call update_ensemble_metadata exactly once."""
    mock_update = _run_train_single_with_rank(rank=0)
    assert mock_update.call_count == 1


def test_train_single_non_rank_zero_skips_metadata():
    """Non-zero global rank must NOT call update_ensemble_metadata."""
    mock_update = _run_train_single_with_rank(rank=1)
    assert mock_update.call_count == 0


def test_train_single_multi_node_only_global_rank_zero_writes():
    """Regression for the LOCAL_RANK multi-node race.

    Simulate two processes that would *both* have LOCAL_RANK=0 on a 2-node
    DDP launch: node 0's global rank is 0, node 1's is (devices_per_node).
    Only the global rank-0 process should touch ensemble_metadata.yaml.
    """
    # Node 0, LOCAL_RANK=0 → global rank 0 → writes.
    assert _run_train_single_with_rank(rank=0).call_count == 1
    # Node 1, LOCAL_RANK=0 → global rank 4 (4 GPUs/node) → must skip.
    assert _run_train_single_with_rank(rank=4).call_count == 0


def test_resolve_folds_warns_about_a_validation_fold_off_the_rotation():
    """A ModelEnsemble assigns fold roles by "validation is the fold after the test fold"."""
    genome_config = _make_genome_config(k=5)
    # The logger is patched: other tests may have stopped the cerberus logger propagating.
    with patch("cerberus.train.logger") as log:
        assert resolve_folds(genome_config, 4) == (4, 0)  # the rotation wraps around
        log.warning.assert_not_called()
        assert resolve_folds(genome_config, 1, 3) == (1, 3)
        message, *values = log.warning.call_args.args
        assert "is not the fold after" in message and values == [3, 1]
        log.warning.reset_mock()
        assert resolve_folds(genome_config, 2, 2) == (2, 2)
        assert "are both" in log.warning.call_args.args[0]
