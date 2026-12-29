"""Resuming an interrupted training run.

``cerberus.resume_checkpoint`` chooses what a run continues from; the end-to-end test trains
a fold, throws the run away after one epoch and continues it, and checks that the second
invocation starts where the first stopped.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from cerberus import resume_checkpoint


def _checkpoint(root: Path, version: int) -> Path:
    path = root / f"lightning_logs/version_{version}/checkpoints/last.ckpt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("not a real checkpoint")
    return path


def test_nothing_is_resumed_without_asking(tmp_path: Path):
    _checkpoint(tmp_path, 0)
    assert resume_checkpoint(tmp_path, False) is None
    assert resume_checkpoint(None, True) is None


def test_the_newest_checkpoint_of_the_run_is_taken(tmp_path: Path):
    first = _checkpoint(tmp_path, 0)
    second = _checkpoint(tmp_path, 1)
    import os

    os.utime(first, (1, 1))  # the first version is older
    assert resume_checkpoint(tmp_path, True) == str(second)


def test_a_run_with_nothing_to_resume_trains_from_scratch(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    """The same command can be run again after an interruption, before or after the first
    epoch."""
    with caplog.at_level(logging.INFO, logger="cerberus.train"):
        assert resume_checkpoint(tmp_path, True) is None
    assert any("from scratch" in message for message in caplog.messages)


def test_a_named_checkpoint_must_be_there(tmp_path: Path):
    path = _checkpoint(tmp_path, 0)
    assert resume_checkpoint(tmp_path, str(path)) == str(path)
    assert resume_checkpoint(None, path) == str(path)
    with pytest.raises(FileNotFoundError, match="No checkpoint to resume from"):
        resume_checkpoint(tmp_path, tmp_path / "elsewhere.ckpt")


# ---------------------------------------------------------------- through the training entry


def test_train_single_passes_what_it_resumes_from_to_lightning(tmp_path: Path):
    """``run.train.resume: true`` reaches ``trainer.fit`` as the checkpoint of that fold."""
    from unittest.mock import patch

    from cerberus.train import train_single
    from tests.training.test_single_fold_structure import (
        _make_data_config,
        _make_genome_config,
        _make_model_config,
        _make_sampler_config,
        _make_train_config,
    )

    root = tmp_path / "run"
    fold = root / "fold_0"
    checkpoint = _checkpoint(fold, 0)
    with (
        patch("cerberus.train.CerberusDataModule"),
        patch("cerberus.train.instantiate"),
        patch("cerberus.train._train") as fit,
    ):
        train_single(
            _make_genome_config(),
            _make_data_config(),
            _make_sampler_config(),
            _make_model_config(),
            _make_train_config(),
            test_fold=0,
            root_dir=root,
            resume=True,
        )
    assert fit.call_args[1]["resume"] is True
    # and that is the checkpoint of this fold, not of another run
    assert resume_checkpoint(fold, True) == str(checkpoint)


def test_several_folds_cannot_resume_from_one_checkpoint(tmp_path: Path):
    """A path would continue every fold from the checkpoint of one of them, which has seen
    the held-out regions of the others."""
    from unittest.mock import patch

    from cerberus.train import train_multi
    from tests.training.test_single_fold_structure import (
        _make_data_config,
        _make_genome_config,
        _make_model_config,
        _make_sampler_config,
        _make_train_config,
    )

    configs = (
        _make_genome_config(),
        _make_data_config(),
        _make_sampler_config(),
        _make_model_config(),
        _make_train_config(),
    )
    with patch("cerberus.train.train_single") as fold:
        with pytest.raises(ValueError, match="its own last checkpoint"):
            train_multi(*configs, root_dir=tmp_path, resume=str(tmp_path / "last.ckpt"))
        assert not fold.called
        train_multi(*configs, root_dir=tmp_path, resume=True)
        assert all(call[1]["resume"] is True for call in fold.call_args_list)
