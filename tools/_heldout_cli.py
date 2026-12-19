"""The held-out regions of a trained run, shared by the tools that score a run on them.

A run directory holds one model per trained fold, and each was trained with one test fold and
one validation fold held out. The tools that score a run on held-out regions name them with
the same flags, ``--fold``, ``--split``, ``--seed``, ``--batch-size``, ``--num-workers`` and
``--device`` (:func:`add_heldout_arguments`), and draw them with the same function
(:func:`split_loader`), so two steps of a configuration score the same regions. They load
the model of a fold with :func:`fold_model`.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from cerberus.config import CerberusConfig
from cerberus.datamodule import CerberusDataModule
from cerberus.model_ensemble import ModelEnsemble
from cerberus.train import resolve_folds

logger = logging.getLogger(__name__)


def add_heldout_arguments(parser: argparse.ArgumentParser) -> None:
    """``--fold``, ``--split``, ``--seed``, ``--batch-size``, ``--num-workers``, ``--device``."""
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Score this trained fold only. Default: every fold of ensemble_metadata.yaml.",
    )
    parser.add_argument(
        "--split",
        choices=["test", "val"],
        default="test",
        help="The held-out fold of each model to score: its test fold (default) or its "
        "validation fold, on which the checkpoint was selected.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed of the region sampler. Give the seed of the training run to score the "
        "background regions it drew (default: 42).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Default: train_config.batch_size of the run.",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="cuda, cuda:1, mps or cpu. Default: CUDA when available, else MPS, else CPU.",
    )


def trained_folds(run_dir: Path, fold: int | None = None) -> list[int]:
    """The trained folds of a run directory, or ``[fold]`` when that fold is one of them.

    Raises:
        FileNotFoundError: If ``run_dir`` has no ``ensemble_metadata.yaml``.
        ValueError: If ``fold`` is not a trained fold of the run.
    """
    metadata = run_dir / "ensemble_metadata.yaml"
    if not metadata.is_file():
        raise FileNotFoundError(
            f"{metadata} not found: {run_dir} is not a run directory"
        )
    trained = [int(index) for index in yaml.safe_load(metadata.read_text())["folds"]]
    if fold is None:
        return trained
    if fold not in trained:
        raise ValueError(f"--fold {fold} is not a trained fold of {run_dir}: {trained}")
    return [fold]


def fold_model(
    run_dir: Path, fold: int, device: torch.device | str | None = None
) -> tuple[torch.nn.Module, CerberusConfig]:
    """The trained model of one fold, in evaluation mode, and the configuration of that fold.

    The weights are ``fold_<fold>/model.pt``, the model every later stage reads, and the
    configuration is the ``hparams.yaml`` of that fold, whose ``genome_config.fold_args``
    names its test and its validation fold.
    """
    ensemble = ModelEnsemble(run_dir, device=device, fold=fold)
    return ensemble[str(fold)].eval(), ensemble.cerberus_config


def split_loader(
    config: CerberusConfig,
    split: str,
    *,
    seed: int,
    batch_size: int | None = None,
    num_workers: int = 0,
) -> DataLoader:
    """The regions of one held-out fold of a run, as the run's own sampler draws them.

    Args:
        config: The configuration of the trained fold (its ``hparams.yaml``), whose
            ``genome_config.fold_args`` names the test and the validation fold.
        split: ``"test"`` or ``"val"``.
        seed: Seed of the sampler. The seed of the training run draws the background
            regions that run validated on.
        batch_size: Regions per batch. Default: ``train_config.batch_size`` of the run.
        num_workers: Worker processes of the loader.

    Raises:
        ValueError: If ``split`` is neither, or the fold holds no region.
    """
    if split not in ("test", "val"):
        raise ValueError(f"split must be 'test' or 'val', got {split!r}")
    test_fold, val_fold = resolve_folds(config.genome_config)
    datamodule = CerberusDataModule(
        genome_config=config.genome_config,
        data_config=config.data_config,
        sampler_config=config.sampler_config,
        test_fold=test_fold,
        val_fold=val_fold,
        seed=seed,
    )
    datamodule.prepare_data()
    datamodule.setup(
        batch_size=batch_size or config.train_config.batch_size,
        num_workers=num_workers,
        in_memory=False,
    )
    loader = (
        datamodule.test_dataloader() if split == "test" else datamodule.val_dataloader()
    )
    n_regions = len(loader.dataset)  # type: ignore[arg-type]
    if not n_regions:
        raise ValueError(
            f"The {split} fold ({test_fold if split == 'test' else val_fold}) holds no region"
        )
    logger.info("%s fold: %d regions", split, n_regions)
    return loader
