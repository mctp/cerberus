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
import hashlib
import logging
import math
from collections.abc import Iterable
from itertools import compress
from pathlib import Path
from typing import Any, cast

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from cerberus.config import CerberusConfig, SamplerConfig
from cerberus.datamodule import CerberusDataModule
from cerberus.dataset import CerberusDataset
from cerberus.genome import partition_fingerprint
from cerberus.model_ensemble import (
    ModelEnsemble,
    load_backbone_weights_from_fold_dir,
    load_fold_config,
)
from cerberus.model_ensemble import (
    trained_folds as ensemble_folds,
)
from cerberus.module import (
    CerberusModule,
    configured_objective,
    instantiate_model,
)
from cerberus.train import resolve_folds
from cerberus.utils import input_revisions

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
    """Scoring uses the numbered test folds of the selected run."""
    return [int(index) for index in ensemble_folds(run_dir, fold)]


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
    regions: Path | None = None,
    folds: tuple[int, int] | None = None,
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
        folds: Test and validation indices already resolved from this run.
        regions: Optional BED of evaluation candidates. Use its windows only,
            without drawing negatives, and keep the original split and exclusions.

    Raises:
        ValueError: If ``split`` is neither, or the fold holds no region.
    """
    if split not in ("test", "val"):
        raise ValueError(f"split must be 'test' or 'val', got {split!r}")
    test_fold, val_fold = folds or resolve_folds(config.genome_config)
    config.data_config.validate_target_fit(config.genome_config, (test_fold, val_fold))
    sampler = config.sampler_config
    if regions is not None:
        sampler = SamplerConfig(
            sampler_type="interval",
            padded_size=sampler.padded_size,
            sampler_args={"intervals_path": str(regions)},
        )
    datamodule = CerberusDataModule(
        genome_config=config.genome_config,
        data_config=config.data_config,
        sampler_config=sampler,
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


def scored_regions(
    loader: DataLoader, mask: Iterable[bool] | None = None
) -> dict[str, int | str]:
    """Identify all target windows or a subset in held-out loader order.

    The held-out sampler already holds every draw. Mirror the two deterministic
    center crops (padded to input, then input to target), including odd margins.
    Sorting removes order dependence but preserves the weight of repeated draws.
    """
    dataset = cast(CerberusDataset, loader.dataset)
    assert dataset.sampler is not None
    data = dataset.data_config
    width = min(data.input_len, data.output_len)
    intervals = dataset.sampler if mask is None else compress(dataset.sampler, mask)
    rows = sorted(
        interval.center(data.input_len).center(width).to_bed_row()
        for interval in intervals
    )
    digest = hashlib.sha256()
    for row in rows:
        digest.update(row.encode())
        digest.update(b"\n")
    return {"n_regions": len(rows), "region_fingerprint": digest.hexdigest()[:32]}


def add_score_arguments(parser: argparse.ArgumentParser) -> None:
    """The two metrics exporters allow a BED independent of the training sampler."""
    add_heldout_arguments(parser)
    parser.add_argument(
        "--regions",
        type=Path,
        metavar="BED",
        help="Score only the held-out windows of this BED or narrowPeak, without added "
        "background. Default: the trained sampler, including any background.",
    )


def scoring_fold(
    run_dir: Path, fold: int, args: argparse.Namespace
) -> tuple[torch.nn.Module, CerberusConfig, DataLoader, dict[str, Any]]:
    """Load one backbone, one split and the measurement settings shared by both scores."""
    directory = run_dir / f"fold_{fold}"
    config = load_fold_config(directory)
    test, val = resolve_folds(config.genome_config)
    if test != fold:
        raise ValueError(
            f"{directory} records test fold {test} in its hparams.yaml; expected {fold}"
        )
    loader = split_loader(
        config,
        args.split,
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        regions=args.regions,
        folds=(test, val),
    )
    model = instantiate_model(config.model_config_, config.data_config, compile=False)
    weights = load_backbone_weights_from_fold_dir(model, directory, device="cpu")
    genome = config.genome_config
    targets = config.data_config.targets
    tasks = sorted(targets)
    record = {
        "test_fold": test,
        "val_fold": val,
        "weights": str(weights),
        "tasks": tasks,
        "target_revisions": input_revisions(targets[name] for name in tasks),
        "partition_fingerprint": partition_fingerprint(
            genome.chrom_sizes, genome.fold_type, genome.fold_args
        ),
        "target_scale": config.data_config.target_scale,
        "regions": str(args.regions) if args.regions else None,
        **scored_regions(loader),
    }
    return model, config, loader, record


def standard_metrics(
    model: torch.nn.Module,
    config: CerberusConfig,
    loader: DataLoader,
    device: torch.device,
    *,
    callbacks: list[pl.Callback] | None = None,
) -> dict[str, Any]:
    """Run the configured Lightning test step. A joint export also observes these batches."""
    spec = config.model_config_
    metrics, criterion, metric_args = configured_objective(spec)
    module = CerberusModule(
        model=model,
        train_config=config.train_config,
        data_config=config.data_config,
        model_config=spec,
        criterion=criterion,
        metrics=metrics,
    )
    trainer = pl.Trainer(
        accelerator="gpu" if device.type == "cuda" else device.type,
        devices=1 if device.index is None else [device.index],
        callbacks=callbacks,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    (logged,) = trainer.test(module, dataloaders=loader, verbose=False)
    values = {key.removeprefix("test_"): float(value) for key, value in logged.items()}
    not_finite = sorted(
        key for key, value in values.items() if not math.isfinite(value)
    )
    if not_finite:
        logger.warning("Non-finite held-out metrics: %s", ", ".join(not_finite))
    return {
        "pseudocount": spec.count_pseudocount,
        "output_bin_size": config.data_config.output_bin_size,
        "log_transform": config.data_config.log_transform,
        "loss_config": {"loss_cls": spec.loss_cls, "loss_args": spec.loss_args},
        "metrics_config": {
            "metrics_cls": spec.metrics_cls,
            "metrics_args": metric_args,
        },
        "metric_names": module.test_metric_names,
        "metrics": values,
    }
