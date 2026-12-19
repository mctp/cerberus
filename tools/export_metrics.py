#!/usr/bin/env python
"""Held-out metrics of a trained run: its loss terms and metric collection on a held-out fold.

For each trained fold of a run directory, the model saved as ``fold_k/model.pt`` is scored on
that fold's test fold (or its validation fold) with the loss and the metric collection of the
run's own configuration. The computation is ``CerberusModule.test_step``, the one that
``train_single(run_test=True)`` runs at the end of training, so any model that trains from
configuration is scored the same way: single-task or multi-task, with or without a profile.

    python tools/export_metrics.py --run-dir runs/pomeranian_kl10 \\
        --output runs/pomeranian_kl10/evaluate/test_metrics.json

As a step of the evaluate stage (``docs/experiment_components.md``)::

    evaluate:
      metrics:
        tool: export_metrics
        run-dir: ${run.dir}
        seed: ${seed}
        output: ${run.dir}/evaluate/test_metrics.json

- Regions: those of the run's sampler on the held-out fold. ``--seed`` seeds the sampler, so
  the seed of the training run draws the background regions that run validated on.
- Weights: ``fold_k/model.pt``, the model every later stage reads.
- Loss terms: the loss is built as configured. A loss with trainable weights
  (``UncertaintyWeightedLoss``) is not restored from the run, so its terms are those of its
  initial weights; the metric collection does not depend on it.
"""

from __future__ import annotations

import argparse
import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
from _heldout_cli import add_heldout_arguments, split_loader, trained_folds
from _step_cli import StepParser, add_run_dir_argument, write_record

import cerberus
from cerberus.model_ensemble import (
    find_latest_hparams,
    load_backbone_weights_from_fold_dir,
    parse_hparams_config,
)
from cerberus.module import instantiate
from cerberus.train import resolve_folds
from cerberus.utils import resolve_device

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = StepParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_run_dir_argument(
        parser,
        "model_path",
        "Run directory: ensemble_metadata.yaml and one fold_k/ per trained fold.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON file to write. Default: <run directory>/<split>_metrics.json.",
    )
    add_heldout_arguments(parser)
    return parser


def score_fold(
    run_dir: Path,
    fold: int,
    split: str,
    seed: int,
    batch_size: int | None,
    num_workers: int,
    device: str | None,
) -> dict[str, Any]:
    """Loss terms and metrics of ``fold_<fold>/model.pt`` on its test or validation fold."""
    fold_dir = run_dir / f"fold_{fold}"
    config = parse_hparams_config(find_latest_hparams(fold_dir))
    test_fold, val_fold = resolve_folds(config.genome_config)
    if test_fold != fold:
        raise ValueError(
            f"{fold_dir} records test fold {test_fold} in its hparams.yaml; expected {fold}"
        )

    module = instantiate(
        model_config=config.model_config_,
        data_config=config.data_config,
        train_config=config.train_config,
    )
    weights = load_backbone_weights_from_fold_dir(module.model, fold_dir, device="cpu")

    loader = split_loader(
        config, split, seed=seed, batch_size=batch_size, num_workers=num_workers
    )
    n_regions = len(loader.dataset)  # type: ignore[arg-type]

    target = resolve_device(device)
    trainer = pl.Trainer(
        accelerator="gpu" if target.type == "cuda" else target.type,
        devices=1 if target.index is None else [target.index],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    # The test loop on either loader: the names are test_*, the regions are those of `split`.
    (logged,) = trainer.test(module, dataloaders=loader, verbose=False)
    metrics = {
        name.removeprefix("test_"): float(value) for name, value in logged.items()
    }
    not_finite = sorted(
        name for name, value in metrics.items() if not math.isfinite(value)
    )
    if not_finite:
        logger.warning(
            "Fold %d, %s: not finite: %s", fold, split, ", ".join(not_finite)
        )
    logger.info("Fold %d, %s fold, %d regions: %s", fold, split, n_regions, metrics)
    return {
        "test_fold": test_fold,
        "val_fold": val_fold,
        "weights": str(weights),
        "n_regions": n_regions,
        "metrics": metrics,
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cerberus.setup_logging()
    run_dir: Path = args.run_dir
    record = {
        "run_dir": str(run_dir),
        "split": args.split,
        "seed": args.seed,
        "folds": {
            str(fold): score_fold(
                run_dir,
                fold,
                args.split,
                args.seed,
                args.batch_size,
                args.num_workers,
                args.device,
            )
            for fold in trained_folds(run_dir, args.fold)
        },
    }
    write_record(args.output or run_dir / f"{args.split}_metrics.json", record)


if __name__ == "__main__":
    main()
