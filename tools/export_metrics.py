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

- Regions: the held-out part of ``--regions BED`` without added background, or the
  training sampler on the held-out fold by default. ``--seed`` seeds the sampler, so
  the seed of the training run draws the background regions that run validated on.
  Each fold records the target window count and an order-independent fingerprint.
- Weights: ``fold_k/model.pt``, the model every later stage reads.
- Loss terms: the loss is built as configured. A loss with trainable weights
  (``UncertaintyWeightedLoss``) is not restored from the run, so its terms are those of its
  initial weights; the metric collection does not depend on it.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from _heldout_cli import (
    add_score_arguments,
    scoring_fold,
    standard_metrics,
    trained_folds,
)
from _step_cli import StepParser, add_run_dir_argument, write_record

import cerberus
from cerberus.utils import resolve_device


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
    add_score_arguments(parser)
    return parser


def score_fold(run_dir: Path, fold: int, args: argparse.Namespace) -> dict[str, Any]:
    """Score one model on the requested held-out windows."""
    model, config, loader, record = scoring_fold(run_dir, fold, args)
    return record | standard_metrics(model, config, loader, resolve_device(args.device))


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cerberus.setup_logging()
    run_dir: Path = args.run_dir
    record = {
        "run_dir": str(run_dir),
        "split": args.split,
        "seed": args.seed,
        "folds": {
            str(fold): score_fold(run_dir, fold, args)
            for fold in trained_folds(run_dir, args.fold)
        },
    }
    write_record(args.output or run_dir / f"{args.split}_metrics.json", record)


if __name__ == "__main__":
    main()
