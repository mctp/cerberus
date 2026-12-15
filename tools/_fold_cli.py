"""Shared CLI helper for the fold-partition flag family across train_* tools.

Every tool already exposes ``--val-fold`` / ``--test-fold``; this module adds
the three flags that choose *how* the genome is partitioned into those folds
and turns them into the ``fold_type`` / ``fold_args`` pair that
:func:`cerberus.genome.create_genome_config` takes.

``chrom_partition`` (the default) splits whole chromosomes into ``k`` folds.
``bed_partition`` reads a 4-column BED(.gz) of ``chrom/start/end/fold`` labels,
which is how region-level splits such as AlphaGenome's FOLD_1 and Borzoi's
folds are carried between tools.
"""

from __future__ import annotations

import argparse
from typing import Any

#: Fold strategies understood by :func:`cerberus.genome.create_genome_config`.
FOLD_TYPES = ("chrom_partition", "bed_partition")


def add_fold_cli_args(
    parser: argparse.ArgumentParser | argparse._ArgumentGroup,
    *,
    default_num_folds: int = 5,
) -> None:
    """Register ``--fold-type`` / ``--num-folds`` / ``--fold-bed`` on ``parser``.

    ``--val-fold`` and ``--test-fold`` stay with each tool: they pick folds
    rather than define the partition, and some tools document their own
    defaults for them.

    Args:
        parser: An ``ArgumentParser`` or an ``add_argument_group(...)`` group.
        default_num_folds: The tool's canonical fold count (5 everywhere so
            far; AlphaGenome / Borzoi BED partitions use 8).
    """
    parser.add_argument(
        "--fold-type",
        type=str,
        default="chrom_partition",
        choices=list(FOLD_TYPES),
        help=(
            "Fold strategy for train/val/test routing. Use bed_partition with "
            "--fold-bed/--num-folds for region-level folds such as Borzoi."
        ),
    )
    parser.add_argument("--num-folds", type=int, default=default_num_folds)
    parser.add_argument(
        "--fold-bed",
        type=str,
        default=None,
        help="4-column BED(.gz) with chrom/start/end/fold labels for bed_partition.",
    )


def fold_args_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Build ``create_genome_config(fold_args=...)`` from parsed CLI args.

    Reads ``num_folds``, ``val_fold``, ``test_fold``, ``fold_type`` and
    ``fold_bed``.  ``bed_partition`` additionally carries the BED path.

    Raises:
        ValueError: If ``--fold-type bed_partition`` is used without
            ``--fold-bed``.
    """
    fold_args: dict[str, Any] = {
        "k": args.num_folds,
        "val_fold": args.val_fold,
        "test_fold": args.test_fold,
    }
    if args.fold_type == "bed_partition":
        if not args.fold_bed:
            raise ValueError("--fold-bed is required when --fold-type=bed_partition")
        fold_args["path"] = args.fold_bed
    return fold_args
