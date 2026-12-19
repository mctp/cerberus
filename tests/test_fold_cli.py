"""Tests for the shared fold-partition CLI family (``tools/_fold_cli.py``).

The flags are registered by the ``train_*`` tools that build their folds from
the command line; this module pins the flag surface and the ``fold_args`` dict
every one of them hands to ``create_genome_config``. ``test_train_tools_folds.py``
runs the tools themselves.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest

# Sibling-import shim: same pattern as test_train_chrombpnet_multitask.py so
# the tools' `from _fold_cli import ...` resolves under pytest.
_TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from tools._fold_cli import (  # noqa: E402
    FOLD_TYPES,
    add_fold_cli_args,
    fold_args_from_args,
)


def _parser(**fold_kwargs: object) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-fold", type=int, default=1)
    parser.add_argument("--test-fold", type=int, default=0)
    add_fold_cli_args(parser, **fold_kwargs)  # type: ignore[arg-type]
    return parser


def test_defaults_are_the_historical_chrom_partition():
    """No fold flags == the five-fold whole-chromosome split the tools used
    before the flags existed."""
    args = _parser().parse_args([])
    assert args.fold_type == "chrom_partition"
    assert args.num_folds == 5
    assert args.fold_bed is None
    assert fold_args_from_args(args) == {"k": 5, "val_fold": 1, "test_fold": 0}


def test_bed_partition_carries_the_fold_bed_path():
    args = _parser().parse_args(
        [
            "--fold-type",
            "bed_partition",
            "--fold-bed",
            "/tmp/folds.bed.gz",
            "--num-folds",
            "8",
            "--val-fold",
            "3",
            "--test-fold",
            "4",
        ]
    )
    assert fold_args_from_args(args) == {
        "k": 8,
        "val_fold": 3,
        "test_fold": 4,
        "path": "/tmp/folds.bed.gz",
    }


def test_bed_partition_without_fold_bed_is_rejected():
    args = _parser().parse_args(["--fold-type", "bed_partition"])
    with pytest.raises(ValueError, match="--fold-bed is required"):
        fold_args_from_args(args)


def test_chrom_partition_ignores_a_stray_fold_bed():
    """``--fold-bed`` without ``--fold-type bed_partition`` does not leak into
    the chrom_partition fold_args (create_genome_config would reject 'path')."""
    args = _parser().parse_args(["--fold-bed", "/tmp/folds.bed.gz"])
    assert "path" not in fold_args_from_args(args)


def test_unknown_fold_type_is_rejected_by_argparse():
    with pytest.raises(SystemExit):
        _parser().parse_args(["--fold-type", "kfold"])
    assert set(FOLD_TYPES) == {"chrom_partition", "bed_partition"}


def test_default_num_folds_is_per_tool():
    args = _parser(default_num_folds=8).parse_args([])
    assert fold_args_from_args(args)["k"] == 8
