"""Fold flags shared by differential BPNet and pseudobulk normalization."""

from __future__ import annotations

import argparse

import pytest

from tools._fold_cli import (
    FOLD_TYPES,
    add_fold_cli_args,
    fold_args_from_args,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    add_fold_cli_args(parser)
    return parser


def test_default_is_five_chromosome_folds():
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
