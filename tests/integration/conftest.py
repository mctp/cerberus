"""Synthetic genome, tracks and training inputs for experiment tests."""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

import pybigtools
import pyfaidx
import pytest

# The tools import the modules next to them (``_step_cli``), as they do when they run.
_TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from .experiment_support import (  # noqa: E402
    _CHROMS,
    INPUT_LEN,
    OUTPUT_LEN,
    TASKS,
    _write,
    model_block,
)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Three 6 kb chromosomes, three coverage tracks, 26 peaks per chromosome, and the
    configuration of a three-task BPNet on them (genome in the short form)."""
    root = tmp_path_factory.mktemp("tiny")
    rng = random.Random(0)
    fasta = root / "genome.fa"
    with fasta.open("w") as handle:
        for chrom, size in _CHROMS.items():
            handle.write(
                f">{chrom}\n{''.join(rng.choice('ACGT') for _ in range(size))}\n"
            )
    pyfaidx.Faidx(str(fasta))  # writes genome.fa.fai

    targets = {}
    for task in TASKS:
        records = [
            (chrom, start, start + 50, float(rng.randint(0, 9)))
            for chrom, size in _CHROMS.items()
            for start in range(0, size, 50)
        ]
        path = root / f"{task}.bw"
        bw = pybigtools.open(str(path), "w")  # type: ignore[attr-defined]
        bw.write(_CHROMS, iter(records))
        targets[task] = str(path)

    peaks = root / "peaks.bed"
    peaks.write_text(
        "".join(
            f"{chrom}\t{start}\t{start + 100}\n"
            for chrom in _CHROMS
            for start in range(500, 5600, 200)
        )
    )

    config = {
        "genome_config": {
            "name": "tiny",
            "fasta_path": str(fasta),
            "species": "human",
            "fold_type": "chrom_partition",
            "fold_args": {"k": 3, "test_fold": 0, "val_fold": 1},
        },
        "data_config": {
            "inputs": {},
            "targets": targets,
            "input_len": INPUT_LEN,
            "output_len": OUTPUT_LEN,
            "max_jitter": 0,
            "output_bin_size": 1,
            "encoding": "ACGT",
            "log_transform": False,
            "reverse_complement": True,
            "use_sequence": True,
            "target_scale": 1.0,
        },
        "sampler_config": {
            "sampler_type": "peak",
            "padded_size": INPUT_LEN,
            "sampler_args": {"intervals_path": str(peaks), "background_ratio": 0.0},
        },
        "model_config": model_block("bpnet", "none"),
        "train_config": {
            "batch_size": 8,
            "max_epochs": 1,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "patience": 1,
            "optimizer": "adamw",
            "scheduler_type": "default",
            "scheduler_args": {},
            "filter_bias_and_bn": False,
            "reload_dataloaders_every_n_epochs": 0,
            "adam_eps": 1e-8,
        },
        "seed": 0,
    }
    return {"root": root, "config": _write(root / "base.yaml", config)}
