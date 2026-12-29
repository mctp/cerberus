"""Shared Phase 2 objective for the differential trainers."""

import logging
from pathlib import Path
from typing import Any

import torch

from cerberus.config import CerberusConfig, GenomeConfig
from cerberus.model_ensemble import load_fold_config
from cerberus.train import resolve_folds
from cerberus.utils import get_precision_kwargs

logger = logging.getLogger(__name__)


def phase2_objective(
    a: int, b: int, *, override: float | None, quantile: float, n_samples: int
) -> dict[str, Any]:
    """Use one B minus A contrast and fit the noise floor only without an override."""
    indices = {"cond_a_idx": a, "cond_b_idx": b}
    loss_args: dict[str, Any] = dict(indices)
    if override is None:
        loss_args["noise_floor"] = {"quantile": quantile, "n_samples": n_samples}
        override = 0.0
    return {
        "loss_cls": "cerberus.loss.DifferentialCountLoss",
        "loss_args": loss_args,
        "metrics_cls": "cerberus.models.bpnet.DifferentialBPNetMetricCollection",
        "metrics_args": indices,
        "count_pseudocount": override,
    }


def phase2_precision(
    precision: str, accelerator: str, devices: str | int
) -> dict[str, Any]:
    """The profile head is unused by the count-only loss, even without a freeze."""
    settings = get_precision_kwargs(precision, accelerator, devices)
    strategy = settings["strategy"]
    if strategy not in ("auto", "ddp_find_unused_parameters_false"):
        return settings
    devices = settings["devices"]
    if devices in ("auto", -1):
        multiple = accelerator in ("auto", "gpu") and torch.cuda.device_count() > 1
    elif isinstance(devices, str):
        multiple = len(devices.rstrip(",").split(",")) > 1
    else:
        multiple = devices > 1
    if strategy == "ddp_find_unused_parameters_false" or (
        strategy == "auto" and multiple
    ):
        settings["strategy"] = "ddp_find_unused_parameters_true"
    return settings


def check_phase_split(
    checkpoint: Path,
    genome: GenomeConfig,
    test: int,
    val: int,
    *,
    multi: bool,
    phase: int = 1,
) -> CerberusConfig | None:
    """Validate the split and return the published configuration when available."""
    directory = checkpoint.parent
    if not (directory / "model.json").is_file() and not any(
        directory.rglob("hparams.yaml")
    ):
        if multi:
            raise ValueError(f"Missing Phase {phase} split metadata for {checkpoint}")
        logger.warning(
            "Phase %d checkpoint %s has no hparams. Its split is unverified.",
            phase,
            checkpoint,
        )
        return None
    source = load_fold_config(directory, expected_genome=genome)
    if resolve_folds(source.genome_config) != (test, val):
        raise ValueError(
            f"Phase {phase} split in {directory} does not match test={test}, val={val}"
        )
    return source
