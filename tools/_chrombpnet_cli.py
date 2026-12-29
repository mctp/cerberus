"""Shared ChromBPNet objective argument and post-training outputs."""

import argparse
import logging
from pathlib import Path

import torch

from cerberus.model_ensemble import fold_log_dir
from cerberus.pretrained import extract_prefix

logger = logging.getLogger(__name__)


def parse_alpha(value: str) -> float | str:
    if value == "adaptive":
        return "adaptive"
    try:
        return float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--alpha must be a float or 'adaptive', got {value!r}"
        ) from exc


def export_accessibility_checkpoints(folds: list[Path]) -> None:
    """Export accessibility-only state dicts next to each full ``model.pt``.

    Matches the single-task ``train_chrombpnet.py`` convention so downstream
    inference / interpretation tools can load just the accessibility branch
    without instantiating the bias submodule.
    """
    for fold in folds:
        model_pt = fold / "model.pt"
        state_dict = torch.load(model_pt, map_location="cpu", weights_only=True)
        acc_sd = extract_prefix(state_dict, "accessibility_model")
        out_path = model_pt.with_name("chrombpnet_wo_bias.pt")
        torch.save(acc_sd, out_path)
        logger.info("Saved accessibility-only checkpoint to %s", out_path)


def plot_training_curves(folds: list[Path]) -> None:
    """Plot the Lightning version that produced each new model."""
    try:
        from plot_training_results import plot_metrics
    except ImportError as exc:  # pragma: no cover - optional plotting deps
        logger.warning("Skipping training plots: %s", exc)
        return

    for fold in folds:
        metrics_path = fold_log_dir(fold) / "metrics.csv"
        if not metrics_path.is_file():
            logger.warning("No training metrics at %s", metrics_path)
            continue
        logger.info("Plotting training metrics from %s", metrics_path)
        plot_metrics(metrics_path, metrics_path.parent)
