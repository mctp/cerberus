#!/usr/bin/env python
"""Held-out contrast metrics of a trained run: predicted against observed log counts, read on
contrast bases.

``tools/export_metrics.py`` scores a run with the loss and the metric collection it was
trained with. This tool asks the question a multi-task model is trained for: does it predict
how the tasks differ? For each trained fold, ``fold_k/model.pt`` predicts the log counts of
every task on the regions of that fold's test fold (or its validation fold). Predicted and
observed log counts are then read on every named contrast basis
(``cerberus.contrast.ContrastBasis``), and every row of every basis is scored in one run:

- per row of a basis: Pearson and Spearman correlation across regions. With ``absolute`` a
  row is one task; with ``one_vs_rest`` a task against the mean of the others; with
  ``pairwise`` the log fold change between two tasks; a saved lineage or PCA basis gives its
  own rows.
- across tasks: per region, the correlation of predicted and observed log counts across the
  tasks, averaged over the regions where both vary.

    python tools/export_contrast_metrics.py --run-dir runs/pomeranian_kl10 \\
        --basis absolute one_vs_rest pairwise

As a step of the evaluate stage (``docs/experiment_components.md``)::

    evaluate:
      contrasts:
        tool: export_contrast_metrics
        run-dir: ${run.dir}
        seed: ${seed}
        basis: [absolute, one_vs_rest, pairwise]
        output: ${run.dir}/evaluate/test_contrast_metrics.json

- With ``--metrics-output FILE``, write standard scores in the same pass.
- Regions: the held-out subset of ``--regions BED`` or the original sampler, as in ``export_metrics.py``.
- Log counts: both sides are ``log(count + pseudocount)``, the log-count contract of
  ``cerberus.quantity`` that the contrast loss terms and the training metrics use. The
  pseudocount is ``model_config.count_pseudocount`` of the run; a run whose loss uses none
  (Poisson, negative binomial) needs ``--pseudocount``.
- Branch: ``total`` (default) is the model's output, the signal the tracks hold.
  ``accessibility`` reads the accessibility branch of a bias-factorized model alone, as it
  is, against the same observed log counts.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytorch_lightning as pl
import torch
from _heldout_cli import (
    add_score_arguments,
    scored_regions,
    scoring_fold,
    standard_metrics,
    trained_folds,
)
from _readout_cli import add_basis_arguments, add_quantity_arguments, named_quantity
from _step_cli import StepParser, add_run_dir_argument, write_record
from torch.utils.data import DataLoader

import cerberus
from cerberus import ContrastBasis
from cerberus.interpret import correlation
from cerberus.output import get_log_count_params
from cerberus.quantity import Quantity, observed_counts, predicted_log_counts
from cerberus.utils import resolve_device

logger = logging.getLogger(__name__)

_METRICS = ("pearson", "spearman")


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
        help="JSON file to write. Default: <run directory>/<split>_contrast_metrics.json.",
    )
    add_score_arguments(parser)
    parser.add_argument(
        "--metrics-output",
        type=Path,
        help="Also write the configured standard metrics to this separate JSON "
        "using the same batches and forward passes.",
    )
    # Log counts: the quantity whose observed value the log-count contract defines.
    add_quantity_arguments(
        parser, outputs=("log_counts",), default_branch="total", window=False
    )
    add_basis_arguments(parser, rows=False, several=True)
    parser.add_argument(
        "--pseudocount",
        type=float,
        default=None,
        help="Pseudocount of the log-count space, in the units of the tracks as the model "
        "reads them. Default: model_config.count_pseudocount of the run.",
    )
    parser.add_check(_check_pseudocount)
    return parser


def _check_pseudocount(args: argparse.Namespace, written: frozenset[str]) -> None:
    output = args.output or args.run_dir / f"{args.split}_contrast_metrics.json"
    if (
        args.metrics_output is not None
        and args.metrics_output.resolve() == output.resolve()
    ):
        raise ValueError("--metrics-output and --output must name different files")
    if args.pseudocount is not None and not args.pseudocount > 0:
        raise ValueError("--pseudocount must be positive")


def named_bases(
    names: Sequence[str] | None, tasks: Sequence[str]
) -> dict[str, ContrastBasis]:
    """The bases that ``--basis`` names, by the key they have in the result.

    Without ``--basis``: ``absolute``, and with more than one task ``one_vs_rest`` and
    ``pairwise``. A saved basis is keyed by the name of its file without the extension.
    ``pairwise`` is one row per pair, in task order (``ContrastBasis.pairwise``):
    ``b_minus_a`` has the correlations of ``a_minus_b``.
    """
    if names is None:
        names = (
            ["absolute"] if len(tasks) < 2 else ["absolute", "one_vs_rest", "pairwise"]
        )
    bases: dict[str, ContrastBasis] = {}
    for name in names:
        basis = (
            ContrastBasis.pairwise(tasks)
            if name == "pairwise"
            else ContrastBasis.from_name(name, tasks)
        )
        key = name if name == basis.kind else Path(name).stem
        if key in bases:
            raise ValueError(f"--basis names {key!r} twice")
        bases[key] = basis
    return bases


class _Counts(pl.Callback):
    """Collect only per-task counts. The joint path observes Lightning's test batches."""

    def __init__(self, log1p_targets: bool):
        self.log1p_targets = log1p_targets
        self.predictions: list[torch.Tensor] = []
        self.observations: list[torch.Tensor] = []

    def observe(self, targets: torch.Tensor) -> None:
        targets = targets.float()
        if self.log1p_targets:
            targets = torch.expm1(targets)
        self.observations.append(observed_counts(targets).cpu())

    def on_test_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        self.observe(batch["targets"])

    def arrays(
        self, quantity: Quantity, pseudocount: float, includes_pseudocount: bool
    ):
        predicted = torch.cat(self.predictions)
        if quantity.branch == "total":
            predicted = predicted_log_counts(
                predicted, pseudocount, includes_pseudocount=includes_pseudocount
            )
        return predicted.numpy(), torch.cat(self.observations).numpy()


@torch.no_grad()
def collect_log_counts(
    model: torch.nn.Module,
    quantity: Quantity,
    loader: Any,
    device: torch.device,
    *,
    pseudocount: float,
    includes_pseudocount: bool,
    log1p_targets: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Read the requested branch only when no standard scores are requested."""
    readout = quantity.readout(model).to(device).eval()
    counts = _Counts(log1p_targets)
    for batch in loader:
        counts.predictions.append(readout(batch["inputs"].to(device)).float().cpu())
        counts.observe(batch["targets"])
    return counts.arrays(quantity, pseudocount, includes_pseudocount)


def _mean(values: Sequence[float]) -> float:
    finite = [value for value in values if np.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def basis_metrics(
    basis: ContrastBasis, predicted: np.ndarray, observed: np.ndarray
) -> dict[str, Any]:
    """Correlation across regions for every row of one basis.

    Args:
        basis: A basis over the ``T`` tasks.
        predicted: Predicted ``log(count + pseudocount)``, ``(N, T)``.
        observed: Observed ``count + pseudocount``, ``(N, T)``.

    Returns:
        ``kind``; ``rows``, by row name the Pearson and Spearman correlation across the
        ``N`` regions (NaN for a row that is constant on either side); ``mean``, their mean
        over the rows that have a value.
    """
    predicted_rows = basis.project(predicted)
    observed_rows = basis.project_log(observed)
    if basis.kind == "one_vs_rest":
        # A shared level cancels exactly. Summing float32 log counts can
        # otherwise turn rounding noise into a perfect correlation.
        predicted_rows[np.ptp(predicted, axis=1) == 0] = 0
        observed_rows[np.ptp(observed, axis=1) == 0] = 0
    rows = {
        name: {
            "pearson": correlation(predicted_rows[:, k], observed_rows[:, k]),
            "spearman": correlation(
                predicted_rows[:, k], observed_rows[:, k], rank=True
            ),
        }
        for k, name in enumerate(basis.names)
    }
    return {
        "kind": basis.kind,
        "rows": rows,
        "mean": {
            metric: _mean([row[metric] for row in rows.values()]) for metric in _METRICS
        },
    }


def across_task_metrics(
    predicted: np.ndarray, observed: np.ndarray, *, loader: DataLoader | None = None
) -> dict[str, Any]:
    """Per region, the correlation of predicted and observed log counts across tasks.

    Args:
        predicted: Predicted ``log(count + pseudocount)``, ``(N, T)``.
        observed: Observed ``log(count + pseudocount)``, ``(N, T)``.

    Returns:
        For Pearson and Spearman: the mean and the median over the regions where both sides
        vary across tasks, and their number. Empty with fewer than three tasks, where a
        correlation across tasks is 1 or -1 by construction. With a loader, identify
        excluded windows so comparisons can verify which regions contributed.
    """
    if predicted.shape[1] < 3:
        return {}
    summary: dict[str, Any] = {}
    for metric in _METRICS:
        values = np.array(
            [
                correlation(p, o, rank=metric == "spearman")
                for p, o in zip(predicted, observed, strict=True)
            ]
        )
        valid = np.isfinite(values)
        values = values[valid]
        summary[metric] = {
            "mean": float(values.mean()) if len(values) else float("nan"),
            "median": float(np.median(values)) if len(values) else float("nan"),
            "n_regions": int(len(values)),
        }
        if loader is not None and not valid.all():
            summary[metric]["excluded_region_fingerprint"] = scored_regions(
                loader, ~valid
            )["region_fingerprint"]
    return summary


def score_fold(
    run_dir: Path, fold: int, args: argparse.Namespace, device: torch.device
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Optionally score the run's own objective in the same forward pass."""
    model, config, loader, common = scoring_fold(run_dir, fold, args)
    tasks = common["tasks"]
    n_bins = config.data_config.output_len // config.data_config.output_bin_size
    quantity = named_quantity(args, model, n_bins)

    includes_pseudocount, pseudocount = get_log_count_params(config.model_config_)
    if args.pseudocount is not None:
        if includes_pseudocount and args.pseudocount != pseudocount:
            raise ValueError(
                f"The run was trained on log(count + {pseudocount}): its log counts are "
                f"in that space, and --pseudocount {args.pseudocount} names another"
            )
        pseudocount = args.pseudocount
    if not pseudocount > 0:
        raise ValueError(
            "The loss of this run uses no count pseudocount, so the log of a region "
            "without reads is not finite: give --pseudocount"
        )

    bases = named_bases(args.basis, tasks)
    standard = None
    logged = config.data_config.log_transform
    if args.metrics_output is None:
        predicted, counts = collect_log_counts(
            model,
            quantity,
            loader,
            device,
            pseudocount=pseudocount,
            includes_pseudocount=includes_pseudocount,
            log1p_targets=logged,
        )
    else:
        collector = _Counts(logged)
        branch = model
        if quantity.branch == "accessibility":
            if not hasattr(model, "accessibility_model"):
                raise ValueError(f"{type(model).__name__} has no accessibility branch")
            branch = model.accessibility_model

        def capture(module, inputs, output):
            values = quantity.predicted(output)
            if quantity.branch == "accessibility":
                values = model.accessibility_log_counts_from_raw(values)
            collector.predictions.append(values.float().cpu())

        with branch.register_forward_hook(capture):
            standard = common | standard_metrics(
                model, config, loader, device, callbacks=[collector]
            )
        predicted, counts = collector.arrays(
            quantity, pseudocount, includes_pseudocount
        )
    if predicted.shape[1] != len(tasks):
        raise ValueError(
            f"The model predicts {predicted.shape[1]} log count(s) per region for "
            f"{len(tasks)} tasks; a contrast between tasks needs one per task"
        )
    observed = counts + pseudocount
    record = {
        **common,
        "quantity": quantity.to_dict(),
        "basis_definitions": {
            key: {
                "kind": basis.kind,
                "names": list(basis.names),
                "weights_sha256": hashlib.sha256(
                    basis.weights.astype("<f8", copy=False).tobytes()
                ).hexdigest(),
            }
            for key, basis in bases.items()
        },
        "pseudocount": pseudocount,
        "bases": {
            key: basis_metrics(basis, predicted, observed)
            for key, basis in bases.items()
        },
        "across_tasks": across_task_metrics(predicted, np.log(observed), loader=loader),
    }
    logger.info(
        "Fold %d, %s fold, %d regions: %s",
        fold,
        args.split,
        len(predicted),
        {key: value["mean"] for key, value in record["bases"].items()},
    )
    return record, standard


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cerberus.setup_logging()
    run_dir: Path = args.run_dir
    device = resolve_device(args.device)
    header = {"run_dir": str(run_dir), "split": args.split, "seed": args.seed}
    contrasts, metrics = {}, {}
    for fold in trained_folds(run_dir, args.fold):
        contrast, standard = score_fold(run_dir, fold, args, device)
        contrasts[str(fold)] = contrast
        if standard is not None:
            metrics[str(fold)] = standard
    write_record(
        args.output or run_dir / f"{args.split}_contrast_metrics.json",
        {**header, "folds": contrasts},
    )
    if args.metrics_output is not None:
        write_record(args.metrics_output, {**header, "folds": metrics})


if __name__ == "__main__":
    main()
