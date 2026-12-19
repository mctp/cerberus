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

- Regions: those of the run's sampler on the held-out fold, as in ``export_metrics.py``.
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
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from _heldout_cli import add_heldout_arguments, fold_model, split_loader, trained_folds
from _readout_cli import add_basis_arguments, add_quantity_arguments, named_quantity
from _step_cli import StepParser, add_run_dir_argument, write_record

import cerberus
from cerberus import ContrastBasis
from cerberus.interpret import correlation
from cerberus.output import get_log_count_params
from cerberus.quantity import Quantity, observed_counts, predicted_log_counts
from cerberus.train import resolve_folds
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
    add_heldout_arguments(parser)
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
    """Predicted log counts and observed counts of every region of a loader.

    Returns:
        ``(N, T)`` predicted ``log(count + pseudocount)`` and ``(N, T)`` observed counts.
    """
    readout = quantity.readout(model).to(device).eval()
    predicted: list[torch.Tensor] = []
    observed: list[torch.Tensor] = []
    for batch in loader:
        values = readout(batch["inputs"].to(device)).float()
        if quantity.branch == "total":
            values = predicted_log_counts(
                values, pseudocount, includes_pseudocount=includes_pseudocount
            )
        predicted.append(values.cpu())
        targets = batch["targets"].float()
        observed.append(
            observed_counts(torch.expm1(targets) if log1p_targets else targets)
        )
    return torch.cat(predicted).numpy(), torch.cat(observed).numpy()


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


def across_task_metrics(predicted: np.ndarray, observed: np.ndarray) -> dict[str, Any]:
    """Per region, the correlation of predicted and observed log counts across tasks.

    Args:
        predicted: Predicted ``log(count + pseudocount)``, ``(N, T)``.
        observed: Observed ``log(count + pseudocount)``, ``(N, T)``.

    Returns:
        For Pearson and Spearman: the mean and the median over the regions where both sides
        vary across tasks, and their number. Empty with fewer than three tasks, where a
        correlation across tasks is 1 or -1 by construction.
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
        values = values[np.isfinite(values)]
        summary[metric] = {
            "mean": float(values.mean()) if len(values) else float("nan"),
            "median": float(np.median(values)) if len(values) else float("nan"),
            "n_regions": int(len(values)),
        }
    return summary


def score_fold(
    run_dir: Path, fold: int, args: argparse.Namespace, device: torch.device
) -> dict[str, Any]:
    """Contrast metrics of ``fold_<fold>/model.pt`` on its test or validation fold."""
    model, config = fold_model(run_dir, fold, device)
    test_fold, val_fold = resolve_folds(config.genome_config)
    tasks = sorted(config.data_config.targets)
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
    loader = split_loader(
        config,
        args.split,
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    predicted, counts = collect_log_counts(
        model,
        quantity,
        loader,
        device,
        pseudocount=pseudocount,
        includes_pseudocount=includes_pseudocount,
        log1p_targets=config.data_config.log_transform,
    )
    if predicted.shape[1] != len(tasks):
        raise ValueError(
            f"The model predicts {predicted.shape[1]} log count(s) per region for "
            f"{len(tasks)} tasks; a contrast between tasks needs one per task"
        )
    observed = counts + pseudocount
    record = {
        "test_fold": test_fold,
        "val_fold": val_fold,
        "n_regions": int(len(predicted)),
        "quantity": quantity.to_dict(),
        "pseudocount": pseudocount,
        "bases": {
            key: basis_metrics(basis, predicted, observed)
            for key, basis in bases.items()
        },
        "across_tasks": across_task_metrics(predicted, np.log(observed)),
    }
    logger.info(
        "Fold %d, %s fold, %d regions: %s",
        fold,
        args.split,
        len(predicted),
        {key: value["mean"] for key, value in record["bases"].items()},
    )
    return record


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cerberus.setup_logging()
    run_dir: Path = args.run_dir
    device = resolve_device(args.device)
    record = {
        "run_dir": str(run_dir),
        "split": args.split,
        "seed": args.seed,
        "folds": {
            str(fold): score_fold(run_dir, fold, args, device)
            for fold in trained_folds(run_dir, args.fold)
        },
    }
    write_record(args.output or run_dir / f"{args.split}_contrast_metrics.json", record)


if __name__ == "__main__":
    main()
