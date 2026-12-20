#!/usr/bin/env python
"""Checks of expected integrated gradients on a trained run: is a map of this readout, at
these settings, the map of the model?

An attribution map is read only when it does not depend on how it was estimated. For each
trained fold, expected integrated gradients of one readout is computed on held-out peaks
with ``--n-references`` shuffled references and ``--ig-steps`` integration steps, and
checked (``cerberus.interpret.check_locus``):

- completeness: the map sums to the readout at the sequence minus its mean over the
  references (``scaled_residual``, the error over ``1 + |difference|``);
- step convergence: the map agrees with the map of the same references at
  ``--ig-steps-fine`` steps (``step_map_r``);
- reference convergence: the map agrees with the map of an independent reference set
  (``reference_map_r``);
- sign balance: the observed-base contributions, pooled over the loci, have no map-wide
  offset (``contribution_offset``), which would make TF-MoDISco call one sign.

    python tools/check_attributions.py --run-dir runs/pomeranian_kl10 \\
        --basis one_vs_rest --basis-row CD14_Mono_vs_rest

As a step of the interpret stage, before the attribution it checks
(``docs/experiment_components.md``)::

    interpret:
      checks:
        tool: check_attributions
        run-dir: ${run.dir}
        seed: ${seed}
        basis: one_vs_rest
        basis-row: CD14_Mono_vs_rest
        output: ${run.dir}/interpret/attribution_checks.json

- Readout: named as in the attribution step, ``--quantity``, ``--branch``, ``--basis`` and
  ``--basis-row``.
- Loci: the first ``--n-loci`` held-out peaks of the split. ``--seed`` plus the index of a
  locus seeds its references, so the first reference set is the one the edit panel
  (``score_edit_panel.py``) draws for the same seed.
- Output: one JSON file with a row of checks per locus (``rows``), their mean, median and
  range over the loci (``summary``) and the pooled ``contribution_offset``. The tool
  reports; it applies no threshold.
- Cost: ``n-references * (2 * ig-steps + ig-steps-fine + 3)`` gradient evaluations per
  locus.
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
from _loci_cli import add_loci_arguments, first_loci
from _readout_cli import add_readout_arguments, named_quantity, named_row
from _step_cli import StepParser, add_run_dir_argument, write_record

import cerberus
from cerberus.interpret import (
    ReadoutBackend,
    check_locus,
    contribution_offset,
    estimator_versions,
)
from cerberus.train import resolve_folds
from cerberus.utils import resolve_device

logger = logging.getLogger(__name__)

_IG_ENGINES = ("auto", "captum", "backend")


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
        help="JSON file to write. Default: <run directory>/attribution_checks.json.",
    )
    add_heldout_arguments(parser)
    add_loci_arguments(parser, specific=False, default=20)
    add_readout_arguments(parser)

    estimator = parser.add_argument_group("expected integrated gradients")
    estimator.add_argument(
        "--n-references",
        type=int,
        default=25,
        help="Shuffled references per locus, the number that is checked (default: 25).",
    )
    estimator.add_argument(
        "--ig-steps",
        type=int,
        default=25,
        help="Integration steps per reference, the number that is checked (default: 25).",
    )
    estimator.add_argument(
        "--ig-steps-fine",
        type=int,
        default=None,
        help="The larger number of steps the map is compared with. Default: four times "
        "--ig-steps.",
    )
    estimator.add_argument(
        "--ig-engine",
        choices=_IG_ENGINES,
        default="auto",
        help="What integrates the gradients: captum, the backend's own loop, or auto "
        "(Captum when it is installed). Default: auto.",
    )
    parser.add_check(_check_numbers)
    return parser


def _check_numbers(args: argparse.Namespace, written: frozenset[str]) -> None:
    for flag in ("n_loci", "n_references", "ig_steps"):
        if getattr(args, flag) < 1:
            raise ValueError(f"--{flag.replace('_', '-')} must be at least 1")
    if args.ig_steps_fine is not None and args.ig_steps_fine <= args.ig_steps:
        raise ValueError("--ig-steps-fine must be larger than --ig-steps")


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Mean, median and range of every check over the loci where it is finite."""
    summary: dict[str, dict[str, float]] = {}
    for key in rows[0]:
        if not isinstance(rows[0][key], float):
            continue
        values = np.array([row[key] for row in rows], dtype=float)
        values = values[np.isfinite(values)]
        nan = float("nan")
        summary[key] = {
            "mean": float(values.mean()) if len(values) else nan,
            "median": float(np.median(values)) if len(values) else nan,
            "min": float(values.min()) if len(values) else nan,
            "max": float(values.max()) if len(values) else nan,
            "n": len(values),
        }
    return summary


def check_fold(
    run_dir: Path, fold: int, args: argparse.Namespace, device: torch.device
) -> dict[str, Any]:
    """The checks of ``fold_<fold>/model.pt`` on peaks of its held-out fold."""
    model, config = fold_model(run_dir, fold, device)
    data = config.data_config
    if data.inputs:
        raise ValueError(
            "The run reads input tracks next to the sequence; the references of "
            "expected integrated gradients shuffle a sequence only"
        )
    test_fold, val_fold = resolve_folds(config.genome_config)
    tasks = sorted(data.targets)
    quantity = named_quantity(args, model, data.output_len // data.output_bin_size)
    basis, row = named_row(args, tasks)
    weights = basis.row(row)

    batch_size = args.batch_size or config.train_config.batch_size
    loader = split_loader(
        config,
        args.split,
        seed=args.seed,
        batch_size=batch_size,
        num_workers=args.num_workers,
    )
    loci = first_loci(loader, args.n_loci)
    backend = ReadoutBackend(quantity.readout(model), device, batch_size)
    steps = (args.ig_steps, args.ig_steps_fine or 4 * args.ig_steps)

    rows: list[dict[str, Any]] = []
    maps: list[np.ndarray] = []
    engine = None
    for index, locus in enumerate(loci):
        seed = args.seed + index
        checks, checked = check_locus(
            backend,
            locus.x,
            weights,
            seed,
            n_references=args.n_references,
            steps=steps,
            engine=args.ig_engine,
        )
        rows.append({**locus.record(), "seed": seed, **checks})
        maps.append(checked.hypothetical_ig)
        engine = checked.engine
        if (index + 1) % 10 == 0 or index + 1 == len(loci):
            logger.info("Fold %d: %d of %d loci", fold, index + 1, len(loci))

    return {
        "test_fold": test_fold,
        "val_fold": val_fold,
        "readout": {
            "quantity": quantity.to_dict(),
            "basis": {"kind": basis.kind, "row": row},
        },
        "engine": engine,
        "n_loci": len(loci),
        "summary": summarize(rows),
        "contribution_offset": contribution_offset(
            np.stack(maps), np.stack([locus.x for locus in loci])
        ),
        "rows": rows,
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cerberus.setup_logging()
    run_dir: Path = args.run_dir
    device = resolve_device(args.device)
    record = {
        "run_dir": str(run_dir),
        "split": args.split,
        "seed": args.seed,
        "expected_ig": {
            "n_references": args.n_references,
            "steps": args.ig_steps,
            "steps_fine": args.ig_steps_fine or 4 * args.ig_steps,
        },
        "versions": estimator_versions(),
        "folds": {
            str(fold): check_fold(run_dir, fold, args, device)
            for fold in trained_folds(run_dir, args.fold)
        },
    }
    write_record(args.output or run_dir / "attribution_checks.json", record)


if __name__ == "__main__":
    main()
