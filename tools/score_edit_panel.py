#!/usr/bin/env python
"""The edit panel of a trained run: does a task-specific prediction rest on sequence that an
attribution finds?

For each trained fold, held-out loci that are specific to one task are edited in silico and
``fold_k/model.pt`` is scored on the edits (``cerberus.interpret.interpret_locus``). The
panel separates two questions:

- model selectivity: does shuffling the 20-bp window chosen by *occlusion*, which uses no
  gradient, lower the task the locus is specific to more than the other tasks?
- gradient readability: does the window chosen by the *input gradient*, or by expected
  integrated gradients, do as well as the one occlusion chose?

    python tools/score_edit_panel.py --run-dir runs/pomeranian_kl10 --n-loci 100

As a step of the evaluate stage (``docs/experiment_components.md``)::

    evaluate:
      edit_panel:
        tool: score_edit_panel
        run-dir: ${run.dir}
        seed: ${seed}
        n-loci: 100
        output: ${run.dir}/evaluate/edit_panel.json

- Loci: for each task, the held-out peaks most specific to it by the *observed* one-vs-rest
  log-count contrast (``--n-loci`` per task), so every run trained on the same data is
  scored on the same loci and two runs can be compared locus by locus. ``--loci`` names a
  table of loci instead.
- Readout: the log counts of every task, of the model or of its accessibility branch
  (``--branch``), read for the task of the locus as it is (``--basis absolute``) and against
  the mean of the other tasks (``--basis one_vs_rest``).
- Edits: ``--seed`` plus the index of the locus seeds its edits, its references and its
  control window, so they do not depend on the model. With the default edits, 25 references
  and 100 steps this is the protocol of ``cerberus.interpret``.
- Output: one JSON file with a row per locus, readout and method (``rows``), and their
  means with intervals from resampling 1-Mb blocks of the genome (``summary``).
- Cost: expected integrated gradients takes ``2 * n-references * (ig-steps + 1)`` gradient
  evaluations per locus. ``--no-expected-ig`` leaves it out and keeps the occlusion, input
  gradient and random rows.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from _heldout_cli import add_heldout_arguments, fold_model, split_loader, trained_folds
from _loci_cli import Locus, add_loci_arguments, listed_loci, specific_loci
from _readout_cli import add_basis_arguments, add_quantity_arguments, named_quantity
from _step_cli import StepParser, add_run_dir_argument, write_record

import cerberus
from cerberus.interpret import (
    ReadoutBackend,
    block_bootstrap_mean,
    estimator_versions,
    interpret_locus,
    make_edit_bank,
    retrieval_ratio,
)
from cerberus.interpret.readout import ReadoutMode
from cerberus.output import get_log_count_params
from cerberus.train import resolve_folds
from cerberus.utils import resolve_device

logger = logging.getLogger(__name__)

# The readout modes of cerberus.interpret, by the basis each one is a row of.
_MODES: dict[str, ReadoutMode] = {"absolute": "absolute", "one_vs_rest": "mean_ovr"}


def named_modes(args: argparse.Namespace) -> list[ReadoutMode]:
    """The readout modes ``--basis`` names: a row of each basis, in the order given."""
    return [_MODES[name] for name in (args.basis or _MODES)]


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
        help="JSON file to write. Default: <run directory>/edit_panel.json.",
    )
    add_heldout_arguments(parser)
    add_loci_arguments(parser, specific=True)
    add_quantity_arguments(parser, outputs=("log_counts",), window=False)
    add_basis_arguments(parser, rows=False, several=True, kinds=tuple(_MODES))

    edits = parser.add_argument_group("edits")
    edits.add_argument(
        "--edit-width",
        type=int,
        default=20,
        help="Width in bp of a shuffled window (default: 20).",
    )
    edits.add_argument(
        "--edit-region",
        type=int,
        default=1000,
        help="Width in bp of the edited region at the centre of the sequence, a "
        "multiple of --edit-width (default: 1000).",
    )
    edits.add_argument(
        "--edit-repeats",
        type=int,
        default=8,
        help="Shuffles per window: the first half chooses the occlusion window, the "
        "second half scores every method (default: 8).",
    )
    edits.add_argument(
        "--edit-snvs",
        type=int,
        default=32,
        help="Positions substituted by each of the three other bases (default: 32).",
    )

    estimator = parser.add_argument_group("expected integrated gradients")
    estimator.add_argument(
        "--no-expected-ig",
        action="store_true",
        help="Leave out the expected-IG and path-gradient rows.",
    )
    estimator.add_argument(
        "--n-references",
        type=int,
        default=25,
        help="Shuffled references per locus (default: 25).",
    )
    estimator.add_argument(
        "--ig-steps",
        type=int,
        default=100,
        help="Integration steps per reference (default: 100).",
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
    for flag in ("n_loci", "edit_width", "edit_snvs", "n_references", "ig_steps"):
        if getattr(args, flag) < 1:
            raise ValueError(f"--{flag.replace('_', '-')} must be at least 1")
    if args.edit_repeats < 2:
        raise ValueError(
            "--edit-repeats must be at least 2: one shuffle chooses the window and "
            "another scores it"
        )
    if args.edit_region < args.edit_width or args.edit_region % args.edit_width:
        raise ValueError("--edit-region must be a multiple of --edit-width")
    if args.loci is not None and "n_loci" in written:
        raise ValueError("--loci names the loci, and so does --n-loci. Give one")


def summarize(
    rows: Sequence[dict[str, Any]], metadata: Sequence[str]
) -> dict[str, Any]:
    """The mean of every metric over the loci, per readout mode and method.

    Args:
        rows: Rows of :func:`cerberus.interpret.interpret_locus`, each with ``block``.
        metadata: Keys of a row that describe the locus and are not metrics.

    Returns:
        ``{mode: {method: {metric: {"mean", "low", "high", "n", "n_blocks"}}}}``, the 95%
        interval from resampling the blocks (:func:`cerberus.interpret.block_bootstrap_mean`).
    """
    summary: dict[str, Any] = {}
    for row in rows:
        cell = summary.setdefault(row["mode"], {}).setdefault(row["method"], {})
        for key, value in row.items():
            if isinstance(value, float) and key not in metadata:
                cell.setdefault(key, []).append((value, row["block"]))
    return {
        mode: {
            method: {
                metric: block_bootstrap_mean(
                    [value for value, _ in pairs], [block for _, block in pairs]
                )
                for metric, pairs in sorted(metrics.items())
            }
            for method, metrics in methods.items()
        }
        for mode, methods in summary.items()
    }


def score_fold(
    run_dir: Path, fold: int, args: argparse.Namespace, device: torch.device
) -> dict[str, Any]:
    """The edit panel of ``fold_<fold>/model.pt`` on loci of its held-out fold."""
    model, config = fold_model(run_dir, fold, device)
    data = config.data_config
    if data.inputs:
        raise ValueError(
            "The run reads input tracks next to the sequence; the edit panel edits a "
            "model whose only input is the sequence"
        )
    test_fold, val_fold = resolve_folds(config.genome_config)
    tasks = sorted(data.targets)
    quantity = named_quantity(args, model, data.output_len // data.output_bin_size)
    modes = named_modes(args)
    if len(tasks) < 2:
        raise ValueError(
            "The edit panel scores loci specific to one task among several"
        )
    if args.edit_region > data.input_len:
        raise ValueError(
            f"--edit-region {args.edit_region} is wider than the input of the model "
            f"({data.input_len} bp)"
        )

    batch_size = args.batch_size or config.train_config.batch_size
    loader = split_loader(
        config,
        args.split,
        seed=args.seed,
        batch_size=batch_size,
        num_workers=args.num_workers,
    )
    loci: list[Locus]
    if args.loci is not None:
        loci = listed_loci(
            loader.dataset,
            args.loci,
            tasks,
            config.sampler_config.padded_size,
            test_fold if args.split == "test" else val_fold,
        )
    else:
        # The pseudocount of the run; 1 in the units of its tracks when its loss has none.
        _, pseudocount = get_log_count_params(config.model_config_)
        loci = specific_loci(
            loader,
            tasks,
            args.n_loci,
            pseudocount=pseudocount or 1.0,
            log1p_targets=data.log_transform,
        )

    backend = ReadoutBackend(quantity.readout(model), device, batch_size)
    rows: list[dict[str, Any]] = []
    for index, locus in enumerate(loci):
        seed = args.seed + index
        assert locus.task is not None  # both routes name the task of a locus
        rows.extend(
            interpret_locus(
                backend,
                locus.x,
                tasks.index(locus.task),
                seed,
                modes=modes,
                expected_ig=not args.no_expected_ig,
                n_references=args.n_references,
                steps=args.ig_steps,
                engine=args.ig_engine,
                metadata={**locus.record(), "seed": seed},
                bank=make_edit_bank(
                    locus.x,
                    seed,
                    width=args.edit_width,
                    central_width=args.edit_region,
                    n_repeats=args.edit_repeats,
                    n_snv_positions=args.edit_snvs,
                ),
            )
        )
        if (index + 1) % 10 == 0 or index + 1 == len(loci):
            logger.info("Fold %d: %d of %d loci", fold, index + 1, len(loci))

    metadata = set(loci[0].record()) | {"seed"}
    record: dict[str, Any] = {
        "test_fold": test_fold,
        "val_fold": val_fold,
        "quantity": quantity.to_dict(),
        "n_loci": len(loci),
        "loci_per_task": {
            task: sum(locus.task == task for locus in loci) for task in tasks
        },
        "summary": summarize(rows, sorted(metadata)),
        "rows": rows,
    }
    if not args.no_expected_ig:
        # How much of what path integration finds the local gradient finds.
        record["gradient_over_expected_ig"] = {
            mode: _retrieval_ratio(rows, mode) for mode in modes
        }
    return record


def _retrieval_ratio(
    rows: Sequence[dict[str, Any]], mode: str
) -> dict[str, Any] | None:
    try:
        return retrieval_ratio(rows, mode)
    except ValueError as error:  # no locus where both windows have a finite drop
        logger.warning("No gradient / expected-IG ratio for %s: %s", mode, error)
        return None


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cerberus.setup_logging()
    run_dir: Path = args.run_dir
    device = resolve_device(args.device)
    record = {
        "run_dir": str(run_dir),
        "split": args.split,
        "seed": args.seed,
        "loci": "specific" if args.loci is None else str(args.loci),
        "modes": named_modes(args),
        "edits": {
            "width": args.edit_width,
            "region": args.edit_region,
            "repeats": args.edit_repeats,
            "snvs": args.edit_snvs,
        },
        "expected_ig": None
        if args.no_expected_ig
        else {
            "n_references": args.n_references,
            "steps": args.ig_steps,
            "engine": args.ig_engine,
        },
        "versions": estimator_versions(),
        "folds": {
            str(fold): score_fold(run_dir, fold, args, device)
            for fold in trained_folds(run_dir, args.fold)
        },
    }
    write_record(args.output or run_dir / "edit_panel.json", record)


if __name__ == "__main__":
    main()
