#!/usr/bin/env python
"""Two runs side by side: which component differs, and what that difference is worth.

A comparison is read only when the runs differ in one component. This tool reads the
configurations of the runs and says which components differ
(``cerberus.components.diff``, ``label``), then puts the numbers their steps wrote next to
each other: the metrics of the evaluate stage, the edit panel, the attribution checks. Where
both runs scored the same loci, the difference is taken locus by locus and carries a 95%
interval from resampling 1-Mb genomic blocks (``cerberus.interpret.paired_difference``), so
a difference can be read against the noise of the locus sample.

    python tools/compare_runs.py --run-dir runs/pomeranian_kl10 \\
        --against runs/pomeranian_nokl --output comparison.json

As a step of the evaluate stage of the run that is reported
(``docs/experiment_components.md``)::

    evaluate:
      against_nokl:
        tool: compare_runs
        run-dir: ${run.dir}
        against: [runs/pomeranian_nokl]
        output: ${run.dir}/evaluate/against_nokl.json

- **Which numbers.** Every result a step of either run wrote: a JSON file under the run
  directory whose top level has ``run_dir`` and ``folds``. Files are paired by their path
  relative to the run directory, so `evaluate/test_metrics.json` of one run is read against
  the same file of the other.
- **Which folds.** Those both runs trained, unless ``--fold`` names one.
- **The component.** The configuration of a run is its ``train.yaml`` (what was asked); for a
  run trained by a `tools/train_*.py` it is the ``hparams.yaml`` of the fold (what was
  built). Two runs recorded different ways are compared on what they have in common, and the
  tool says so.
- **Output.** A table on standard output, and the whole comparison as JSON with ``--output``.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from _heldout_cli import trained_folds
from _step_cli import StepParser, add_run_dir_argument, write_record

import cerberus
from cerberus import components
from cerberus.interpret import paired_difference

logger = logging.getLogger(__name__)

#: Key of a fold that holds its per-locus rows rather than numbers.
ROWS = "rows"

#: A cell that holds an estimate with its interval, by the keys it may have: the estimate
#: is the number the table reads, and the others describe the same number.
ESTIMATE_KEYS = frozenset(
    {"mean", "ratio", "low", "high", "n", "n_blocks", "median", "min", "max", "sd"}
)

#: The estimate of such a cell, in the order it is looked for.
ESTIMATE = ("mean", "ratio")


def build_parser() -> argparse.ArgumentParser:
    parser = StepParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_run_dir_argument(parser, "run_dir", "The run directory that is reported.")
    parser.add_argument(
        "--against",
        type=Path,
        nargs="+",
        required=True,
        help="One baseline run directory or several. Each is compared with --run-dir.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Read this trained fold only. Default: every fold both runs trained.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON file to write. Default: the table is printed and nothing is written.",
    )
    return parser


def configuration(run_dir: Path) -> tuple[dict[str, Any], str]:
    """What a run recorded of its design, and where it was read.

    ``<run>/train.yaml`` is the experiment configuration the entry wrote (what was asked).
    A run trained by a ``tools/train_*.py`` has none; the ``hparams.yaml`` Lightning wrote
    for its first trained fold is read instead (what was built). The file is read as it is,
    without building the model: the keys of the component table are the keys of that file.
    """
    asked = run_dir / "train.yaml"
    if asked.exists():
        return yaml.safe_load(asked.read_text()), str(asked)
    fold = trained_folds(run_dir)[0]
    built = sorted(
        (run_dir / f"fold_{fold}").glob("lightning_logs/version_*/hparams.yaml")
    )
    if not built:
        raise FileNotFoundError(
            f"{run_dir} has neither train.yaml nor a hparams.yaml of fold {fold}: "
            "it records nothing of how it was trained"
        )
    return yaml.safe_load(built[-1].read_text()), str(built[-1])


def shared_components(
    a: Mapping[str, Any], b: Mapping[str, Any], *, shared_keys: bool = False
) -> dict[str, Any]:
    """The components that differ between two configurations, and the verdict.

    Args:
        a: The configuration of the run that is reported.
        b: The configuration of the baseline.
        shared_keys: Compare the keys both configurations have and leave the rest out. That
            is right for two runs recorded different ways (one as an experiment
            configuration, one as a ``hparams.yaml``), where a key the other format does not
            write is not a difference of design. For two runs recorded the same way a key
            that only one of them has **is** a difference — a value written in one run and
            left to its default in the other — and is reported.
    """
    flat_a, flat_b = components.flatten(a), components.flatten(b)
    kept = set(flat_a) & set(flat_b) if shared_keys else set(flat_a) | set(flat_b)
    changed = components.diff(
        _nest({key: value for key, value in flat_a.items() if key in kept}),
        _nest({key: value for key, value in flat_b.items() if key in kept}),
    )
    return {
        "label": components.label(changed),
        "changed": {
            unit: [list(row) for row in rows] for unit, rows in changed.items()
        },
        "n_keys_compared": len(kept),
        "shared_keys_only": shared_keys,
    }


def _nest(flat: Mapping[str, Any]) -> dict[str, Any]:
    """A flat ``a.b.c`` mapping back as nested mappings, for :func:`components.diff`."""
    nested: dict[str, Any] = {}
    for key, value in flat.items():
        node = nested
        *parents, leaf = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return nested


def results(run_dir: Path) -> dict[str, dict[str, Any]]:
    """The results of the steps of a run, by their path relative to the run directory.

    A result is a JSON file a step wrote: its top level has ``run_dir`` and ``folds``.
    """
    found: dict[str, dict[str, Any]] = {}
    for path in sorted(run_dir.rglob("*.json")):
        try:
            record = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(record, dict) and {"run_dir", "folds"} <= set(record):
            found[str(path.relative_to(run_dir))] = record
    return found


#: What a result file says about how it was measured, outside its folds.
MEASUREMENT = ("split", "seed", "loci", "modes", "edits", "expected_ig", "quantity")


def how_measured(
    a: Mapping[str, Any], b: Mapping[str, Any]
) -> dict[str, tuple[Any, Any]]:
    """Where two results of the same step were not measured the same way.

    A step records what it read and how (the split, the seed, the loci, the settings of the
    estimator). Two files that differ there are not comparable, however well their numbers
    line up.
    """
    return {
        key: (a.get(key), b.get(key))
        for key in MEASUREMENT
        if key in a or key in b
        if a.get(key) != b.get(key)
    }


def numbers(fold: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    """Every number of one fold of a result, by its dotted path.

    The per-locus rows of the fold are left out (they are paired instead, see :func:`paired`),
    and a cell that holds an estimate with its interval is read as the estimate:
    ``summary.absolute.occlusion.readout_drop`` is the mean of that cell, not five rows of
    mean, low, high and counts. A cell is recognized by the keys it has, so a run whose
    interval is ``null`` (every locus non-finite) is still read as one number and still lines
    up with the other run.
    """
    flat: dict[str, float] = {}
    for key, value in fold.items():
        if key == ROWS and not prefix:
            continue  # the rows of the fold; a "rows" of a basis holds numbers
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            estimate = next((name for name in ESTIMATE if name in value), None)
            if estimate is not None and set(value) <= ESTIMATE_KEYS:
                if isinstance(value[estimate], (int, float)) and not isinstance(
                    value[estimate], bool
                ):
                    flat[path] = float(value[estimate])
            else:
                flat |= numbers(value, f"{path}.")
        elif isinstance(value, bool):
            continue
        elif isinstance(value, (int, float)):
            flat[path] = float(value)
    return flat


def paired(
    rows_a: Sequence[Mapping[str, Any]], rows_b: Sequence[Mapping[str, Any]]
) -> dict[str, dict[str, float]]:
    """Per-locus differences of the metrics two runs scored on the same loci.

    Rows are grouped by readout mode and method when they name them (the edit panel), and
    taken as one group otherwise (the attribution checks). Each metric both runs report is
    averaged over the loci they share, with the block-bootstrap interval of the protocol
    (:data:`cerberus.interpret.DEFAULT_BOOTSTRAP_SEED`).
    """
    rows_a = [{"mode": "", "method": "", **row} for row in rows_a]
    rows_b = [{"mode": "", "method": "", **row} for row in rows_b]
    groups = {(row["mode"], row["method"]) for row in rows_a} & {
        (row["mode"], row["method"]) for row in rows_b
    }
    differences: dict[str, dict[str, float]] = {}
    for mode, method in sorted(groups):
        in_a = [row for row in rows_a if (row["mode"], row["method"]) == (mode, method)]
        in_b = [row for row in rows_b if (row["mode"], row["method"]) == (mode, method)]
        metrics = {
            key
            for row in in_a
            for key, value in row.items()
            if isinstance(value, float) and any(key in other for other in in_b)
        }
        for metric in sorted(metrics):
            name = ".".join(part for part in (mode, method, metric) if part)
            # A value a tool could not compute is null in the file; a locus whose value is
            # missing on either side is left out of that metric, as a non-finite value is.
            finite_a = [row for row in in_a if isinstance(row.get(metric), float)]
            finite_b = [row for row in in_b if isinstance(row.get(metric), float)]
            if not finite_a or not finite_b:
                continue
            differences[name] = paired_difference(
                finite_a, finite_b, metric, method, mode
            )
    return differences


def compare(run_dir: Path, against: Path, args: argparse.Namespace) -> dict[str, Any]:
    """One comparison: the components, the numbers of each result, and paired differences."""
    here, here_from = configuration(run_dir)
    there, there_from = configuration(against)
    # Two runs recorded different ways (an experiment configuration against a hparams.yaml)
    # are compared on the keys they share; two of a kind on every key.
    shared_keys = here_from.endswith("train.yaml") != there_from.endswith("train.yaml")
    if shared_keys:
        logger.warning(
            "%s and %s recorded their design differently (%s against %s); the components "
            "are compared on the keys both files have",
            run_dir,
            against,
            Path(here_from).name,
            Path(there_from).name,
        )
    folds = set(trained_folds(run_dir, args.fold)) & set(
        trained_folds(against, args.fold)
    )
    if not folds:
        raise ValueError(f"{run_dir} and {against} share no trained fold")

    mine, theirs = results(run_dir), results(against)
    shared_files = sorted(set(mine) & set(theirs))
    if not shared_files:
        logger.warning(
            "No result of a step is in both runs: run the same evaluate and interpret "
            "steps on each"
        )
    compared: dict[str, Any] = {}
    for name in shared_files:
        measured = how_measured(mine[name], theirs[name])
        if measured:
            logger.warning(
                "%s was measured differently in the two runs: %s. Its numbers are put "
                "next to each other all the same",
                name,
                "; ".join(
                    f"{key}: {here!r} against {there!r}"
                    for key, (here, there) in measured.items()
                ),
            )
        per_fold: dict[str, Any] = {}
        for fold in sorted(folds):
            a = mine[name]["folds"].get(str(fold))
            b = theirs[name]["folds"].get(str(fold))
            if a is None or b is None:
                continue
            here_numbers, there_numbers = numbers(a), numbers(b)
            cell: dict[str, Any] = {
                "numbers": {
                    key: {
                        "run": here_numbers[key],
                        "against": there_numbers[key],
                        "difference": here_numbers[key] - there_numbers[key],
                    }
                    for key in sorted(set(here_numbers) & set(there_numbers))
                }
            }
            if a.get(ROWS) and b.get(ROWS):
                cell["paired"] = paired(a[ROWS], b[ROWS])
            per_fold[str(fold)] = cell
        if per_fold:
            compared[name] = per_fold
            if measured:
                compared[name]["measured_differently"] = measured
    return {
        "against": str(against),
        "configurations": {"run": here_from, "against": there_from},
        "components": shared_components(here, there, shared_keys=shared_keys),
        "folds": sorted(folds),
        "results": compared,
        "results_only_in_run": sorted(set(mine) - set(theirs)),
        "results_only_in_against": sorted(set(theirs) - set(mine)),
    }


def table(comparison: Mapping[str, Any]) -> list[str]:
    """The comparison as a markdown table, the paired difference where there is one."""
    lines = [
        f"## {comparison['against']}",
        "",
        f"- components: {comparison['components']['label']}",
    ]
    if comparison["components"]["shared_keys_only"]:
        lines.append(
            "  - the runs recorded their design differently; only the "
            f"{comparison['components']['n_keys_compared']} keys both files have "
            "were compared"
        )
    for unit, rows in comparison["components"]["changed"].items():
        for key, here, there in rows:
            lines.append(f"  - {unit}: {key}: {here!r} vs {there!r}")
    for name, per_fold in comparison["results"].items():
        for fold, cell in per_fold.items():
            lines += [
                "",
                f"### {name}, fold {fold}",
                "",
                "| metric | run | against | difference | paired difference [95%] |",
                "|---|---|---|---|---|",
            ]
            paired_rows = cell.get("paired", {})
            seen: set[str] = set()
            for key, value in cell["numbers"].items():
                interval = ""
                # A paired difference is named by the row it comes from (mode, method,
                # metric); the same numbers are summarized under a key that ends with it.
                name = next(
                    (
                        other
                        for other in paired_rows
                        if key == other or key.endswith(f".{other}")
                    ),
                    None,
                )
                row = paired_rows.get(name) if name is not None else None
                if row is not None:
                    seen.add(name or "")
                    interval = (
                        f"{row['mean']:+.4g} [{row['low']:+.4g}, {row['high']:+.4g}] "
                        f"n={row['n']}"
                    )
                lines.append(
                    f"| {key} | {value['run']:.4g} | {value['against']:.4g} | "
                    f"{value['difference']:+.4g} | {interval} |"
                )
            # A paired metric the summary does not hold (a per-locus metric only).
            for key, row in paired_rows.items():
                if key not in seen:
                    lines.append(
                        f"| {key} | | | | {row['mean']:+.4g} "
                        f"[{row['low']:+.4g}, {row['high']:+.4g}] n={row['n']} |"
                    )
    return lines


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cerberus.setup_logging()
    run_dir: Path = args.run_dir
    record = {
        "run_dir": str(run_dir),
        "comparisons": [compare(run_dir, against, args) for against in args.against],
    }
    print("\n".join(line for one in record["comparisons"] for line in table(one)))
    if args.output is not None:
        write_record(args.output, record)


if __name__ == "__main__":
    main()
