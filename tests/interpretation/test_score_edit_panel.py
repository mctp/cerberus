"""``tools/score_edit_panel.py``: the edit panel of a trained run.

The tool is run on a trained run through the entry in ``tests/integration/test_experiment_pipeline.py``. Here its
command line and its summary are held to values that are known in advance.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from cerberus.interpret import READOUT_MODES, block_bootstrap_mean  # noqa: E402
from tools.score_edit_panel import _MODES, build_parser, summarize  # noqa: E402


def _rows(n: int = 6) -> list[dict[str, Any]]:
    rng = np.random.default_rng(0)
    return [
        {
            "locus": f"chr1:{i}00-{i}08",
            "block": f"chr1:{i // 3}",
            "task": "a",
            "seed": i,
            "target": 0,
            "mode": mode,
            "method": method,
            "window": i,
            "readout_drop": float(rng.normal()),
        }
        for i in range(n)
        for mode in READOUT_MODES
        for method in ("occlusion", "random")
    ]


# ---------------------------------------------------------------- the command line


def test_a_basis_is_a_readout_mode_of_the_library():
    """``--basis`` names a contrast basis; the panel reads one row of it per locus, which is
    a readout mode of ``cerberus.interpret``."""
    assert set(_MODES.values()) == set(READOUT_MODES)
    parser = build_parser()
    assert parser.parse_args(["--run-dir", "run"]).basis is None  # both modes
    assert parser.parse_args(["--run-dir", "run", "--basis", "one_vs_rest"]).basis == [
        "one_vs_rest"
    ]
    with pytest.raises(SystemExit):
        parser.parse_args(["--run-dir", "run", "--basis", "pairwise"])


def test_the_edits_must_divide_the_region_they_cover():
    parser = build_parser()
    with pytest.raises(SystemExit, match="2"):
        parser.parse_args(
            ["--run-dir", "run", "--edit-region", "90", "--edit-width", "20"]
        )
    with pytest.raises(SystemExit, match="2"):
        parser.parse_args(["--run-dir", "run", "--edit-repeats", "1"])
    with pytest.raises(SystemExit, match="2"):
        parser.parse_args(["--run-dir", "run", "--n-loci", "0"])
    args = parser.parse_args(
        ["--run-dir", "run", "--edit-region", "100", "--edit-width", "25"]
    )
    assert (args.edit_region, args.edit_width, args.edit_repeats) == (100, 25, 8)


def test_loci_are_named_once():
    parser = build_parser()
    with pytest.raises(SystemExit, match="2"):
        parser.parse_args(["--run-dir", "run", "--loci", "loci.tsv", "--n-loci", "10"])
    # The default number is left alone when the table is given.
    assert parser.parse_args(["--run-dir", "run", "--loci", "loci.tsv"]).loci == Path(
        "loci.tsv"
    )


def test_the_defaults_are_the_protocol_of_the_library():
    args = build_parser().parse_args(["--run-dir", "run"])
    assert (args.edit_width, args.edit_region, args.edit_repeats, args.edit_snvs) == (
        20,
        1000,
        8,
        32,
    )
    assert (args.n_references, args.ig_steps, args.ig_engine) == (25, 100, "auto")
    assert (args.seed, args.split, args.quantity) == (42, "test", "log_counts")
    assert not args.no_expected_ig


# ---------------------------------------------------------------- the summary


def test_every_metric_is_summarized_per_mode_and_method():
    rows = _rows()
    summary = summarize(rows, ["locus", "block", "task", "seed"])
    assert set(summary) == set(READOUT_MODES)
    assert set(summary["absolute"]) == {"occlusion", "random"}
    assert set(summary["absolute"]["occlusion"]) == {"readout_drop"}
    cell = summary["absolute"]["occlusion"]["readout_drop"]
    scored = [
        row
        for row in rows
        if row["mode"] == "absolute" and row["method"] == "occlusion"
    ]
    values = [row["readout_drop"] for row in scored]
    assert cell == block_bootstrap_mean(values, [row["block"] for row in scored])
    assert cell["n"] == len(values) and cell["n_blocks"] == 2
    assert cell["low"] <= cell["mean"] <= cell["high"]


def test_a_metric_only_one_method_reports_is_summarized_for_it():
    """The input-gradient row carries the SNV-fidelity metrics; the others do not."""
    rows = _rows(3)
    for row in rows:
        if row["method"] == "occlusion":
            row["snv_taylor_pearson"] = 0.5
    summary = summarize(rows, ["locus", "block", "task", "seed"])
    assert "snv_taylor_pearson" in summary["absolute"]["occlusion"]
    assert "snv_taylor_pearson" not in summary["absolute"]["random"]


def test_a_locus_whose_metric_is_not_finite_is_left_out_of_that_metric():
    rows = _rows(4)
    rows[0]["readout_drop"] = float("nan")
    summary = summarize(rows, ["locus", "block", "task", "seed"])
    cell = summary[rows[0]["mode"]][rows[0]["method"]]["readout_drop"]
    assert cell["n"] == 3 and np.isfinite(cell["mean"])
