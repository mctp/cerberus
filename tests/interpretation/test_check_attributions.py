"""``tools/check_attributions.py``: the checks an attribution map must pass on a trained run.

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

from tools.check_attributions import build_parser, summarize  # noqa: E402


def _rows(values: list[float]) -> list[dict[str, Any]]:
    return [
        {
            "locus": f"chr1:{i}00-{i}08",
            "block": "chr1:0",
            "seed": i,
            "step_map_r": value,
            "scaled_residual": 0.5,
        }
        for i, value in enumerate(values)
    ]


# ---------------------------------------------------------------- the command line


def test_the_readout_is_named_as_in_the_attribution_step():
    args = build_parser().parse_args(
        ["--run-dir", "run", "--basis", "one_vs_rest", "--basis-row", "cd4_vs_rest"]
    )
    assert (args.quantity, args.branch) == ("log_counts", None)
    assert (args.basis, args.basis_row) == ("one_vs_rest", "cd4_vs_rest")
    assert (args.window_start, args.window_end) == (None, None)


def test_the_fine_integration_must_be_finer():
    parser = build_parser()
    with pytest.raises(SystemExit, match="2"):
        parser.parse_args(
            ["--run-dir", "run", "--ig-steps", "50", "--ig-steps-fine", "50"]
        )
    with pytest.raises(SystemExit, match="2"):
        parser.parse_args(["--run-dir", "run", "--n-references", "0"])
    args = parser.parse_args(
        ["--run-dir", "run", "--ig-steps", "50", "--ig-steps-fine", "200"]
    )
    assert (args.ig_steps, args.ig_steps_fine) == (50, 200)


def test_the_defaults_check_the_setting_the_library_integrates_at():
    args = build_parser().parse_args(["--run-dir", "run"])
    assert (args.n_references, args.ig_steps, args.ig_steps_fine) == (25, 25, None)
    assert (args.n_loci, args.seed, args.split) == (20, 42, "test")
    assert args.ig_engine == "auto"


# ---------------------------------------------------------------- the summary


def test_every_check_is_summarized_over_the_loci():
    rows = _rows([0.1, 0.5, 0.9])
    summary = summarize(rows)
    assert set(summary) == {"step_map_r", "scaled_residual"}  # not locus, block or seed
    assert summary["step_map_r"] == {
        "mean": pytest.approx(0.5),
        "median": pytest.approx(0.5),
        "min": pytest.approx(0.1),
        "max": pytest.approx(0.9),
        "n": 3,
    }


def test_a_locus_whose_check_is_not_finite_is_left_out():
    """A constant map gives no correlation; the loci that have one are still summarized."""
    summary = summarize(_rows([0.4, float("nan"), 0.6]))
    assert summary["step_map_r"]["n"] == 2
    assert summary["step_map_r"]["mean"] == pytest.approx(0.5)
    assert summary["scaled_residual"]["n"] == 3
    empty = summarize(_rows([float("nan")]))
    assert empty["step_map_r"]["n"] == 0 and np.isnan(empty["step_map_r"]["mean"])
