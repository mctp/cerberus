"""``tools/export_contrast_metrics.py``: held-out log counts scored on contrast bases.

The tool is run through the entry, on a trained run, in ``tests/integration/test_experiment_pipeline.py``. Here its
parts are held to values that are known in advance.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from cerberus import ContrastBasis  # noqa: E402
from cerberus.output import ProfileCountOutput  # noqa: E402
from cerberus.quantity import Quantity  # noqa: E402
from tools.export_contrast_metrics import (  # noqa: E402
    across_task_metrics,
    basis_metrics,
    build_parser,
    collect_log_counts,
    named_bases,
)

TASKS = ["a", "b", "c"]


def _counts(n: int = 40, seed: int = 0) -> np.ndarray:
    """Observed counts plus a pseudocount, ``(n, 3)``, with every task varying."""
    return np.random.default_rng(seed).gamma(2.0, 20.0, size=(n, len(TASKS))) + 1.0


# ---------------------------------------------------------------- the bases of a command line


def test_default_bases_follow_the_number_of_tasks():
    assert list(named_bases(None, ["only"])) == ["absolute"]
    bases = named_bases(None, TASKS)
    assert list(bases) == ["absolute", "one_vs_rest", "pairwise"]
    assert bases["absolute"].names == ("a", "b", "c")
    assert bases["one_vs_rest"].names == ("a_vs_rest", "b_vs_rest", "c_vs_rest")


def test_a_pair_is_scored_once():
    """``b_minus_a`` has the correlations of ``a_minus_b``: one row per pair, in task order,
    still read as the log of a ratio."""
    pairwise = named_bases(["pairwise"], TASKS)["pairwise"]
    assert pairwise.names == ("a_minus_b", "a_minus_c", "b_minus_c")
    counts = _counts()
    np.testing.assert_allclose(
        pairwise.project_log(counts)[:, 0], np.log(counts[:, 0] / counts[:, 1])
    )


def test_a_saved_basis_is_keyed_by_its_file(tmp_path: Path):
    lineage = ContrastBasis.from_rows(TASKS, {"ab_vs_c": [0.5, 0.5, -1.0]})
    lineage.save(tmp_path / "lineage.json")
    bases = named_bases(["absolute", str(tmp_path / "lineage.json")], TASKS)
    assert list(bases) == ["absolute", "lineage"]
    assert bases["lineage"].names == ("ab_vs_c",)
    with pytest.raises(ValueError, match="names 'absolute' twice"):
        named_bases(["absolute", "absolute"], TASKS)
    with pytest.raises(ValueError, match="Unknown basis"):
        named_bases(["no_such_basis"], TASKS)


# ---------------------------------------------------------------- the metrics


def test_a_perfect_prediction_scores_one_on_every_row():
    counts = _counts()
    for basis in named_bases(None, TASKS).values():
        scored = basis_metrics(basis, np.log(counts), counts)
        assert scored["kind"] == basis.kind
        assert list(scored["rows"]) == list(basis.names)
        for row in scored["rows"].values():
            assert row == pytest.approx({"pearson": 1.0, "spearman": 1.0})
        assert scored["mean"] == pytest.approx({"pearson": 1.0, "spearman": 1.0})


def test_a_row_is_scored_on_its_own_contrast():
    """A model that is right about every task's level and wrong about one difference: the
    absolute rows stay high, the contrast that it reverses is negative."""
    rng = np.random.default_rng(1)
    level = rng.normal(5.0, 2.0, size=(200, 1))
    difference = rng.normal(0.0, 0.2, size=200)
    observed = np.exp(level + np.stack([difference, -difference, 0 * difference], 1))
    predicted = level + np.stack([-difference, difference, 0 * difference], 1)
    absolute = basis_metrics(ContrastBasis.absolute(TASKS), predicted, observed)
    assert min(row["pearson"] for row in absolute["rows"].values()) > 0.9
    pairwise = basis_metrics(
        named_bases(["pairwise"], TASKS)["pairwise"], predicted, observed
    )
    assert pairwise["rows"]["a_minus_b"]["pearson"] == pytest.approx(-1.0)
    assert pairwise["rows"]["a_minus_b"]["spearman"] == pytest.approx(-1.0)


def test_a_constant_row_has_no_correlation_and_is_left_out_of_the_mean():
    counts = _counts()
    predicted = np.log(counts)
    predicted[:, 2] = 3.0  # the model predicts one value for task c
    scored = basis_metrics(ContrastBasis.absolute(TASKS), predicted, counts)
    assert np.isnan(scored["rows"]["c"]["pearson"])
    assert scored["mean"]["pearson"] == pytest.approx(1.0)
    nothing = basis_metrics(
        ContrastBasis.absolute(TASKS), np.full_like(predicted, 3.0), counts
    )
    assert np.isnan(nothing["mean"]["spearman"])


@pytest.mark.parametrize("shared", ["prediction", "observation", "both"])
def test_shared_signal_has_no_one_vs_rest_correlation(shared: str):
    # The shared level changes across loci. In float32 even log(7) can
    # leave a rounding residual when subtracting the mean of the other tasks.
    equal = np.repeat(np.arange(1, 11, dtype=np.float32)[:, None], 3, axis=1)
    varying = equal.copy()
    varying[:, 1] = equal[::-1, 1]
    predicted = varying if shared == "observation" else equal
    observed = varying if shared == "prediction" else equal
    scores = basis_metrics(ContrastBasis.one_vs_rest(TASKS), np.log(predicted), observed)
    for row in [*scores["rows"].values(), scores["mean"]]:
        assert np.isnan(row["pearson"]) and np.isnan(row["spearman"])


def test_across_tasks_scores_each_region():
    counts = _counts()
    observed = np.log(counts)
    same = across_task_metrics(observed, observed)
    assert same["pearson"] == pytest.approx(
        {"mean": 1.0, "median": 1.0, "n_regions": len(counts)}
    )
    reversed_ = across_task_metrics(-observed, observed)
    assert reversed_["spearman"]["mean"] == pytest.approx(-1.0)
    # A region where the model predicts one value for every task has no correlation.
    flat = observed.copy()
    flat[:5] = 2.0
    assert (
        across_task_metrics(flat, observed)["pearson"]["n_regions"] == len(counts) - 5
    )
    # With two tasks a correlation across tasks is 1 or -1 by construction.
    assert across_task_metrics(observed[:, :2], observed[:, :2]) == {}


def test_undefined_across_task_scores_identify_the_excluded_windows():
    from unittest.mock import MagicMock

    from cerberus.interval import Interval

    windows = [Interval("chr1", i, i + 10) for i in (10, 30, 50)]
    observed = np.log(_counts(3))
    predicted = observed.copy()
    predicted[0] = 1.0

    def excluded(indices: list[int], predictions: np.ndarray) -> str:
        loader = MagicMock()
        loader.dataset.sampler = [windows[i] for i in indices]
        loader.dataset.data_config.input_len = 10
        loader.dataset.data_config.output_len = 8
        summary = across_task_metrics(predictions, observed[indices], loader=loader)
        assert summary["pearson"]["n_regions"] == 2
        return summary["pearson"]["excluded_region_fingerprint"]

    first = excluded([0, 1, 2], predicted)
    assert first == excluded([1, 0, 2], predicted[[1, 0, 2]])
    assert first != excluded([0, 1, 2], predicted[[1, 0, 2]])


# ---------------------------------------------------------------- the values that are scored


class _Model(torch.nn.Module):
    """Log counts that are a fixed function of the sequence: one per task."""

    def forward(self, x: torch.Tensor) -> ProfileCountOutput:
        log_counts = torch.stack(
            [x[:, task].sum(dim=-1) * (task + 1) for task in range(len(TASKS))], dim=1
        )
        return ProfileCountOutput(
            logits=torch.zeros(len(x), len(TASKS), 8), log_counts=log_counts
        )


def _batches() -> list[dict[str, torch.Tensor]]:
    generator = torch.Generator().manual_seed(0)
    return [
        {
            "inputs": torch.rand(4, 4, 16, generator=generator),
            "targets": torch.rand(4, len(TASKS), 8, generator=generator) * 10,
        }
        for _ in range(3)
    ]


@pytest.mark.parametrize("includes_pseudocount", [True, False])
def test_both_sides_are_in_the_log_count_space_of_the_run(includes_pseudocount: bool):
    """Log counts of an MSE-family run already are ``log(count + pseudocount)``; those of
    a Poisson run are ``log(count)`` and get the pseudocount in linear space."""
    batches = _batches()
    predicted, counts = collect_log_counts(
        _Model(),
        Quantity("log_counts"),
        batches,
        torch.device("cpu"),
        pseudocount=2.0,
        includes_pseudocount=includes_pseudocount,
        log1p_targets=False,
    )
    inputs = torch.cat([batch["inputs"] for batch in batches])
    raw = _Model()(inputs).log_counts
    expected = raw if includes_pseudocount else torch.log(torch.exp(raw) + 2.0)
    assert predicted.shape == counts.shape == (12, len(TASKS))
    np.testing.assert_allclose(predicted, expected.numpy(), rtol=1e-5)
    np.testing.assert_allclose(
        counts,
        torch.cat([batch["targets"] for batch in batches]).sum(dim=-1).numpy(),
        rtol=1e-5,
    )


def test_log1p_targets_are_counted_as_counts():
    batches = _batches()
    logged = [
        {"inputs": batch["inputs"], "targets": torch.log1p(batch["targets"])}
        for batch in batches
    ]
    arguments = {
        "pseudocount": 1.0,
        "includes_pseudocount": True,
        "log1p_targets": False,
    }
    device = torch.device("cpu")
    _, counts = collect_log_counts(
        _Model(), Quantity("log_counts"), batches, device, **arguments
    )
    _, from_logged = collect_log_counts(
        _Model(),
        Quantity("log_counts"),
        logged,
        device,
        **{**arguments, "log1p_targets": True},
    )
    np.testing.assert_allclose(from_logged, counts, rtol=1e-4)


# ---------------------------------------------------------------- the command line


def test_the_parser_names_the_run_the_fold_and_the_bases(
    capsys: pytest.CaptureFixture[str],
):
    args = build_parser().parse_args(
        ["--run-dir", "runs/x", "--basis", "absolute", "pairwise", "--split", "val"]
    )
    assert args.run_dir == Path("runs/x")
    assert (args.basis, args.split, args.branch) == (
        ["absolute", "pairwise"],
        "val",
        "total",
    )
    assert build_parser().parse_args(["runs/x"]).basis is None
    for refused, message in (
        (["runs/x", "--quantity", "profile_shape"], "invalid choice"),
        (["runs/x", "--pseudocount", "0"], "--pseudocount must be positive"),
        (
            ["runs/x", "--output", "one.json", "--metrics-output", "one.json"],
            "different files",
        ),
        (["runs/x", "--window-start", "3"], "unrecognized arguments"),
    ):
        with pytest.raises(SystemExit):
            build_parser().parse_args(refused)
        assert message in capsys.readouterr().err
