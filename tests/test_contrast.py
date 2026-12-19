"""Tests for cerberus.contrast.ContrastBasis and the legacy helpers that now call it."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from cerberus import ContrastBasis
from cerberus.contrast import one_vs_rest_exact, pair_basis, standard_basis
from cerberus.interpret import (
    ContrastReadout,
    ReadoutMode,
    WeightedReadout,
    readout_weights,
)
from cerberus.layers import one_vs_rest_contrast

CELLS = ("B", "CD14", "CD16", "CD4", "CytoT", "DC", "NK")
LYMPHOID, MYELOID = ("B", "CD4", "CytoT", "NK"), ("DC", "CD14", "CD16")
SPLITS = (
    ("lymphoid_vs_myeloid", LYMPHOID, MYELOID),
    ("DC_vs_monocyte", ("DC",), ("CD14", "CD16")),
    ("B_vs_TNK", ("B",), ("CD4", "CytoT", "NK")),
    ("CD4_vs_CytoTNK", ("CD4",), ("CytoT", "NK")),
    ("CytoT_vs_NK", ("CytoT",), ("NK",)),
    ("CD14_vs_CD16", ("CD14",), ("CD16",)),
)


def legacy_ovr(values: torch.Tensor) -> torch.Tensor:
    """cerberus.layers.one_vs_rest_contrast as it was before cerberus.contrast."""
    other_mean = (values.sum(dim=-1, keepdim=True) - values) / (values.shape[-1] - 1)
    return values - other_mean


def legacy_readout_weights(target: int, n_tasks: int, mode: str) -> np.ndarray:
    """cerberus.interpret.readout_weights as it was before cerberus.contrast."""
    weights = np.zeros(n_tasks, dtype=np.float32)
    if mode == "mean_ovr":
        weights.fill(-1 / (n_tasks - 1))
    weights[target] = 1
    return weights


def random_values(*shape: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape)


# --------------------------------------------------------------------------- constructors


def test_absolute_is_identity_with_task_names():
    basis = ContrastBasis.absolute(CELLS)
    assert basis.kind == "absolute" and basis.names == CELLS and basis.tasks == CELLS
    np.testing.assert_array_equal(basis.weights, np.eye(7))
    assert basis.is_orthonormal()


def test_integer_tasks_are_numbered():
    assert ContrastBasis.absolute(3).tasks == ("0", "1", "2")


def test_one_vs_rest_rows():
    basis = ContrastBasis.one_vs_rest(CELLS)
    assert basis.names[0] == "B_vs_rest" and basis.weights.shape == (7, 7)
    np.testing.assert_allclose(
        basis.row("CD14_vs_rest"), [-1 / 6, 1, -1 / 6, -1 / 6, -1 / 6, -1 / 6, -1 / 6]
    )
    np.testing.assert_allclose(basis.weights.sum(1), 0, atol=1e-15)
    assert not basis.is_orthonormal()


def test_pairwise_default_and_given_pairs():
    all_pairs = ContrastBasis.pairwise(CELLS)
    assert all_pairs.n_rows == 21 and all_pairs.names[0] == "B_minus_CD14"
    one = ContrastBasis.pairwise(CELLS, [("CD14", "CD16")])
    np.testing.assert_array_equal(one.weights, [[0, 1, -1, 0, 0, 0, 0]])
    assert one.info["pairs"] == [["CD14", "CD16"]]


def test_lineage_of_a_binary_tree_is_orthonormal_ilr():
    basis = ContrastBasis.lineage(CELLS, SPLITS)
    assert basis.names == ("shared",) + tuple(s[0] for s in SPLITS)
    assert basis.is_orthonormal(atol=1e-12)
    np.testing.assert_allclose(basis.row("shared"), np.full(7, 1 / math.sqrt(7)))
    row = basis.row("lymphoid_vs_myeloid")
    r, s = 4, 3
    for i, cell in enumerate(CELLS):
        expected = (
            math.sqrt(s / (r * (r + s)))
            if cell in LYMPHOID
            else -math.sqrt(r / (s * (r + s)))
        )
        assert row[i] == pytest.approx(expected)
    # A balance is sqrt(rs/(r+s)) * (mean(left) - mean(right)).
    values = random_values(5, 7)
    lymph = values[:, [CELLS.index(c) for c in LYMPHOID]].mean(1)
    myelo = values[:, [CELLS.index(c) for c in MYELOID]].mean(1)
    np.testing.assert_allclose(
        basis.project(values)[:, 1], math.sqrt(12 / 7) * (lymph - myelo)
    )


@pytest.mark.parametrize(
    "splits, message",
    [
        ([("bad", ("B",), ())], "both sides"),
        ([("bad", ("B",), ("X",))], "unknown tasks"),
        ([("bad", ("B", "B"), ("NK",))], "repeats a task"),
        ([("bad", ("B",), ("B", "NK"))], "repeats a task"),
    ],
)
def test_lineage_rejects_bad_splits(splits: list, message: str):
    with pytest.raises(ValueError, match=message):
        ContrastBasis.lineage(CELLS, splits)


def test_lineage_without_shared_row():
    basis = ContrastBasis.lineage(CELLS, SPLITS[:2], shared=False)
    assert basis.names == ("lymphoid_vs_myeloid", "DC_vs_monocyte")


def test_pca_matches_svd_and_orders_by_variance():
    rng = np.random.default_rng(1)
    values = rng.normal(size=(500, 7)) @ rng.normal(size=(7, 7))
    basis = ContrastBasis.pca(CELLS, values)
    assert basis.kind == "pca" and basis.names[0] == "pc1"
    assert basis.is_orthonormal(atol=1e-10)
    assert sum(basis.info["explained"]) == pytest.approx(1)
    assert basis.info["n_fit"] == 500
    variances = basis.project(values - values.mean(0)).var(0)
    assert np.all(np.diff(variances) <= 1e-9)
    for row in basis.weights:  # sign convention: largest-magnitude entry positive
        assert row[np.abs(row).argmax()] > 0
    _, _, vt = np.linalg.svd(values - values.mean(0), full_matrices=False)
    np.testing.assert_allclose(np.abs(basis.weights), np.abs(vt), atol=1e-10)


def test_pca_n_components_and_validation():
    values = random_values(50, 7)
    assert ContrastBasis.pca(CELLS, values, n_components=3).n_rows == 3
    with pytest.raises(ValueError, match="n_components"):
        ContrastBasis.pca(CELLS, values, n_components=8)
    with pytest.raises(ValueError, match=r"\(N, 7\)"):
        ContrastBasis.pca(CELLS, values[:, :6])


def test_from_rows_by_mapping_and_vector():
    basis = ContrastBasis.from_rows(
        ("Mono-R", "Mono-S", "NK-R", "NK-S"),
        {"Mono_S_minus_R": {"Mono-S": 1, "Mono-R": -1}, "NK_S_minus_R": [0, 0, -1, 1]},
    )
    np.testing.assert_array_equal(basis.weights, [[-1, 1, 0, 0], [0, 0, -1, 1]])
    assert basis.kind == "custom"
    with pytest.raises(ValueError, match="unknown tasks"):
        ContrastBasis.from_rows(("a", "b"), {"r": {"c": 1}})
    with pytest.raises(ValueError, match="needs 2 weights"):
        ContrastBasis.from_rows(("a", "b"), {"r": [1, 0, 0]})


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (
            dict(tasks=("a", "b"), names=("r",), weights=np.ones((1, 3))),
            "does not match",
        ),
        (dict(tasks=("a", "b"), names=("r", "r"), weights=np.ones((2, 2))), "unique"),
        (dict(tasks=("a", "a"), names=("r",), weights=np.ones((1, 2))), "unique"),
        (
            dict(tasks=("a", "b"), names=("r",), weights=np.array([[1, np.nan]])),
            "finite",
        ),
        (
            dict(tasks=("a", "b"), names=("r",), weights=np.ones((1, 2)), kind="other"),
            "Unknown kind",
        ),
    ],
)
def test_validation(kwargs: dict[str, Any], message: str):
    with pytest.raises(ValueError, match=message):
        ContrastBasis(**kwargs)


def test_weights_are_a_read_only_copy():
    source = np.eye(2)
    basis = ContrastBasis(("a", "b"), ("x", "y"), source)
    source[0, 0] = 5
    assert basis.weights[0, 0] == 1
    with pytest.raises(ValueError):
        basis.weights[0, 0] = 2
    basis.row("x")[0] = 9  # row() returns a copy
    assert basis.weights[0, 0] == 1


# --------------------------------------------------------------------------- project


@pytest.mark.parametrize(
    "basis",
    [
        ContrastBasis.absolute(CELLS),
        ContrastBasis.one_vs_rest(CELLS),
        ContrastBasis.pairwise(CELLS),
        ContrastBasis.lineage(CELLS, SPLITS),
        ContrastBasis.pca(CELLS, random_values(40, 7, seed=3)),
        ContrastBasis.from_rows(CELLS, {"r": random_values(7, seed=4)}),
    ],
    ids=lambda b: b.kind,
)
def test_project_equals_the_weight_matrix_product(basis: ContrastBasis):
    values = random_values(6, 7, seed=5)
    np.testing.assert_allclose(
        basis.project(values), values @ basis.weights.T, atol=1e-12
    )
    tensor = torch.tensor(values, dtype=torch.float64)
    torch.testing.assert_close(
        basis.project(tensor), tensor @ torch.tensor(basis.weights).T
    )


def test_project_on_another_axis_and_batch_shapes():
    basis = ContrastBasis.lineage(CELLS, SPLITS)
    values = random_values(4, 7, 9)  # (B, T, L)
    out = basis.project(values, axis=1)
    assert out.shape == (4, 7, 9)
    np.testing.assert_allclose(out[:, :, 2], basis.project(values[:, :, 2]))
    pairs = ContrastBasis.pairwise(CELLS)
    assert pairs.project(values, axis=1).shape == (4, 21, 9)


def test_project_keeps_dtype_and_gradient():
    basis = ContrastBasis.lineage(CELLS, SPLITS)
    x = torch.randn(3, 7, dtype=torch.float32, requires_grad=True)
    out = basis.project(x)
    assert out.dtype == torch.float32 and out.shape == (3, 7)
    out[:, 1].sum().backward()
    assert x.grad is not None
    torch.testing.assert_close(
        x.grad[0], torch.tensor(basis.row("lymphoid_vs_myeloid"), dtype=torch.float32)
    )
    assert basis.project(np.ones((2, 7), dtype=np.float32)).dtype == np.float32
    assert basis.project(np.ones((2, 7), dtype=np.int64)).dtype == np.float64


def test_absolute_projection_is_a_copy():
    values = np.zeros((2, 3))
    ContrastBasis.absolute(3).project(values)[0, 0] = 1
    assert values[0, 0] == 0


def test_project_rejects_wrong_task_count():
    with pytest.raises(ValueError, match="7 tasks"):
        ContrastBasis.absolute(CELLS).project(np.zeros((2, 6)))


# --------------------------------------------------------------------------- legacy helpers


@pytest.mark.parametrize("n_tasks", [2, 3, 7, 22])
def test_one_vs_rest_contrast_is_bit_identical_to_before(n_tasks: int):
    values = torch.randn(64, n_tasks, generator=torch.Generator().manual_seed(n_tasks))
    assert torch.equal(one_vs_rest_contrast(values), legacy_ovr(values))
    assert torch.equal(
        ContrastBasis.one_vs_rest(n_tasks).project(values), legacy_ovr(values)
    )
    numpy_values = (
        values.numpy()
    )  # same formula in numpy (numpy and torch sum in different orders)
    expected = numpy_values - (numpy_values.sum(-1, keepdims=True) - numpy_values) / (
        n_tasks - 1
    )
    np.testing.assert_array_equal(one_vs_rest_exact(numpy_values), expected)


def test_one_vs_rest_contrast_keeps_its_error():
    with pytest.raises(
        ValueError, match="one_vs_rest_contrast requires at least two tasks"
    ):
        one_vs_rest_contrast(torch.zeros(3, 1))


@pytest.mark.parametrize("mode", ["absolute", "mean_ovr"])
@pytest.mark.parametrize("n_tasks", [2, 7, 14])
def test_readout_weights_are_identical_to_before(mode: ReadoutMode, n_tasks: int):
    for target in range(n_tasks):
        new = readout_weights(target, n_tasks, mode)
        assert new.dtype == np.float32
        np.testing.assert_array_equal(
            new, legacy_readout_weights(target, n_tasks, mode)
        )


def test_standard_basis_is_cached_and_limited():
    assert standard_basis("one_vs_rest", 7) is standard_basis("one_vs_rest", 7)
    with pytest.raises(ValueError, match="supports"):
        standard_basis("pca", 7)


class _Linear(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(4 * 10, 7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x.flatten(1))


def test_contrast_readout_matches_weighted_readout_rows():
    torch.manual_seed(0)
    readout = _Linear()
    basis = ContrastBasis.lineage(CELLS, SPLITS)
    x = torch.randn(5, 4, 10)
    all_rows = ContrastReadout(readout, basis)(x)
    assert all_rows.shape == (5, 7)
    for k, name in enumerate(basis.names):
        torch.testing.assert_close(
            all_rows[:, k], WeightedReadout(readout, basis.row(name))(x)
        )


def test_project_log_is_the_projection_of_the_logs():
    values = np.abs(random_values(6, 7, seed=8)) + 0.5
    for basis in (
        ContrastBasis.absolute(CELLS),
        ContrastBasis.one_vs_rest(CELLS),
        ContrastBasis.lineage(CELLS, SPLITS),
    ):
        np.testing.assert_array_equal(
            basis.project_log(values), basis.project(np.log(values))
        )
        tensor = torch.tensor(values, dtype=torch.float32)
        torch.testing.assert_close(
            basis.project_log(tensor),
            basis.project(torch.log(tensor)),
            rtol=0,
            atol=0,
        )


def test_project_log_of_a_pairwise_basis_is_the_log_of_the_ratio():
    basis = ContrastBasis.pairwise(CELLS, [("NK", "B"), ("CD14", "CD16")])
    values = np.abs(random_values(6, 7, seed=9)) + 0.5
    expected = np.log(values[:, [6, 1]] / values[:, [0, 2]])
    np.testing.assert_array_equal(basis.project_log(values), expected)
    np.testing.assert_allclose(basis.project_log(values), basis.project(np.log(values)))
    tensor = torch.tensor(values.T.copy(), dtype=torch.float32, requires_grad=True)
    out = basis.project_log(tensor, axis=0)
    assert out.shape == (2, 6) and out.dtype == torch.float32
    torch.testing.assert_close(
        out, torch.log(tensor[[6, 1]] / tensor[[0, 2]]), rtol=0, atol=0
    )
    out.sum().backward()
    assert tensor.grad is not None and tensor.grad[[3, 4, 5]].abs().sum() == 0
    with pytest.raises(ValueError, match="basis has 7 tasks"):
        basis.project_log(values[:, :5])


def test_pair_basis_is_the_cached_delta_between_two_channels():
    basis = pair_basis(5, 1, 3)
    assert basis is pair_basis(5, 1, 3) and basis.kind == "pairwise"
    np.testing.assert_array_equal(basis.weights, [[0.0, -1.0, 0.0, 1.0, 0.0]])
    values = torch.tensor(random_values(4, 5, seed=10), dtype=torch.float32)
    torch.testing.assert_close(
        basis.project(values)[:, 0], values[:, 3] - values[:, 1], rtol=0, atol=0
    )
    with pytest.raises(ValueError, match="out of range"):
        pair_basis(5, 1, 5)
    with pytest.raises(ValueError, match="two different tasks"):
        pair_basis(5, 2, 2)


def test_edit_panel_mean_ovr_drop_is_a_one_vs_rest_row():
    """selectivity_metrics now reads mean_ovr_drop from the basis; it used ``rest.mean()``."""
    from cerberus.interpret import selectivity_metrics

    drops = random_values(20, 7, seed=11)
    for drop in drops:
        for target in range(7):
            metrics = selectivity_metrics(drop, target)
            legacy = drop[target] - np.delete(drop, target).mean()
            assert metrics["mean_ovr_drop"] == pytest.approx(legacy, rel=0, abs=1e-14)
            assert metrics["mean_ovr_drop"] == pytest.approx(
                metrics["target_log_drop"] - metrics["mean_rest_log_drop"], abs=1e-14
            )


# --------------------------------------------------------------------------- persistence


def test_save_and_load_round_trip(tmp_path: Path):
    basis = ContrastBasis.pca(CELLS, random_values(30, 7, seed=6), n_components=4)
    path = tmp_path / "basis.json"
    basis.save(path)
    loaded = ContrastBasis.load(path)
    assert (loaded.tasks, loaded.names, loaded.kind) == (
        basis.tasks,
        basis.names,
        "pca",
    )
    np.testing.assert_array_equal(loaded.weights, basis.weights)
    assert loaded.info["explained"] == basis.info["explained"]
    pairs = ContrastBasis.pairwise(CELLS, [("NK", "B")])
    restored = ContrastBasis.from_dict(pairs.to_dict())
    np.testing.assert_array_equal(restored.project(np.eye(7)), pairs.project(np.eye(7)))
    with pytest.raises(ValueError, match="schema"):
        ContrastBasis.from_dict({"schema": "other"})


def test_subset_keeps_rows_in_order():
    basis = ContrastBasis.lineage(CELLS, SPLITS)
    sub = basis.subset(["CytoT_vs_NK", "shared"])
    assert sub.names == ("CytoT_vs_NK", "shared") and sub.kind == "custom"
    np.testing.assert_array_equal(sub.weights[1], basis.row("shared"))
    with pytest.raises(KeyError):
        basis.subset(["missing"])


# --------------------------------------------------------------------------- by name


def assert_same_basis(basis: ContrastBasis, expected: ContrastBasis) -> None:
    assert (basis.tasks, basis.names, basis.kind) == (
        expected.tasks,
        expected.names,
        expected.kind,
    )
    np.testing.assert_array_equal(basis.weights, expected.weights)


def test_from_name_builds_the_kinds_that_a_name_defines():
    assert_same_basis(
        ContrastBasis.from_name("absolute", CELLS), ContrastBasis.absolute(CELLS)
    )
    assert_same_basis(
        ContrastBasis.from_name("one_vs_rest", CELLS), ContrastBasis.one_vs_rest(CELLS)
    )
    # Pairwise by name holds both orders of every pair, so either direction is a row.
    pairwise = ContrastBasis.from_name("pairwise", CELLS)
    assert pairwise.kind == "pairwise"
    assert len(pairwise.names) == len(CELLS) * (len(CELLS) - 1)
    np.testing.assert_array_equal(
        pairwise.row("CD14_minus_CD16"), -pairwise.row("CD16_minus_CD14")
    )
    np.testing.assert_array_equal(
        pairwise.row("CD14_minus_CD16"),
        ContrastBasis.pairwise(CELLS, [("CD14", "CD16")]).weights[0],
    )


def test_from_name_reads_a_saved_basis(tmp_path: Path):
    """A lineage, PCA or custom basis is named by the file it was saved to."""
    lineage = ContrastBasis.lineage(CELLS, SPLITS)
    path = tmp_path / "lineage.json"
    lineage.save(path)
    assert_same_basis(ContrastBasis.from_name(path, CELLS), lineage)
    assert_same_basis(ContrastBasis.from_name(str(path), list(CELLS)), lineage)

    # Its rows are weights by position: other tasks, or another order, are refused.
    with pytest.raises(ValueError, match="must be equal"):
        ContrastBasis.from_name(path, CELLS[::-1])
    with pytest.raises(ValueError, match="must be equal"):
        ContrastBasis.from_name(path, CELLS[:-1])


@pytest.mark.parametrize(
    "name, message",
    [
        ("lineage", "A lineage basis is not built from its name"),
        ("pca", "A pca basis is not built from its name"),
        ("custom", "A custom basis is not built from its name"),
        ("ovr", "Unknown basis 'ovr'"),
        ("missing/basis.json", "Unknown basis 'missing/basis.json'"),
    ],
)
def test_from_name_rejects_what_a_name_cannot_define(name: str, message: str):
    with pytest.raises(ValueError, match=message):
        ContrastBasis.from_name(name, CELLS)


def test_weighted_readout_refuses_values_of_another_width():
    """One shared count per sequence is not broadcast over the weights of seven tasks."""

    class SharedCount(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.sum(dim=(1, 2)).unsqueeze(-1)  # (B, 1)

    readout = WeightedReadout(SharedCount(), ContrastBasis.absolute(CELLS).row("NK"))
    with pytest.raises(ValueError, match=r"gives 1 value\(s\).*name 7 task\(s\)"):
        readout(torch.randn(2, 4, 10))
