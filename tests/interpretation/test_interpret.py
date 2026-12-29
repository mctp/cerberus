"""Tests for :mod:`cerberus.interpret` (estimators, checks and edit-panel metrics)."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from cerberus import interpret as ci
from cerberus.interpret.stats import _average_ranks
from cerberus.models import MultitaskChromBPNet

LENGTH = 1040  # central 1000 bp (50 windows of 20 bp) plus 20 bp flanks
LEFT = (LENGTH - 1000) // 2


def _one_hot(seed: int = 0, length: int = LENGTH) -> np.ndarray:
    bases = np.random.default_rng(seed).integers(4, size=length)
    return np.eye(4, dtype=np.float32)[bases].T.copy()


# ---------------------------------------------------------------------------
# Frozen copies of the PBMC interpretation benchmark (cerberus_developmental_
# experiments, tools/gse194028/seven_task/interpretation), used to check that
# the library reproduces it bit for bit.
# ---------------------------------------------------------------------------


def _reference_edit_bank(x, seed, n_windows=50, width=20, n_repeats=8):
    left = (x.shape[1] - 1000) // 2
    starts = left + np.arange(n_windows) * width
    rng = np.random.default_rng(seed)
    perms = np.stack([rng.permutation(width) for _ in range(n_repeats)])
    windows = np.repeat(x[None], n_windows * n_repeats, axis=0)
    for j, start in enumerate(starts):
        for r, perm in enumerate(perms):
            windows[j * n_repeats + r, :, start : start + width] = x[:, start + perm]
    positions = np.sort(rng.choice(np.arange(left, left + 1000), 32, replace=False))
    observed = x.argmax(0)
    alternatives = np.array([a for p in positions for a in range(4) if a != observed[p]])
    snvs = np.repeat(x[None], len(alternatives), axis=0)
    for j, (pos, alt) in enumerate(zip(np.repeat(positions, 3), alternatives, strict=True)):
        snvs[j, :, pos] = 0
        snvs[j, alt, pos] = 1
    return windows, snvs, starts, positions, alternatives


def _reference_references(x, n=25, seed=20260918):
    rng = np.random.default_rng(seed)
    length = x.shape[1]
    width = min(length, 2048)
    left = (length - width) // 2
    center = np.stack([rng.permutation(width) + left for _ in range(n)])
    flanks = np.r_[np.arange(left), np.arange(left + width, length)]
    references = []
    for permutation in center:
        ref = x.copy()
        ref[:, left : left + width] = x[:, permutation]
        if len(flanks):
            ref[:, flanks] = x[:, rng.permutation(flanks)]
        references.append(ref)
    return np.stack(references)


class _ReferenceBackend:
    def __init__(self, model, batch_size=32):
        self.model = model.eval()
        self.batch_size = batch_size

    def predict(self, values):
        outputs = []
        with torch.no_grad():
            for start in range(0, len(values), self.batch_size):
                x = torch.as_tensor(values[start : start + self.batch_size])
                outputs.append(self.model(x).float().cpu().numpy())
        return np.concatenate(outputs)

    def gradient(self, values, weights):
        x = torch.as_tensor(values).requires_grad_(True)
        w = torch.as_tensor(weights)
        score = (self.model(x) * w).sum()
        return torch.autograd.grad(score, x)[0].detach().float().cpu().numpy()


def _reference_integrate(backend, x, references, weights, steps=25, quadrature="trapezoid"):
    x = np.asarray(x, dtype=np.float32)
    references = np.asarray(references, dtype=np.float32)
    if quadrature == "trapezoid":
        alpha = np.linspace(0, 1, steps + 1, dtype=np.float32)
        integration_weights = np.full(steps + 1, 1 / steps, dtype=np.float32)
        integration_weights[[0, -1]] *= 0.5
    else:
        nodes, node_weights = np.polynomial.legendre.leggauss(steps)
        alpha = ((nodes + 1) / 2).astype(np.float32)
        integration_weights = (node_weights / 2).astype(np.float32)
    paths = references[:, None] + alpha[None, :, None, None] * (x[None, None] - references[:, None])
    paths = paths.reshape(-1, *x.shape)
    gradients = []
    for start in range(0, len(paths), backend.batch_size):
        gradients.append(backend.gradient(paths[start : start + backend.batch_size], weights))
    gradients = np.concatenate(gradients).reshape(len(references), len(alpha), *x.shape)
    per_reference = np.einsum("raij,a->rij", gradients, integration_weights)
    mean_gradient = per_reference.mean(axis=0)
    allocations = (per_reference * (x[None] - references)).mean(axis=0)
    reference_projection = (per_reference * references).sum(axis=1).mean(axis=0)
    hypothetical = mean_gradient - reference_projection[None]
    centered = mean_gradient - mean_gradient.mean(axis=0, keepdims=True)
    endpoints = backend.predict(np.concatenate([x[None], references])) @ weights
    difference = float(endpoints[0] - endpoints[1:].mean())
    residual = float(allocations.sum(dtype=np.float64) - difference)
    return dict(expected_ig=allocations, hypothetical_ig=hypothetical, path_centered=centered,
                mean_gradient=mean_gradient, difference=difference, residual=residual,
                relative_residual=abs(residual) / max(abs(difference), 1e-3))


# ---------------------------------------------------------------------------
# Toy readouts (B, 4, L) -> (B, T)
# ---------------------------------------------------------------------------


class _Linear(nn.Module):
    """Additive model: readout_t = sum(W_t * x)."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("tbl,nbl->nt", self.weight, x)


class _Saturating(_Linear):
    """``c * tanh(sum(W x) / c)``: the native sequence sits on the plateau."""

    def __init__(self, weight: torch.Tensor, scale: float) -> None:
        super().__init__(weight)
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * torch.tanh(super().forward(x) / self.scale)


class _Conv(nn.Module):
    """Small nonlinear model for numerical-identity checks."""

    def __init__(self, n_tasks: int = 3, activation: type[nn.Module] = nn.GELU) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.net = nn.Sequential(nn.Conv1d(4, 8, 7, padding=3), activation(), nn.Conv1d(8, n_tasks, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 5 * self.net(x).mean(-1)


class _ForwardOnly:
    """A backend with predictions only, like a model behind an API."""

    def __init__(self, model: nn.Module, batch_size: int = 32) -> None:
        self._backend = _ReferenceBackend(model, batch_size)
        self.batch_size = batch_size

    def predict(self, values):
        return self._backend.predict(values)


def _motif_weights(x: np.ndarray, windows_per_task: list[list[int]], strength: float) -> torch.Tensor:
    """Weight on the observed base at every position of the given windows."""
    weight = np.zeros((len(windows_per_task), *x.shape), dtype=np.float32)
    for t, windows in enumerate(windows_per_task):
        for j in windows:
            sl = slice(LEFT + 20 * j, LEFT + 20 * (j + 1))
            weight[t, :, sl] = strength * x[:, sl]
    return torch.as_tensor(weight)


def _backend(model: nn.Module) -> ci.ReadoutBackend:
    return ci.ReadoutBackend(model, device="cpu", batch_size=32)


# ---------------------------------------------------------------------------
# Readout weights and edit bank
# ---------------------------------------------------------------------------


def test_readout_weights():
    np.testing.assert_array_equal(ci.readout_weights(1, 3), [0, 1, 0])
    np.testing.assert_allclose(ci.readout_weights(1, 3, "mean_ovr"), [-0.5, 1, -0.5])
    assert ci.readout_weights(0, 7, "mean_ovr").dtype == np.float32
    with pytest.raises(ValueError, match="two conditions"):
        ci.readout_weights(0, 1, "mean_ovr")
    with pytest.raises(ValueError, match="out of range"):
        ci.readout_weights(3, 3)
    with pytest.raises(ValueError, match="Unknown readout mode"):
        ci.readout_weights(0, 3, "pairwise")  # type: ignore[arg-type]


def test_edit_bank_reproduces_benchmark():
    x = _one_hot(1, 2114)
    bank = ci.make_edit_bank(x, 20260930 + 15)
    windows, snvs, starts, positions, alternatives = _reference_edit_bank(x, 20260930 + 15)
    assert np.array_equal(bank.windows, windows) and np.array_equal(bank.snvs, snvs)
    assert np.array_equal(bank.window_starts, starts) and bank.window_starts[0] == 557
    assert np.array_equal(bank.snv_positions, positions)
    assert np.array_equal(bank.snv_alternatives, alternatives)
    assert bank.n_windows == 50 and bank.windows.shape == (400, 4, 2114) and bank.snvs.shape == (96, 4, 2114)


def test_edit_bank_shuffles_only_its_window_and_keeps_composition():
    x = _one_hot(2)
    bank = ci.make_edit_bank(x, 7)
    for j, start in enumerate(bank.window_starts):
        for r in range(bank.n_repeats):
            edited = bank.windows[j * bank.n_repeats + r]
            outside = np.ones(LENGTH, bool)
            outside[start : start + 20] = False
            assert np.array_equal(edited[:, outside], x[:, outside])
            np.testing.assert_array_equal(edited[:, start : start + 20].sum(1), x[:, start : start + 20].sum(1))
    changed = (bank.snvs != x[None]).any(1).sum(1)
    assert np.all(changed == 1)
    assert np.all(bank.snvs.sum(1) == 1)
    assert np.array_equal(ci.make_edit_bank(x, 7).windows, bank.windows)
    assert not np.array_equal(ci.make_edit_bank(x, 8).windows, bank.windows)


def test_edit_bank_rejects_undefined_bases_and_bad_tiling():
    x = _one_hot(3)
    x[:, 5] = 0
    with pytest.raises(ValueError, match="A/C/G/T"):
        ci.make_edit_bank(x, 0)
    with pytest.raises(ValueError, match="multiple of width"):
        ci.make_edit_bank(_one_hot(3), 0, width=30)


def test_random_window_is_seeded():
    assert ci.random_window(20260930 + 15, 50) == int(np.random.default_rng(20260930 + 15 + 31).integers(50))


# ---------------------------------------------------------------------------
# Expected IG
# ---------------------------------------------------------------------------


def test_shuffled_references_reproduce_benchmark():
    x = _one_hot(4, 2114)
    refs = ci.shuffled_references(x, 5, seed=11)
    assert np.array_equal(refs, _reference_references(x, 5, seed=11))
    np.testing.assert_array_equal(refs.sum(2), np.repeat(x.sum(1)[None], 5, 0))


@pytest.mark.parametrize("quadrature,steps", [("trapezoid", 8), ("gausslegendre", 6)])
def test_backend_expected_ig_is_bit_identical_to_benchmark(quadrature, steps):
    model = _Conv()
    x = _one_hot(5, 200)
    refs = ci.shuffled_references(x, 3, seed=1)
    weights = ci.readout_weights(0, 3, "mean_ovr")
    result = ci.expected_integrated_gradients(_backend(model), x, refs, weights, steps, quadrature, engine="backend")
    expected = _reference_integrate(_ReferenceBackend(model), x, refs, weights, steps, quadrature)
    for key, value in expected.items():
        assert np.array_equal(getattr(result, key), value), key
    assert result.engine == "backend"


@pytest.mark.parametrize("quadrature,steps", [("trapezoid", 1), ("trapezoid", 8), ("gausslegendre", 6)])
@pytest.mark.parametrize("batch_size", [2, 32])
def test_captum_expected_ig_matches_backend(quadrature, steps, batch_size):
    """Captum and the backend implementation agree for the same nodes and references."""
    captum = pytest.importorskip("captum")
    model = _Conv()
    x = _one_hot(5, 200)
    refs = ci.shuffled_references(x, 5, seed=1)
    weights = ci.readout_weights(0, 3, "mean_ovr")
    backend = ci.ReadoutBackend(model, device="cpu", batch_size=batch_size)
    captum_result = ci.expected_integrated_gradients(backend, x, refs, weights, steps, quadrature, engine="captum")
    own = ci.expected_integrated_gradients(backend, x, refs, weights, steps, quadrature, engine="backend")
    assert captum_result.engine == f"captum {captum.__version__}"
    for key in ("expected_ig", "hypothetical_ig", "path_centered", "mean_gradient"):
        reference = getattr(own, key)
        np.testing.assert_allclose(getattr(captum_result, key), reference, rtol=0, atol=1e-5 * np.abs(reference).max())
    assert captum_result.difference == own.difference
    assert captum_result.residual == pytest.approx(own.residual, abs=1e-5 * abs(own.difference))


def test_captum_trapezoid_weights_still_need_rescaling():
    """Captum's trapezoid weights sum to (n - 1)/n; the captum engine rescales by n/(n - 1).

    If a Captum release fixes the weights, this test fails and the rescaling
    in ``_captum_path_integrals`` must be removed.
    """
    pytest.importorskip("captum")
    from captum.attr._utils.approximation_methods import approximation_parameters

    step_sizes, alphas = approximation_parameters("riemann_trapezoid")
    for n in (2, 9, 101):
        assert sum(step_sizes(n)) == pytest.approx((n - 1) / n)
        np.testing.assert_allclose(alphas(n), np.linspace(0, 1, n), atol=1e-7)


def test_expected_ig_engine_selection():
    pytest.importorskip("captum")
    model = _Conv()
    x = _one_hot(5, 200)
    refs = ci.shuffled_references(x, 2, seed=1)
    weights = ci.readout_weights(0, 3)
    assert ci.expected_integrated_gradients(_backend(model), x, refs, weights, 2).engine.startswith("captum")
    numpy_backend = _ReferenceBackend(model)
    assert ci.expected_integrated_gradients(numpy_backend, x, refs, weights, 2).engine == "backend"
    with pytest.raises(TypeError, match="ReadoutBackend"):
        ci.expected_integrated_gradients(numpy_backend, x, refs, weights, 2, engine="captum")
    with pytest.raises(TypeError, match="no gradient"):
        ci.expected_integrated_gradients(_ForwardOnly(model), x, refs, weights, 2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown engine"):
        ci.expected_integrated_gradients(numpy_backend, x, refs, weights, 2, engine="jax")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown quadrature"):
        ci.expected_integrated_gradients(numpy_backend, x, refs, weights, 2, "simpson")  # type: ignore[arg-type]


def test_expected_ig_is_exact_for_an_additive_model():
    pytest.importorskip("captum")
    x = _one_hot(6, 200)
    weight = torch.randn(2, 4, 200, generator=torch.Generator().manual_seed(0))
    refs = ci.shuffled_references(x, 4, seed=2)
    result = ci.expected_integrated_gradients(_backend(_Linear(weight)), x, refs, ci.readout_weights(1, 2), steps=2)
    w = weight[1].numpy()
    np.testing.assert_allclose(result.expected_ig, (w * (x[None] - refs)).mean(0), atol=1e-6)
    assert result.relative_residual < 1e-5
    # The observed-base projection of the hypothetical scores is the allocation.
    np.testing.assert_allclose((result.hypothetical_ig * x).sum(0), result.expected_ig.sum(0), atol=1e-5)
    np.testing.assert_allclose(result.mean_gradient, w, atol=1e-6)


# ---------------------------------------------------------------------------
# Per-locus metrics
# ---------------------------------------------------------------------------


def test_selectivity_metrics():
    m = ci.selectivity_metrics(np.array([0.5, 0.1, 0.2]), 0)
    assert m["preferential_drop_10pct"] == 1.0
    assert m["worst_rest_margin"] == pytest.approx(0.3)
    assert m["mean_ovr_drop"] == pytest.approx(0.35)
    assert m["target_fraction_drop"] == pytest.approx(1 - np.exp(-0.5))
    # Below the 10% threshold, or another condition drops more: not preferential.
    assert ci.selectivity_metrics(np.array([0.05, 0.0, 0.0]), 0)["preferential_drop_10pct"] == 0.0
    shared = ci.selectivity_metrics(np.array([0.5, 0.6]), 0)
    assert shared["preferential_drop_10pct"] == 0.0 and shared["worst_rest_margin"] == pytest.approx(-0.1)
    single = ci.selectivity_metrics(np.array([0.4]), 0)
    assert single["target_log_drop"] == pytest.approx(0.4) and np.isnan(single["worst_rest_margin"])


def test_percentile_counts_ties_half():
    assert ci.percentile(2.0, np.array([1.0, 2.0, 3.0, 2.0])) == pytest.approx(0.5)


def test_correlation_ranks_ties_like_scipy():
    np.testing.assert_array_equal(_average_ranks(np.array([10.0, 20.0, 20.0, 5.0])), [2, 3.5, 3.5, 1])
    assert ci.correlation([1, 2, 3, 4], [1, 4, 9, 16], rank=True) == pytest.approx(1.0)
    assert np.isnan(ci.correlation([1, 1, 1], [1, 2, 3]))


def test_additive_model_has_exact_taylor_fidelity():
    x = _one_hot(7)
    weight = torch.randn(2, 4, LENGTH, generator=torch.Generator().manual_seed(1)) * 0.1
    backend = _backend(_Linear(weight))
    bank = ci.make_edit_bank(x, 3)
    responses = ci.score_locus(backend, x, bank)
    weights = ci.readout_weights(0, 2, "mean_ovr")
    additivity = ci.window_taylor_additivity(responses, bank, weights)
    assert additivity["window_taylor_slope"] == pytest.approx(1.0, abs=1e-4)
    assert additivity["window_taylor_spearman"] == pytest.approx(1.0, abs=1e-6)
    assert additivity["top5_taylor_fraction"] == pytest.approx(1.0, abs=1e-4)
    snv = ci.snv_taylor_metrics(responses, bank, weights)
    assert snv["snv_taylor_pearson"] == pytest.approx(1.0, abs=1e-6)
    assert snv["snv_taylor_nmse"] < 1e-8


def test_saturating_model_underestimates_window_effects():
    """On a plateau the native gradient sees little of a motif's effect: slope < 1."""
    x = _one_hot(8)
    weight = _motif_weights(x, [[5, 20, 35]], strength=0.15)  # 3 motifs x 3.0 at native
    backend = _backend(_Saturating(weight, scale=2.0))
    bank = ci.make_edit_bank(x, 4)
    responses = ci.score_locus(backend, x, bank)
    weights = ci.readout_weights(0, 1)
    additivity = ci.window_taylor_additivity(responses, bank, weights)
    assert 0 < additivity["window_taylor_slope"] < 0.5
    assert 0 < additivity["top5_taylor_fraction"] < 0.5
    # Single SNVs are still ranked well: one-base linearity holds.
    assert ci.snv_taylor_metrics(responses, bank, weights)["snv_taylor_spearman"] > 0.9
    linear = ci.score_locus(_backend(_Linear(weight)), x, bank)
    assert ci.window_taylor_additivity(linear, bank, weights)["window_taylor_slope"] == pytest.approx(1.0, abs=1e-4)


def test_selective_window_is_found_by_every_method():
    """Task 0 depends on window 10 only, task 1 on window 30: a selective locus."""
    pytest.importorskip("captum")
    x = _one_hot(9)
    weight = _motif_weights(x, [[10], [30]], strength=0.1)
    backend = _backend(_Linear(weight))
    rows = ci.interpret_locus(backend, x, target=0, seed=5, steps=4, n_references=3, metadata={"locus": 9})
    methods = {(r["mode"], r["method"]) for r in rows}
    assert methods == {(m, k) for m in ci.READOUT_MODES
                       for k in ("input_gradient", "occlusion", "random", "expected_ig", "path_gradient")}
    for row in rows:
        assert row["locus"] == 9 and row["target"] == 0
        if row["method"] != "random":
            assert row["window"] == 10, row
            assert row["preferential_drop_10pct"] == 1.0
            assert row["worst_rest_margin"] > 0.1
            assert row["heldout_window_percentile"] > 0.95
    gradient = next(r for r in rows if r["method"] == "input_gradient" and r["mode"] == "mean_ovr")
    assert gradient["window_taylor_slope"] == pytest.approx(1.0, abs=1e-4)
    eig_row = next(r for r in rows if r["method"] == "expected_ig")
    assert eig_row["scaled_ig_residual"] < 1e-5 and eig_row["ig_engine"].startswith("captum")


def test_shared_window_is_not_preferential():
    """When the attributed window drives every condition, the drop is not selective."""
    x = _one_hot(10)
    weight = _motif_weights(x, [[10], [10]], strength=0.1)
    weight[1] *= 1.2
    responses = ci.score_locus(_backend(_Linear(weight)), x, bank := ci.make_edit_bank(x, 6))
    rows = ci.evaluate_locus(responses, bank, 0, "absolute", control_window=0)
    occlusion = next(r for r in rows if r["method"] == "occlusion")
    assert occlusion["window"] == 10
    assert occlusion["preferential_drop_10pct"] == 0.0 and occlusion["worst_rest_margin"] < 0


def test_evaluate_locus_rejects_reserved_attribution_names():
    x = _one_hot(11)
    bank = ci.make_edit_bank(x, 0)
    responses = ci.score_locus(_backend(_Conv(2)), x, bank)
    with pytest.raises(ValueError, match="reserved"):
        ci.evaluate_locus(responses, bank, 0, "absolute", 0, {"occlusion": np.zeros_like(x)})


def test_window_log_drops_split():
    x = _one_hot(12)
    bank = ci.make_edit_bank(x, 0)
    responses = ci.score_locus(_backend(_Conv(2)), x, bank)
    selection, evaluation = ci.window_log_drops(responses)
    drop = responses.wt.astype(float) - responses.window_pred.astype(float)
    np.testing.assert_allclose(selection, drop[:, :4].mean(1))
    np.testing.assert_allclose(evaluation, drop[:, 4:].mean(1))
    with pytest.raises(ValueError, match="n_select"):
        ci.window_log_drops(responses, n_select=8)


def test_log_counts_readout_branches():
    model = MultitaskChromBPNet(
        input_len=2114, output_len=1000, output_channels=["a", "b"],
        accessibility_cls="cerberus.models.pomeranian.Pomeranian",
        accessibility_args={"filters": 8},
        bias_args={"filters": 4, "n_dilated_layers": 1},
    ).eval()
    x = torch.randn(2, 4, 2114)
    with torch.no_grad():
        torch.testing.assert_close(ci.LogCountsReadout(model)(x), model(x).log_counts)
        torch.testing.assert_close(ci.LogCountsReadout(model, "accessibility")(x), model.accessibility_log_counts(x))
    with pytest.raises(ValueError, match="no accessibility branch"):
        ci.LogCountsReadout(model.accessibility_model, "accessibility")
    backend = ci.ReadoutBackend(ci.LogCountsReadout(model, "accessibility"))
    assert backend.device == torch.device("cpu")
    assert backend.jacobian(_one_hot(0, 2114), 2).shape == (2, 4, 2114)


# ---------------------------------------------------------------------------
# Across loci
# ---------------------------------------------------------------------------


def test_block_bootstrap_mean_is_deterministic_and_drops_nan():
    values = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0])
    blocks = np.array(["a", "a", "b", "b", "c", "c"])
    result = ci.block_bootstrap_mean(values, blocks)
    assert result["mean"] == pytest.approx(3.6) and result["n"] == 5 and result["n_blocks"] == 3
    assert result["low"] <= result["mean"] <= result["high"]
    assert ci.block_bootstrap_mean(values, blocks) == result
    assert np.isnan(ci.block_bootstrap_mean([np.nan], ["a"])["mean"])


def test_block_bootstrap_ratio_is_ratio_of_sums():
    result = ci.block_bootstrap_ratio([1.0, 2.0, 3.0], [2.0, 2.0, 2.0], ["a", "b", "c"])
    assert result["ratio"] == pytest.approx(1.0)
    assert result["low"] <= 1.0 <= result["high"]


def _rows(model_gain: dict[str, list[float]], blocks: list[str], mode: str = "mean_ovr") -> list[dict]:
    return [dict(locus=i, block=blocks[i], mode=mode, method=method, random_adjusted_drop=gain,
                 preferential_drop_10pct=float(gain > 0.5))
            for method, gains in model_gain.items() for i, gain in enumerate(gains)]


def test_retrieval_ratio_and_paired_difference():
    blocks = ["a", "a", "b", "c"]
    rows = _rows({"input_gradient": [0.2, 0.4, 0.1, 0.3], "expected_ig": [0.5, 0.5, 0.5, 0.5]}, blocks)
    ratio = ci.retrieval_ratio(rows, "mean_ovr")
    assert ratio["ratio"] == pytest.approx(0.5) and ratio["n"] == 4
    other = _rows({"input_gradient": [0.6, 0.6, 0.6, 0.1]}, blocks)
    paired = ci.paired_difference(other, rows, "preferential_drop_10pct", "input_gradient", "mean_ovr")
    assert paired["mean"] == pytest.approx(0.75) and paired["n"] == 4
    with pytest.raises(ValueError, match="No loci"):
        ci.retrieval_ratio(rows, "absolute")
    with pytest.raises(ValueError, match="Duplicate"):
        ci.retrieval_ratio(rows + rows, "mean_ovr")


# ---------------------------------------------------------------------------
# Readout, Captum and tangermeme estimators
# ---------------------------------------------------------------------------


def test_weighted_readout_is_the_weighted_sum():
    model = _Conv()
    x = torch.as_tensor(_one_hot(13, 100)[None])
    weights = ci.readout_weights(2, 3, "mean_ovr")
    with torch.no_grad():
        expected = (model(x) * torch.as_tensor(weights)).sum(-1)
        torch.testing.assert_close(ci.WeightedReadout(model, weights)(x), expected)
    with pytest.raises(ValueError, match="vector"):
        ci.WeightedReadout(model, np.ones((2, 3)))


def test_saliency_and_input_x_gradient_match_backend_gradient():
    pytest.importorskip("captum")
    model = _Conv()
    x = _one_hot(14, 120)
    weights = ci.readout_weights(1, 3, "mean_ovr")
    gradient = _backend(model).gradient(x[None], weights)[0]
    np.testing.assert_allclose(ci.saliency(model, x, weights), gradient, rtol=0, atol=1e-7)
    np.testing.assert_allclose(ci.input_x_gradient(model, x, weights), gradient * x, rtol=0, atol=1e-7)
    batch = ci.saliency(model, np.stack([x, x]), weights)
    assert batch.shape == (2, 4, 120)
    with pytest.raises(ValueError, match="one-hot DNA"):
        ci.saliency(model, x[0], weights)


def test_ism_returns_readout_differences():
    pytest.importorskip("tangermeme")
    model = _Conv()
    x = _one_hot(15, 120)
    weights = ci.readout_weights(0, 3, "mean_ovr")
    backend = _ReferenceBackend(model)
    effects = ci.ism(model, x, weights, start=50, end=54, device="cpu")
    assert effects.shape == (4, 120)
    native = backend.predict(x[None])[0] @ weights
    for p in range(50, 54):
        for b in range(4):
            edited = x.copy()
            edited[:, p] = 0
            edited[b, p] = 1
            expected = backend.predict(edited[None])[0] @ weights - native
            assert effects[b, p] == pytest.approx(expected, abs=1e-6)
    assert np.all(effects[:, :50] == 0) and np.all(effects[:, 54:] == 0)
    assert np.all(effects[x.astype(bool)] == 0)
    with pytest.raises(ValueError, match="start < end"):
        ci.ism(model, x, weights, start=10, end=10)


def test_deep_lift_shap_conserves_the_readout_difference():
    pytest.importorskip("tangermeme")
    model = _Conv(activation=nn.ReLU)
    x = _one_hot(16, 150)
    weights = ci.readout_weights(1, 3, "mean_ovr")
    refs = ci.dinucleotide_references(x, 8, seed=3)
    backend = _ReferenceBackend(model)
    difference = backend.predict(x[None])[0] @ weights - (backend.predict(refs) @ weights).mean()
    observed = ci.deep_lift_shap(model, x, weights, references=refs, device="cpu")
    assert observed.shape == (4, 150)
    assert observed.sum() == pytest.approx(difference, rel=1e-4, abs=1e-6)
    hypothetical = ci.deep_lift_shap(model, x, weights, references=refs, hypothetical=True, device="cpu")
    np.testing.assert_allclose((hypothetical * x).sum(), observed.sum(), rtol=1e-5)
    default = ci.deep_lift_shap(model, np.stack([x, x]), weights, n_shuffles=4, seed=1, device="cpu")
    assert default.shape == (2, 4, 150)
    with pytest.raises(ValueError, match="references must be"):
        ci.deep_lift_shap(model, x, weights, references=refs[:, :, :10], device="cpu")


def test_dinucleotide_references_are_seeded_shuffles():
    pytest.importorskip("tangermeme")
    x = _one_hot(17, 300)
    refs = ci.dinucleotide_references(x, 6, seed=4)
    assert refs.shape == (6, 4, 300) and refs.dtype == np.float32
    np.testing.assert_array_equal(refs.sum(2), np.repeat(x.sum(1)[None], 6, 0))
    assert np.array_equal(refs, ci.dinucleotide_references(x, 6, seed=4))
    assert not np.array_equal(refs, ci.dinucleotide_references(x, 6, seed=5))


def test_estimator_versions_names_both_libraries():
    captum = pytest.importorskip("captum")
    pytest.importorskip("tangermeme")
    versions = ci.estimator_versions()
    assert versions["captum"] == captum.__version__
    assert versions["tangermeme"] is not None


# ---------------------------------------------------------------------------
# Forward-only backends (e.g. a prediction API)
# ---------------------------------------------------------------------------


def test_forward_only_backend_gets_occlusion_metrics():
    x = _one_hot(18)
    weight = _motif_weights(x, [[10], [30]], strength=0.1)
    backend = _ForwardOnly(_Linear(weight))
    assert isinstance(backend, ci.ForwardBackend) and not ci.has_gradient(backend)
    rows = ci.interpret_locus(backend, x, target=0, seed=5, expected_ig=False)
    assert {(r["mode"], r["method"]) for r in rows} == {(m, k) for m in ci.READOUT_MODES for k in ("occlusion", "random")}
    occlusion = next(r for r in rows if r["method"] == "occlusion" and r["mode"] == "mean_ovr")
    assert occlusion["window"] == 10 and occlusion["preferential_drop_10pct"] == 1.0
    with pytest.raises(ValueError, match="expected_ig=False"):
        ci.interpret_locus(backend, x, target=0, seed=5)
    bank = ci.make_edit_bank(x, 5)
    responses = ci.score_locus(backend, x, bank)
    assert responses.jacobian is None
    with pytest.raises(ValueError, match="forward-only"):
        ci.snv_taylor_metrics(responses, bank, ci.readout_weights(0, 2))


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def test_map_agreement_uses_observed_base_projection():
    x = _one_hot(19, 50)
    rng = np.random.default_rng(0)
    a = rng.normal(size=(4, 50))
    off_base = a + 5 * rng.normal(size=(4, 50)) * (1 - x)  # differs only at unobserved bases
    assert ci.map_agreement(a, off_base, x) == pytest.approx(1.0)
    assert ci.map_agreement(a, off_base) < 0.9
    with pytest.raises(ValueError, match="differ in shape"):
        ci.map_agreement(a, a[:, :10])


def test_step_convergence_is_exact_for_an_additive_model():
    pytest.importorskip("captum")
    x = _one_hot(20, 200)
    weight = torch.randn(2, 4, 200, generator=torch.Generator().manual_seed(2))
    refs = ci.shuffled_references(x, 3, seed=2)
    result = ci.step_convergence(_backend(_Linear(weight)), x, refs, ci.readout_weights(0, 2), steps=(2, 8))
    assert result["map_r"] == pytest.approx(1.0)
    assert result["scaled_residual_low"] < 1e-5 and result["scaled_residual_high"] < 1e-5
    nonlinear = ci.step_convergence(_backend(_Conv()), x, refs, ci.readout_weights(0, 3), steps=(1, 16))
    assert nonlinear["scaled_residual_high"] < nonlinear["scaled_residual_low"]
    with pytest.raises(ValueError, match="increasing"):
        ci.step_convergence(_backend(_Conv()), x, refs, ci.readout_weights(0, 3), steps=(8, 8))


def test_reference_convergence_reports_both_sets():
    pytest.importorskip("captum")
    pytest.importorskip("tangermeme")
    model = _Conv()
    x = _one_hot(21, 200)
    weights = ci.readout_weights(0, 3, "mean_ovr")
    refs = ci.shuffled_references(x, 4, seed=1)
    same = ci.reference_convergence(_backend(model), x, refs, refs, weights, steps=4)
    assert same["map_r"] == pytest.approx(1.0) and same["difference_a"] == same["difference_b"]
    other = ci.reference_convergence(_backend(model), x, refs, ci.dinucleotide_references(x, 4, seed=1), weights, steps=4)
    assert -1 <= other["map_r"] < 1


def test_contribution_offset_is_not_removed_by_base_centering():
    x = _one_hot(22, 400)
    rng = np.random.default_rng(1)
    scores = rng.normal(size=(4, 400)) + 0.5  # a map-wide positive field
    offset = ci.contribution_offset(scores, x)
    proj = (scores * x).sum(0)
    assert offset["mean"] == pytest.approx(proj.mean()) and offset["sd"] == pytest.approx(proj.std())
    assert offset["offset_sd"] == pytest.approx(proj.mean() / proj.std())
    centered = ci.contribution_offset(scores - scores.mean(0, keepdims=True), x)
    assert abs(centered["mean"]) < abs(offset["mean"])
    assert centered["mean"] == pytest.approx((proj - scores.mean(0)).mean())
    pooled = ci.contribution_offset(np.stack([scores, scores]), np.stack([x, x]))
    assert pooled["offset_sd"] == pytest.approx(offset["offset_sd"])
    assert np.isnan(ci.contribution_offset(np.zeros((4, 10)), _one_hot(0, 10))["offset_sd"])


def test_check_locus_runs_the_three_checks_at_one_setting():
    """The checked setting is ``n_references`` references at ``steps[0]``: its map is
    compared with more steps and with an independent reference set."""
    pytest.importorskip("captum")
    model = _Conv()
    x = _one_hot(23, 200)
    weights = ci.readout_weights(0, 3, "mean_ovr")
    checks, checked = ci.check_locus(
        _backend(model), x, weights, seed=7, n_references=4, steps=(2, 16)
    )
    # The returned map is the checked setting, from the references of seed 7.
    expected = ci.expected_integrated_gradients(
        _backend(model), x, ci.shuffled_references(x, 4, seed=7), weights, 2
    )
    np.testing.assert_allclose(checked.hypothetical_ig, expected.hypothetical_ig)
    assert checks["difference"] == pytest.approx(expected.difference)
    assert checks["scaled_residual"] == pytest.approx(expected.scaled_residual)
    # An independent set gives a different readout difference, so a different map.
    assert checks["difference_other"] != checks["difference"]
    assert -1 <= checks["reference_map_r"] <= 1
    assert checks["scaled_residual_fine"] < checks["scaled_residual"]
    with pytest.raises(ValueError, match="increasing"):
        ci.check_locus(_backend(model), x, weights, seed=7, steps=(16, 16))


def test_check_locus_separates_the_steps_from_the_references():
    """An additive model integrates exactly at any step count, so step convergence is 1
    whatever the references; its hypothetical scores still carry the reference field, so
    reference convergence rises with the number of references. The two checks are
    independent, which is why both are run."""
    pytest.importorskip("captum")
    x = _one_hot(24, 200)
    weight = torch.randn(2, 4, 200, generator=torch.Generator().manual_seed(3))
    backend = _backend(_Linear(weight))
    weights = ci.readout_weights(0, 2)
    few, _ = ci.check_locus(backend, x, weights, seed=3, n_references=3, steps=(2, 8))
    many, _ = ci.check_locus(backend, x, weights, seed=3, n_references=60, steps=(2, 8))
    assert few["step_map_r"] == pytest.approx(1.0)
    assert many["step_map_r"] == pytest.approx(1.0)
    assert few["scaled_residual"] < 1e-5 and few["scaled_residual_other"] < 1e-5
    assert few["reference_map_r"] < 0.9 < many["reference_map_r"]
    repeated, _ = ci.check_locus(backend, x, weights, seed=3, n_references=3, steps=(2, 8))
    assert repeated == few


def test_interpret_locus_takes_a_bank():
    """The default bank is the benchmark's; another one scores a shorter input."""
    pytest.importorskip("captum")
    x = _one_hot(25)
    weight = _motif_weights(x, [[10], [30]], strength=0.1)
    backend = _backend(_Linear(weight))
    given = ci.interpret_locus(
        backend, x, target=0, seed=5, steps=4, n_references=3, bank=ci.make_edit_bank(x, 5)
    )
    default = ci.interpret_locus(backend, x, target=0, seed=5, steps=4, n_references=3)
    assert [sorted(row) for row in given] == [sorted(row) for row in default]
    for a, b in zip(given, default, strict=True):
        for key, value in a.items():
            if isinstance(value, float):
                assert value == pytest.approx(b[key], nan_ok=True), key
            else:
                assert value == b[key], key
    short = _one_hot(26, 200)
    bank = ci.make_edit_bank(short, 5, central_width=100, n_snv_positions=4)
    rows = ci.interpret_locus(
        _backend(_Conv()), short, target=0, seed=5, steps=2, n_references=2, bank=bank
    )
    assert {row["window"] for row in rows} <= set(range(bank.n_windows))
    assert bank.n_windows == 5
