"""Edit-panel metrics: does a model's condition-specific prediction rest on sequence an attribution finds?

They separate two questions that a single motif atlas conflates:

- **Model selectivity**: does shuffling the window chosen by *occlusion*
  (no gradients involved) lower the target condition more than the others?
- **Gradient readability**: does the window chosen by the *input gradient*
  (or Expected IG) do as well as occlusion?

Workflow for one locus ``x`` (one-hot ``(4, L)``), given a backend:

1. :func:`make_edit_bank` freezes, before any inference, 20-bp
   mononucleotide shuffles tiling the central 1,000 bp (8 repeats each) and
   all three alternatives at 32 random positions. Randomness depends only on
   ``seed``, so every model sees the same edits.
2. :func:`score_locus` evaluates the backend on the native sequence and
   every edit, and takes the per-condition input Jacobian when the backend
   has gradients.
3. :func:`~cerberus.interpret.expected_integrated_gradients` (optional)
   integrates gradients from :func:`~cerberus.interpret.shuffled_references`.
4. :func:`evaluate_locus` chooses one window per method (occlusion on the
   first half of the shuffle repeats, gradient methods on their summed
   observed-base scores) and scores every choice on the held-out repeats:
   preferential drop, worst off-target margin, random-adjusted drop and more.
   The input-gradient row also carries single-SNV and 20-bp window Taylor
   fidelity (:func:`snv_taylor_metrics`, :func:`window_taylor_additivity`).

:func:`interpret_locus` runs steps 1-4. A forward-only backend (e.g. a model
behind a prediction API) gets the occlusion and random rows only.

Conventions:

- Model outputs are per-condition log counts ``(B, T)``. "Drop" is native
  minus edited log count.
- A readout combines conditions with weights ``w``
  (:func:`~cerberus.interpret.readout_weights`).
- All perturbation metrics describe the frozen predictor, not measured
  biology.
- The edit bank, reference draws and control window follow the PBMC
  interpretation benchmark, so its records can be reproduced
  (``engine="backend"``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from cerberus.contrast import standard_basis
from cerberus.interpret.backend import ForwardBackend, GradientBackend, has_gradient, jacobian
from cerberus.interpret.estimators import N_NUCLEOTIDES, IGEngine, expected_integrated_gradients
from cerberus.interpret.readout import READOUT_MODES, ReadoutMode, readout_weights
from cerberus.interpret.references import shuffled_references
from cerberus.interpret.stats import correlation, percentile


@dataclass(frozen=True)
class EditBank:
    """Model-independent edits of one locus (see :func:`make_edit_bank`).

    Attributes:
        windows: ``(n_windows * n_repeats, 4, L)`` window shuffles, window
            major (``windows[j * n_repeats + r]``).
        snvs: ``(3 * n_snv_positions, 4, L)`` single-base substitutions.
        window_starts: ``(n_windows,)`` first position of each window.
        snv_positions: ``(n_snv_positions,)`` sorted substituted positions.
        snv_alternatives: ``(3 * n_snv_positions,)`` substituted base index,
            three per position in ``snv_positions`` order.
        n_repeats: Shuffles per window.
        width: Window width in bp.
        central_start: First position of the scored central region.
        central_width: Width of the scored central region.
    """

    windows: np.ndarray
    snvs: np.ndarray
    window_starts: np.ndarray
    snv_positions: np.ndarray
    snv_alternatives: np.ndarray
    n_repeats: int
    width: int
    central_start: int
    central_width: int

    @property
    def n_windows(self) -> int:
        return len(self.window_starts)


def _check_one_hot(x: np.ndarray) -> None:
    if x.ndim != 2 or x.shape[0] != N_NUCLEOTIDES:
        raise ValueError(f"Expected one-hot DNA of shape (4, L), got {x.shape}")
    if not np.all(x.sum(0) == 1):
        raise ValueError("Every position must be one of A/C/G/T; undefined bases need an explicit edit policy")


def make_edit_bank(
    x: np.ndarray,
    seed: int,
    *,
    width: int = 20,
    central_width: int = 1000,
    n_repeats: int = 8,
    n_snv_positions: int = 32,
) -> EditBank:
    """Freeze window shuffles and SNVs for one locus before any inference.

    The central ``central_width`` bp are tiled by non-overlapping windows of
    ``width`` bp. Each window is shuffled ``n_repeats`` times with the same
    ``n_repeats`` permutations for every window (mononucleotide shuffles:
    composition is kept). ``n_snv_positions`` positions are sampled without
    replacement from the central region and mutated to all three
    alternatives. All randomness comes from ``numpy.random.default_rng(seed)``.

    With the defaults and ``seed = 20260930 + locus index`` this is the edit
    bank of the PBMC interpretation benchmark.

    Args:
        x: One-hot DNA ``(4, L)``; every position must be defined.
        seed: Seed of the locus's edits.
        width: Window width. Must divide ``central_width``.
        central_width: Width of the scored, centered region.
        n_repeats: Shuffles per window.
        n_snv_positions: SNV positions.
    """
    _check_one_hot(x)
    x = np.asarray(x, dtype=np.float32)
    length = x.shape[1]
    if central_width > length or central_width % width:
        raise ValueError("central_width must fit the sequence and be a multiple of width")
    left = (length - central_width) // 2
    starts = left + np.arange(central_width // width) * width
    rng = np.random.default_rng(seed)
    perms = np.stack([rng.permutation(width) for _ in range(n_repeats)])
    windows = np.repeat(x[None], len(starts) * n_repeats, axis=0)
    for j, start in enumerate(starts):
        for r, perm in enumerate(perms):
            windows[j * n_repeats + r, :, start : start + width] = x[:, start + perm]
    positions = np.sort(rng.choice(np.arange(left, left + central_width), n_snv_positions, replace=False))
    observed = x.argmax(0)
    alternatives = np.array([a for p in positions for a in range(N_NUCLEOTIDES) if a != observed[p]])
    snvs = np.repeat(x[None], len(alternatives), axis=0)
    for j, (pos, alt) in enumerate(zip(np.repeat(positions, 3), alternatives, strict=True)):
        snvs[j, :, pos] = 0
        snvs[j, alt, pos] = 1
    return EditBank(
        windows=windows,
        snvs=snvs,
        window_starts=starts,
        snv_positions=positions,
        snv_alternatives=alternatives,
        n_repeats=n_repeats,
        width=width,
        central_start=left,
        central_width=central_width,
    )


def random_window(seed: int, n_windows: int) -> int:
    """Index of the random control window (the benchmark draws it with ``seed + 31``)."""
    return int(np.random.default_rng(seed + 31).integers(n_windows))


@dataclass(frozen=True)
class LocusResponses:
    """A readout's responses to one locus and its edit bank.

    Attributes:
        x: One-hot DNA ``(4, L)``.
        wt: Native-sequence readout ``(T,)``.
        rc_wt: Readout of the reverse complement ``(T,)`` (strand check).
        window_pred: ``(n_windows, n_repeats, T)`` readout of each shuffle.
        snv_pred: ``(3 * n_snv_positions, T)`` readout of each SNV.
        jacobian: ``(T, 4, L)`` per-condition input gradient at ``x``, or
            None for a forward-only backend.
    """

    x: np.ndarray
    wt: np.ndarray
    rc_wt: np.ndarray
    window_pred: np.ndarray
    snv_pred: np.ndarray
    jacobian: np.ndarray | None

    @property
    def n_tasks(self) -> int:
        return len(self.wt)


def score_locus(backend: ForwardBackend, x: np.ndarray, bank: EditBank) -> LocusResponses:
    """Evaluate ``backend`` on ``x``, its reverse complement and every edit.

    The Jacobian is taken only when the backend has gradients.
    """
    _check_one_hot(x)
    x = np.asarray(x, dtype=np.float32)
    predictions = backend.predict(np.concatenate([x[None], x[None, ::-1, ::-1], bank.windows, bank.snvs]))
    n_window_edits = len(bank.windows)
    n_tasks = predictions.shape[1]
    window_pred = predictions[2 : 2 + n_window_edits].reshape(bank.n_windows, bank.n_repeats, n_tasks)
    jac = jacobian(backend, x, n_tasks) if isinstance(backend, GradientBackend) and has_gradient(backend) else None
    if not np.isfinite(predictions).all() or (jac is not None and not np.isfinite(jac).all()):
        raise ValueError("Nonfinite model output or gradient")
    return LocusResponses(
        x=x,
        wt=predictions[0],
        rc_wt=predictions[1],
        window_pred=window_pred,
        snv_pred=predictions[2 + n_window_edits :],
        jacobian=jac,
    )


def _require_jacobian(responses: LocusResponses) -> np.ndarray:
    if responses.jacobian is None:
        raise ValueError("This metric needs input gradients; the responses come from a forward-only backend")
    return responses.jacobian


def input_gradient_scores(jacobian: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Readout gradient ``(4, L)``, centered over the four bases at each position."""
    grad = np.einsum("t,tbl->bl", weights, jacobian)
    return grad - grad.mean(0, keepdims=True)


def window_attribution_scores(scores: np.ndarray, x: np.ndarray, bank: EditBank) -> np.ndarray:
    """Observed-base attribution summed over each edit-bank window.

    ``scores`` is ``(..., 4, L)``; the result is ``(..., n_windows)``.
    """
    left = bank.central_start
    observed = (scores * x).sum(axis=-2)[..., left : left + bank.central_width]
    return observed.reshape(*observed.shape[:-1], bank.n_windows, bank.width).sum(-1)


def window_log_drops(
    responses: LocusResponses, n_select: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Mean log drop per window and condition on the selection and held-out repeats.

    Returns ``(selection, evaluation)``, each ``(n_windows, T)``: native
    minus shuffled readout, averaged over the first ``n_select`` repeats
    (default: half) and over the rest. Occlusion chooses its window on
    ``selection``; every method is scored on ``evaluation``.
    """
    n_repeats = responses.window_pred.shape[1]
    n_select = n_repeats // 2 if n_select is None else n_select
    if not 0 < n_select < n_repeats:
        raise ValueError("n_select must leave at least one repeat on each side")
    drop = responses.wt.astype(float) - responses.window_pred.astype(float)
    return drop[:, :n_select].mean(1), drop[:, n_select:].mean(1)


def selectivity_metrics(drop: np.ndarray, target: int) -> dict[str, float]:
    """Condition selectivity of one edit's per-condition log drop ``(T,)``.

    - ``target_log_drop``, ``mean_rest_log_drop``, ``mean_ovr_drop``
      (target minus mean of the others: row ``target`` of the one-vs-rest
      :class:`~cerberus.contrast.ContrastBasis`).
    - ``worst_rest_margin``: target drop minus the largest off-target drop;
      positive when no other condition drops more.
    - ``preferential_drop_10pct``: 1 if the target falls by at least 10%
      (``1 - exp(-drop) >= 0.1``) and by more than any other condition.
    - ``target_fraction_drop``: ``1 - exp(-target drop)``.

    Fractions are relative to the predicted native value (plus pseudocount),
    not measured accessibility. Off-target metrics are NaN for one condition.
    """
    drop = np.asarray(drop, dtype=float)
    fraction = -np.expm1(-drop)
    if len(drop) < 2:
        nan = float("nan")
        return dict(target_log_drop=float(drop[target]), mean_rest_log_drop=nan, mean_ovr_drop=nan,
                    worst_rest_margin=nan, preferential_drop_10pct=nan,
                    target_fraction_drop=float(fraction[target]))
    rest = np.delete(drop, target)
    return dict(
        target_log_drop=float(drop[target]),
        mean_rest_log_drop=float(rest.mean()),
        mean_ovr_drop=float(standard_basis("one_vs_rest", len(drop)).project(drop)[target]),
        worst_rest_margin=float(drop[target] - rest.max()),
        preferential_drop_10pct=float(
            fraction[target] >= 0.1 and fraction[target] > np.delete(fraction, target).max()
        ),
        target_fraction_drop=float(fraction[target]),
    )


def window_choice_metrics(
    evaluation: np.ndarray,
    chosen: int,
    target: int,
    weights: np.ndarray,
    control_window: int,
) -> dict[str, float]:
    """Held-out effect of shuffling window ``chosen`` (from :func:`window_log_drops`).

    Adds to :func:`selectivity_metrics` the readout drop of the chosen window,
    its gain over the random ``control_window`` (``random_adjusted_drop``)
    and its percentile among all windows.
    """
    effects = evaluation @ weights
    return dict(
        window=int(chosen),
        **selectivity_metrics(evaluation[chosen], target),
        readout_drop=float(effects[chosen]),
        random_adjusted_drop=float(effects[chosen] - effects[control_window]),
        heldout_window_percentile=percentile(effects[chosen], effects),
    )


def snv_taylor_metrics(responses: LocusResponses, bank: EditBank, weights: np.ndarray) -> dict[str, float]:
    """How well the native gradient predicts single-SNV effects on the readout.

    The first-order prediction of substituting base ``a`` at ``p`` is
    ``g[a, p] - g[ref, p]``. Returns Pearson, Spearman, the normalized MSE
    (``mean((true - approx)**2) / mean(true**2)``) and the RMS true effect.
    """
    jac = _require_jacobian(responses)
    positions = np.repeat(bank.snv_positions, 3)
    bases = responses.x.argmax(0)[positions]
    taylor = (jac[:, bank.snv_alternatives, positions] - jac[:, bases, positions]).T
    true = (responses.snv_pred.astype(float) - responses.wt.astype(float)) @ weights
    approx = taylor @ weights
    denom = float(np.mean(true**2))
    return dict(
        snv_taylor_pearson=correlation(true, approx),
        snv_taylor_spearman=correlation(true, approx, rank=True),
        snv_taylor_nmse=float(np.mean((true - approx) ** 2) / denom) if denom > 1e-12 else float("nan"),
        snv_effect_rms=float(np.sqrt(denom)),
    )


def window_taylor_additivity(
    responses: LocusResponses,
    bank: EditBank,
    weights: np.ndarray,
    n_select: int | None = None,
    top_k: int = 5,
) -> dict[str, float]:
    """First-order (gradient) prediction of each window shuffle's effect.

    For window ``j`` the prediction is ``-sum g . (x_shuffled - x)``,
    averaged over the held-out repeats, and the truth is the held-out mean
    log drop, both on the ``weights`` readout. Single-SNV fidelity
    (:func:`snv_taylor_metrics`) tests one-base linearity; this tests
    whether motif-scale effects are additive over bases.

    - ``window_taylor_spearman``: rank agreement over windows.
    - ``window_taylor_slope``: slope of the prediction regressed on the
      truth. 1 for an additive model; below 1 when the gradient
      underestimates multi-base effects (saturation or cooperativity at the
      native sequence); above 1 when it overestimates them.
    - ``top5_taylor_fraction``: predicted over true drop of the ``top_k``
      windows with the largest true drop.
    """
    n_repeats = responses.window_pred.shape[1]
    n_select = n_repeats // 2 if n_select is None else n_select
    jac = _require_jacobian(responses).astype(float)
    x = responses.x
    windows = bank.windows.reshape(bank.n_windows, bank.n_repeats, *x.shape)[:, n_select:]
    taylor = np.asarray(np.einsum("tcl,wrcl->wrt", jac, windows - x[None, None]), dtype=float).mean(1)
    _, true = window_log_drops(responses, n_select)
    t = np.asarray(true @ weights, dtype=float)
    p = -np.asarray(taylor @ weights, dtype=float)
    top = np.argsort(-t)[:top_k]
    return dict(
        window_taylor_spearman=correlation(p, t, rank=True),
        window_taylor_slope=float(np.cov(p, t)[0, 1] / np.var(t, ddof=1)),
        top5_taylor_fraction=float(p[top].sum() / t[top].sum()),
    )


def evaluate_locus(
    responses: LocusResponses,
    bank: EditBank,
    target: int,
    mode: ReadoutMode,
    control_window: int,
    attributions: Mapping[str, np.ndarray] | None = None,
    n_select: int | None = None,
) -> list[dict[str, Any]]:
    """Score each method's chosen window on the held-out shuffles of one locus.

    Methods:

    - ``"occlusion"``: the window with the largest readout drop on the
      selection repeats. Uses only model outputs, so it measures what the
      model function itself makes selective.
    - ``"input_gradient"`` (gradient backends only): the window with the
      largest summed observed-base centered readout gradient. Its row also
      has SNV and window Taylor fidelity and ``gradient_window_spearman``
      (window score vs held-out effect).
    - ``"random"``: ``control_window``, a model-independent baseline.
    - Each entry of ``attributions`` (``(4, L)`` scores for this readout,
      e.g. ``{"expected_ig": result.hypothetical_ig}``): the window with
      the largest summed observed-base score.

    Returns one row per method with :func:`window_choice_metrics` values.
    """
    weights = readout_weights(target, responses.n_tasks, mode)
    selection, evaluation = window_log_drops(responses, n_select)
    chosen: dict[str, int] = {}
    gradient_windows = None
    if responses.jacobian is not None:
        gradient = input_gradient_scores(responses.jacobian, weights)
        gradient_windows = window_attribution_scores(gradient, responses.x, bank)
        chosen["input_gradient"] = int(gradient_windows.argmax())
    chosen["occlusion"] = int((selection @ weights).argmax())
    chosen["random"] = int(control_window)
    reserved = {"input_gradient", "occlusion", "random"}
    for method, scores in (attributions or {}).items():
        if method in reserved or method in chosen:
            raise ValueError(f"Attribution name {method!r} is reserved")
        chosen[method] = int(window_attribution_scores(scores, responses.x, bank).argmax())
    rows = []
    for method, window in chosen.items():
        row: dict[str, Any] = dict(mode=mode, method=method)
        row.update(window_choice_metrics(evaluation, window, target, weights, control_window))
        if method == "input_gradient" and gradient_windows is not None:
            row.update(snv_taylor_metrics(responses, bank, weights))
            row["gradient_window_spearman"] = correlation(gradient_windows, evaluation @ weights, rank=True)
            row.update(window_taylor_additivity(responses, bank, weights, n_select))
        rows.append(row)
    return rows


def interpret_locus(
    backend: ForwardBackend,
    x: np.ndarray,
    target: int,
    seed: int,
    *,
    modes: Sequence[ReadoutMode] = READOUT_MODES,
    expected_ig: bool = True,
    n_references: int = 25,
    steps: int = 100,
    engine: IGEngine = "auto",
    metadata: Mapping[str, Any] | None = None,
    bank: EditBank | None = None,
) -> list[dict[str, Any]]:
    """Edit-panel rows for one locus: every readout mode and method.

    Builds the edit bank from ``seed``, scores it, optionally adds Expected
    IG (``"expected_ig"``: hypothetical scores; ``"path_gradient"``: centered
    mean path gradient) from :func:`~cerberus.interpret.shuffled_references`
    with the same ``seed``, and draws the random control window from
    ``seed + 31``. With ``seed = 20260930 + locus index``, 25 references,
    100 trapezoid steps and ``engine="backend"`` this is the PBMC benchmark
    protocol, bit for bit.

    Args:
        backend: Readout backend. Expected IG and the input-gradient row
            need a :class:`~cerberus.interpret.GradientBackend`; a
            forward-only backend needs ``expected_ig=False``.
        x: One-hot DNA ``(4, L)``.
        target: Index of the condition the locus is specific to.
        seed: Seed of the edits, references and control window.
        modes: Readout modes to evaluate.
        expected_ig: Also compute Expected IG (``len(modes) * n_references
            * (steps + 1)`` gradient evaluations).
        n_references: Shuffled references for Expected IG.
        steps: Trapezoid intervals for Expected IG.
        engine: Expected IG engine (see
            :func:`~cerberus.interpret.expected_integrated_gradients`).
        metadata: Copied into every row (e.g. ``locus``, ``block``, ``model``).
        bank: The edits of the locus, from :func:`make_edit_bank` on ``x``. Default:
            ``make_edit_bank(x, seed)``, the bank of the benchmark. Pass one to score
            another window width or central region, e.g. for a model whose input is
            shorter than 1,000 bp.
    """
    if expected_ig and not has_gradient(backend):
        raise ValueError(f"{type(backend).__name__} has no gradient(); pass expected_ig=False")
    x = np.asarray(x, dtype=np.float32)
    if bank is None:
        bank = make_edit_bank(x, seed)
    responses = score_locus(backend, x, bank)
    control = random_window(seed, bank.n_windows)
    references = shuffled_references(x, n_references, seed=seed) if expected_ig else None
    rows: list[dict[str, Any]] = []
    for mode in modes:
        attributions: dict[str, np.ndarray] = {}
        extra: dict[str, Any] = {}
        if references is not None and isinstance(backend, GradientBackend):
            weights = readout_weights(target, responses.n_tasks, mode)
            result = expected_integrated_gradients(backend, x, references, weights, steps, engine=engine)
            attributions = {"expected_ig": result.hypothetical_ig, "path_gradient": result.path_centered}
            extra = dict(scaled_ig_residual=result.scaled_residual, ig_engine=result.engine)
        for row in evaluate_locus(responses, bank, target, mode, control, attributions):
            if row["method"] == "expected_ig":
                row.update(extra)
            rows.append({**(metadata or {}), "target": target, **row})
    return rows
