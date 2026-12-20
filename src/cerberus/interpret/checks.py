"""Checks an attribution map must pass before it is used.

Calling a standard estimator does not make its settings right for a given
model. These checks belong to the protocol, not to the estimator:

- completeness: :attr:`ExpectedIG.relative_residual` / ``scaled_residual``;
- step convergence: :func:`step_convergence` (same references, more steps);
- reference convergence: :func:`reference_convergence` (an independent
  reference set);
- sign balance: :func:`contribution_offset` (a map-wide offset that skews
  TF-MoDISco toward one sign).

:func:`check_locus` runs the first three at one locus for one setting of
Expected IG; ``tools/check_attributions.py`` runs it on a trained run.
"""

from __future__ import annotations

import numpy as np

from cerberus.interpret.backend import GradientBackend
from cerberus.interpret.estimators import (
    ExpectedIG,
    IGEngine,
    Quadrature,
    expected_integrated_gradients,
)
from cerberus.interpret.references import shuffled_references
from cerberus.interpret.stats import correlation


def map_agreement(a: np.ndarray, b: np.ndarray, x: np.ndarray | None = None) -> float:
    """Pearson correlation between two attribution maps.

    With ``x`` (one-hot, broadcastable to the maps) the maps are first
    reduced to observed-base contributions ``sum_b map[b, p] * x[b, p]``,
    the quantity windows and seqlets are called on.
    """
    u = np.asarray(a, dtype=float)
    v = np.asarray(b, dtype=float)
    if u.shape != v.shape:
        raise ValueError(f"Maps differ in shape: {u.shape} vs {v.shape}")
    if x is not None:
        u = (u * x).sum(-2)
        v = (v * x).sum(-2)
    return correlation(u, v)


def step_convergence(
    backend: GradientBackend,
    x: np.ndarray,
    references: np.ndarray,
    weights: np.ndarray,
    steps: tuple[int, int] = (25, 100),
    quadrature: Quadrature = "trapezoid",
    engine: IGEngine = "auto",
) -> dict[str, float]:
    """Expected IG at two step counts with the same references.

    Returns ``map_r`` (:func:`map_agreement` of the observed-base
    projections of the hypothetical scores) and the scaled completeness
    residual at each step count. A low ``map_r`` means the coarse
    integration changes which positions carry the attribution.
    """
    low, high = steps
    if not 0 < low < high:
        raise ValueError(f"steps must be increasing positive integers, got {steps}")
    coarse = expected_integrated_gradients(backend, x, references, weights, low, quadrature, engine)
    fine = expected_integrated_gradients(backend, x, references, weights, high, quadrature, engine)
    return dict(
        steps_low=float(low),
        steps_high=float(high),
        map_r=map_agreement(coarse.hypothetical_ig, fine.hypothetical_ig, np.asarray(x)),
        scaled_residual_low=coarse.scaled_residual,
        scaled_residual_high=fine.scaled_residual,
    )


def reference_convergence(
    backend: GradientBackend,
    x: np.ndarray,
    references_a: np.ndarray,
    references_b: np.ndarray,
    weights: np.ndarray,
    steps: int = 25,
    quadrature: Quadrature = "trapezoid",
    engine: IGEngine = "auto",
) -> dict[str, float]:
    """Expected IG from two independent reference sets at the same steps.

    Returns ``map_r`` (observed-base projections of the hypothetical
    scores) and each set's readout difference. A low ``map_r`` means the
    map depends on which references were drawn, so more references are
    needed before reading it.
    """
    a = expected_integrated_gradients(backend, x, references_a, weights, steps, quadrature, engine)
    b = expected_integrated_gradients(backend, x, references_b, weights, steps, quadrature, engine)
    return dict(
        map_r=map_agreement(a.hypothetical_ig, b.hypothetical_ig, np.asarray(x)),
        difference_a=a.difference,
        difference_b=b.difference,
        scaled_residual_a=a.scaled_residual,
        scaled_residual_b=b.scaled_residual,
    )


def check_locus(
    backend: GradientBackend,
    x: np.ndarray,
    weights: np.ndarray,
    seed: int,
    *,
    n_references: int = 25,
    steps: tuple[int, int] = (25, 100),
    quadrature: Quadrature = "trapezoid",
    engine: IGEngine = "auto",
) -> tuple[dict[str, float], ExpectedIG]:
    """Completeness, step convergence and reference convergence of Expected IG at one locus.

    The setting that is checked is ``n_references`` shuffled references and ``steps[0]``
    integration steps. Its map is compared with the map of the same references at
    ``steps[1]`` steps, and with the map of an independent reference set at ``steps[0]``
    steps: three integrations, ``n_references * (2 * steps[0] + steps[1] + 3)`` gradient
    evaluations.

    Args:
        backend: A :class:`~cerberus.interpret.ReadoutBackend` or any gradient backend.
        x: One-hot DNA ``(4, L)``.
        weights: ``(T,)`` readout weights, a row of a
            :class:`~cerberus.contrast.ContrastBasis`.
        seed: Seed of the references. The first set is
            ``shuffled_references(x, n_references, seed)``, the set
            :func:`~cerberus.interpret.interpret_locus` draws from the same seed; the second
            is drawn from a seed derived from ``(seed, 1)``.
        n_references: References per set.
        steps: The step count that is checked, and the larger one it is compared with.
        quadrature: ``"trapezoid"`` or ``"gausslegendre"``.
        engine: See :func:`~cerberus.interpret.expected_integrated_gradients`.

    Returns:
        The checks of the locus, and the :class:`~cerberus.interpret.ExpectedIG` at the
        checked setting (its ``hypothetical_ig`` is what :func:`contribution_offset` pools
        over loci). The checks are ``step_map_r`` and ``reference_map_r``
        (:func:`map_agreement` of the observed-base projections), ``scaled_residual`` and
        ``relative_residual`` (completeness at the checked setting),
        ``scaled_residual_fine`` (at ``steps[1]``), ``scaled_residual_other`` (the second
        reference set), and ``difference`` and ``difference_other`` (the readout at ``x``
        minus its mean over each reference set).
    """
    low, high = steps
    if not 0 < low < high:
        raise ValueError(f"steps must be increasing positive integers, got {steps}")
    x = np.asarray(x, dtype=np.float32)
    other_seed = int(np.random.SeedSequence([seed, 1]).generate_state(1)[0])
    references = shuffled_references(x, n_references, seed=seed)
    other_references = shuffled_references(x, n_references, seed=other_seed)
    checked = expected_integrated_gradients(backend, x, references, weights, low, quadrature, engine)
    fine = expected_integrated_gradients(backend, x, references, weights, high, quadrature, engine)
    other = expected_integrated_gradients(backend, x, other_references, weights, low, quadrature, engine)
    return (
        dict(
            step_map_r=map_agreement(checked.hypothetical_ig, fine.hypothetical_ig, x),
            reference_map_r=map_agreement(checked.hypothetical_ig, other.hypothetical_ig, x),
            scaled_residual=checked.scaled_residual,
            relative_residual=checked.relative_residual,
            scaled_residual_fine=fine.scaled_residual,
            scaled_residual_other=other.scaled_residual,
            difference=checked.difference,
            difference_other=other.difference,
        ),
        checked,
    )


def contribution_offset(scores: np.ndarray, x: np.ndarray) -> dict[str, float]:
    """Map-wide offset of observed-base contributions.

    ``proj = sum_b scores[..., b, p] * x[..., b, p]`` is pooled over all
    positions (and loci, for ``(N, 4, L)`` input). Returns its ``mean``,
    ``sd`` and ``offset_sd = mean / sd``. A large ``|offset_sd|`` means one
    sign dominates the map, e.g. a reference-projection field left in
    hypothetical scores, and TF-MoDISco will then call mostly one sign.

    Centering the scores over bases does not remove the offset: for one-hot
    ``x`` it subtracts the per-position base mean from ``proj``, which
    shifts the mean rather than zeroing it. Report the statistic; compare
    maps with and without the suspected field instead of centering.
    """
    proj = (np.asarray(scores, dtype=float) * np.asarray(x, dtype=float)).sum(-2).ravel()
    mean = float(proj.mean())
    sd = float(proj.std())
    return dict(mean=mean, sd=sd, offset_sd=mean / sd if sd > 0 else float("nan"))
