"""Checks an attribution map must pass before it is used.

Calling a standard estimator does not make its settings right for a given
model. These checks belong to the protocol, not to the estimator:

- completeness: :attr:`ExpectedIG.relative_residual` / ``scaled_residual``;
- step convergence: :func:`step_convergence` (same references, more steps);
- reference convergence: :func:`reference_convergence` (an independent
  reference set);
- sign balance: :func:`contribution_offset` (a map-wide offset that skews
  TF-MoDISco toward one sign).
"""

from __future__ import annotations

import numpy as np

from cerberus.interpret.backend import GradientBackend
from cerberus.interpret.estimators import IGEngine, Quadrature, expected_integrated_gradients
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
