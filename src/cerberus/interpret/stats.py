"""Correlations and genomic-block bootstrap intervals across loci."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np

DEFAULT_BOOTSTRAP_SEED = 20260930
"""Base seed of the PBMC interpretation benchmark, so intervals reproduce."""


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks from 1, ties sharing their average rank (``scipy.stats.rankdata``)."""
    order = np.argsort(values, kind="mergesort")
    ordered = values[order]
    group = np.cumsum(np.r_[True, ordered[1:] != ordered[:-1]]) - 1
    counts = np.bincount(group)
    ends = np.cumsum(counts)
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = (ends - (counts - 1) / 2)[group]
    return ranks


def correlation(a: Iterable[float] | np.ndarray, b: Iterable[float] | np.ndarray, rank: bool = False) -> float:
    """Pearson (or, with ``rank=True``, Spearman) correlation; NaN if constant."""
    u = np.asarray(a, dtype=float).ravel()
    v = np.asarray(b, dtype=float).ravel()
    if len(u) != len(v) or not np.isfinite(u).all() or not np.isfinite(v).all():
        raise ValueError("Invalid paired vectors")
    if rank:
        u, v = _average_ranks(u), _average_ranks(v)
    u, v = u - u.mean(), v - v.mean()
    denominator = np.linalg.norm(u) * np.linalg.norm(v)
    return float(u @ v / denominator) if denominator > 1e-15 else float("nan")


def percentile(value: float, candidates: np.ndarray) -> float:
    """Mid-rank percentile of ``value`` among ``candidates`` (ties count half)."""
    candidates = np.asarray(candidates)
    return float(((candidates < value).sum() + 0.5 * (candidates == value).sum()) / len(candidates))


def block_bootstrap_mean(
    values: Sequence[float] | np.ndarray,
    blocks: Sequence[Hashable] | np.ndarray,
    repeats: int = 2000,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Mean with a 95% interval from resampling genomic blocks.

    Whole blocks (e.g. 1-Mb bins ``"chr1:12"``) are resampled with
    replacement, keeping every locus of a block, so nearby loci are not
    treated as independent. Non-finite values are dropped first. The
    interval covers locus sampling only, not training-seed variability.

    Returns ``mean``, ``low``, ``high``, ``n`` and ``n_blocks``.
    """
    values = np.asarray(values, dtype=float)
    blocks = np.asarray(blocks)
    valid = np.isfinite(values)
    values, blocks = values[valid], blocks[valid]
    if not len(values):
        nan = float("nan")
        return dict(mean=nan, low=nan, high=nan, n=0, n_blocks=0)
    _, ids = np.unique(blocks, return_inverse=True)
    n = ids.max() + 1
    totals = np.bincount(ids, weights=values, minlength=n)
    counts = np.bincount(ids, minlength=n)
    sampled = np.random.default_rng(seed).integers(n, size=(repeats, n))
    boot = totals[sampled].sum(1) / counts[sampled].sum(1)
    return dict(
        mean=float(values.mean()),
        low=float(np.quantile(boot, 0.025)),
        high=float(np.quantile(boot, 0.975)),
        n=len(values),
        n_blocks=int(n),
    )


def block_bootstrap_ratio(
    numerator: Sequence[float] | np.ndarray,
    denominator: Sequence[float] | np.ndarray,
    blocks: Sequence[Hashable] | np.ndarray,
    repeats: int = 2000,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Ratio of means over the same loci with a block-bootstrap 95% interval."""
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    _, ids = np.unique(np.asarray(blocks), return_inverse=True)
    n = ids.max() + 1
    a, b = np.bincount(ids, num, n), np.bincount(ids, den, n)
    sampled = np.random.default_rng(seed).integers(n, size=(repeats, n))
    boot = a[sampled].sum(1) / b[sampled].sum(1)
    return dict(
        ratio=float(a.sum() / b.sum()),
        low=float(np.quantile(boot, 0.025)),
        high=float(np.quantile(boot, 0.975)),
    )


def _rows_by_locus(
    rows: Iterable[Mapping[str, Any]], method: str, mode: str, key: str
) -> dict[Hashable, Mapping[str, Any]]:
    selected: dict[Hashable, Mapping[str, Any]] = {}
    for row in rows:
        if row["method"] == method and row["mode"] == mode:
            if row[key] in selected:
                raise ValueError(f"Duplicate {key}={row[key]!r} for {method}/{mode}")
            selected[row[key]] = row
    return selected


def paired_difference(
    rows_a: Iterable[Mapping[str, Any]],
    rows_b: Iterable[Mapping[str, Any]],
    metric: str,
    method: str,
    mode: str,
    key: str = "locus",
    block: str = "block",
) -> dict[str, float]:
    """Mean per-locus difference ``a - b`` of ``metric`` with a block interval.

    ``rows_a`` and ``rows_b`` are :func:`~cerberus.interpret.interpret_locus`
    rows of two models on the same panel, paired on ``key``. This is the
    comparison that isolates one component: two models differing only in
    that component.
    """
    a = _rows_by_locus(rows_a, method, mode, key)
    b = _rows_by_locus(rows_b, method, mode, key)
    common = sorted(set(a) & set(b), key=str)
    return block_bootstrap_mean(
        [a[k][metric] - b[k][metric] for k in common], [a[k][block] for k in common]
    )


def retrieval_ratio(
    rows: Iterable[Mapping[str, Any]],
    mode: str,
    method: str = "input_gradient",
    reference: str = "expected_ig",
    metric: str = "random_adjusted_drop",
    key: str = "locus",
    block: str = "block",
) -> dict[str, float]:
    """Edit gain of ``method`` relative to ``reference`` on the same loci.

    The default is the grad/EIG ratio: the mean random-adjusted drop of the
    input-gradient window over that of the Expected IG window. Near 1, the
    local gradient finds what path integration finds; well below 1, reading
    the model needs integration (or the gradient is unreliable).
    """
    rows = list(rows)
    a = _rows_by_locus(rows, method, mode, key)
    b = _rows_by_locus(rows, reference, mode, key)
    common = [k for k in sorted(set(a) & set(b), key=str)
              if np.isfinite(a[k][metric]) and np.isfinite(b[k][metric])]
    if not common:
        raise ValueError(f"No loci with both {method} and {reference} for mode {mode!r}")
    return dict(
        **block_bootstrap_ratio(
            [a[k][metric] for k in common], [b[k][metric] for k in common], [a[k][block] for k in common]
        ),
        n=len(common),
    )
