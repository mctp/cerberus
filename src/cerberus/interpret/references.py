"""Reference sequences for path attributions.

Every model in a comparison must be explained against the same references, so
the reference set is part of the protocol: it is drawn from a seed before any
model is loaded.
"""

from __future__ import annotations

import numpy as np
import torch

from cerberus.interpret.stats import DEFAULT_BOOTSTRAP_SEED


def shuffled_references(
    x: np.ndarray,
    n: int = 25,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    central_width: int = 2048,
) -> np.ndarray:
    """Mononucleotide-shuffled references ``(n, 4, L)`` for Expected IG.

    The central ``min(L, central_width)`` bp and the flanks are permuted
    separately, so 2,048- and 2,114-bp models share the central
    permutations. The PBMC interpretation benchmark uses
    ``seed = 20260930 + locus index``; this generator reproduces its
    references exactly.
    """
    rng = np.random.default_rng(seed)
    length = x.shape[1]
    width = min(length, central_width)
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


def dinucleotide_references(x: np.ndarray, n: int = 20, seed: int = 0) -> np.ndarray:
    """Dinucleotide-shuffled references ``(n, 4, L)`` from tangermeme.

    Calls :func:`tangermeme.ersatz.dinucleotide_shuffle`, the reference
    generator of tangermeme's DeepLIFT-SHAP, so the same references can be
    used for Expected IG and DeepLIFT-SHAP.

    Args:
        x: One-hot DNA ``(4, L)``.
        n: Number of references.
        seed: ``random_state`` passed to tangermeme.
    """
    try:
        from tangermeme.ersatz import dinucleotide_shuffle  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover - exercised only without extras
        raise ImportError(
            "tangermeme is required for dinucleotide_references; "
            "install with: pip install tangermeme (or pip install -e .[extras])"
        ) from exc
    shuffled = dinucleotide_shuffle(torch.as_tensor(np.asarray(x, dtype=np.float32)[None]), n=n, random_state=seed)
    return shuffled[0].numpy().astype(np.float32)
