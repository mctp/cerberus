"""What is attributed: per-condition log counts and weighted readouts of them."""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch

ReadoutMode = Literal["absolute", "mean_ovr"]
READOUT_MODES: tuple[ReadoutMode, ...] = ("absolute", "mean_ovr")


class LogCountsReadout(torch.nn.Module):
    """Per-condition log counts ``(B, T)`` of a Cerberus model.

    Args:
        model: A model returning :class:`~cerberus.output.ProfileCountOutput`.
        branch: ``"total"`` explains ``model(x).log_counts``.
            ``"accessibility"`` explains a bias-factorized model's
            accessibility branch alone
            (:meth:`cerberus.models.chrombpnet.ChromBPNet.accessibility_log_counts`),
            excluding the Tn5 bias branch.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        branch: Literal["total", "accessibility"] = "total",
    ) -> None:
        super().__init__()
        if branch not in ("total", "accessibility"):
            raise ValueError(f"branch must be 'total' or 'accessibility', got {branch!r}")
        if branch == "accessibility" and not hasattr(model, "accessibility_log_counts"):
            raise ValueError(
                f"{type(model).__name__} has no accessibility branch; use branch='total'"
            )
        self.model = model
        self.branch = branch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.branch == "accessibility":
            return self.model.accessibility_log_counts(x)  # type: ignore[operator]
        return self.model(x).log_counts


def readout_weights(target: int, n_tasks: int, mode: ReadoutMode = "absolute") -> np.ndarray:
    """Condition weights of a readout: one-hot, or target minus mean of the rest."""
    if not 0 <= target < n_tasks:
        raise ValueError(f"target={target} is out of range for {n_tasks} conditions")
    weights = np.zeros(n_tasks, dtype=np.float32)
    if mode == "mean_ovr":
        if n_tasks < 2:
            raise ValueError("mean_ovr readout requires at least two conditions")
        weights.fill(-1 / (n_tasks - 1))
    elif mode != "absolute":
        raise ValueError(f"Unknown readout mode {mode!r}; expected one of {READOUT_MODES}")
    weights[target] = 1
    return weights


class WeightedReadout(torch.nn.Module):
    """One scalar per sequence, ``sum_t weights[t] * readout(x)[:, t]``, shape ``(B,)``.

    This is the module handed to Captum and tangermeme: they attribute one
    scalar per sequence, and ``weights`` (e.g. :func:`readout_weights`)
    decides which condition or contrast that scalar is.

    Args:
        readout: Maps ``(B, 4, L)`` to ``(B, T)``, e.g. :class:`LogCountsReadout`.
        weights: ``(T,)`` condition weights.
    """

    weights: torch.Tensor

    def __init__(self, readout: torch.nn.Module, weights: np.ndarray | torch.Tensor) -> None:
        super().__init__()
        w = torch.as_tensor(np.asarray(weights, dtype=np.float32))
        if w.ndim != 1:
            raise ValueError(f"weights must be a vector, got shape {tuple(w.shape)}")
        self.readout = readout
        self.register_buffer("weights", w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.readout(x) * self.weights).sum(-1)
