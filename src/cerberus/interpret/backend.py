"""Model access for the interpretation protocol.

The edit panel and Expected IG talk to a model only through a backend:

- :class:`ForwardBackend` (``predict``) is enough for occlusion metrics, so a
  model behind a prediction API can be scored.
- :class:`GradientBackend` (``predict`` and ``gradient``) adds input
  gradients, Taylor fidelity and Expected IG, e.g. a JAX model.
- :class:`ReadoutBackend` is the PyTorch implementation. With it, Expected IG
  is computed by Captum.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import torch


@runtime_checkable
class ForwardBackend(Protocol):
    """Batched readout predictions ``(N, 4, L) -> (N, T)``, NumPy in and out."""

    batch_size: int

    def predict(self, values: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class GradientBackend(ForwardBackend, Protocol):
    """A :class:`ForwardBackend` that also returns input gradients.

    ``gradient(values, weights)`` is the gradient of
    ``sum_t weights[t] * readout_t`` with respect to each input ``(N, 4, L)``.
    """

    def gradient(self, values: np.ndarray, weights: np.ndarray) -> np.ndarray: ...


def has_gradient(backend: ForwardBackend) -> bool:
    """Whether ``backend`` provides input gradients."""
    return callable(getattr(backend, "gradient", None))


def jacobian(backend: GradientBackend, x: np.ndarray, n_tasks: int) -> np.ndarray:
    """Per-condition input gradients ``(T, 4, L)`` at one sequence ``(4, L)``."""
    eye = np.eye(n_tasks, dtype=np.float32)
    return np.stack([backend.gradient(x[None], eye[t])[0] for t in range(n_tasks)])


class ReadoutBackend:
    """PyTorch :class:`GradientBackend` around a readout module.

    The readout must map ``(B, 4, L)`` float inputs to ``(B, T)``. The
    module is put in eval mode (and moved to ``device`` when given).

    Args:
        readout: E.g. a :class:`~cerberus.interpret.LogCountsReadout`.
        device: Device for the forward passes. Default: the readout's
            parameter device, or CPU.
        batch_size: Sequences per forward pass (also the path-gradient batch
            of :func:`~cerberus.interpret.expected_integrated_gradients`).
            Default: 32.
    """

    def __init__(
        self,
        readout: torch.nn.Module,
        device: torch.device | str | None = None,
        batch_size: int = 32,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.device = module_device(readout) if device is None else torch.device(device)
        self.model = readout.to(self.device).eval()
        self.batch_size = batch_size

    def predict(self, values: np.ndarray) -> np.ndarray:
        """Readout values ``(N, T)`` for inputs ``(N, 4, L)``, in batches."""
        outputs = []
        with torch.no_grad():
            for start in range(0, len(values), self.batch_size):
                x = torch.as_tensor(values[start : start + self.batch_size], device=self.device)
                outputs.append(self.model(x).float().cpu().numpy())
        return np.concatenate(outputs)

    def gradient(self, values: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Input gradient of ``sum_t weights[t] * readout_t`` for each input."""
        x = torch.as_tensor(values, device=self.device).requires_grad_(True)
        w = torch.as_tensor(weights, device=self.device)
        with torch.enable_grad():
            score = (self.model(x) * w).sum()
            (grad,) = torch.autograd.grad(score, x)
        return grad.detach().float().cpu().numpy()

    def jacobian(self, x: np.ndarray, n_tasks: int) -> np.ndarray:
        """Per-condition input gradients ``(T, 4, L)`` at one sequence ``(4, L)``."""
        return jacobian(self, x, n_tasks)


def module_device(module: torch.nn.Module) -> torch.device:
    """Device of ``module``'s first parameter, or CPU when it has none."""
    parameter = next(module.parameters(), None)
    return parameter.device if parameter is not None else torch.device("cpu")
