"""Attribution estimators.

For PyTorch models the estimators are called, not rewritten: input gradients
and Integrated Gradients come from Captum, DeepLIFT-SHAP and in-silico
mutagenesis from tangermeme. The functions here only adapt the inputs (one
scalar readout per sequence, NumPy in and out) and record which library
produced a result (:func:`estimator_versions`, :attr:`ExpectedIG.engine`).

Models outside PyTorch (JAX, a prediction API) cannot use either library. For
them :func:`expected_integrated_gradients` integrates the gradients of a
:class:`~cerberus.interpret.GradientBackend` itself (``engine="backend"``).
On PyTorch models that implementation agrees with Captum to float32 precision
for the same quadrature nodes and references, which the test suite checks.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Literal

import numpy as np
import torch

from cerberus.interpret.backend import GradientBackend, ReadoutBackend, has_gradient, module_device
from cerberus.interpret.readout import WeightedReadout

Quadrature = Literal["trapezoid", "gausslegendre"]
IGEngine = Literal["auto", "captum", "backend"]

_CAPTUM_METHODS: dict[str, str] = {"trapezoid": "riemann_trapezoid", "gausslegendre": "gausslegendre"}


def estimator_versions() -> dict[str, str | None]:
    """Installed versions of the estimator libraries (``None`` when absent).

    Store this with attribution results: an estimator's defaults and
    conventions can change between releases.
    """
    versions: dict[str, str | None] = {}
    for package in ("captum", "tangermeme"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _import_captum() -> Any:
    try:
        import captum.attr
    except ImportError as exc:  # pragma: no cover - exercised only without extras
        raise ImportError(
            "captum is required for this estimator; install with: pip install captum "
            "(or pip install -e .[extras])"
        ) from exc
    return captum.attr


def _tangermeme_missing() -> ImportError:  # pragma: no cover - exercised only without extras
    return ImportError(
        "tangermeme is required for this estimator; install with: pip install tangermeme "
        "(or pip install -e .[extras])"
    )


def _as_batch(x: np.ndarray) -> tuple[np.ndarray, bool]:
    """``(N, 4, L)`` float32 array and whether the input was a single ``(4, L)``."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        return x[None], True
    if x.ndim == 3:
        return x, False
    raise ValueError(f"Expected one-hot DNA of shape (4, L) or (N, 4, L), got {x.shape}")


def _scalar_target(
    readout: torch.nn.Module, weights: np.ndarray, device: torch.device | str | None
) -> tuple[WeightedReadout, torch.device]:
    """The weighted readout in eval mode on ``device`` (default: the readout's)."""
    target_device = module_device(readout) if device is None else torch.device(device)
    target = WeightedReadout(readout, weights).to(target_device).eval()
    return target, target_device


@contextmanager
def _tangermeme_device(device: torch.device) -> Iterator[str]:
    """Device name for tangermeme, which needs a bare type (``"cpu"``, ``"cuda"``).

    tangermeme passes its ``device`` to ``torch.autocast(device_type=...)``,
    which rejects ``"cuda:1"``. The CUDA index is set as the current device
    instead, so ``"cuda"`` resolves to it.
    """
    if device.type == "cuda" and device.index is not None:
        with torch.cuda.device(device.index):
            yield device.type
    else:
        yield device.type


class _Column(torch.nn.Module):
    """``(B,)`` to ``(B, 1)``: tangermeme indexes the last output dimension."""

    def __init__(self, module: torch.nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x)[:, None]


# --------------------------------------------------------------------------
# Gradients (Captum)
# --------------------------------------------------------------------------


def saliency(
    readout: torch.nn.Module,
    x: np.ndarray,
    weights: np.ndarray,
    *,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Input gradient of the weighted readout, by Captum ``Saliency(abs=False)``.

    Args:
        readout: Maps ``(B, 4, L)`` to ``(B, T)``, e.g.
            :class:`~cerberus.interpret.LogCountsReadout`. Put in eval mode.
        x: One-hot DNA ``(4, L)`` or ``(N, 4, L)``.
        weights: ``(T,)`` condition weights (:func:`~cerberus.interpret.readout_weights`).
        device: Default: the readout's parameter device.

    Returns:
        Raw gradients with the shape of ``x`` (all four bases, not centered).
    """
    attr = _import_captum()
    batch, single = _as_batch(x)
    target, target_device = _scalar_target(readout, weights, device)
    inputs = torch.as_tensor(batch, device=target_device).requires_grad_(True)
    scores = attr.Saliency(target).attribute(inputs, abs=False)
    result = scores.detach().float().cpu().numpy()
    return result[0] if single else result


def input_x_gradient(
    readout: torch.nn.Module,
    x: np.ndarray,
    weights: np.ndarray,
    *,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Gradient times input of the weighted readout, by Captum ``InputXGradient``.

    Same arguments as :func:`saliency`. For one-hot ``x`` the result is the
    observed-base gradient (zero at the other three bases).
    """
    attr = _import_captum()
    batch, single = _as_batch(x)
    target, target_device = _scalar_target(readout, weights, device)
    inputs = torch.as_tensor(batch, device=target_device).requires_grad_(True)
    scores = attr.InputXGradient(target).attribute(inputs)
    result = scores.detach().float().cpu().numpy()
    return result[0] if single else result


# --------------------------------------------------------------------------
# Expected Integrated Gradients (Captum, or a gradient backend)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpectedIG:
    """Result of :func:`expected_integrated_gradients` for one readout.

    Attributes:
        expected_ig: ``(4, L)`` complete IG allocation, averaged over
            references; sums to ``difference`` up to ``residual``.
        hypothetical_ig: ``(4, L)`` hypothetical-base scores whose
            observed-base projection equals ``expected_ig`` summed over bases
            (TF-MoDISco input; used to choose windows).
        path_centered: ``(4, L)`` mean path gradient, centered over bases.
        mean_gradient: ``(4, L)`` mean path gradient (no input factor).
        difference: Readout at ``x`` minus the mean readout of the references.
        residual: ``expected_ig.sum() - difference`` (completeness error).
        relative_residual: ``|residual| / max(|difference|, 1e-3)``.
        engine: What integrated the gradients: ``"captum <version>"`` or
            ``"backend"``.
    """

    expected_ig: np.ndarray
    hypothetical_ig: np.ndarray
    path_centered: np.ndarray
    mean_gradient: np.ndarray
    difference: float
    residual: float
    relative_residual: float
    engine: str = "backend"

    @property
    def scaled_residual(self) -> float:
        """``|residual| / (1 + |difference|)``, the benchmark's acceptance scale."""
        return abs(self.residual) / (1 + abs(self.difference))


def _backend_path_integrals(
    backend: GradientBackend,
    x: np.ndarray,
    references: np.ndarray,
    weights: np.ndarray,
    steps: int,
    quadrature: Quadrature,
) -> np.ndarray:
    """Per-reference integral of the path gradient ``(R, 4, L)`` from backend gradients."""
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
        g = backend.gradient(paths[start : start + backend.batch_size], weights)
        if not np.isfinite(g).all():
            raise ValueError("Nonfinite input gradient")
        gradients.append(g)
    gradients = np.concatenate(gradients).reshape(len(references), len(alpha), *x.shape)
    return np.einsum("raij,a->rij", gradients, integration_weights)


def _captum_path_integrals(
    backend: ReadoutBackend,
    x: np.ndarray,
    references: np.ndarray,
    weights: np.ndarray,
    steps: int,
    quadrature: Quadrature,
) -> np.ndarray:
    """Per-reference integral of the path gradient ``(R, 4, L)`` from Captum IG.

    ``IntegratedGradients(multiply_by_inputs=False)`` returns the integrated
    gradient without the ``(x - reference)`` factor. Captum's trapezoid rule
    counts nodes, so ``steps`` intervals are ``steps + 1`` Captum steps.

    Captum's ``riemann_trapezoid`` (checked in 0.9.0) weights each of its
    ``n`` nodes on ``[0, 1]`` by ``1/n`` with the two ends halved, so the
    weights sum to ``(n - 1)/n`` instead of 1 and completeness falls short
    by ``1/n``. The result is rescaled by ``n/(n - 1)``, which turns those
    weights into the trapezoid rule exactly; the parity test against the
    backend implementation fails if Captum changes this convention.
    Gauss-Legendre weights are used as Captum returns them.

    References are sent in chunks of at most ``backend.batch_size`` so each
    Captum call fits its internal batch.
    """
    attr = _import_captum()
    target = WeightedReadout(backend.model, weights).to(backend.device).eval()
    ig = attr.IntegratedGradients(target, multiply_by_inputs=False)
    n_steps = steps + 1 if quadrature == "trapezoid" else steps
    chunk = min(len(references), backend.batch_size)
    integrals = []
    for start in range(0, len(references), chunk):
        refs = torch.as_tensor(references[start : start + chunk], device=backend.device)
        inputs = torch.as_tensor(x, device=backend.device).expand_as(refs).contiguous()
        result = ig.attribute(
            inputs,
            baselines=refs,
            n_steps=n_steps,
            method=_CAPTUM_METHODS[quadrature],
            internal_batch_size=backend.batch_size,
        )
        integrals.append(result.detach().float().cpu().numpy())
    integrals_array = np.concatenate(integrals)
    if quadrature == "trapezoid":
        integrals_array = integrals_array * np.float32(n_steps / (n_steps - 1))
    if not np.isfinite(integrals_array).all():
        raise ValueError("Nonfinite input gradient")
    return integrals_array


def expected_integrated_gradients(
    backend: GradientBackend,
    x: np.ndarray,
    references: np.ndarray,
    weights: np.ndarray,
    steps: int = 25,
    quadrature: Quadrature = "trapezoid",
    engine: IGEngine = "auto",
) -> ExpectedIG:
    """Expected Integrated Gradients of ``weights @ readout`` from ``references``.

    Each reference is integrated separately (``steps`` intervals, trapezoid
    or Gauss-Legendre nodes) before forming its allocation
    ``integral * (x - reference)``; allocations are then averaged. With one
    reference this is ordinary Integrated Gradients from that baseline.
    Check ``relative_residual`` (or ``scaled_residual``) and
    :func:`~cerberus.interpret.step_convergence` to choose ``steps``.

    Args:
        backend: A :class:`~cerberus.interpret.ReadoutBackend` (PyTorch) or
            any :class:`~cerberus.interpret.GradientBackend`; its
            ``batch_size`` sets the path batch.
        x: One-hot DNA ``(4, L)``.
        references: ``(R, 4, L)``, e.g. :func:`~cerberus.interpret.shuffled_references`.
        weights: ``(T,)`` readout weights (:func:`~cerberus.interpret.readout_weights`).
        steps: Integration intervals (trapezoid) or nodes (Gauss-Legendre).
        quadrature: ``"trapezoid"`` or ``"gausslegendre"``.
        engine: ``"captum"`` integrates with Captum (PyTorch backends only);
            ``"backend"`` with the backend's own gradients (any engine; this
            reproduces the PBMC benchmark bit for bit); ``"auto"`` picks
            Captum for a :class:`~cerberus.interpret.ReadoutBackend` and the
            backend otherwise.
    """
    x = np.asarray(x, dtype=np.float32)
    references = np.asarray(references, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    if x.ndim != 2 or references.ndim != 3 or references.shape[1:] != x.shape or steps < 1:
        raise ValueError("Invalid DNA/reference shapes or integration steps")
    if quadrature not in _CAPTUM_METHODS:
        raise ValueError(f"Unknown quadrature: {quadrature}")
    if engine == "auto":
        engine = "captum" if isinstance(backend, ReadoutBackend) else "backend"
    if engine == "captum":
        if not isinstance(backend, ReadoutBackend):
            raise TypeError("engine='captum' needs a PyTorch ReadoutBackend")
        per_reference = _captum_path_integrals(backend, x, references, weights, steps, quadrature)
        label = f"captum {estimator_versions()['captum']}"
    elif engine == "backend":
        if not has_gradient(backend):
            raise TypeError(f"{type(backend).__name__} has no gradient(); Expected IG needs a GradientBackend")
        per_reference = _backend_path_integrals(backend, x, references, weights, steps, quadrature)
        label = "backend"
    else:
        raise ValueError(f"Unknown engine {engine!r}; expected 'auto', 'captum' or 'backend'")
    mean_gradient = per_reference.mean(axis=0)
    allocations = (per_reference * (x[None] - references)).mean(axis=0)
    # Hypothetical base substitution against each reference; the observed-base
    # projection sums to the same total as the complete allocation above.
    reference_projection = (per_reference * references).sum(axis=1).mean(axis=0)
    hypothetical = mean_gradient - reference_projection[None]
    centered = mean_gradient - mean_gradient.mean(axis=0, keepdims=True)
    endpoints = backend.predict(np.concatenate([x[None], references])) @ weights
    difference = float(endpoints[0] - endpoints[1:].mean())
    residual = float(allocations.sum(dtype=np.float64) - difference)
    return ExpectedIG(
        expected_ig=allocations,
        hypothetical_ig=hypothetical,
        path_centered=centered,
        mean_gradient=mean_gradient,
        difference=difference,
        residual=residual,
        relative_residual=abs(residual) / max(abs(difference), 1e-3),
        engine=label,
    )


# --------------------------------------------------------------------------
# DeepLIFT-SHAP and in-silico mutagenesis (tangermeme)
# --------------------------------------------------------------------------


def deep_lift_shap(
    readout: torch.nn.Module,
    x: np.ndarray,
    weights: np.ndarray,
    *,
    references: np.ndarray | None = None,
    n_shuffles: int = 20,
    seed: int = 0,
    hypothetical: bool = False,
    batch_size: int = 32,
    device: torch.device | str | None = None,
    warning_threshold: float = 1e-3,
    additional_nonlinear_ops: dict | None = None,
) -> np.ndarray:
    """DeepLIFT-SHAP of the weighted readout, by :func:`tangermeme.deep_lift_shap.deep_lift_shap`.

    tangermeme checks conservation (attributions sum to the readout
    difference from the references) and raises when the convergence delta
    exceeds ``warning_threshold``. That happens when the model uses an
    operation DeepLIFT has no rule for (gating, normalization, functional
    activations); register such modules with ``additional_nonlinear_ops`` or
    use :func:`expected_integrated_gradients` instead.

    Args:
        readout: Maps ``(B, 4, L)`` to ``(B, T)``. Put in eval mode.
        x: One-hot DNA ``(4, L)`` or ``(N, 4, L)``.
        weights: ``(T,)`` condition weights.
        references: ``(R, 4, L)`` shared by every sequence, or
            ``(N, R, 4, L)``. Default: ``n_shuffles`` dinucleotide shuffles
            drawn by tangermeme with ``random_state=seed``.
        n_shuffles: References per sequence when ``references`` is None.
        seed: ``random_state`` for the default references.
        hypothetical: Return hypothetical scores for all four bases (the
            TF-MoDISco input) instead of observed-base attributions.
        batch_size: Sequence-reference pairs per pass.
        device: Default: the readout's parameter device.
        warning_threshold: Largest accepted convergence delta.
        additional_nonlinear_ops: Passed to tangermeme.
    """
    try:
        from tangermeme.deep_lift_shap import deep_lift_shap as tangermeme_deep_lift_shap  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover - exercised only without extras
        raise _tangermeme_missing() from exc
    batch, single = _as_batch(x)
    target, target_device = _scalar_target(readout, weights, device)
    if references is None:
        reference_arg: Any = None
    else:
        refs = np.asarray(references, dtype=np.float32)
        if refs.ndim == 3:
            refs = np.broadcast_to(refs[None], (len(batch), *refs.shape))
        if refs.ndim != 4 or refs.shape[0] != len(batch) or refs.shape[2:] != batch.shape[1:]:
            raise ValueError(f"references must be (R, 4, L) or (N, R, 4, L), got {np.shape(references)}")
        reference_arg = torch.from_numpy(np.array(refs, dtype=np.float32, copy=True))
        n_shuffles = refs.shape[1]
    kwargs: dict[str, Any] = {} if reference_arg is None else {"references": reference_arg}
    with _tangermeme_device(target_device) as device_name:
        scores = tangermeme_deep_lift_shap(
            _Column(target),
            torch.as_tensor(batch),
            target=0,
            batch_size=batch_size,
            n_shuffles=n_shuffles,
            hypothetical=hypothetical,
            warning_threshold=warning_threshold,
            additional_nonlinear_ops=additional_nonlinear_ops,
            device=device_name,
            random_state=seed,
            **kwargs,
        )
    result = scores.detach().float().cpu().numpy()
    return result[0] if single else result


def ism(
    readout: torch.nn.Module,
    x: np.ndarray,
    weights: np.ndarray,
    *,
    start: int = 0,
    end: int | None = None,
    batch_size: int = 32,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Readout change of every single-base substitution, by tangermeme's saturation mutagenesis.

    Calls :func:`tangermeme.saturation_mutagenesis.saturation_mutagenesis`
    with ``raw_outputs=True`` and returns the plain differences, not
    tangermeme's default z-scored aggregate.

    Args:
        readout: Maps ``(B, 4, L)`` to ``(B, T)``. Put in eval mode.
        x: One-hot DNA ``(4, L)`` or ``(N, 4, L)``.
        weights: ``(T,)`` condition weights.
        start: First mutated position.
        end: One past the last mutated position. Default: the sequence end.
        batch_size: Sequences per forward pass.
        device: Default: the readout's parameter device.

    Returns:
        ``(4, L)`` (or ``(N, 4, L)``): entry ``[b, p]`` is the weighted
        readout with base ``b`` at position ``p`` minus the native readout.
        Zero at the observed base and outside ``[start, end)``.
    """
    try:
        from tangermeme.saturation_mutagenesis import saturation_mutagenesis  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover - exercised only without extras
        raise _tangermeme_missing() from exc
    batch, single = _as_batch(x)
    length = batch.shape[-1]
    end = length if end is None else end
    if not 0 <= start < end <= length:
        raise ValueError(f"Need 0 <= start < end <= {length}, got start={start}, end={end}")
    target, target_device = _scalar_target(readout, weights, device)
    with _tangermeme_device(target_device) as device_name:
        native, mutated = saturation_mutagenesis(
            _Column(target),
            torch.as_tensor(batch),
            start=start,
            end=end,
            batch_size=batch_size,
            raw_outputs=True,
            device=device_name,
        )
    native_np = native.detach().float().cpu().numpy()[:, 0]
    mutated_np = mutated.detach().float().cpu().numpy()[..., 0]
    result = np.zeros_like(batch)
    result[:, :, start:end] = mutated_np - native_np[:, None, None]
    result[batch.astype(bool)] = 0.0
    return result[0] if single else result
