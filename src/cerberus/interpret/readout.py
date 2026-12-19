"""What is attributed: the Readout component.

A readout is two choices: the quantity read per task
(:class:`cerberus.quantity.Quantity`: log counts, a profile window or
predicted counts, on the total or the accessibility branch) and how the tasks
are combined (:class:`cerberus.contrast.ContrastBasis`).

- :class:`LogCountsReadout` (the log-count
  :class:`~cerberus.quantity.QuantityReadout`), :func:`readout_weights`,
  :class:`WeightedReadout` and :class:`ContrastReadout`: per-condition values
  and weighted or contrast readouts of them.
- :class:`AttributionTarget`: one scalar per sequence from a named
  ``reduction`` that fixes both choices at once (one channel, a pairwise
  delta, one-vs-rest). It computes them through the same
  :class:`~cerberus.quantity.Quantity` and
  :class:`~cerberus.contrast.ContrastBasis`. Moved here from
  ``cerberus.attribution``, which still re-exports it.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch

from cerberus.contrast import ContrastBasis, pair_basis, standard_basis
from cerberus.quantity import Quantity, QuantityReadout

ReadoutMode = Literal["absolute", "mean_ovr"]
READOUT_MODES: tuple[ReadoutMode, ...] = ("absolute", "mean_ovr")


class LogCountsReadout(QuantityReadout):
    """Per-condition log counts ``(B, T)`` of a Cerberus model.

    The ``"log_counts"`` case of :class:`~cerberus.quantity.QuantityReadout`;
    use that class for the profile-window and predicted-count quantities.

    Args:
        model: A model returning :class:`~cerberus.output.ProfileCountOutput`, or a scalar
            log-count model returning :class:`~cerberus.output.LogCountOutput`
            (:class:`~cerberus.models.alphagenome.AlphaGenomeFinetune`; ``"total"`` only).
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
        if branch not in ("total", "accessibility"):
            raise ValueError(f"branch must be 'total' or 'accessibility', got {branch!r}")
        super().__init__(model, Quantity("log_counts", branch=branch))
        self.branch = branch


def readout_weights(target: int, n_tasks: int, mode: ReadoutMode = "absolute") -> np.ndarray:
    """Condition weights of a readout: one-hot, or target minus mean of the rest.

    Row ``target`` of :meth:`cerberus.contrast.ContrastBasis.absolute` or
    :meth:`~cerberus.contrast.ContrastBasis.one_vs_rest`, as float32. For pairwise, lineage, PCA
    or custom rows use :meth:`ContrastBasis.row` directly.
    """
    if not 0 <= target < n_tasks:
        raise ValueError(f"target={target} is out of range for {n_tasks} conditions")
    if mode == "mean_ovr":
        if n_tasks < 2:
            raise ValueError("mean_ovr readout requires at least two conditions")
    elif mode != "absolute":
        raise ValueError(f"Unknown readout mode {mode!r}; expected one of {READOUT_MODES}")
    basis = standard_basis("one_vs_rest" if mode == "mean_ovr" else "absolute", n_tasks)
    return basis.weights[target].astype(np.float32)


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
        values = self.readout(x)
        if values.shape[-1] != self.weights.shape[0]:
            # A model with one shared count would otherwise broadcast over the weights.
            raise ValueError(
                f"The readout gives {values.shape[-1]} value(s) per sequence and the "
                f"weights name {self.weights.shape[0]} task(s)"
            )
        return (values * self.weights).sum(-1)


class ContrastReadout(torch.nn.Module):
    """Every row of a :class:`~cerberus.contrast.ContrastBasis`, shape ``(B, K)``.

    Args:
        readout: Maps ``(B, 4, L)`` to ``(B, T)``, e.g. :class:`LogCountsReadout`.
        basis: Contrast basis over the same ``T`` tasks, in the readout's channel order.

    For one scalar per sequence (what Captum and tangermeme attribute), use
    ``WeightedReadout(readout, basis.row(name))``.
    """

    def __init__(self, readout: torch.nn.Module, basis: ContrastBasis) -> None:
        super().__init__()
        self.readout = readout
        self.basis = basis

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.basis.project(self.readout(x))


TARGET_REDUCTIONS = {
    "log_counts",
    "profile_bin",
    "profile_window_sum",
    "pred_count_bin",
    "pred_count_window_sum",
    "profile_shape",
    "one_vs_rest_log_counts",
    "delta_log_counts",
    "delta_profile_window_sum",
}

_DELTA_REDUCTIONS = frozenset({"delta_log_counts", "delta_profile_window_sum"})

# Reductions that read only the per-task log counts. A scalar log-count model
# (:class:`~cerberus.output.LogCountOutput`) supports these and no other.
_LOG_COUNT_REDUCTIONS = frozenset(
    {"log_counts", "delta_log_counts", "one_vs_rest_log_counts"}
)

# Single-channel reductions that read a window (or one bin) of a profile output.
_WINDOW_REDUCTIONS = {
    "profile_bin": "profile_window_sum",
    "profile_window_sum": "profile_window_sum",
    "pred_count_bin": "pred_count_window_sum",
    "pred_count_window_sum": "pred_count_window_sum",
}


class AttributionTarget(torch.nn.Module):
    """Wrap Cerberus model output into a scalar target tensor.

    The ``reduction`` argument names the strategy used to reduce the model's
    multi-channel / multi-bin output to a single scalar per batch element,
    which is what attribution methods (ISM, TISM, IG, DLS) differentiate.
    Each reduction is one :class:`~cerberus.quantity.Quantity` read on one row
    of a :class:`~cerberus.contrast.ContrastBasis`;
    :data:`cerberus.components.TARGET_REDUCTION_READOUT` lists the pairs.

    ``channels`` is either a single ``int`` (for the single-channel
    reductions) or a ``(cond_a_idx, cond_b_idx)`` pair (for the two delta
    reductions, which compute ``f_B - f_A``). Arity is validated at
    construction time.

    Reductions:

    ``"log_counts"``
        ``log_counts[:, channels]``. Total binding / accessibility.

    ``"profile_bin"``
        ``logits[:, channels, bin_index]``. A single profile bin.

    ``"profile_window_sum"``
        ``logits[:, channels, window_start:window_end].sum(-1)``. Summed
        profile over a window.

    ``"pred_count_bin"``
        Softmax-normalised profile × ``exp(log_counts)`` at ``bin_index``.

    ``"pred_count_window_sum"``
        Softmax-normalised profile × ``exp(log_counts)`` summed over a window.

    ``"profile_shape"``
        :func:`cerberus.quantity.profile_shape` of one channel:
        ``sum_l softmax(z)_l * (z_l - mean(z))`` over every output bin, with the
        softmax weights detached. The profile attribution target of BPNet and
        ChromBPNet: which bases decide where reads fall, independently of how
        many there are.

    ``"delta_log_counts"``
        ``log_counts[:, channels[1]] - log_counts[:, channels[0]]``. Attributes
        features that change total binding / accessibility between two
        conditions. Aligned with the
        :class:`~cerberus.loss.DifferentialCountLoss` training objective
        (Naqvi et al. 2025). Required for nonlinear attribution
        (DeepLIFT / DeepLIFTSHAP) where ``attr(f_B) - attr(f_A)`` does not
        equal ``attr(f_B - f_A)``.

    ``"one_vs_rest_log_counts"``
        Computes ``log_counts[:, channels]`` minus the mean of every other
        channel, independently of the training objective or model architecture.

    ``"delta_profile_window_sum"``
        ``(logits[:, channels[1]] - logits[:, channels[0]])[:, start:end].sum(-1)``.
        Attributes features that change the binding-footprint shape.

    The three log-count reductions (``"log_counts"``, ``"delta_log_counts"``,
    ``"one_vs_rest_log_counts"``) also accept a model whose scalar head predicts
    one log count per task and returns :class:`~cerberus.output.LogCountOutput`
    (:class:`~cerberus.models.alphagenome.AlphaGenomeFinetune`). Such a model has
    no profile, so the other reductions raise. A model returning a plain
    :class:`~cerberus.output.PeakRegressionOutput` (DeepPBMC, linear signal) has
    no log counts and is not accepted.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        reduction: str,
        channels: int | tuple[int, int],
        bin_index: int | None = None,
        window_start: int | None = None,
        window_end: int | None = None,
    ) -> None:
        super().__init__()
        if reduction not in TARGET_REDUCTIONS:
            raise ValueError(
                f"Unsupported reduction: {reduction!r}. "
                f"Must be one of {sorted(TARGET_REDUCTIONS)}."
            )
        if reduction in _DELTA_REDUCTIONS:
            if not (
                isinstance(channels, tuple)
                and len(channels) == 2
                and all(
                    isinstance(c, int) and not isinstance(c, bool) for c in channels
                )
            ):
                raise TypeError(
                    f"Reduction {reduction!r} requires channels=(cond_a_idx, "
                    f"cond_b_idx) as a 2-tuple of ints, got {channels!r}."
                )
            if channels[0] == channels[1]:
                raise ValueError(
                    f"channels must differ for delta reductions, got both={channels[0]}"
                )
        else:
            if not (isinstance(channels, int) and not isinstance(channels, bool)):
                raise TypeError(
                    f"Reduction {reduction!r} requires channels: int, got {channels!r}."
                )

        self.model = model
        self.reduction = reduction
        self.channels = channels
        self.bin_index = bin_index
        self.window_start = window_start
        self.window_end = window_end

    def _check_single_channel(self, n_channels: int) -> int:
        channel = self.channels
        assert isinstance(channel, int)
        if not (0 <= channel < n_channels):
            raise ValueError(
                f"Requested channel={channel}, but target has {n_channels} channels."
            )
        return channel

    def _check_delta_channels(self, n_channels: int) -> tuple[int, int]:
        assert isinstance(self.channels, tuple)
        a, b = self.channels
        for name, idx in (("cond_a_idx", a), ("cond_b_idx", b)):
            if not (0 <= idx < n_channels):
                raise ValueError(
                    f"{name}={idx} is out of range for output with {n_channels} channels."
                )
        return a, b

    def _resolve_window(self, length: int) -> tuple[int, int]:
        start = 0 if self.window_start is None else self.window_start
        end = length if self.window_end is None else self.window_end
        if not (0 <= start < end <= length):
            raise ValueError(
                f"Invalid window [{start}, {end}) for output length {length}."
            )
        return start, end

    def _resolve_bin(self, length: int) -> int:
        if self.bin_index is None:
            return length // 2
        if not (0 <= self.bin_index < length):
            raise ValueError(
                f"Invalid bin_index={self.bin_index} for output length {length}."
            )
        return self.bin_index

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        log_counts = Quantity("log_counts").predicted(out)

        if self.reduction == "log_counts":
            channel = self._check_single_channel(log_counts.shape[1])
            return log_counts[:, channel]

        if self.reduction == "delta_log_counts":
            a, b = self._check_delta_channels(log_counts.shape[-1])
            return pair_basis(log_counts.shape[-1], a, b).project(log_counts)[:, 0]

        if self.reduction == "one_vs_rest_log_counts":
            num_channels = log_counts.shape[-1]
            if num_channels < 2:
                raise ValueError(
                    "one_vs_rest_log_counts requires at least two output channels"
                )
            channel = self._check_single_channel(num_channels)
            basis = standard_basis("one_vs_rest", num_channels)
            return basis.project(log_counts)[:, channel]

        if not hasattr(out, "logits"):
            raise ValueError(
                f"Reduction {self.reduction!r} reads profile logits and "
                f"{type(out).__name__} has none; a scalar log-count model supports "
                f"{sorted(_LOG_COUNT_REDUCTIONS)}."
            )
        logits = out.logits

        if self.reduction in _WINDOW_REDUCTIONS:
            channel = self._check_single_channel(logits.shape[1])
            length = logits.shape[-1]
            if self.reduction.endswith("_bin"):
                bin_index = self._resolve_bin(length)
                window = (bin_index, bin_index + 1)
            else:
                window = self._resolve_window(length)
            quantity = Quantity(_WINDOW_REDUCTIONS[self.reduction], window=window)
            return quantity.predicted(out)[:, channel]

        if self.reduction == "profile_shape":
            channel = self._check_single_channel(logits.shape[1])
            return Quantity("profile_shape").predicted(out)[:, channel]

        if self.reduction == "delta_profile_window_sum":
            a, b = self._check_delta_channels(logits.shape[1])
            start, end = self._resolve_window(logits.shape[-1])
            # Contrast each bin, then sum the window: the order of the original
            # ``(logits[:, b] - logits[:, a])[:, start:end].sum(-1)``.
            basis = pair_basis(logits.shape[1], a, b)
            return basis.project(logits[:, :, start:end], axis=1)[:, 0].sum(dim=-1)

        raise ValueError(f"Unsupported reduction: {self.reduction!r}")
