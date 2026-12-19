"""Quantities: which per-task value is read from a model and from the observed tracks.

A multi-task profile + count model returns, per locus, profile ``logits`` ``(B, T, L)`` and
``log_counts`` ``(B, T)``. A :class:`Quantity` picks one value per task, ``(B, T)``, out of that
output, and gives the matching value of the observed tracks ``(B, T, L)``. A model with a scalar
log-count head and no profile (:class:`~cerberus.models.alphagenome.AlphaGenomeFinetune`) returns
a :class:`~cerberus.output.LogCountOutput`, which has ``log_counts`` and no ``logits``: its
``"log_counts"`` quantity is read like a count head's, and it has no profile quantities. A loss term, a metric
and an attribution readout that all say "log counts" then use one definition. How the ``T`` values
are combined afterwards (one task, one-vs-rest, a lineage balance, ...) is a
:class:`~cerberus.contrast.ContrastBasis`; a readout is a quantity and a basis.

Two choices define a quantity:

- ``output``: ``"log_counts"`` (the count head), ``"profile_window_sum"`` (profile logits summed
  over a window of output bins), ``"pred_count_window_sum"`` (predicted counts,
  ``softmax(logits) * exp(log_counts)``, summed over a window) or ``"profile_shape"`` (how far
  the predicted profile is from flat, :func:`profile_shape`; the profile attribution target of
  BPNet and ChromBPNet).
- ``branch``: ``"total"`` (the model's output) or ``"accessibility"`` (a bias-factorized model's
  accessibility branch alone, without the Tn5 bias branch). A model without a bias branch has no
  ``"accessibility"`` branch; its total already is accessibility.

The log-count contract is written once here, as functions on tensors:

- :func:`observed_counts` and :func:`observed_log_counts`: ``log(sum_l targets + pseudocount)``.
- :func:`predicted_log_counts`: the model's per-task log counts in that same
  ``log(count + pseudocount)`` space.
- :func:`total_log_counts`: one log count per locus, summed over tasks.
- :func:`log_count_contrasts`: predicted and observed log counts read on the same contrast basis.
- :func:`log_count_deltas`: predicted and observed log fold change between two channels.

Example::

    quantity = Quantity("log_counts", branch="accessibility")
    readout = quantity.readout(model)                    # module: (B, 4, L) -> (B, T)
    values = quantity.predicted(model(x))                # (B, T) from a model output
    observed = quantity.observed(targets, pseudocount)   # (B, T) from observed tracks
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from cerberus.contrast import ContrastBasis, pair_basis
from cerberus.pseudocount import _log_count_plus_pseudocount

OUTPUTS = ("log_counts", "profile_window_sum", "pred_count_window_sum", "profile_shape")
# Outputs that take a ``window`` of output bins, and outputs the observed tracks also have.
_WINDOW_OUTPUTS = ("profile_window_sum", "pred_count_window_sum")
_OBSERVED_OUTPUTS = ("log_counts", "pred_count_window_sum")
BRANCHES = ("total", "accessibility")


class _ProfileCount(Protocol):
    """What :meth:`Quantity.predicted` reads from a profile + count output."""

    logits: torch.Tensor
    log_counts: torch.Tensor


class _LogCounts(Protocol):
    """What :meth:`Quantity.predicted` reads from a log-count output with no profile
    (:class:`~cerberus.output.LogCountOutput`)."""

    @property
    def log_counts(self) -> torch.Tensor: ...


# ---------------------------------------------------------------------- log-count contract


def observed_counts(targets: torch.Tensor, *, per_task: bool = True) -> torch.Tensor:
    """Observed counts of ``(B, T, L)`` tracks: ``(B, T)``, or ``(B,)`` summed over tasks.

    ``targets`` are linear counts; undo a ``log1p`` target transform before calling.
    """
    if targets.ndim != 3:
        raise ValueError(f"targets must be (B, T, L), got shape {tuple(targets.shape)}")
    return targets.sum(dim=-1) if per_task else targets.sum(dim=(1, 2))


def observed_log_counts(
    targets: torch.Tensor, pseudocount: float, *, per_task: bool = True
) -> torch.Tensor:
    """``log(observed_counts + pseudocount)``: ``(B, T)``, or ``(B,)`` when ``per_task=False``.

    ``pseudocount`` is in the units of ``targets`` (``ModelConfig.count_pseudocount``).
    """
    return torch.log(observed_counts(targets, per_task=per_task) + pseudocount)


def predicted_log_counts(
    log_counts: torch.Tensor, pseudocount: float, *, includes_pseudocount: bool
) -> torch.Tensor:
    """Predicted per-task log counts in ``log(count + pseudocount)`` space, as float32.

    Args:
        log_counts: A count head's output, ``(B, T)``.
        pseudocount: The pseudocount of the space to return.
        includes_pseudocount: True when ``log_counts`` already are ``log(count + pseudocount)``
            (MSE-family losses, see :func:`cerberus.output.get_log_count_params`); they are
            returned unchanged. False when they are ``log(count)`` (Poisson and
            negative-binomial losses); the pseudocount is added in linear space.
    """
    if includes_pseudocount:
        return log_counts.float()
    return _log_count_plus_pseudocount(log_counts, pseudocount)


def total_log_counts(
    log_counts: torch.Tensor, pseudocount: float, *, includes_pseudocount: bool
) -> torch.Tensor:
    """One log count per locus from per-task log counts ``(B, T)``: ``(B,)``.

    When ``log_counts`` are ``log(count + pseudocount)``, each task's pseudocount is removed,
    the counts are summed and one pseudocount is added back, giving ``log(total + pseudocount)``
    rather than the ``log(total + T * pseudocount)`` of a plain ``logsumexp``.
    """
    if includes_pseudocount:
        total = (torch.exp(log_counts.float()) - pseudocount).clamp_min(0.0).sum(dim=1)
        return torch.log(total + pseudocount)
    return torch.logsumexp(log_counts.float(), dim=1)


def log_count_contrasts(
    log_counts: torch.Tensor,
    targets: torch.Tensor,
    basis: ContrastBasis,
    *,
    pseudocount: float,
    includes_pseudocount: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predicted and observed log counts on one contrast basis, each ``(B, K)``.

    Both sides are in ``log(count + pseudocount)`` space before the basis is applied, so a loss
    term and the metric reported for it compare the same pair of tensors.

    Args:
        log_counts: Predicted per-task log counts ``(B, T)``.
        targets: Observed linear tracks ``(B, T, L)``.
        basis: Contrast basis over the same ``T`` tasks.
        pseudocount: Pseudocount of the log-count space.
        includes_pseudocount: See :func:`predicted_log_counts`.
    """
    predicted = basis.project(
        predicted_log_counts(
            log_counts, pseudocount, includes_pseudocount=includes_pseudocount
        )
    )
    observed = basis.project_log(observed_counts(targets) + pseudocount)
    return predicted, observed


def log_count_deltas(
    log_counts: torch.Tensor,
    targets: torch.Tensor,
    minus: int,
    plus: int,
    *,
    pseudocount: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predicted and observed log fold change of channel ``plus`` over ``minus``, each ``(B,)``.

    The pair that :class:`cerberus.loss.DifferentialCountLoss` trains and the differential
    log-count metrics report. ``pseudocount`` is added to both counts in linear space, which
    shrinks the log ratio toward zero where both channels are at the noise floor:

    - predicted: ``log(exp(log_counts[:, plus]) + pc) - log(exp(log_counts[:, minus]) + pc)``;
    - observed: ``log((count[:, plus] + pc) / (count[:, minus] + pc))``.

    Each side is the single row of :func:`cerberus.contrast.pair_basis` over its own channels,
    so ``targets`` may carry more channels than the count head.
    """
    predicted = pair_basis(log_counts.shape[-1], minus, plus).project(
        predicted_log_counts(log_counts, pseudocount, includes_pseudocount=False)
    )
    observed = pair_basis(targets.shape[1], minus, plus).project_log(
        observed_counts(targets) + pseudocount
    )
    return predicted[..., 0], observed[..., 0]


# ---------------------------------------------------------------------- profile shape


def profile_shape(logits: torch.Tensor) -> torch.Tensor:
    """How far each task's predicted profile is from flat: ``(B, T, L)`` to ``(B, T)``.

    ``sum_l p_l * (z_l - mean_l z)`` with ``p = softmax(z)`` over the ``L`` positions of one
    task. This is the scalar BPNet and ChromBPNet attribute for the profile head (ChromBPNet's
    ``get_weightedsum_meannormed_logits``), computed for each task separately.

    - The value does not change when a constant is added to a task's logits, is 0 for a flat
      profile, and equals ``KL(p || uniform) + KL(uniform || p)``. It does not depend on the
      count head, so it is the complement of ``"log_counts"``: total counts say how many reads,
      this says how unevenly they are placed.
    - ``p`` is detached: the gradient treats the probabilities as fixed weights, as in BPNet and
      ChromBPNet, so ``d value / d z_l = p_l - 1 / L``. This is not the gradient of the
      symmetric KL divergence.
    """
    if logits.ndim != 3:
        raise ValueError(f"logits must be (B, T, L), got shape {tuple(logits.shape)}")
    centred = logits - logits.mean(dim=-1, keepdim=True)
    weights = torch.softmax(centred.detach(), dim=-1)
    return (weights * centred).sum(dim=-1)


# ---------------------------------------------------------------------- Quantity


@dataclass(frozen=True)
class Quantity:
    """One value per task, read from a model output and from the observed tracks.

    Args:
        output: One of :data:`OUTPUTS`.
        branch: One of :data:`BRANCHES`. Used by :meth:`readout`, which runs the model.
        window: ``(start, end)`` output bins of the two ``*_window_sum`` outputs (the other
            outputs take none); ``None`` sums
            every bin. A single bin is ``(i, i + 1)``.
    """

    output: str = "log_counts"
    branch: str = "total"
    window: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if self.output not in OUTPUTS:
            raise ValueError(
                f"Unknown output {self.output!r}; expected one of {OUTPUTS}"
            )
        if self.branch not in BRANCHES:
            raise ValueError(
                f"Unknown branch {self.branch!r}; expected one of {BRANCHES}"
            )
        if self.window is not None:
            if self.output not in _WINDOW_OUTPUTS:
                raise ValueError(
                    f"window applies to the *_window_sum outputs, not {self.output}"
                )
            start, end = (int(v) for v in self.window)
            if not 0 <= start < end:
                raise ValueError(
                    f"window must satisfy 0 <= start < end, got {self.window}"
                )
            object.__setattr__(self, "window", (start, end))

    @property
    def has_observed(self) -> bool:
        """Whether the observed tracks have a matching value (the profile-logit outputs do not)."""
        return self.output in _OBSERVED_OUTPUTS

    def _window(self, length: int) -> tuple[int, int]:
        start, end = (0, length) if self.window is None else self.window
        if not 0 <= start < end <= length:
            raise ValueError(
                f"Invalid window [{start}, {end}) for output length {length}."
            )
        return start, end

    def predicted(self, output: _ProfileCount | _LogCounts) -> torch.Tensor:
        """The quantity of every task, ``(B, T)``, from one model output.

        ``output`` is one of:

        - a profile + count output with ``logits`` ``(B, T, L)`` and ``log_counts`` ``(B, T)``
          (:class:`~cerberus.output.ProfileCountOutput`); every quantity can be read;
        - a :class:`~cerberus.output.LogCountOutput` with ``log_counts`` ``(B, T)`` and no
          profile (:class:`~cerberus.models.alphagenome.AlphaGenomeFinetune`). Only
          ``"log_counts"`` can be read; the three profile quantities raise.

        A plain :class:`~cerberus.output.PeakRegressionOutput` has no ``log_counts`` and is not
        read: its scalars need not be log counts (DeepPBMC's are linear signal).

        ``branch`` is not applied here: pass the output of the branch to read, or use
        :meth:`readout`.

        ``"pred_count_window_sum"`` scales each task's profile by ``exp(log_counts)``. For a
        model trained with a count pseudocount that is ``count + pseudocount``; for a model with
        one shared count ``(B, 1)`` every task is scaled by that total.
        """
        if self.output == "log_counts":
            return output.log_counts
        logits = getattr(output, "logits", None)
        if logits is None:
            raise ValueError(
                f"{self.output} reads profile logits and {type(output).__name__} has none"
            )
        if self.output == "profile_shape":
            return profile_shape(logits)
        start, end = self._window(logits.shape[-1])
        if self.output == "profile_window_sum":
            return logits[:, :, start:end].sum(dim=-1)
        counts = torch.softmax(logits, dim=-1) * torch.exp(output.log_counts).unsqueeze(
            -1
        )
        return counts[:, :, start:end].sum(dim=-1)

    def observed(self, targets: torch.Tensor, pseudocount: float = 0.0) -> torch.Tensor:
        """The matching value of observed linear tracks ``(B, T, L)``, shape ``(B, T)``.

        - ``"log_counts"``: ``log(sum_l targets + pseudocount)``.
        - ``"pred_count_window_sum"``: counts in the window (``pseudocount`` is not used).
        - ``"profile_window_sum"`` has no observed value: profile logits are defined only up to
          a constant per task.
        - ``"profile_shape"`` has no observed value: it needs the log probability of every
          position, which is not finite where a track has no reads.
        """
        if self.output == "log_counts":
            return observed_log_counts(targets, pseudocount)
        if self.output not in _OBSERVED_OUTPUTS:
            hint = (
                "; compare pred_count_window_sum instead"
                if self.output == "profile_window_sum"
                else ""
            )
            raise ValueError(f"{self.output} has no observed value{hint}")
        if targets.ndim != 3:
            raise ValueError(
                f"targets must be (B, T, L), got shape {tuple(targets.shape)}"
            )
        start, end = self._window(targets.shape[-1])
        return targets[:, :, start:end].sum(dim=-1)

    def readout(self, model: torch.nn.Module) -> QuantityReadout:
        """A module mapping sequences ``(B, 4, L)`` to this quantity ``(B, T)`` on ``branch``."""
        return QuantityReadout(model, self)

    def to_dict(self) -> dict[str, Any]:
        """The ``score_config.readout.quantity`` record of a run (see :mod:`cerberus.components`)."""
        record: dict[str, Any] = {"output": self.output, "branch": self.branch}
        if self.window is not None:
            record["window"] = list(self.window)
        return record

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Quantity:
        window = data.get("window")
        return cls(
            output=data.get("output", "log_counts"),
            branch=data.get("branch", "total"),
            window=None if window is None else (int(window[0]), int(window[1])),
        )


class QuantityReadout(torch.nn.Module):
    """A :class:`Quantity` of a model: sequences ``(B, 4, L)`` to per-task values ``(B, T)``.

    Args:
        model: A model returning :class:`~cerberus.output.ProfileCountOutput`, or, for
            ``"log_counts"`` on ``branch="total"``, a scalar log-count model returning
            :class:`~cerberus.output.LogCountOutput`
            (:class:`~cerberus.models.alphagenome.AlphaGenomeFinetune`).
        quantity: What to read. With ``branch="accessibility"`` the model must expose its
            accessibility branch: ``accessibility_log_counts(x)`` for log counts and
            ``accessibility_output(x)`` for the profile outputs
            (:class:`cerberus.models.chrombpnet.ChromBPNet` has both).

    Combine the ``T`` values with :class:`cerberus.interpret.WeightedReadout` (one scalar per
    sequence) or :class:`cerberus.interpret.ContrastReadout` (every row of a basis).
    """

    def __init__(self, model: torch.nn.Module, quantity: Quantity) -> None:
        super().__init__()
        if quantity.branch == "accessibility":
            needed = (
                "accessibility_log_counts"
                if quantity.output == "log_counts"
                else "accessibility_output"
            )
            if not hasattr(model, needed):
                raise ValueError(
                    f"{type(model).__name__} has no accessibility branch; use branch='total'"
                )
        self.model = model
        self.quantity = quantity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quantity.branch == "total":
            return self.quantity.predicted(self.model(x))
        if self.quantity.output == "log_counts":
            return self.model.accessibility_log_counts(x)  # type: ignore[operator]
        return self.quantity.predicted(self.model.accessibility_output(x))  # type: ignore[operator]
