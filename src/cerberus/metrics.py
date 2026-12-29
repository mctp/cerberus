from typing import Any, ClassVar, cast

import torch
import torch.nn.functional as F
from torchmetrics import MeanAbsoluteError, MeanSquaredError, Metric, MetricCollection
from torchmetrics.regression import ConcordanceCorrCoef, PearsonCorrCoef
from torchmetrics.wrappers.abstract import WrapperMetric

from cerberus.contrast import standard_basis
from cerberus.output import (
    FactorizedProfileCountOutput,
    LogCountOutput,
    PeakRegressionOutput,
    ProfileCountOutput,
    ProfileLogits,
    ProfileLogRates,
)
from cerberus.quantity import (
    log_count_contrasts,
    log_count_deltas,
    observed_log_counts,
    predicted_log_counts,
    total_log_counts,
)


def _prepare_multitask_correlation_inputs(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    log1p_multiplier: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and optionally transform ``(region, task)`` tensors."""
    if predictions.shape != targets.shape:
        raise ValueError(
            "predictions and targets must have the same shape, got "
            f"{tuple(predictions.shape)} and {tuple(targets.shape)}"
        )
    if predictions.ndim != 2:
        raise ValueError(
            "multitask correlations require tensors shaped (regions, tasks), "
            f"got {tuple(predictions.shape)}"
        )

    predictions = predictions.float()
    targets = targets.float()
    if log1p_multiplier is not None:
        predictions = torch.log1p(log1p_multiplier * predictions.clamp_min(0.0))
        targets = torch.log1p(log1p_multiplier * targets)
    return predictions, targets


def _validate_log1p_multiplier(log1p_multiplier: float | None) -> None:
    """Reject invalid optional multipliers at metric construction."""
    if log1p_multiplier is not None and log1p_multiplier <= 0:
        raise ValueError("log1p_multiplier must be positive")


class PerTaskPearsonCorrCoef(PearsonCorrCoef):
    """Pearson correlation across regions independently for every task.

    Updates accept matching ``(regions, tasks)`` tensors. ``compute()``
    returns a length-``num_tasks`` tensor, preserving task order. A constant
    prediction or target column produces ``NaN`` for that task. When
    ``log1p_multiplier`` is set, both tensors are transformed before
    accumulation; predictions are clamped at zero first to match CREsted's
    non-negative peak-regression metric.
    """

    def __init__(
        self,
        num_tasks: int,
        *,
        log1p_multiplier: float | None = None,
        **kwargs: Any,
    ) -> None:
        if num_tasks < 2:
            raise ValueError("num_tasks must be at least 2")
        _validate_log1p_multiplier(log1p_multiplier)
        super().__init__(num_outputs=num_tasks, **kwargs)
        self.log1p_multiplier = log1p_multiplier

    def update(self, predictions: torch.Tensor, targets: torch.Tensor) -> None:
        predictions, targets = _prepare_multitask_correlation_inputs(
            predictions, targets, self.log1p_multiplier
        )
        if predictions.shape[1] != self.num_outputs:
            raise ValueError(
                f"expected {self.num_outputs} tasks, got {predictions.shape[1]}"
            )
        super().update(predictions, targets)


class FlattenedPearsonCorrCoef(PearsonCorrCoef):
    """One Pearson correlation pooled across all regions and tasks.

    Updates accept matching ``(regions, tasks)`` tensors and flatten them to
    one vector. This differs from averaging the correlations returned by
    :class:`PerTaskPearsonCorrCoef` because between-task scale differences
    contribute to the pooled statistic.
    """

    def __init__(
        self,
        *,
        log1p_multiplier: float | None = None,
        **kwargs: Any,
    ) -> None:
        _validate_log1p_multiplier(log1p_multiplier)
        super().__init__(num_outputs=1, **kwargs)
        self.log1p_multiplier = log1p_multiplier

    def update(self, predictions: torch.Tensor, targets: torch.Tensor) -> None:
        predictions, targets = _prepare_multitask_correlation_inputs(
            predictions, targets, self.log1p_multiplier
        )
        super().update(predictions.flatten(), targets.flatten())


class FlattenedConcordanceCorrCoef(ConcordanceCorrCoef):
    """One concordance correlation pooled across all regions and tasks."""

    def __init__(
        self,
        *,
        log1p_multiplier: float | None = None,
        **kwargs: Any,
    ) -> None:
        _validate_log1p_multiplier(log1p_multiplier)
        super().__init__(num_outputs=1, **kwargs)
        self.log1p_multiplier = log1p_multiplier

    def update(self, predictions: torch.Tensor, targets: torch.Tensor) -> None:
        predictions, targets = _prepare_multitask_correlation_inputs(
            predictions, targets, self.log1p_multiplier
        )
        super().update(predictions.flatten(), targets.flatten())


def _per_example_pearson(
    preds: torch.Tensor, target: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """
    Compute Pearson correlation per example along the last dimension.

    Args:
        preds: (B, C, L) predicted values.
        target: (B, C, L) target values.
        eps: Small constant to avoid division by zero.

    Returns:
        (B, C) tensor of per-example, per-channel Pearson correlations.
        Returns NaN where either preds or target has near-zero variance.
    """
    preds_c = preds - preds.mean(dim=-1, keepdim=True)
    target_c = target - target.mean(dim=-1, keepdim=True)
    cov = (preds_c * target_c).sum(dim=-1)
    denom = preds_c.pow(2).sum(dim=-1).sqrt() * target_c.pow(2).sum(dim=-1).sqrt()
    return torch.where(
        denom > eps, cov / denom, torch.tensor(float("nan"), device=preds.device)
    )


def _validate_differential_channel_indices(
    cond_a_idx: int, cond_b_idx: int
) -> tuple[int, int]:
    """Reject equal-index or negative-index configurations at construction.

    Matches :class:`cerberus.loss.DifferentialCountLoss`'s own validation so
    a metric and the loss it accompanies fail in the same way on the same
    misconfiguration.
    """
    if cond_a_idx == cond_b_idx:
        raise ValueError(
            f"cond_a_idx and cond_b_idx must differ, got both={cond_a_idx}"
        )
    for name, idx in (("cond_a_idx", cond_a_idx), ("cond_b_idx", cond_b_idx)):
        if idx < 0:
            raise ValueError(f"{name} must be non-negative, got {idx}")
    return cond_a_idx, cond_b_idx


def _extract_differential_log_count_pairs(
    preds: ProfileCountOutput,
    target: torch.Tensor,
    cond_a_idx: int,
    cond_b_idx: int,
    delta_count_pseudocount: float,
    log1p_targets: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive predicted and target delta-log-count scalars for each example.

    The same pair as :class:`cerberus.loss.DifferentialCountLoss`, from
    :func:`cerberus.quantity.log_count_deltas`: prediction is
    ``log((exp(log_counts[:, b]) + pc) / (exp(log_counts[:, a]) + pc))``
    and target is ``log((sum_b + pc) / (sum_a + pc))`` with sums over
    the length axis of the ``(B, N, L)`` targets tensor.
    """
    if not isinstance(preds, ProfileCountOutput):
        raise TypeError(
            "Differential log-count metrics require ProfileCountOutput, "
            f"got {type(preds).__name__}"
        )

    log_counts = preds.log_counts
    if log_counts.ndim != 2:
        raise ValueError(
            "Differential log-count metrics require log_counts of shape (B, N); "
            f"got {tuple(log_counts.shape)}"
        )
    n_channels = log_counts.shape[-1]
    a, b = cond_a_idx, cond_b_idx
    for name, idx in (("cond_a_idx", a), ("cond_b_idx", b)):
        if idx >= n_channels:
            raise ValueError(
                f"{name}={idx} is out of range for log_counts with "
                f"{n_channels} channels"
            )

    target = target.float()
    if log1p_targets:
        target = torch.expm1(target)
    if target.ndim != 3:
        raise ValueError(
            "Differential log-count metrics require targets of shape (B, N, L); "
            f"got {tuple(target.shape)}"
        )
    if target.shape[1] < n_channels:
        # Same minimum-channel check as the per-index range guard above,
        # but on the targets tensor — both must address the requested pair.
        raise ValueError(
            f"targets must have at least {n_channels} channels to cover "
            f"cond_a_idx={a} and cond_b_idx={b}, got shape {tuple(target.shape)}"
        )

    pred_delta, target_delta = log_count_deltas(  # (B,), (B,)
        log_counts, target, a, b, pseudocount=delta_count_pseudocount
    )
    return pred_delta.flatten(), target_delta.flatten()


def _extract_one_vs_rest_log_count_pairs(
    preds: ProfileCountOutput,
    target: torch.Tensor,
    *,
    num_tasks: int,
    count_pseudocount: float,
    log1p_targets: bool = False,
    log_counts_include_pseudocount: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive matching ``(batch, task)`` OVR offset-log-count tensors.

    Both sides are :func:`cerberus.quantity.log_count_contrasts` on the
    one-vs-rest :class:`~cerberus.contrast.ContrastBasis`, the pair
    :class:`cerberus.models.bpnet.MultitaskBPNetOneVsRestLoss` trains.
    """
    if not isinstance(preds, ProfileCountOutput):
        raise TypeError(
            "One-vs-rest log-count metrics require ProfileCountOutput, "
            f"got {type(preds).__name__}"
        )
    pred_log_counts = preds.log_counts
    if pred_log_counts.ndim != 2 or pred_log_counts.shape[1] != num_tasks:
        raise ValueError(
            "One-vs-rest log-count metrics require predictions shaped "
            f"(B, {num_tasks}), got {tuple(pred_log_counts.shape)}"
        )

    target = target.float()
    if log1p_targets:
        target = torch.expm1(target)
    if target.ndim != 3 or target.shape[1] != num_tasks:
        raise ValueError(
            "One-vs-rest log-count metrics require targets shaped "
            f"(B, {num_tasks}, L), got {tuple(target.shape)}"
        )
    pred_contrasts, target_contrasts = log_count_contrasts(
        pred_log_counts,
        target,
        standard_basis("one_vs_rest", num_tasks),
        pseudocount=count_pseudocount,
        includes_pseudocount=log_counts_include_pseudocount,
    )
    if pred_contrasts.shape != target_contrasts.shape:
        raise ValueError(
            "Predicted contrasts must match the target contrast shape; "
            f"got {tuple(pred_contrasts.shape)} and {tuple(target_contrasts.shape)}"
        )
    return pred_contrasts, target_contrasts


class ProfilePearsonCorrCoef(Metric):
    """
    Pearson Correlation Coefficient for profile probabilities.

    Computes Pearson correlation for each (example, channel) pair along the
    sequence length dimension, then averages across channels and examples.
    Numerically stable in float32 (no cross-batch accumulation of raw sums).

    Operates on probabilities (Softmax of logits or log_rates).
    """

    full_state_update: bool | None = False
    sum_corr: torch.Tensor
    count: torch.Tensor

    def __init__(self, log1p_targets: bool = False, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.log1p_targets = log1p_targets
        self.add_state("sum_corr", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state(
            "count", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum"
        )

    def update(
        self, preds: ProfileLogRates | ProfileLogits, target: torch.Tensor
    ) -> None:  # type: ignore[override]
        if isinstance(preds, ProfileLogRates):
            logits = preds.log_rates
        elif isinstance(preds, ProfileLogits):
            logits = preds.logits
        else:
            raise TypeError(
                "ProfilePearsonCorrCoef requires ProfileLogRates or ProfileLogits"
            )

        probs = F.softmax(logits, dim=-1)

        if self.log1p_targets:
            target = torch.expm1(target)

        corr = _per_example_pearson(probs.detach(), target.detach())  # (B, C)
        corr_mean = torch.nanmean(corr, dim=-1)  # (B,) — average over channels
        valid = ~torch.isnan(corr_mean)
        self.sum_corr += corr_mean[valid].sum()
        self.count += valid.sum()

    def compute(self) -> torch.Tensor:
        if self.count == 0:
            return torch.tensor(float("nan"), device=self.sum_corr.device)
        return (self.sum_corr / self.count).float()


class CountProfilePearsonCorrCoef(Metric):
    """
    Pearson Correlation for reconstructed profile counts (BPNet-style).

    Reconstructs predicted profile counts from (logits, log_counts) before
    computing per-example Pearson correlation along the sequence length.
    Numerically stable in float32.
    Preds = Softmax(logits) * (Exp(log_counts) - count_pseudocount).
    """

    full_state_update: bool | None = False
    sum_corr: torch.Tensor
    count: torch.Tensor

    def __init__(
        self, log1p_targets: bool = False, count_pseudocount: float = 1.0, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.log1p_targets = log1p_targets
        self.count_pseudocount = count_pseudocount
        self.add_state("sum_corr", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state(
            "count", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum"
        )

    def update(self, preds: ProfileCountOutput, target: torch.Tensor) -> None:  # type: ignore[override]
        if not isinstance(preds, ProfileCountOutput):
            raise TypeError("CountProfilePearsonCorrCoef requires ProfileCountOutput")

        logits = preds.logits
        log_counts = preds.log_counts

        probs = F.softmax(logits, dim=-1)
        total_counts = (
            torch.exp(log_counts.float()) - self.count_pseudocount
        ).clamp_min(0.0)

        if total_counts.dim() == 1:
            total_counts = total_counts.unsqueeze(1)

        # When log_counts is global (B, 1) but logits has C > 1 channels,
        # distribute the total count equally across channels so that
        # sum(preds_counts) = total, not C * total.
        n_channels = logits.shape[1]
        if total_counts.shape[1] == 1 and n_channels > 1:
            total_counts = total_counts / n_channels

        preds_counts = probs * total_counts.unsqueeze(-1)  # (B, C, L)

        target = target.float()
        if self.log1p_targets:
            target = torch.expm1(target)

        corr = _per_example_pearson(preds_counts.detach(), target.detach())  # (B, C)
        corr_mean = torch.nanmean(corr, dim=-1)  # (B,) — average over channels
        valid = ~torch.isnan(corr_mean)
        self.sum_corr += corr_mean[valid].sum()
        self.count += valid.sum()

    def compute(self) -> torch.Tensor:
        if self.count == 0:
            return torch.tensor(float("nan"), device=self.sum_corr.device)
        return (self.sum_corr / self.count).float()


class CountProfileMeanSquaredError(MeanSquaredError):
    """
    Mean Squared Error for reconstructed profile counts (BPNet-style).

    Reconstructs predicted profile counts from (logits, log_counts) before
    computing MSE against targets.
    Preds = Softmax(logits) * (Exp(log_counts) - count_pseudocount).
    """

    def __init__(
        self, log1p_targets: bool = False, count_pseudocount: float = 1.0, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.log1p_targets = log1p_targets
        self.count_pseudocount = count_pseudocount

    def update(self, preds: ProfileCountOutput, target: torch.Tensor) -> None:  # type: ignore[override]
        if not isinstance(preds, ProfileCountOutput):
            raise TypeError("CountProfileMeanSquaredError requires ProfileCountOutput")

        logits = preds.logits
        log_counts = preds.log_counts

        probs = F.softmax(logits, dim=-1)
        total_counts = (
            torch.exp(log_counts.float()) - self.count_pseudocount
        ).clamp_min(0.0)

        # Handle (Batch,) edge case
        if total_counts.dim() == 1:
            total_counts = total_counts.unsqueeze(1)

        # When log_counts is global (B, 1) but logits has C > 1 channels,
        # distribute the total count equally across channels so that
        # sum(preds_counts) = total, not C * total.
        n_channels = logits.shape[1]
        if total_counts.shape[1] == 1 and n_channels > 1:
            total_counts = total_counts / n_channels

        # Broadcasting handles (B, 1, 1) * (B, C, L) -> (B, C, L)
        preds_counts = probs * total_counts.unsqueeze(-1)

        if self.log1p_targets:
            target = torch.expm1(target)

        # torchmetrics flattens via view(), including for a sliced target.
        super().update(preds_counts, target.contiguous())


class ProfileMeanSquaredError(MeanSquaredError):
    """
    Mean Squared Error on Probability Profiles.

    Computes MSE between:
    1. Predicted Probabilities (Softmax of logits)
    2. Target Probabilities (Target Counts / Profile Counts)
    """

    def __init__(self, log1p_targets: bool = False, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.log1p_targets = log1p_targets

    def update(
        self, preds: ProfileLogRates | ProfileLogits, target: torch.Tensor
    ) -> None:  # type: ignore[override]
        if isinstance(preds, ProfileLogRates):
            logits = preds.log_rates
        elif isinstance(preds, ProfileLogits):
            logits = preds.logits
        else:
            raise TypeError(
                "ProfileMeanSquaredError requires ProfileLogRates or ProfileLogits"
            )

        probs = F.softmax(logits, dim=-1)

        target = target.float()
        if self.log1p_targets:
            target = torch.expm1(target)

        # Normalize targets to be probabilities (sum to 1 along length)
        # Add epsilon to avoid division by zero
        target_sum = target.sum(dim=-1, keepdim=True)
        target_probs = target / (target_sum + 1e-8)

        super().update(probs, target_probs)


def _log_count_pairs(
    preds: ProfileCountOutput | ProfileLogRates,
    target: torch.Tensor,
    *,
    count_per_channel: bool,
    log1p_targets: bool,
    count_pseudocount: float,
    log_counts_include_pseudocount: bool,
    metric: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predicted and observed log counts of a batch, per channel or one total per example.

    Shared by :class:`LogCountsMeanSquaredError` and :class:`LogCountsPearsonCorrCoef`.
    Predictions come from ``log_counts`` or from the logsumexp of ``log_rates``;
    the observed side is :func:`cerberus.quantity.observed_log_counts`. A total
    over several per-channel log counts is :func:`cerberus.quantity.total_log_counts`.
    """
    if isinstance(preds, ProfileCountOutput):
        pred_log_counts = preds.log_counts
        if (
            not count_per_channel
            and pred_log_counts.ndim == 2
            and pred_log_counts.shape[1] > 1
        ):
            pred_log_counts = total_log_counts(
                pred_log_counts,
                count_pseudocount,
                includes_pseudocount=log_counts_include_pseudocount,
            )
    elif isinstance(preds, ProfileLogRates):
        if count_per_channel:
            pred_log_counts = torch.logsumexp(preds.log_rates.float(), dim=2)
        else:
            pred_log_counts = torch.logsumexp(
                preds.log_rates.float().flatten(start_dim=1), dim=-1
            )
    else:
        raise TypeError(f"{metric}requires ProfileCountOutput or ProfileLogRates")

    target = target.float()
    if log1p_targets:
        target = torch.expm1(target)
    target_log_counts = observed_log_counts(
        target, count_pseudocount, per_task=count_per_channel
    )

    # Ensure dimensions match (flatten to 1D if global)
    if not count_per_channel:
        pred_log_counts = pred_log_counts.flatten()
        target_log_counts = target_log_counts.flatten()
    return pred_log_counts, target_log_counts


class LogCountsMeanSquaredError(MeanSquaredError):
    """
    Mean Squared Error on Log Counts.

    Computes MSE between:
    1. Predicted Log Counts (from log_counts or logsumexp of log_rates)
    2. Target Log Counts: log(sum(targets) + count_pseudocount)
    """

    def __init__(
        self,
        count_per_channel: bool = False,
        log1p_targets: bool = False,
        count_pseudocount: float = 1.0,
        log_counts_include_pseudocount: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.count_per_channel = count_per_channel
        self.log1p_targets = log1p_targets
        self.count_pseudocount = count_pseudocount
        self.log_counts_include_pseudocount = log_counts_include_pseudocount

    def update(
        self, preds: ProfileCountOutput | ProfileLogRates, target: torch.Tensor
    ) -> None:  # type: ignore[override]
        pred_log_counts, target_log_counts = _log_count_pairs(
            preds,
            target,
            count_per_channel=self.count_per_channel,
            log1p_targets=self.log1p_targets,
            count_pseudocount=self.count_pseudocount,
            log_counts_include_pseudocount=self.log_counts_include_pseudocount,
        )
        super().update(pred_log_counts, target_log_counts)


class LogCountsPearsonCorrCoef(Metric):
    """
    Pearson Correlation on Log Counts.

    Collects per-example (pred_log_count, target_log_count) pairs and computes
    a single Pearson correlation at epoch end. Numerically stable because counts
    are 1 scalar per example (not L=1024), so the accumulation is small.
    """

    full_state_update: bool | None = False
    preds_list: list[torch.Tensor]
    targets_list: list[torch.Tensor]

    def __init__(
        self,
        count_per_channel: bool = False,
        log1p_targets: bool = False,
        count_pseudocount: float = 1.0,
        log_counts_include_pseudocount: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.count_per_channel = count_per_channel
        self.log1p_targets = log1p_targets
        self.count_pseudocount = count_pseudocount
        self.log_counts_include_pseudocount = log_counts_include_pseudocount
        self.add_state("preds_list", default=[], dist_reduce_fx="cat")
        self.add_state("targets_list", default=[], dist_reduce_fx="cat")

    def update(
        self, preds: ProfileCountOutput | ProfileLogRates, target: torch.Tensor
    ) -> None:  # type: ignore[override]
        pred_log_counts, target_log_counts = _log_count_pairs(
            preds,
            target,
            count_per_channel=self.count_per_channel,
            log1p_targets=self.log1p_targets,
            count_pseudocount=self.count_pseudocount,
            log_counts_include_pseudocount=self.log_counts_include_pseudocount,
            metric="LogCountsPearsonCorrCoef ",
        )
        self.preds_list.append(pred_log_counts.detach())
        self.targets_list.append(target_log_counts.detach())

    def compute(self) -> torch.Tensor:
        # After DDP reduce with dist_reduce_fx="cat", the list may already
        # be a single concatenated tensor rather than a list of tensors.
        if isinstance(self.preds_list, torch.Tensor):
            all_preds = cast(torch.Tensor, self.preds_list)
            all_targets = cast(torch.Tensor, self.targets_list)
        elif len(self.preds_list) == 0:
            return torch.tensor(float("nan"), device=self.device)
        else:
            all_preds = torch.cat(self.preds_list)
            all_targets = torch.cat(self.targets_list)
        if all_preds.numel() < 2:
            return torch.tensor(float("nan"), device=all_preds.device)
        preds_c = all_preds - all_preds.mean()
        target_c = all_targets - all_targets.mean()
        cov = (preds_c * target_c).sum()
        denom = preds_c.pow(2).sum().sqrt() * target_c.pow(2).sum().sqrt()
        if denom < 1e-8:
            return torch.tensor(float("nan"), device=all_preds.device)
        return (cov / denom).float()


class DifferentialLogCountsMeanSquaredError(MeanSquaredError):
    """
    Mean Squared Error on differential log-count targets.

    Companion to :class:`cerberus.loss.DifferentialCountLoss`: for each
    example, reduces the ``(B, N, L)`` targets tensor to a per-example
    scalar ``target_delta = log((sum_b + pc) / (sum_a + pc))`` and
    compares it against
    ``pred_delta = log((exp(log_counts[:, b]) + pc) /
    (exp(log_counts[:, a]) + pc))``.
    """

    def __init__(
        self,
        cond_a_idx: int = 0,
        cond_b_idx: int = 1,
        log1p_targets: bool = False,
        delta_count_pseudocount: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.cond_a_idx, self.cond_b_idx = _validate_differential_channel_indices(
            cond_a_idx, cond_b_idx
        )
        self.log1p_targets = log1p_targets
        self.delta_count_pseudocount = delta_count_pseudocount

    def update(self, preds: ProfileCountOutput, target: torch.Tensor) -> None:  # type: ignore[override]
        pred_delta, target_delta = _extract_differential_log_count_pairs(
            preds,
            target,
            cond_a_idx=self.cond_a_idx,
            cond_b_idx=self.cond_b_idx,
            delta_count_pseudocount=self.delta_count_pseudocount,
            log1p_targets=self.log1p_targets,
        )
        super().update(pred_delta, target_delta)


class DifferentialLogCountsRootMeanSquaredError(DifferentialLogCountsMeanSquaredError):
    """
    Root Mean Squared Error on differential log-count targets.

    Identical update semantics to
    :class:`DifferentialLogCountsMeanSquaredError`; ``compute()`` returns
    the square root, clamped at zero for numerical safety on tiny MSEs.
    """

    def compute(self) -> torch.Tensor:
        return torch.sqrt(super().compute().clamp_min(0.0)).float()


class DifferentialLogCountsPearsonCorrCoef(Metric):
    """
    Pearson Correlation on differential log-count targets.

    Accumulates per-example ``(pred_delta, target_delta)`` pairs across
    batches and computes a single Pearson correlation at epoch end —
    same pattern as :class:`LogCountsPearsonCorrCoef`, with the delta
    target derived inline from the ``(B, N, L)`` targets tensor.
    Returns NaN when fewer than two examples have been accumulated or
    either side has zero variance.
    """

    full_state_update: bool | None = False
    preds_list: list[torch.Tensor]
    targets_list: list[torch.Tensor]

    def __init__(
        self,
        cond_a_idx: int = 0,
        cond_b_idx: int = 1,
        log1p_targets: bool = False,
        delta_count_pseudocount: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.cond_a_idx, self.cond_b_idx = _validate_differential_channel_indices(
            cond_a_idx, cond_b_idx
        )
        self.log1p_targets = log1p_targets
        self.delta_count_pseudocount = delta_count_pseudocount
        self.add_state("preds_list", default=[], dist_reduce_fx="cat")
        self.add_state("targets_list", default=[], dist_reduce_fx="cat")

    def update(self, preds: ProfileCountOutput, target: torch.Tensor) -> None:  # type: ignore[override]
        pred_delta, target_delta = _extract_differential_log_count_pairs(
            preds,
            target,
            cond_a_idx=self.cond_a_idx,
            cond_b_idx=self.cond_b_idx,
            delta_count_pseudocount=self.delta_count_pseudocount,
            log1p_targets=self.log1p_targets,
        )
        self.preds_list.append(pred_delta.detach())
        self.targets_list.append(target_delta.detach())

    def compute(self) -> torch.Tensor:
        # After DDP reduce with dist_reduce_fx="cat", the list may already
        # be a single concatenated tensor rather than a list of tensors.
        if isinstance(self.preds_list, torch.Tensor):
            all_preds = cast(torch.Tensor, self.preds_list)
            all_targets = cast(torch.Tensor, self.targets_list)
        elif len(self.preds_list) == 0:
            return torch.tensor(float("nan"), device=self.device)
        else:
            all_preds = torch.cat(self.preds_list)
            all_targets = torch.cat(self.targets_list)

        if all_preds.numel() < 2:
            return torch.tensor(float("nan"), device=all_preds.device)

        preds_c = all_preds - all_preds.mean()
        target_c = all_targets - all_targets.mean()
        cov = (preds_c * target_c).sum()
        denom = preds_c.pow(2).sum().sqrt() * target_c.pow(2).sum().sqrt()
        if denom < 1e-8:
            return torch.tensor(float("nan"), device=all_preds.device)
        return (cov / denom).float()


class _MacroPerTaskPearsonCorrCoef(PerTaskPearsonCorrCoef):
    """Macro-average shared streaming Pearson, ignoring undefined task columns.

    Uses the shared metric's constant/near-zero variance policy, with state
    proportional to task count rather than the number of observed regions.
    """

    def compute(self) -> torch.Tensor:
        return torch.nanmean(super().compute())


class OneVsRestLogCountsMetrics(WrapperMetric):
    """Atomic OVR evaluation: one input transform and three tensor metrics.

    Returns MSE, MAE and macro per-task Pearson in a dictionary. Unlike a
    collection-level input adapter, this Metric stays intact when nested in
    another MetricCollection. Child metrics own accumulation, compute caches
    and distributed synchronization; WrapperMetric delegates that lifecycle.
    """

    def __init__(
        self,
        num_tasks: int,
        *,
        count_pseudocount: float = 1.0,
        log1p_targets: bool = False,
        log_counts_include_pseudocount: bool = True,
    ) -> None:
        super().__init__()
        self.metrics = MetricCollection(
            {
                "mse_ovr_log_counts": MeanSquaredError(),
                "mae_ovr_log_counts": MeanAbsoluteError(),
                "pearson_ovr_log_counts": _MacroPerTaskPearsonCorrCoef(num_tasks),
            },
            compute_groups=False,
        )
        self.num_tasks = num_tasks
        self.count_pseudocount = count_pseudocount
        self.log1p_targets = log1p_targets
        self.log_counts_include_pseudocount = log_counts_include_pseudocount

    def _ovr_inputs(
        self, outputs: ProfileCountOutput, targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _extract_one_vs_rest_log_count_pairs(
            outputs,
            targets,
            num_tasks=self.num_tasks,
            count_pseudocount=self.count_pseudocount,
            log1p_targets=self.log1p_targets,
            log_counts_include_pseudocount=self.log_counts_include_pseudocount,
        )

    def update(self, outputs: ProfileCountOutput, targets: torch.Tensor) -> None:
        self.metrics.update(*self._ovr_inputs(outputs, targets))

    def compute(self) -> dict[str, torch.Tensor]:
        return self.metrics.compute()

    def forward(
        self, outputs: ProfileCountOutput, targets: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        return self.metrics(*self._ovr_inputs(outputs, targets))

    def reset(self) -> None:
        self.metrics.reset()
        super().reset()


class DefaultMetricCollection(MetricCollection):
    """Profile probabilities and log counts, or just shape for a profile-only fit.

    The selector sets ``add_prediction_pseudocount`` for raw Poisson/NB outputs.
    Legacy configurations keep their original metric inputs. Stranded heads
    normalize one distribution over both strands, just like the joint loss.
    """

    accepts: ClassVar[tuple[type, ...]] = (
        ProfileCountOutput,
        FactorizedProfileCountOutput,
        ProfileLogRates,
    )
    _reconstruct_counts: ClassVar[bool] = False

    def __init__(
        self,
        log1p_targets: bool = False,
        count_pseudocount: float = 1.0,
        log_counts_include_pseudocount: bool = False,
        *,
        add_prediction_pseudocount: bool = False,
        flatten_channels: bool = False,
        profile_only: bool = False,
    ) -> None:
        if self._reconstruct_counts:
            profiles: dict[str, Any] = dict(
                log1p_targets=log1p_targets, count_pseudocount=count_pseudocount
            )
            metrics: dict[str, Metric | MetricCollection] = {
                "pearson": CountProfilePearsonCorrCoef(**profiles),
                "mse_profile": CountProfileMeanSquaredError(**profiles),
            }
        else:
            metrics = {
                "pearson": ProfilePearsonCorrCoef(log1p_targets=log1p_targets),
                "mse_profile": ProfileMeanSquaredError(log1p_targets=log1p_targets),
            }
        if not profile_only:
            counts: dict[str, Any] = dict(
                log1p_targets=log1p_targets,
                count_pseudocount=count_pseudocount,
                log_counts_include_pseudocount=log_counts_include_pseudocount
                or add_prediction_pseudocount,
            )
            metrics["mse_log_counts"] = LogCountsMeanSquaredError(**counts)
            metrics["pearson_log_counts"] = LogCountsPearsonCorrCoef(**counts)
        super().__init__(metrics)
        self._prediction_offset = (
            count_pseudocount if add_prediction_pseudocount else 0.0
        )
        self._flatten_channels = flatten_channels

    def _metric_inputs(
        self, preds: ProfileCountOutput | ProfileLogRates, target: torch.Tensor
    ) -> tuple[ProfileCountOutput | ProfileLogRates, torch.Tensor]:
        if not self._flatten_channels and not self._prediction_offset:
            return preds, target
        if isinstance(preds, ProfileLogRates):
            logits = preds.log_rates
            log_counts = torch.logsumexp(logits.float(), dim=-1)
        else:
            logits, log_counts = preds.logits, preds.log_counts
        if self._flatten_channels:
            logits = logits.flatten(1).unsqueeze(1)
            target = target.flatten(1).unsqueeze(1)
        if self._prediction_offset:
            log_counts = predicted_log_counts(
                log_counts, self._prediction_offset, includes_pseudocount=False
            )
        return ProfileCountOutput(logits=logits, log_counts=log_counts), target

    def update(
        self, preds: ProfileCountOutput | ProfileLogRates, target: torch.Tensor
    ) -> None:
        super().update(*self._metric_inputs(preds, target))

    def forward(
        self, preds: ProfileCountOutput | ProfileLogRates, target: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        return super().forward(*self._metric_inputs(preds, target))


class _PairedLogCountsPearsonCorrCoef(LogCountsPearsonCorrCoef):
    """:class:`LogCountsPearsonCorrCoef` fed precomputed ``(B, T)`` log-count pairs.

    Keeps the parent's ``preds_list``/``targets_list`` state, so the validation
    scatter plot picks it up under the ``pearson_log_counts`` key.
    """

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:  # type: ignore[override]
        self.preds_list.append(preds.detach().flatten())
        self.targets_list.append(target.detach().flatten())


class LogCountRegressionMetricCollection(MetricCollection):
    """Log-count metrics for scalar outputs that are per-task log counts.

    The counterpart of :class:`~cerberus.loss.LogCountSoftmaxKLLoss`: reads
    ``PeakRegressionOutput.predictions`` (or a bare ``(B, T)`` tensor) as
    per-task log counts and compares them with
    :func:`cerberus.quantity.observed_log_counts` of the ``(B, T, L)`` targets.

    Metrics: ``mse_log_counts`` (over examples and tasks), ``pearson_log_counts``
    (pooled over examples and tasks) and, when ``num_tasks`` is given,
    ``per_task_pearson_log_counts`` (Pearson across examples for each task,
    then the mean over tasks).

    Args:
        num_tasks: Number of tasks, for the per-task Pearson; ``None`` skips it.
        count_pseudocount: Pseudocount of the log-count space, in target units.
        log_counts_include_pseudocount: True when the predictions already are
            ``log(count + count_pseudocount)`` (set from the loss by
            :func:`cerberus.module.instantiate_metrics_and_loss`).
    """

    #: Output types this collection reads (``cerberus.output.check_output_contract``).
    accepts: ClassVar[tuple[type, ...]] = (LogCountOutput,)

    def __init__(
        self,
        num_tasks: int | None = None,
        count_pseudocount: float = 1.0,
        log_counts_include_pseudocount: bool = True,
    ) -> None:
        metrics: dict[str, Metric | MetricCollection] = {
            "mse_log_counts": MeanSquaredError(),
            "pearson_log_counts": _PairedLogCountsPearsonCorrCoef(),
        }
        if num_tasks is not None:
            metrics["per_task_pearson_log_counts"] = _MacroPerTaskPearsonCorrCoef(
                num_tasks
            )
        super().__init__(metrics, compute_groups=False)
        self.count_pseudocount = float(count_pseudocount)
        self.log_counts_include_pseudocount = bool(log_counts_include_pseudocount)

    def _log_count_pairs(
        self, outputs: PeakRegressionOutput | torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(outputs, PeakRegressionOutput):
            predictions = outputs.predictions
        elif isinstance(outputs, torch.Tensor):
            predictions = outputs
        else:
            raise TypeError(
                "LogCountRegressionMetricCollection requires PeakRegressionOutput or a Tensor, "
                f"got {type(outputs).__name__}"
            )
        predicted = predicted_log_counts(
            predictions,
            self.count_pseudocount,
            includes_pseudocount=self.log_counts_include_pseudocount,
        )
        return predicted, observed_log_counts(targets.float(), self.count_pseudocount)

    def update(  # type: ignore[override]
        self, outputs: PeakRegressionOutput | torch.Tensor, targets: torch.Tensor
    ) -> None:
        super().update(*self._log_count_pairs(outputs, targets))

    def forward(  # type: ignore[override]
        self, outputs: PeakRegressionOutput | torch.Tensor, targets: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        return super().forward(*self._log_count_pairs(outputs, targets))
