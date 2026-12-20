from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Protocol, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from cerberus.contrast import ContrastBasis, standard_basis
from cerberus.output import (
    FactorizedProfileCountOutput,
    LogCountOutput,
    PeakRegressionOutput,
    ProfileCountOutput,
    ProfileLogRates,
    reduce_peak_regression_tensors,
)
from cerberus.quantity import (
    log_count_contrasts,
    log_count_deltas,
    observed_counts,
    observed_log_counts,
)
from cerberus.samplers import PEAK_INTERVAL_SOURCES
from cerberus.utils import import_class


class CerberusLoss(Protocol):
    """Protocol for all cerberus loss functions.

    Every loss must implement ``loss_components`` (returning a dict of named
    scalar tensors) and ``__call__`` (returning the combined scalar loss).
    """

    def loss_components(
        self,
        outputs: object,
        targets: torch.Tensor,
        **kwargs: object,
    ) -> dict[str, torch.Tensor]: ...

    def __call__(
        self,
        outputs: object,
        targets: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor: ...


def _signed_log1p(values: torch.Tensor, multiplier: float) -> torch.Tensor:
    """CREsted's sign-preserving ``log1p`` transform.

    Returns ``sign(x) * log1p(multiplier * abs(x))``, written as the
    difference of the positive and negative branches so it stays
    differentiable at zero.  Shared by :class:`CosineMSELogLoss` and the
    DeepPBMC log-space metrics.
    """
    return torch.log1p(multiplier * values.clamp_min(0.0)) - torch.log1p(
        (multiplier * values.clamp_max(0.0)).abs()
    )


# ``exp`` overflows to ``inf`` above ~88 in float32. A count head that overshoots that
# ceiling for a single step turns the linear-count inversion below into ``inf``, a cosine
# term into NaN, and every Adam moment that consumes the resulting gradient into NaN for the
# rest of training. Genuine total counts are orders of magnitude below ``exp(30)``, so
# capping the exponent is inert for any healthy model while removing the cliff: above the cap
# the term simply stops contributing gradient and the log-count MSE term pulls the head back
# into range.
MAX_COUNT_LOG_EXPONENT = 30.0


def linear_counts(log_counts: torch.Tensor, count_pseudocount: float) -> torch.Tensor:
    """Invert the MSE-family log-count contract without overflowing float32."""
    return torch.exp(log_counts.clamp(max=MAX_COUNT_LOG_EXPONENT)) - count_pseudocount


def add_regularization(
    loss: torch.Tensor, components: dict[str, torch.Tensor]
) -> torch.Tensor:
    """Add a model-supplied regularization term to a data loss, if present.

    Model-level penalties (e.g. :attr:`ChromBPNet.accessibility_l2`) arrive on
    the output object and are surfaced by ``loss_components``.  Losses call
    this instead of repeating the presence check in every ``forward``.
    """
    if "regularization_loss" not in components:
        return loss
    return loss + components["regularization_loss"]


class CosineMSELogLoss(nn.Module):
    """CREsted peak-regression loss, reproduced exactly in PyTorch.

    The objective combines one batch-global log-space MSE with a per-example
    negative cosine similarity:

    ``loss = mean(weight * -cosine(y_true, y_pred) + log_mse)``

    where ``weight = clip(log_mse, 1, max_weight)``.  CREsted writes that as
    ``min(max(abs(log_mse), 1), max_weight)``; the ``abs`` is a no-op because
    ``log_mse`` is a mean of squares.  CREsted's default mean-coverage
    mean-coverage configuration uses ``max_weight=1`` while the released
    DeepPBMC fine-tuned checkpoint records ``max_weight=100``. Cerberus defaults
    to the released checkpoint value and uses ``multiplier=1000``.

    Predictions use CREsted's signed log transform so this loss remains
    equivalent for unconstrained heads, although DeepPBMC itself has a
    non-negative softplus head.  Three-dimensional profile targets are
    reduced to their mean over the last axis, matching CREsted's
    ``target="mean"`` import convention.
    """

    #: Output types this loss reads (``cerberus.output.check_output_contract``). The
    #: type is compared exactly, so a subclass on another scale is refused.
    accepts: ClassVar[tuple[type, ...]] = (PeakRegressionOutput,)

    uses_count_pseudocount: bool = False

    def __init__(
        self,
        max_weight: float = 100.0,
        multiplier: float = 1000.0,
        count_pseudocount: float = 0.0,
    ) -> None:
        super().__init__()
        if max_weight <= 0:
            raise ValueError("max_weight must be positive")
        if multiplier <= 0:
            raise ValueError("multiplier must be positive")
        self.max_weight = float(max_weight)
        self.multiplier = float(multiplier)
        # Accepted for Cerberus's common loss-construction plumbing. This loss
        # uses log1p(multiplier * value), not a count pseudocount.
        self.count_pseudocount = float(count_pseudocount)

    def loss_components(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        predictions, targets = reduce_peak_regression_tensors(outputs, targets)
        regularization = targets.new_zeros(())
        if (
            isinstance(outputs, PeakRegressionOutput)
            and outputs.regularization_loss is not None
        ):
            regularization = outputs.regularization_loss.float().mean()

        normalized_targets = F.normalize(targets, p=2, dim=-1)
        normalized_predictions = F.normalize(predictions, p=2, dim=-1)

        log_predictions = _signed_log1p(predictions, self.multiplier)
        log_targets = torch.log1p(self.multiplier * targets)

        log_mse = (log_predictions - log_targets).square().mean()
        cosine_weight = log_mse.clamp(min=1.0, max=self.max_weight)
        cosine_similarity = (normalized_targets * normalized_predictions).sum(dim=-1)
        cosine_loss = -cosine_similarity.mean()

        return {
            "log_mse_loss": log_mse,
            "cosine_similarity": cosine_similarity.mean(),
            "cosine_loss": cosine_loss,
            "cosine_weight": cosine_weight,
            "regularization_loss": regularization,
        }

    def forward(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        components = self.loss_components(outputs, targets, **kwargs)
        return add_regularization(
            components["cosine_weight"] * components["cosine_loss"]
            + components["log_mse_loss"],
            components,
        )


class LogCountSoftmaxKLLoss(nn.Module):
    """Log-count MSE plus compositional softmax KL, for scalar log-count outputs.

    For peak-regression models whose ``PeakRegressionOutput.predictions`` are
    per-task log counts in ``log(count + count_pseudocount)`` space, such as
    :class:`~cerberus.models.AlphaGenomeFinetune`. (DeepPBMC's scalar output is
    linear signal instead; use :class:`CosineMSELogLoss` there.) The observed
    side is :func:`cerberus.quantity.observed_log_counts` of the ``(B, T, L)``
    targets: the per-task sum over the output window, plus the pseudocount, in
    log space.

    ``loss = count + classification_weight * temperature**2 * KL``

    ``count`` is the squared error averaged over examples and tasks. ``KL`` is
    ``KL(softmax(observed / T) || softmax(predicted / T))``, summed over tasks
    and averaged over examples, as in
    :class:`~cerberus.models.bpnet.MultitaskBPNetSoftmaxKLLoss`.
    ``classification_weight=0`` gives plain log-count MSE; weight 10 at
    temperature 1 is the AlphaGenome S3 ``kl10`` objective.

    Args:
        classification_weight: Weight of the softmax KL relative to the count MSE.
        temperature: Positive softmax temperature shared by both distributions.
        count_pseudocount: Pseudocount of the log-count space, in target units.
    """

    #: Output types this loss reads (``cerberus.output.check_output_contract``). The
    #: type is compared exactly, so a subclass on another scale is refused.
    accepts: ClassVar[tuple[type, ...]] = (LogCountOutput,)

    uses_count_pseudocount: bool = True

    def __init__(
        self,
        classification_weight: float = 0.0,
        temperature: float = 1.0,
        count_pseudocount: float = 1.0,
    ) -> None:
        super().__init__()
        if classification_weight < 0:
            raise ValueError("classification_weight must be non-negative")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.classification_weight = float(classification_weight)
        self.temperature = float(temperature)
        self.count_pseudocount = float(count_pseudocount)

    def loss_components(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        if not isinstance(outputs, PeakRegressionOutput):
            raise TypeError(
                f"LogCountSoftmaxKLLoss requires PeakRegressionOutput, got {type(outputs).__name__}"
            )
        predicted = outputs.predictions.float()
        observed = observed_log_counts(targets.float(), self.count_pseudocount)
        if predicted.shape != observed.shape:
            raise ValueError(
                f"predictions {tuple(predicted.shape)} do not match targets {tuple(observed.shape)}"
            )
        kl = (
            F.kl_div(
                F.log_softmax(predicted / self.temperature, dim=-1),
                F.softmax(observed / self.temperature, dim=-1),
                reduction="none",
            )
            .sum(dim=-1)
            .mean()
        )
        components = {
            "count_loss": (predicted - observed).square().mean(),
            "softmax_kl_loss": kl,
            "temperature_scaled_softmax_kl_loss": self.temperature**2 * kl,
        }
        if outputs.regularization_loss is not None:
            components["regularization_loss"] = (
                outputs.regularization_loss.float().mean()
            )
        return components

    def forward(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        components = self.loss_components(outputs, targets, **kwargs)
        return add_regularization(
            components["count_loss"]
            + self.classification_weight
            * components["temperature_scaled_softmax_kl_loss"],
            components,
        )


class ProfilePoissonNLLLoss(nn.PoissonNLLLoss):
    """
    Poisson NLL Loss on Profile LogRates.

    Interprets input as unnormalized log-counts (log-intensity).
    Computes Poisson NLL between exp(log_rates) and targets.

    Args:
        log1p_targets (bool): If True, assumes targets are log1p transformed.
        count_pseudocount (float): Accepted for compatibility with propagate_pseudocount.
            Not used (PoissonNLLLoss handles count loss directly).
    """

    #: Output types this loss reads (``cerberus.output.check_output_contract``). The
    #: type is compared exactly, so a subclass on another scale is refused.
    accepts: ClassVar[tuple[type, ...]] = (ProfileLogRates,)

    uses_count_pseudocount: bool = False

    def __init__(
        self, log1p_targets: bool = False, count_pseudocount: float = 1.0, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.log1p_targets = log1p_targets
        # count_pseudocount is accepted for compatibility with propagate_pseudocount
        # but not used (PoissonNLLLoss handles count loss directly).

    def loss_components(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        """Returns named loss components."""
        targets = targets.float()

        if not isinstance(outputs, ProfileLogRates):
            raise TypeError("ProfilePoissonNLLLoss requires ProfileLogRates")

        log_input = outputs.log_rates

        if self.log1p_targets:
            targets = torch.expm1(targets).clamp_min(0.0)

        return {"poisson_nll_loss": super().forward(log_input, targets)}

    def forward(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:  # type: ignore[override]
        components = self.loss_components(outputs, targets, **kwargs)
        return components["poisson_nll_loss"]


class BPAITACPoissonNLLLoss(nn.Module):
    """
    bpAI-TAC-style Poisson NLL on reconstructed base-resolution counts.

    Unlike :class:`PoissonMultinomialLoss`, this is not a profile loss plus a
    separate count-head loss. It reconstructs the per-base log-rate from a
    factored BPNet/ChromBPNet output,

    ``log_rate = log_softmax(profile_logits) + log_counts``,

    and applies Poisson negative log-likelihood directly to that full
    ``(batch, task, length)`` rate tensor. For multi-task ChromBPNet this
    requires per-task ``log_counts`` with shape ``(batch, task)`` -- i.e.
    ``predict_total_count=False`` on the accessibility/count branch.

    Targets default to raw non-negative counts. When training on CPM-normalised
    tracks, use ``DataConfig.target_scale`` / ``--target-scale`` to multiply
    every track by the **same** shared scalar before this loss sees the targets
    -- per-task scaling would distort the joint per-base Poisson likelihood.
    Pass ``log1p_targets=True`` only if the targets are already log1p-transformed
    on disk; the loss will invert via ``expm1`` before evaluating the PNLL.
    """

    #: Output types this loss reads (``cerberus.output.check_output_contract``). The
    #: type is compared exactly, so a subclass on another scale is refused.
    accepts: ClassVar[tuple[type, ...]] = (ProfileCountOutput,)

    uses_count_pseudocount: bool = False

    def __init__(
        self,
        log1p_targets: bool = False,
        full: bool = False,
        eps: float = 1e-8,
        count_pseudocount: float = 0.0,
    ) -> None:
        super().__init__()
        self.log1p_targets = log1p_targets
        self.full = full
        self.eps = eps
        # Accepted for compatibility with the common training constructor
        # plumbing. PNLL trains raw log-counts, so this value is intentionally
        # not used.
        self.count_pseudocount = count_pseudocount

    @staticmethod
    def _reconstruct_log_rates(outputs: ProfileCountOutput) -> torch.Tensor:
        logits = outputs.logits.float()
        log_counts = outputs.log_counts.float()
        expected_count_shape = logits.shape[:2]
        if log_counts.shape != expected_count_shape:
            raise ValueError(
                "BPAITACPoissonNLLLoss requires per-channel log_counts with "
                f"shape {expected_count_shape}, but model predicted "
                f"{log_counts.shape}. Set predict_total_count=False for the "
                "accessibility/count branch when using multi-task PNLL."
            )
        return F.log_softmax(logits, dim=-1) + log_counts.unsqueeze(-1)

    def loss_components(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        targets = targets.float()
        if self.log1p_targets:
            targets = torch.expm1(targets).clamp_min(0.0)
        if not isinstance(outputs, ProfileCountOutput):
            raise TypeError("BPAITACPoissonNLLLoss requires ProfileCountOutput")
        if outputs.logits.shape != targets.shape:
            raise ValueError(
                "BPAITACPoissonNLLLoss requires logits and targets to have "
                f"matching shape, got logits {outputs.logits.shape} and "
                f"targets {targets.shape}."
            )
        log_rates = self._reconstruct_log_rates(outputs)
        poisson_nll = F.poisson_nll_loss(
            log_rates,
            targets,
            log_input=True,
            full=self.full,
            eps=self.eps,
            reduction="mean",
        )
        return {"poisson_nll_loss": poisson_nll}

    def forward(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        components = self.loss_components(outputs, targets, **kwargs)
        return components["poisson_nll_loss"]


class ProfileJSDLoss(nn.Module):
    """Profile-only Jensen-Shannon divergence loss.

    This is the bpAI-TAC-style bias-model objective: train the profile logits
    to match the observed base-resolution profile shape and apply no scalar
    count-head loss. The model may still instantiate a count head for checkpoint
    compatibility with :class:`cerberus.models.bpnet.BPNet`; that head simply
    receives no direct loss from this objective.
    """

    #: Output types this loss reads (``cerberus.output.check_output_contract``). The
    #: type is compared exactly, so a subclass on another scale is refused.
    accepts: ClassVar[tuple[type, ...]] = (
        ProfileCountOutput,
        FactorizedProfileCountOutput,
    )

    uses_count_pseudocount: bool = False

    def __init__(
        self,
        log1p_targets: bool = False,
        epsilon: float = 1e-15,
        flatten_channels: bool = False,
        average_channels: bool = True,
        count_pseudocount: float = 0.0,
    ) -> None:
        super().__init__()
        self.log1p_targets = log1p_targets
        self.epsilon = epsilon
        self.flatten_channels = flatten_channels
        self.average_channels = average_channels
        # Accepted for common constructor plumbing; intentionally unused.
        self.count_pseudocount = count_pseudocount

    def _target_probs(self, targets: torch.Tensor) -> torch.Tensor:
        if self.flatten_channels:
            targets = targets.flatten(start_dim=1)
        targets = targets.clamp_min(0.0) + self.epsilon
        return targets / targets.sum(dim=-1, keepdim=True)

    def _pred_probs(self, logits: torch.Tensor) -> torch.Tensor:
        if self.flatten_channels:
            logits = logits.flatten(start_dim=1)
        probs = F.softmax(logits.float(), dim=-1) + self.epsilon
        return probs / probs.sum(dim=-1, keepdim=True)

    def _compute_jsd(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pred = self._pred_probs(logits)
        obs = self._target_probs(targets)
        midpoint = 0.5 * (pred + obs)
        kl_pred = (pred * (pred.log2() - midpoint.log2())).sum(dim=-1)
        kl_obs = (obs * (obs.log2() - midpoint.log2())).sum(dim=-1)
        jsd = 0.5 * (kl_pred + kl_obs)
        if self.flatten_channels or self.average_channels:
            return jsd.mean()
        return jsd.sum(dim=-1).mean()

    def loss_components(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        targets = targets.float()
        if self.log1p_targets:
            targets = torch.expm1(targets).clamp_min(0.0)
        if not isinstance(outputs, ProfileCountOutput):
            raise TypeError("ProfileJSDLoss requires ProfileCountOutput")
        if outputs.logits.shape != targets.shape:
            raise ValueError(
                "ProfileJSDLoss requires logits and targets to have matching "
                f"shape, got logits {outputs.logits.shape} and targets "
                f"{targets.shape}."
            )
        profile_loss = self._compute_jsd(outputs.logits, targets)
        return {"profile_jsd_loss": profile_loss}

    def forward(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        components = self.loss_components(outputs, targets, **kwargs)
        return components["profile_jsd_loss"]


class MSEMultinomialLoss(nn.Module):
    """
    Multinomial NLL Profile Loss + MSE Count Loss.
    Also known as BPNet Loss.

    Objective:
      1. Profile Loss: Multinomial NLL (using logits as unnormalized log-probs).
      2. Count Loss: MSE of log(global_count) (Sum over all channels and length).

    Requires ProfileCountOutput (logits, log_counts).
    """

    #: Output types this loss reads (``cerberus.output.check_output_contract``). The
    #: type is compared exactly, so a subclass on another scale is refused.
    accepts: ClassVar[tuple[type, ...]] = (
        ProfileCountOutput,
        FactorizedProfileCountOutput,
    )

    uses_count_pseudocount: bool = True

    def __init__(
        self,
        count_weight: float = 1.0,
        profile_weight: float = 1.0,
        flatten_channels: bool = False,
        count_per_channel: bool = False,
        average_channels: bool = False,
        log1p_targets: bool = False,
        epsilon: float = 1e-8,
        count_pseudocount: float = 1.0,
    ) -> None:
        """
        Args:
            count_weight (float): Weight for the count loss component.
            profile_weight (float): Weight for the profile loss component.
            flatten_channels (bool): Controls how profile loss is computed across channels.
                - If False (default): Computes Multinomial NLL independently for each channel.
                  Each channel's profile is normalized separately (Softmax over Length).
                  Loss aggregation across channels depends on `average_channels`.
                  Useful when channels represent independent distributions (e.g., stranded profiles).
                - If True: Flattens channels and length into a single dimension.
                  Computes Multinomial NLL over the entire (Channels x Length) output.
                  Profile is normalized globally (Softmax over Channels * Length).
                  Useful when relative abundance between channels matters in the profile shape.
            count_per_channel (bool): Controls how count loss is computed.
                - If False (default): Computes count loss on global count (sum over channels and length).
                - If True: Computes count loss per channel (sum over length only).
            average_channels (bool): If True, averages profile loss across channels (when flatten_channels=False).
                                     If False (default), sums profile loss across channels.
            log1p_targets (bool): If True, assumes targets are log1p transformed.
            epsilon (float): Small constant for numerical stability.
            count_pseudocount (float): Additive offset applied before log-transforming count
                targets: log(count + count_pseudocount). Prevents log(0) for silent regions
                and encodes the minimum meaningful count. Must be in the same units as the
                scaled targets. Set via data_config.count_pseudocount in hparams (propagated
                automatically by propagate_pseudocount in instantiate()). Default 1.0 reproduces log1p behaviour.
        """
        super().__init__()
        self.count_weight = count_weight
        self.profile_weight = profile_weight
        self.flatten_channels = flatten_channels
        self.count_per_channel = count_per_channel
        self.average_channels = average_channels
        self.log1p_targets = log1p_targets
        self.epsilon = epsilon
        self.count_pseudocount = count_pseudocount

    def _compute_profile_loss(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        if self.flatten_channels:
            logits_flat = logits.flatten(start_dim=1)
            targets_flat = targets.flatten(start_dim=1)

            profile_counts = targets_flat.sum(dim=-1)

            log_fact_sum = torch.lgamma(profile_counts + 1)
            log_prod_fact = torch.sum(torch.lgamma(targets_flat + 1), dim=-1)

            log_probs = F.log_softmax(logits_flat, dim=-1)
            log_prod_exp = torch.sum(targets_flat * log_probs, dim=-1)

            profile_loss = -log_fact_sum + log_prod_fact - log_prod_exp
            return profile_loss.mean()

        else:
            profile_counts = targets.sum(dim=-1)

            log_fact_sum = torch.lgamma(profile_counts + 1)
            log_prod_fact = torch.sum(torch.lgamma(targets + 1), dim=-1)

            log_probs = F.log_softmax(logits, dim=-1)
            log_prod_exp = torch.sum(targets * log_probs, dim=-1)

            profile_loss_per_channel = -log_fact_sum + log_prod_fact - log_prod_exp

            if self.average_channels:
                return profile_loss_per_channel.mean()
            else:
                return profile_loss_per_channel.sum(dim=-1).mean()

    def loss_components(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        """Returns named loss components."""
        targets = targets.float()
        if self.log1p_targets:
            targets = torch.expm1(targets).clamp_min(0.0)
        if not isinstance(outputs, ProfileCountOutput):
            raise TypeError("MSEMultinomialLoss requires ProfileCountOutput")
        logits = outputs.logits
        pred_log_counts = outputs.log_counts
        profile_loss = self._compute_profile_loss(logits, targets)
        if self.count_per_channel:
            target_log_counts = observed_log_counts(  # (B, C)
                targets, self.count_pseudocount
            )
            if pred_log_counts.shape != target_log_counts.shape:
                raise ValueError(
                    f"count_per_channel=True requires per-channel log_counts "
                    f"{target_log_counts.shape}, but model predicted "
                    f"{pred_log_counts.shape}. Set predict_total_count=False "
                    f"in model_args when using count_per_channel=True."
                )
            count_loss = F.mse_loss(pred_log_counts, target_log_counts)
        else:
            target_log_global_count = observed_log_counts(
                targets, self.count_pseudocount, per_task=False
            )
            count_loss = F.mse_loss(pred_log_counts.flatten(), target_log_global_count)
        components = {"profile_loss": profile_loss, "count_loss": count_loss}
        if outputs.regularization_loss is not None:
            components["regularization_loss"] = (
                outputs.regularization_loss.float().mean()
            )
        return components

    def forward(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        components = self.loss_components(outputs, targets, **kwargs)
        return add_regularization(
            self.profile_weight * components["profile_loss"]
            + self.count_weight * components["count_loss"],
            components,
        )


class CoupledMSEMultinomialLoss(MSEMultinomialLoss):
    """
    Multinomial NLL Profile Loss + MSE Count Loss (Coupled).
    Mathematically equivalent to MSEMultinomialLoss but derives counts from log_rates.

    Objective:
      1. Profile Loss: Multinomial NLL.
      2. Count Loss: MSE of log(global_count).

    Accepts ProfileLogRates only. Simulates log_counts via LogSumExp
    (interpreting inputs as log-intensities) over all channels and bins.
    Does NOT accept ProfileCountOutput (to avoid ambiguity with MSEMultinomialLoss).
    """

    #: A coupled loss reads the binned log rates, not the profile and count of
    #: its parent: it refuses a ProfileCountOutput by hand as well.
    accepts: ClassVar[tuple[type, ...]] = (ProfileLogRates,)

    def loss_components(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        """Returns named loss components."""
        targets = targets.float()
        if self.log1p_targets:
            targets = torch.expm1(targets).clamp_min(0.0)
        if isinstance(outputs, ProfileCountOutput):
            raise TypeError(
                "CoupledMSEMultinomialLoss does not accept ProfileCountOutput. Use MSEMultinomialLoss instead."
            )
        if not isinstance(outputs, ProfileLogRates):
            raise TypeError("CoupledMSEMultinomialLoss requires ProfileLogRates")
        logits = outputs.log_rates
        if self.count_per_channel:
            pred_log_counts = torch.logsumexp(logits.float(), dim=2)
            target_log_counts = observed_log_counts(targets, self.count_pseudocount)
            count_loss = F.mse_loss(pred_log_counts, target_log_counts)
        else:
            logits_flat = logits.flatten(start_dim=1)
            pred_log_counts = torch.logsumexp(logits_flat.float(), dim=-1)
            target_log_global_count = observed_log_counts(
                targets, self.count_pseudocount, per_task=False
            )
            count_loss = F.mse_loss(pred_log_counts, target_log_global_count)
        profile_loss = self._compute_profile_loss(logits, targets)
        return {"profile_loss": profile_loss, "count_loss": count_loss}

    def forward(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        components = self.loss_components(outputs, targets, **kwargs)
        return (
            self.profile_weight * components["profile_loss"]
            + self.count_weight * components["count_loss"]
        )


class PoissonMultinomialLoss(nn.Module):
    """
    Poisson Multinomial Loss (Global Count).

    Objective:
      1. Profile Loss: Cross Entropy (Multinomial NLL form).
      2. Count Loss: Shifted Poisson NLL on Global Count.

    The shifted Poisson term matches AlphaGenome's convention: subtract the
    target-dependent optimum so the count term is zero when predicted counts
    equal observed counts. This keeps gradients identical to PoissonNLLLoss with
    ``full=False`` but makes the logged count component non-negative.

    Requires ProfileCountOutput.
    """

    #: Output types this loss reads (``cerberus.output.check_output_contract``). The
    #: type is compared exactly, so a subclass on another scale is refused.
    accepts: ClassVar[tuple[type, ...]] = (
        ProfileCountOutput,
        FactorizedProfileCountOutput,
        ProfileLogRates,
    )

    uses_count_pseudocount: bool = False

    def __init__(
        self,
        count_weight: float = 0.2,
        profile_weight: float = 1.0,
        flatten_channels: bool = False,
        count_per_channel: bool = False,
        average_channels: bool = True,
        log1p_targets: bool = False,
        epsilon: float = 1e-8,
        count_pseudocount: float = 1.0,
        shift_poisson_loss: bool = True,
    ) -> None:
        """
        Args:
            count_weight (float): Weight for the count loss component.
            profile_weight (float): Weight for the profile loss component.
            flatten_channels (bool): Controls how profile loss is computed across channels.
                - If False (default): Computes Cross Entropy independently for each channel.
                  (Softmax over Length). Summed across channels.
                - If True: Flattens channels and length. Computes Cross Entropy over
                  (Channels x Length). (Softmax over Channels * Length).
            count_per_channel (bool): Controls how count loss is computed.
                - If False (default): Computes count loss on global count (sum over channels and length).
                - If True: Computes count loss per channel (sum over length only).
            average_channels (bool): If True (default), averages profile loss across channels (when flatten_channels=False).
                                     If False, sums profile loss across channels.
            log1p_targets (bool): If True, assumes targets are log1p transformed.
            epsilon (float): Small constant for numerical stability.
            count_pseudocount (float): Accepted for compatibility with propagate_pseudocount.
                Not used by the Poisson count loss.
            shift_poisson_loss (bool): If True (default), subtracts the
                target-dependent optimum from the Poisson count term, following
                AlphaGenome. If False, uses torch.nn.PoissonNLLLoss(full=False),
                the previous Cerberus behavior.
        """
        super().__init__()
        self.count_weight = count_weight
        self.profile_weight = profile_weight
        self.flatten_channels = flatten_channels
        self.count_per_channel = count_per_channel
        self.average_channels = average_channels
        self.log1p_targets = log1p_targets
        self.epsilon = epsilon
        self.shift_poisson_loss = shift_poisson_loss
        self.count_loss_fn = nn.PoissonNLLLoss(log_input=True, full=False)

    def _compute_profile_loss(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        if self.flatten_channels:
            logits_flat = logits.flatten(start_dim=1)
            targets_flat = targets.flatten(start_dim=1)
            log_probs = F.log_softmax(logits_flat, dim=-1)
            loss_shape = -torch.sum(targets_flat * log_probs, dim=-1).mean()
        else:
            log_probs = F.log_softmax(logits, dim=-1)
            loss_shape_per_channel = -torch.sum(targets * log_probs, dim=-1)
            if self.average_channels:
                loss_shape = loss_shape_per_channel.mean()
            else:
                loss_shape = loss_shape_per_channel.sum(dim=-1).mean()
        return loss_shape

    def _compute_count_loss(
        self, pred_log_counts: torch.Tensor, target_counts: torch.Tensor
    ) -> torch.Tensor:
        if not self.shift_poisson_loss:
            return self.count_loss_fn(pred_log_counts, target_counts)

        target_counts = target_counts.float().clamp_min(0.0)
        pred_log_counts = pred_log_counts.float()
        pred_counts = torch.exp(pred_log_counts)
        loss = pred_counts - target_counts * pred_log_counts
        min_value = target_counts - target_counts * torch.log(
            target_counts + self.epsilon
        )
        return (loss - min_value).mean()

    def loss_components(
        self, predictions: object, targets: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        """Returns named loss components."""
        targets = targets.float()
        if self.log1p_targets:
            targets = torch.expm1(targets).clamp_min(0.0)
        if not isinstance(predictions, ProfileCountOutput):
            raise TypeError("PoissonMultinomialLoss requires ProfileCountOutput")
        logits = predictions.logits
        pred_log_counts = predictions.log_counts
        if self.count_per_channel:
            target_counts = targets.sum(dim=2)  # (B, C)
            if pred_log_counts.shape != target_counts.shape:
                raise ValueError(
                    f"count_per_channel=True requires per-channel log_counts "
                    f"{target_counts.shape}, but model predicted "
                    f"{pred_log_counts.shape}. Set predict_total_count=False "
                    f"in model_args when using count_per_channel=True."
                )
            count_loss = self._compute_count_loss(pred_log_counts, target_counts)
        else:
            target_global_count = targets.sum(dim=(1, 2))
            count_loss = self._compute_count_loss(
                pred_log_counts.flatten(), target_global_count
            )
        profile_loss = self._compute_profile_loss(logits, targets)
        return {"profile_loss": profile_loss, "count_loss": count_loss}

    def forward(
        self, predictions: object, targets: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        components = self.loss_components(predictions, targets, **kwargs)
        return (
            self.count_weight * components["count_loss"]
            + self.profile_weight * components["profile_loss"]
        )


class CoupledPoissonMultinomialLoss(PoissonMultinomialLoss):
    """
    Poisson Multinomial Loss (Coupled/Global Count).
    Mathematically equivalent to PoissonMultinomialLoss but derives counts from log_rates.

    Objective:
      1. Profile Loss: Cross Entropy.
      2. Count Loss: Shifted Poisson NLL on Global Count.

    Accepts ProfileLogRates only. Simulates log_counts via LogSumExp of logits over all channels.
    Does NOT accept ProfileCountOutput (to avoid ambiguity with PoissonMultinomialLoss).
    """

    #: A coupled loss reads the binned log rates, not the profile and count of
    #: its parent: it refuses a ProfileCountOutput by hand as well.
    accepts: ClassVar[tuple[type, ...]] = (ProfileLogRates,)

    def loss_components(
        self, predictions: object, targets: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        """Returns named loss components."""
        targets = targets.float()
        if self.log1p_targets:
            targets = torch.expm1(targets).clamp_min(0.0)
        if isinstance(predictions, ProfileCountOutput):
            raise TypeError(
                "CoupledPoissonMultinomialLoss does not accept ProfileCountOutput. Use PoissonMultinomialLoss instead."
            )
        if not isinstance(predictions, ProfileLogRates):
            raise TypeError("CoupledPoissonMultinomialLoss requires ProfileLogRates")
        logits = predictions.log_rates
        if self.count_per_channel:
            pred_log_counts = torch.logsumexp(logits.float(), dim=2)
            target_counts = targets.sum(dim=2)
            count_loss = self._compute_count_loss(pred_log_counts, target_counts)
        else:
            logits_flat = logits.flatten(start_dim=1)
            pred_log_counts = torch.logsumexp(logits_flat.float(), dim=-1)
            target_global_count = targets.sum(dim=(1, 2))
            count_loss = self._compute_count_loss(pred_log_counts, target_global_count)
        profile_loss = self._compute_profile_loss(logits, targets)
        return {"profile_loss": profile_loss, "count_loss": count_loss}

    def forward(
        self, predictions: object, targets: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        components = self.loss_components(predictions, targets, **kwargs)
        return (
            self.count_weight * components["count_loss"]
            + self.profile_weight * components["profile_loss"]
        )


class NegativeBinomialMultinomialLoss(PoissonMultinomialLoss):
    """
    Negative Binomial Multinomial Loss.

    Objective:
      1. Profile Loss: Cross Entropy (Multinomial NLL form).
      2. Count Loss: Negative Binomial NLL on Global Count.

    Args:
        total_count (float): The 'r' dispersion parameter for Negative Binomial.
                             Fixed hyperparameter. Controls saturation of gradients.
                             Smaller 'total_count' implies higher dispersion (variance >> mean).
                             NB Variance = mu + mu^2 / total_count.
    """

    def __init__(self, total_count: float = 10.0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.total_count = float(total_count)

    def loss_components(
        self, predictions: object, targets: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        """Returns named loss components."""
        targets = targets.float()
        if self.log1p_targets:
            targets = torch.expm1(targets).clamp_min(0.0)
        if not isinstance(predictions, ProfileCountOutput):
            raise TypeError(
                "NegativeBinomialMultinomialLoss requires ProfileCountOutput"
            )
        logits = predictions.logits
        pred_log_counts = predictions.log_counts
        if self.count_per_channel:
            target_counts = targets.sum(dim=2)  # (B, C)
            if pred_log_counts.shape != target_counts.shape:
                raise ValueError(
                    f"count_per_channel=True requires per-channel log_counts "
                    f"{target_counts.shape}, but model predicted "
                    f"{pred_log_counts.shape}. Set predict_total_count=False "
                    f"in model_args when using count_per_channel=True."
                )
        else:
            target_counts = targets.sum(dim=(1, 2))
            if pred_log_counts.ndim > 1:
                pred_log_counts = pred_log_counts.flatten()
        r_tensor = torch.tensor(
            self.total_count, device=pred_log_counts.device, dtype=pred_log_counts.dtype
        )
        nb_logits = pred_log_counts - torch.log(r_tensor)
        nb_dist = torch.distributions.NegativeBinomial(
            total_count=r_tensor, logits=nb_logits
        )
        loss_count = -nb_dist.log_prob(target_counts).mean()
        loss_shape = self._compute_profile_loss(logits, targets)
        return {"profile_loss": loss_shape, "count_loss": loss_count}

    def forward(
        self, predictions: object, targets: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        components = self.loss_components(predictions, targets, **kwargs)
        return (
            self.count_weight * components["count_loss"]
            + self.profile_weight * components["profile_loss"]
        )


class CoupledNegativeBinomialMultinomialLoss(NegativeBinomialMultinomialLoss):
    """
    Negative Binomial Multinomial Loss (Coupled).
    Mathematically equivalent to NegativeBinomialMultinomialLoss but derives counts from log_rates.
    """

    #: A coupled loss reads the binned log rates, not the profile and count of
    #: its parent: it refuses a ProfileCountOutput by hand as well.
    accepts: ClassVar[tuple[type, ...]] = (ProfileLogRates,)

    def loss_components(
        self, predictions: object, targets: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        """Returns named loss components."""
        targets = targets.float()
        if self.log1p_targets:
            targets = torch.expm1(targets).clamp_min(0.0)
        if isinstance(predictions, ProfileCountOutput):
            raise TypeError(
                "CoupledNegativeBinomialMultinomialLoss does not accept ProfileCountOutput. Use NegativeBinomialMultinomialLoss instead."
            )
        if not isinstance(predictions, ProfileLogRates):
            raise TypeError(
                "CoupledNegativeBinomialMultinomialLoss requires ProfileLogRates"
            )
        logits = predictions.log_rates
        if self.count_per_channel:
            pred_log_counts = torch.logsumexp(logits.float(), dim=2)
            target_counts = targets.sum(dim=2)
        else:
            logits_flat = logits.flatten(start_dim=1)
            pred_log_counts = torch.logsumexp(logits_flat.float(), dim=-1)
            target_counts = targets.sum(dim=(1, 2))
        r_tensor = torch.tensor(
            self.total_count, device=pred_log_counts.device, dtype=pred_log_counts.dtype
        )
        nb_logits = pred_log_counts - torch.log(r_tensor)
        nb_dist = torch.distributions.NegativeBinomial(
            total_count=r_tensor, logits=nb_logits
        )
        loss_count = -nb_dist.log_prob(target_counts).mean()
        loss_shape = self._compute_profile_loss(logits, targets)
        return {"profile_loss": loss_shape, "count_loss": loss_count}

    def forward(
        self, predictions: object, targets: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        components = self.loss_components(predictions, targets, **kwargs)
        return (
            self.count_weight * components["count_loss"]
            + self.profile_weight * components["profile_loss"]
        )


class DifferentialCountLoss(nn.Module):
    """Differential count-head loss supervising pc-shrunk predicted log-ratios.

    The delta target is derived inline from the ``(B, N, L)`` ``targets``
    tensor (per-condition absolute-signal tracks; channels A and B are
    the same two channels the model emits ``log_counts`` for):
    for each sample,

    .. math::

        \\Delta_{\\mathrm{target}} = \\log\\left(
          \\frac{\\sum_\\ell \\mathrm{targets}[:, B, \\ell] + \\mathrm{pc}}{
                 \\sum_\\ell \\mathrm{targets}[:, A, \\ell] + \\mathrm{pc}}
        \\right)

    where the sum is over the length axis and ``pc`` is
    ``delta_count_pseudocount``. Here ``pc`` plays the empirical-Bayes
    shrinkage-prior role: it pulls the log-ratio toward zero for
    regions whose per-condition totals sit at the noise floor.
    :func:`cerberus.pseudocount.resolve_noise_floor_pseudocount` derives
    a data-driven value (training-fold per-channel quantile, max across
    channels) suitable to pass here. The returned loss is
    ``MSE(pred_delta, target_delta)`` where
    ``pred_delta = log((exp(log_counts[:, B]) + pc) /
    (exp(log_counts[:, A]) + pc))``.

    Profile loss is disabled (weight 0) following Naqvi et al. (2025): only
    the count head needs to be retargeted. The profile heads are expected
    to already encode condition-specific TF footprint grammar from a prior
    multi-task absolute-signal training pass (see
    ``tools/train_multitask_differential_bpnet.py`` for the end-to-end
    workflow that pairs this loss with such a pretrained model).

    Single code path: ``forward(outputs, targets)`` with no optional
    kwargs, no shape overloading, no absolute-count regularizer.

    Args:
        cond_a_idx: Index of condition A in the ``log_counts`` output. Default 0.
        cond_b_idx: Index of condition B in the ``log_counts`` output. Default 1.
        delta_count_pseudocount: Additive pseudocount used in the log
            fold-change derivation, in the same scaled units as
            ``ModelConfig.count_pseudocount``. Acts as an empirical-Bayes
            shrinkage prior — derive from data via
            :func:`cerberus.pseudocount.resolve_noise_floor_pseudocount`,
            or pass an explicit scaled value. Default 1.0.

    References:
        - Naqvi et al. (2025). *Transfer learning reveals sequence
          determinants of the quantitative response to transcription factor
          dosage.* Cell Genomics. PMC11160683.
        - bpAI-TAC: Chandra et al. (2025). *Refining sequence-to-activity
          models by increasing model resolution.* bioRxiv 2025.01.24.634804.
    """

    #: Output types this loss reads (``cerberus.output.check_output_contract``). The
    #: type is compared exactly, so a subclass on another scale is refused.
    accepts: ClassVar[tuple[type, ...]] = (
        ProfileCountOutput,
        FactorizedProfileCountOutput,
    )

    uses_count_pseudocount: bool = True

    def __init__(
        self,
        cond_a_idx: int = 0,
        cond_b_idx: int = 1,
        delta_count_pseudocount: float = 1.0,
    ) -> None:
        super().__init__()
        if cond_a_idx == cond_b_idx:
            raise ValueError(
                f"cond_a_idx and cond_b_idx must differ, got both={cond_a_idx}"
            )
        for name, idx in (("cond_a_idx", cond_a_idx), ("cond_b_idx", cond_b_idx)):
            if idx < 0:
                raise ValueError(f"{name} must be non-negative, got {idx}")
        self.cond_a_idx = cond_a_idx
        self.cond_b_idx = cond_b_idx
        self.delta_count_pseudocount = delta_count_pseudocount

    def _delta_loss(self, outputs: object, targets: torch.Tensor) -> torch.Tensor:
        if not isinstance(outputs, ProfileCountOutput):
            raise TypeError(
                f"DifferentialCountLoss requires ProfileCountOutput, "
                f"got {type(outputs).__name__}"
            )

        log_counts = outputs.log_counts  # (B, N)
        n_channels = log_counts.shape[-1]
        a, b = self.cond_a_idx, self.cond_b_idx
        for name, idx in (("cond_a_idx", a), ("cond_b_idx", b)):
            if idx >= n_channels:
                raise ValueError(
                    f"{name}={idx} is out of range for log_counts with "
                    f"{n_channels} channels"
                )

        if targets.ndim != 3:
            raise ValueError(
                f"DifferentialCountLoss requires targets of shape (B, N, L); "
                f"got {tuple(targets.shape)}"
            )
        n_cond_needed = max(a, b) + 1
        if targets.shape[1] < n_cond_needed:
            raise ValueError(
                f"targets must have at least {n_cond_needed} channels to "
                f"cover cond_a_idx={a} and cond_b_idx={b}, got shape "
                f"{tuple(targets.shape)}"
            )

        delta_pred, target_delta = log_count_deltas(  # (B,), (B,)
            log_counts,
            targets.float(),
            a,
            b,
            pseudocount=self.delta_count_pseudocount,
        )
        return F.mse_loss(delta_pred, target_delta)

    def loss_components(
        self,
        outputs: object,
        targets: torch.Tensor,
        **kwargs: object,
    ) -> dict[str, torch.Tensor]:
        return {"delta_loss": self._delta_loss(outputs, targets)}

    def forward(
        self,
        outputs: object,
        targets: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        return self._delta_loss(outputs, targets)


class DalmatianLoss(nn.Module):
    """Peak-conditioned factorized loss for the Dalmatian architecture.

    Two loss terms:
      1. L_recon: Combined reconstruction loss on all examples (profile + count).
      2. L_bias: Bias-only reconstruction loss on non-peak (background) examples.

    Gradient separation is handled architecturally (bias outputs are detached
    before combining in Dalmatian.forward), so no explicit signal suppression
    term is needed. Exp21 confirmed that L_signal_bg had zero measurable effect.

    The base loss (e.g. MSEMultinomialLoss) is instantiated internally from
    ``base_loss_cls`` / ``base_loss_args``, enabling nested config via YAML.

    Args:
        base_loss_cls: Fully qualified class name for the base loss
            (e.g. ``"cerberus.loss.MSEMultinomialLoss"``).
        base_loss_args: Keyword arguments forwarded to the base loss constructor.
        bias_weight: Weight for the bias-only reconstruction term.
        count_pseudocount: Forwarded into ``base_loss_args`` (via setdefault)
            so that ``propagate_pseudocount`` works transparently.
    """

    #: Output types this loss reads (``cerberus.output.check_output_contract``). The
    #: type is compared exactly, so a subclass on another scale is refused.
    accepts: ClassVar[tuple[type, ...]] = (FactorizedProfileCountOutput,)

    uses_count_pseudocount: bool = True

    def __init__(
        self,
        base_loss_cls: str,
        base_loss_args: dict[str, object] | None = None,
        bias_weight: float = 1.0,
        count_pseudocount: float = 1.0,
        **kwargs: object,
    ):
        super().__init__()
        self.bias_weight = bias_weight

        loss_cls = import_class(base_loss_cls)
        args = dict(base_loss_args or {})
        args.setdefault("count_pseudocount", count_pseudocount)
        self.base_loss: nn.Module = loss_cls(**args)

    def loss_components(
        self,
        outputs: object,
        targets: torch.Tensor,
        **kwargs: object,
    ) -> dict[str, torch.Tensor]:
        """Returns named loss components.

        Args:
            outputs: Model output with combined and decomposed fields.
            targets: Ground-truth target tensor (B, C, L).
            **kwargs: Batch context. Must contain ``interval_source``
                (list of str) with the class name of each interval's
                originating sub-sampler.  Intervals from ``"IntervalSampler"``
                are treated as peaks; all others as background.
        """
        if not isinstance(outputs, FactorizedProfileCountOutput):
            raise TypeError("DalmatianLoss requires FactorizedProfileCountOutput")
        interval_source: list[str] = kwargs["interval_source"]  # type: ignore[assignment]

        # 1. Combined reconstruction loss (all examples)
        combined = ProfileCountOutput(
            logits=outputs.logits,
            log_counts=outputs.log_counts,
        )
        l_recon = self.base_loss(combined, targets)

        # 2. Bias-only reconstruction (non-peak examples). Peaks report
        # "ListSampler" after split_folds, so match PEAK_INTERVAL_SOURCES (not a
        # single label) or split peaks leak into the bias term.
        non_peak = torch.tensor(
            [s not in PEAK_INTERVAL_SOURCES for s in interval_source],
            dtype=torch.bool,
            device=targets.device,
        )
        l_bias = torch.tensor(0.0, device=targets.device)

        if non_peak.any():
            bias_logits = outputs.bias_logits[non_peak]
            bias_log_counts = outputs.bias_log_counts[non_peak]
            bias_targets = targets[non_peak]
            # shared_bias: 1-channel bias vs N-channel targets — sum targets
            # to get the bulk signal that BiasNet should reconstruct.
            if bias_logits.shape[1] < bias_targets.shape[1]:
                bias_targets = bias_targets.sum(dim=1, keepdim=True)
            bias_out = ProfileCountOutput(
                logits=bias_logits, log_counts=bias_log_counts
            )
            l_bias = self.base_loss(bias_out, bias_targets)

        return {"recon_loss": l_recon, "bias_loss": l_bias}

    def forward(
        self,
        outputs: object,
        targets: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        """Compute factorized loss.

        Args:
            outputs: Model output with combined and decomposed fields.
            targets: Ground-truth target tensor (B, C, L).
            **kwargs: Batch context. Must contain ``interval_source``
                (list of str) identifying each interval's originating
                sub-sampler.

        Returns:
            Scalar loss tensor.
        """
        components = self.loss_components(outputs, targets, **kwargs)
        return components["recon_loss"] + self.bias_weight * components["bias_loss"]


class UncertaintyWeightedLoss(nn.Module):
    """Learned loss balancing in the form used by upstream Cherimoya.

    Wraps a profile/count loss and replaces its fixed component weights with
    one learnable scale ``sigma_k`` per component::

        loss = sum_k component_k / (2 * sigma_k**2) + sum_k log(sigma_k)**2

    This is Kendall et al. (2018) uncertainty weighting with upstream
    Cherimoya's squared-log regularizer (the original uses ``log(sigma_k)``).
    ``sigma`` starts at ``initial_sigma`` (default 1). The wrapped loss is
    built with ``base_loss_args`` and should apply unit weights so the
    learned scales are the only balancing; its components are read through
    ``loss_components``.

    At the end of each training epoch, :meth:`on_train_epoch_end` stops
    learning ``sigma`` once the absolute gradient on the
    ``freeze_component`` scale from the last training step falls below
    ``freeze_grad_threshold``; the regularizer is then dropped, as upstream
    does. ``None`` disables freezing. The gradient is recorded by
    :meth:`on_after_backward`, because Lightning clears gradients before
    validation, which runs before the epoch-end hook. ``sigma`` is a loss parameter: the
    module routes it to its own optimizer group.

    For one output channel this equals upstream's per-signal-group
    weighting. With several channels, upstream learns a pair of scales per
    group, whereas this wrapper learns one scale per named component of the
    wrapped loss.

    Args:
        base_loss_cls: Dotted path of a profile/count loss that uses the
            count pseudocount (the BPNet/MSE-multinomial family).
        base_loss_args: Constructor arguments for the wrapped loss.
        components: Names of the wrapped loss's components to weight.
        initial_sigma: Optional starting scale per component.
        freeze_grad_threshold: Gradient threshold for freezing ``sigma``.
        freeze_component: Component whose scale gradient is tested.
            Defaults to the first component.
        count_pseudocount: Forwarded to the wrapped loss.
    """

    #: This loss reads what the loss it wraps reads.
    accepts_from: ClassVar[str] = "base"

    uses_count_pseudocount: bool = True

    def __init__(
        self,
        base_loss_cls: str = "cerberus.models.bpnet.BPNetLoss",
        base_loss_args: dict[str, Any] | None = None,
        components: tuple[str, ...] | list[str] = ("profile_loss", "count_loss"),
        initial_sigma: dict[str, float] | None = None,
        freeze_grad_threshold: float | None = 1.0,
        freeze_component: str | None = None,
        count_pseudocount: float = 1.0,
    ) -> None:
        super().__init__()
        base_cls = import_class(base_loss_cls)
        if not getattr(base_cls, "uses_count_pseudocount", False):
            raise ValueError(
                "UncertaintyWeightedLoss wraps profile/count losses that use the "
                f"count pseudocount; {base_loss_cls} does not"
            )
        self.base = base_cls(
            **{"count_pseudocount": count_pseudocount, **(base_loss_args or {})}
        )
        self.components = tuple(components)
        if not self.components or len(set(self.components)) != len(self.components):
            raise ValueError("components must be a non-empty list of unique names")
        initial = dict(initial_sigma or {})
        unknown = set(initial) - set(self.components)
        if unknown:
            raise ValueError(
                f"initial_sigma names unknown components: {sorted(unknown)}"
            )
        if any(value <= 0 for value in initial.values()):
            raise ValueError("initial_sigma values must be positive")
        self.sigma = nn.Parameter(
            torch.tensor([float(initial.get(name, 1.0)) for name in self.components])
        )
        self.freeze_grad_threshold = freeze_grad_threshold
        self.freeze_component = freeze_component or self.components[0]
        if self.freeze_component not in self.components:
            raise ValueError(
                f"freeze_component {self.freeze_component!r} is not weighted"
            )
        self._last_grad: torch.Tensor | None = None

    def loss_components(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        """Wrapped components plus the current scale of each (detached)."""
        components = dict(self.base.loss_components(outputs, targets, **kwargs))
        missing = [name for name in self.components if name not in components]
        if missing:
            raise KeyError(f"Wrapped loss does not return components {missing}")
        for name, sigma in zip(self.components, self.sigma.detach(), strict=True):
            components[f"sigma_{name}"] = sigma
        return components

    def forward(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        components = self.base.loss_components(outputs, targets, **kwargs)
        values = torch.stack([components[name] for name in self.components])
        loss = (values / (2.0 * self.sigma**2)).sum()
        if self.sigma.requires_grad:
            loss = loss + (torch.log(self.sigma) ** 2).sum()
        return add_regularization(loss, components)

    def on_after_backward(self) -> None:
        """Record the gradient of ``sigma`` from the latest backward pass."""
        if self.sigma.grad is not None:
            self._last_grad = self.sigma.grad.detach().clone()

    def on_train_epoch_end(self) -> None:
        """Freeze ``sigma`` once its last gradient is small (upstream rule)."""
        grad, self._last_grad = self._last_grad, None
        if (
            self.freeze_grad_threshold is None
            or not self.sigma.requires_grad
            or grad is None
        ):
            return
        index = self.components.index(self.freeze_component)
        if grad[index].abs() < self.freeze_grad_threshold:
            self.sigma.requires_grad_(False)


#: How a cross-task term compares the predicted and the observed vector.
CROSS_TASK_DISTANCES = ("huber", "mse", "l1", "kl", "cosine")

#: The space the vectors are compared in. ``log`` is ``log(count + pseudocount)``, the space
#: of the absolute count term; ``linear`` is counts, where a term is invariant to a common
#: scale (cosine) rather than to a common offset.
CROSS_TASK_SPACES = ("log", "linear")


class CrossTaskTerm(nn.Module):
    """One cross-task term of an objective: a contrast basis, a space, and a distance.

    A multi-task objective is the per-task term (profile and count) plus terms that compare
    the tasks with each other. Such a term is three choices, and this class is those three:

    - **basis**: how the tasks are combined (:class:`~cerberus.contrast.ContrastBasis`).
      ``absolute`` is each task as it is, ``one_vs_rest`` each task against the mean of the
      others, ``pairwise`` every unordered pair once; a path is a basis saved with
      :meth:`ContrastBasis.save` (a lineage or PCA basis). The basis is built for the number
      of tasks the model predicts, so it needs no ``num_tasks``.
    - **space**: ``log`` compares ``log(count + pseudocount)``, so the term reads a
      difference between tasks; ``linear`` compares counts, where ``cosine`` makes the term
      invariant to a common scale. ``linear`` is for the ``absolute`` basis.
    - **distance**: ``huber`` (with ``huber_delta``), ``mse``, ``l1``, ``kl`` (softmax over
      the rows with ``temperature``, scaled by ``temperature**2``) or ``cosine``.

    ``weight`` is the coefficient, and ``scale`` says what it multiplies: ``count`` is
    relative to the count term of the base objective (``alpha * (count + weight * term)``,
    the convention of :class:`~cerberus.models.bpnet.MultitaskBPNetOneVsRestLoss`), and
    ``absolute`` adds ``weight * term`` as it is.

    The named combinations of the existing classes are
    ``one_vs_rest``/``log``/``huber`` (the one-vs-rest Huber term),
    ``absolute``/``log``/``kl`` (the compositional softmax KL) and
    ``absolute``/``linear``/``cosine`` (the CREsted-style cosine term);
    :class:`ComposedLoss` reproduces each of those classes exactly, and combines them.
    """

    def __init__(
        self,
        basis: str = "one_vs_rest",
        distance: str = "huber",
        weight: float = 1.0,
        *,
        space: str = "log",
        temperature: float = 1.0,
        huber_delta: float = 1.0,
        scale: str = "count",
        name: str | None = None,
    ) -> None:
        super().__init__()
        if distance not in CROSS_TASK_DISTANCES:
            raise ValueError(
                f"Unknown distance {distance!r}; expected one of {CROSS_TASK_DISTANCES}"
            )
        if space not in CROSS_TASK_SPACES:
            raise ValueError(
                f"Unknown space {space!r}; expected one of {CROSS_TASK_SPACES}"
            )
        if space == "linear" and basis != "absolute":
            raise ValueError(
                "space='linear' compares counts task by task; use basis='absolute' or "
                "space='log'"
            )
        if scale not in ("count", "absolute"):
            raise ValueError(f"Unknown scale {scale!r}; expected 'count' or 'absolute'")
        if weight < 0:
            raise ValueError("weight must be non-negative")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if huber_delta <= 0:
            raise ValueError("huber_delta must be positive")
        self.basis = basis
        self.distance = distance
        self.weight = float(weight)
        self.space = space
        self.temperature = float(temperature)
        self.huber_delta = float(huber_delta)
        self.scale = scale
        default = (
            f"{basis}_{distance}" if space == "log" else f"{basis}_{space}_{distance}"
        )
        self.name = name or default
        self._basis: ContrastBasis | None = None

    def contrast_basis(self, num_tasks: int) -> ContrastBasis:
        """The basis for a model of ``num_tasks`` tasks, built once and kept."""
        if self._basis is None or len(self._basis.tasks) != num_tasks:
            if self.basis in ("absolute", "one_vs_rest"):
                self._basis = standard_basis(self.basis, num_tasks)
            elif self.basis == "pairwise":
                # One row per unordered pair: the other order is the same contrast.
                self._basis = ContrastBasis.pairwise(
                    [str(task) for task in range(num_tasks)]
                )
            else:
                saved = ContrastBasis.load(self.basis)
                if len(saved.tasks) != num_tasks:
                    raise ValueError(
                        f"{self.basis} is a basis of {len(saved.tasks)} tasks; the model "
                        f"predicts {num_tasks}"
                    )
                self._basis = saved
        return self._basis

    def vectors(
        self, log_counts: torch.Tensor, targets: torch.Tensor, pseudocount: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The predicted and the observed vector this term compares, ``(batch, rows)``."""
        if self.space == "linear":
            return (
                linear_counts(log_counts, pseudocount),
                observed_counts(targets.float()),
            )
        return log_count_contrasts(
            log_counts,
            targets.float(),
            self.contrast_basis(log_counts.shape[-1]),
            pseudocount=pseudocount,
            includes_pseudocount=True,
        )

    def forward(
        self, log_counts: torch.Tensor, targets: torch.Tensor, pseudocount: float
    ) -> torch.Tensor:
        predicted, observed = self.vectors(log_counts, targets, pseudocount)
        if self.distance == "huber":
            return F.huber_loss(predicted, observed, delta=self.huber_delta)
        if self.distance == "mse":
            return F.mse_loss(predicted, observed)
        if self.distance == "l1":
            return F.l1_loss(predicted, observed)
        if self.distance == "cosine":
            return (1.0 - F.cosine_similarity(predicted, observed, dim=-1)).mean()
        # kl: both sides as a distribution over the rows of the basis, at one temperature.
        divergence = (
            F.kl_div(
                F.log_softmax(predicted / self.temperature, dim=-1),
                F.softmax(observed / self.temperature, dim=-1),
                reduction="none",
            )
            .sum(dim=-1)
            .mean()
        )
        return self.temperature**2 * divergence


class ComposedLoss(nn.Module):
    """A per-task objective plus any number of cross-task terms, from configuration.

    The per-task objective is an existing loss class (``base_loss_cls`` with
    ``base_loss_args``), and ``terms`` adds cross-task terms to it, each one a
    :class:`CrossTaskTerm` written as a mapping. One class therefore covers the
    combinations that each had a class of their own, and the combinations that had none::

        model_config:
          loss_cls: cerberus.loss.ComposedLoss
          loss_args:
            base_loss_cls: cerberus.models.bpnet.MultitaskBPNetLoss
            base_loss_args: {alpha: 1.0, beta: 1.0}
            terms:
              - {basis: absolute, distance: kl, weight: 10.0}
              - {basis: one_vs_rest, distance: huber, weight: 1.0}

    The loss of a term appears in :meth:`loss_components` under its ``name`` (by default
    ``<basis>_<distance>``, so ``absolute_kl`` and ``one_vs_rest_huber`` above), next to the
    components of the base objective, so the training logs name every term.

    Args:
        base_loss_cls: Dotted path of the per-task loss. It must read its log counts as
            ``log(count + pseudocount)`` (``uses_count_pseudocount``), which is what the
            terms compare.
        base_loss_args: Constructor arguments of that loss.
        terms: The cross-task terms, each a mapping of :class:`CrossTaskTerm` arguments.
        count_pseudocount: Forwarded to the base loss and used by the terms.
        base_kwargs: Any other argument goes to the base loss, so an overlay file adds
            terms to a model file without repeating that file's weights: ``alpha`` and
            ``beta`` stay where they are (``alpha: adaptive`` included, which
            :func:`cerberus.train.resolve_adaptive_loss_args` reads in ``loss_args``), and
            ``base_loss_args`` wins over them.
    """

    #: This loss reads what the loss it wraps reads.
    accepts_from: ClassVar[str] = "base"

    uses_count_pseudocount: bool = True

    def __init__(
        self,
        base_loss_cls: str = "cerberus.models.bpnet.MultitaskBPNetLoss",
        base_loss_args: dict[str, Any] | None = None,
        terms: Sequence[Mapping[str, Any]] = (),
        count_pseudocount: float = 1.0,
        **base_kwargs: Any,
    ) -> None:
        super().__init__()
        base_cls = import_class(base_loss_cls)
        if not getattr(base_cls, "uses_count_pseudocount", False):
            raise ValueError(
                "ComposedLoss adds terms in the log(count + pseudocount) space of the "
                f"MSE-multinomial family; {base_loss_cls} does not use that contract"
            )
        base_arguments = {
            "count_pseudocount": count_pseudocount,
            **base_kwargs,
            **(base_loss_args or {}),
        }
        # "adaptive" is resolved from the training fold by cerberus.train, which reads the
        # top level of loss_args only; inside base_loss_args it would reach the base loss
        # as the string and fail at the first step.
        sentinels = sorted(
            key for key, value in (base_loss_args or {}).items() if value == "adaptive"
        )
        if sentinels:
            raise ValueError(
                f"base_loss_args{sentinels} is 'adaptive', which is resolved from the "
                "training fold in loss_args only. Write it next to base_loss_cls, where "
                "it reaches the base loss as a number"
            )
        self.base = base_cls(**base_arguments)
        self.count_pseudocount = float(count_pseudocount)
        self.terms = nn.ModuleList(CrossTaskTerm(**dict(term)) for term in terms)
        names = [term.name for term in self.cross_task_terms]
        if len(set(names)) != len(names):
            raise ValueError(f"Two terms have the same name: {sorted(names)}")

    @property
    def cross_task_terms(self) -> tuple[CrossTaskTerm, ...]:
        """The terms, as what they are (``nn.ModuleList`` holds plain modules)."""
        return tuple(cast(CrossTaskTerm, term) for term in self.terms)

    def _log_counts(self, outputs: object) -> torch.Tensor:
        """The log counts per task the terms compare, ``(batch, tasks)``."""
        if not isinstance(outputs, ProfileCountOutput):
            raise TypeError(
                f"ComposedLoss terms read log counts per task; got {type(outputs).__name__}"
            )
        log_counts = outputs.log_counts.float()
        if log_counts.ndim != 2 or log_counts.shape[-1] < 2:
            raise ValueError(
                "ComposedLoss terms compare the tasks with each other; expected log "
                f"counts shaped (batch, tasks >= 2), got {tuple(log_counts.shape)}"
            )
        return log_counts

    def _terms(self, outputs: object, targets: torch.Tensor) -> dict[str, torch.Tensor]:
        """Each term's loss, by the name it is logged under."""
        if not self.terms:
            return {}
        log_counts = self._log_counts(outputs)
        return {
            f"{term.name}_loss": term(log_counts, targets, self.count_pseudocount)
            for term in self.cross_task_terms
        }

    def loss_components(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        return {
            **self.base.loss_components(outputs, targets, **kwargs),
            **self._terms(outputs, targets),
        }

    def forward(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        # The base weighs its own components and adds any regularization; the terms are
        # added to that total. Its components are computed once here, as for any other loss.
        loss = self.base(outputs, targets, **kwargs)
        if not self.terms:
            return loss
        log_counts = self._log_counts(outputs)
        count_weight = float(getattr(self.base, "count_weight", 1.0))
        for term in self.cross_task_terms:
            scale = count_weight if term.scale == "count" else 1.0
            loss = loss + scale * term.weight * term(
                log_counts, targets, self.count_pseudocount
            )
        return loss
