from __future__ import annotations

import dataclasses
import inspect
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from cerberus.interval import Interval
from cerberus.quantity import observed_counts, total_log_counts
from cerberus.utils import import_class

if TYPE_CHECKING:
    from cerberus.config import ModelConfig

logger = logging.getLogger(__name__)


def get_log_count_params(model_config: ModelConfig) -> tuple[bool, float]:
    """Determine log-count transform parameters from the model configuration.

    Losses with ``uses_count_pseudocount = True`` (MSE-family)
    train log_counts in ``log(count + pseudocount)`` space, while
    Poisson/NB losses use ``log(count)`` directly.

    Args:
        model_config: Model configuration containing ``loss_cls`` and
            ``count_pseudocount``.

    Returns:
        Tuple of ``(log_counts_include_pseudocount, count_pseudocount)``.
        The pseudocount is in scaled units or ``0.0`` for losses that
        do not use it.
    """
    # Dalmatian's combined count is supervised by its configured base loss.
    # A Poisson base uses raw log counts even though the MSE base includes an offset.
    loss_cls = import_class(
        model_config.loss_args.get("base_loss_cls", model_config.loss_cls)
    )
    if loss_cls.uses_count_pseudocount:
        return True, model_config.count_pseudocount
    return False, 0.0


@dataclass(kw_only=True)
class ModelOutput:
    """Base class for model outputs."""

    out_interval: Interval | None = None

    def detach(self) -> ModelOutput:
        """Returns a new instance with all tensors detached from the graph."""
        raise NotImplementedError


@dataclass
class PeakRegressionOutput(ModelOutput):
    """Output for models predicting one scalar signal value per task.

    ``regularization_loss`` is repeated once per batch item so training losses
    can average it before adding it to the data objective. It is training-only
    metadata and is excluded from model and interval aggregation.
    """

    predictions: torch.Tensor  # (Batch, Channels)
    regularization_loss: torch.Tensor | None = dataclasses.field(
        default=None,
        metadata={"aggregate": False},
    )  # (Batch,)

    def detach(self) -> PeakRegressionOutput:
        return type(self)(
            predictions=self.predictions.detach(),
            regularization_loss=(
                None
                if self.regularization_loss is None
                else self.regularization_loss.detach()
            ),
            out_interval=self.out_interval,
        )


@dataclass
class LogCountOutput(PeakRegressionOutput):
    """One log count per task from a scalar head, with no profile.

    ``predictions`` are per-task log counts, ``log(count + count_pseudocount)``
    (:class:`~cerberus.models.alphagenome.AlphaGenomeFinetune`). A plain
    :class:`PeakRegressionOutput` does not say what scale it holds (DeepPBMC's
    is linear signal), so a model returns this class to state that its scalars
    are log counts. :class:`~cerberus.quantity.Quantity` and the attribution
    readouts read ``log_counts`` and therefore accept this class and not the
    plain one. Losses and metrics that take a :class:`PeakRegressionOutput`
    take it unchanged.
    """

    @property
    def log_counts(self) -> torch.Tensor:
        """``predictions``, under the name profile + count outputs use."""
        return self.predictions


def reduce_peak_regression_tensors(
    outputs: object,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return matching ``(batch, task)`` peak-regression tensors.

    Unwraps :class:`PeakRegressionOutput` predictions and mean-reduces
    base-resolution ``(batch, task, length)`` targets, matching CREsted's
    ``target="mean"`` import convention. Bare prediction tensors are also
    accepted so losses and metrics can be used independently of a model.
    """
    if isinstance(outputs, PeakRegressionOutput):
        predictions = outputs.predictions.float()
    elif isinstance(outputs, torch.Tensor):
        predictions = outputs.float()
    else:
        raise TypeError(
            "Peak regression requires PeakRegressionOutput or a Tensor, "
            f"got {type(outputs).__name__}"
        )
    targets = targets.float()
    if targets.ndim == 3:
        targets = targets.mean(dim=-1)
    elif targets.ndim != 2:
        raise ValueError(
            "Peak regression requires targets shaped (B, C) or (B, C, L), "
            f"got {tuple(targets.shape)}"
        )
    # Targets are 2-D here, so this also pins predictions to (B, C).
    if predictions.shape != targets.shape:
        raise ValueError(
            "Peak regression requires predictions and reduced targets to "
            f"match, got {tuple(predictions.shape)} and {tuple(targets.shape)}"
        )
    return predictions, targets


@dataclass
class ProfileLogits(ModelOutput):
    """Output for models predicting a profile shape as unnormalized log-probabilities.

    softmax(logits, dim=-1) gives the per-position probability distribution.
    """

    logits: torch.Tensor  # (Batch, Channels, Length)

    def detach(self) -> ProfileLogits:
        return ProfileLogits(
            logits=self.logits.detach(), out_interval=self.out_interval
        )


@dataclass
class ProfileLogRates(ModelOutput):
    """Output for models predicting log-rates (log-intensities).

    exp(log_rates) gives expected counts per bin.
    """

    log_rates: torch.Tensor  # (Batch, Channels, Length)

    def detach(self) -> ProfileLogRates:
        return ProfileLogRates(
            log_rates=self.log_rates.detach(), out_interval=self.out_interval
        )


@dataclass
class ProfileCountOutput(ProfileLogits):
    """Output for models with factored profile shape (logits) and total counts.

    The profile shape and total count are predicted independently:
    predicted_counts = softmax(logits) * exp(log_counts).

    Differential losses, metrics and attribution targets derive contrasts
    from ``log_counts`` without adding fields to the model output.
    """

    log_counts: torch.Tensor  # (Batch, Channels)
    regularization_loss: torch.Tensor | None = dataclasses.field(
        default=None,
        kw_only=True,
        metadata={"aggregate": False},
    )  # (Batch,)

    def detach(self) -> ProfileCountOutput:
        return ProfileCountOutput(
            logits=self.logits.detach(),
            log_counts=self.log_counts.detach(),
            regularization_loss=(
                None
                if self.regularization_loss is None
                else self.regularization_loss.detach()
            ),
            out_interval=self.out_interval,
        )


@dataclass
class FactorizedProfileCountOutput(ProfileCountOutput):
    """Combined output with decomposed sub-model outputs for the Dalmatian model.

    Inherits combined logits and log_counts from ProfileCountOutput.
    Adds decomposed bias and signal sub-model outputs for use by DalmatianLoss
    during training and interpretation tools.
    """

    bias_logits: torch.Tensor  # (B, C, L) -- bias model profile logits
    bias_log_counts: torch.Tensor  # (B, C)   -- bias model log counts
    signal_logits: torch.Tensor  # (B, C, L) -- signal model profile logits
    signal_log_counts: torch.Tensor  # (B, C)   -- signal model log counts

    def detach(self) -> FactorizedProfileCountOutput:
        return FactorizedProfileCountOutput(
            logits=self.logits.detach(),
            log_counts=self.log_counts.detach(),
            bias_logits=self.bias_logits.detach(),
            bias_log_counts=self.bias_log_counts.detach(),
            signal_logits=self.signal_logits.detach(),
            signal_log_counts=self.signal_log_counts.detach(),
            regularization_loss=(
                None
                if self.regularization_loss is None
                else self.regularization_loss.detach()
            ),
            out_interval=self.out_interval,
        )


def unbatch_modeloutput(
    batched_output: ModelOutput, batch_size: int
) -> list[dict[str, Any]]:
    """Splits a batched ModelOutput into per-sample dictionaries.

    Tensor fields are unbound along dim=0. Non-tensor fields (e.g. out_interval)
    are replicated to every sample.

    Args:
        batched_output: Batched ModelOutput with tensors of shape (B, ...).
        batch_size: Number of samples in the batch.

    Returns:
        List of dicts, one per sample, with the same keys as the dataclass fields.
    """
    batched_output_dict = {
        f.name: getattr(batched_output, f.name)
        for f in dataclasses.fields(batched_output)
    }

    unbatched_components = {}
    for key, val in batched_output_dict.items():
        if isinstance(val, torch.Tensor):
            unbatched_components[key] = list(torch.unbind(val, dim=0))
        else:
            unbatched_components[key] = [val] * batch_size

    result_list = []
    keys = unbatched_components.keys()
    for i in range(batch_size):
        item = {key: unbatched_components[key][i] for key in keys}
        result_list.append(item)

    return result_list


def aggregate_tensor_track_values(
    outputs: list[torch.Tensor],
    intervals: list[Interval],
    merged_interval: Interval,
    output_len: int,
    output_bin_size: int,
) -> np.ndarray:
    """Spatially merges overlapping prediction tensors by averaging overlapping bins.

    Each tensor is placed into a unified bin grid defined by merged_interval. Where
    multiple predictions overlap, their values are averaged. Tensors are classified
    as profile (spatial) or scalar based on whether their last dimension matches the
    expected bin count for their interval.

    Snap-to-grid: when output_bin_size > 1, interval starts are floored to the
    nearest bin boundary. Sub-bin shifts (e.g. from jitter) are quantized away.

    Args:
        outputs: Per-interval tensors, each (C, L) for profiles or (C,) for scalars.
        intervals: Genomic interval for each tensor (same length as outputs).
        merged_interval: Union interval covering all inputs.
        output_len: Expected profile length in bins (currently unused, reserved).
        output_bin_size: Bin resolution in base pairs.

    Returns:
        For profiles: (C, n_bins) array over the merged interval.
        For scalars: (C,) array — overlap-weighted mean, excluding empty gaps.
    """
    min_start = merged_interval.start
    max_end = merged_interval.end

    span_bp = max_end - min_start
    n_bins = span_bp // output_bin_size

    n_channels = outputs[0].shape[0]

    accumulator = np.zeros((n_channels, n_bins), dtype=np.float32)
    counts = np.zeros((1, n_bins), dtype=np.float32)
    has_scalar = False

    for out_tensor, interval in zip(outputs, intervals, strict=True):
        val = out_tensor.cpu().numpy()  # (C, L) or (C,)

        rel_start_bp = interval.start - min_start
        rel_start_bin = rel_start_bp // output_bin_size
        interval_bins = (interval.end - interval.start) // output_bin_size
        end_bin = rel_start_bin + interval_bins

        is_profile = val.ndim >= 2 and val.shape[-1] == interval_bins

        if is_profile:
            accumulator[:, rel_start_bin:end_bin] += val
            counts[:, rel_start_bin:end_bin] += 1.0
        else:
            has_scalar = True
            # Broadcast scalar (C,) → (C, 1) for overlap-aware spatial averaging
            val_b = np.expand_dims(val, -1) if val.ndim == 1 else val
            accumulator[:, rel_start_bin:end_bin] += val_b
            counts[:, rel_start_bin:end_bin] += 1.0

    raw_counts = counts.copy()
    counts = np.maximum(counts, 1.0)
    final_values = accumulator / counts

    if has_scalar:
        # Collapse spatial grid back to (C,). Only average over bins that
        # received contributions to avoid dilution from empty gaps.
        valid_mask = raw_counts[0] > 0
        if valid_mask.any():
            final_values = final_values[:, valid_mask].mean(axis=-1)
        else:
            final_values = np.zeros(n_channels, dtype=np.float32)

    return final_values


def aggregate_intervals(
    outputs: list[dict[str, Any]],
    intervals: list[Interval],
    output_len: int,
    output_bin_size: int,
    output_cls: type[ModelOutput] | None = None,
) -> ModelOutput:
    """Merges predictions from multiple genomic intervals into a single ModelOutput.

    Delegates per-tensor spatial merging to ``aggregate_tensor_track_values``.
    Dataclass fields marked ``metadata={"aggregate": False}`` are training-only
    and retain their constructor default in the merged output. All intervals
    must be on the same chromosome and strand.

    Args:
        outputs: Per-interval output dicts (from ``unbatch_modeloutput``).
        intervals: Genomic interval for each output (same length as outputs).
        output_len: Profile length in bins (passed through; currently unused).
        output_bin_size: Bin resolution in base pairs.
        output_cls: ModelOutput subclass to construct the result.

    Returns:
        A single ModelOutput covering the union of all input intervals.
    """
    if output_cls is None:
        raise ValueError("output_cls must be provided to aggregate_intervals")

    keys = [
        field.name
        for field in dataclasses.fields(output_cls)
        if field.metadata.get("aggregate", True)
        and isinstance(outputs[0].get(field.name), torch.Tensor)
    ]

    chrom = intervals[0].chrom
    strand = intervals[0].strand
    min_start = min(i.start for i in intervals)
    max_end = max(i.end for i in intervals)
    merged_interval = Interval(chrom, min_start, max_end, strand)

    aggregated_components = {}
    for key in keys:
        component_outputs = [out[key] for out in outputs]
        agg_np = aggregate_tensor_track_values(
            component_outputs, intervals, merged_interval, output_len, output_bin_size
        )
        aggregated_components[key] = torch.from_numpy(agg_np)

    logger.debug(f"Aggregated {len(outputs)} intervals into {merged_interval}")
    return output_cls(**aggregated_components, out_interval=merged_interval)


def aggregate_models(
    outputs: Sequence[ModelOutput],
    method: str,
    masks: list[torch.Tensor] | None = None,
) -> ModelOutput:
    """Ensembles outputs from multiple models by reducing each tensor field.

    All outputs must be the same ModelOutput subclass with identically-shaped
    tensors. Dataclass fields marked ``metadata={"aggregate": False}`` are
    training-only and retain their constructor default in the ensembled output.
    The out_interval is taken from the first output (all models predict on the
    same intervals).

    When *masks* is provided, each mask is a ``(B,)`` bool tensor indicating
    which batch samples the corresponding model contributed to.  The
    aggregation averages only over models that contributed to each sample.
    This supports heterogeneous batches where different samples are routed
    to different fold models.

    Args:
        outputs: One ModelOutput per model, all for the same input batch.
        method: Reduction across models — ``"mean"`` or ``"median"``.
        masks: Optional parallel list of ``(B,)`` bool tensors.  ``None``
            (default) means every model sees every sample.

    Returns:
        A single ModelOutput of the same type with ensembled tensor fields.
    """
    output_dicts = [
        {f.name: getattr(out, f.name) for f in dataclasses.fields(out)}
        for out in outputs
    ]
    keys = [
        field.name
        for field in dataclasses.fields(outputs[0])
        if field.metadata.get("aggregate", True)
        and isinstance(output_dicts[0][field.name], torch.Tensor)
    ]

    # Pre-compute mask quantities once (independent of per-field tensor shape).
    if masks is not None:
        if method != "mean":
            raise ValueError(f"Masked aggregation only supports 'mean', got '{method}'")
        mask_stacked = torch.stack(masks)  # (M, B)
        count = mask_stacked.sum(dim=0).clamp_min(1)  # (B,)

    aggregated_elements = {}
    for key in keys:
        stacked = torch.stack([out[key] for out in output_dicts])  # (M, B, ...)
        if masks is None:
            if method == "mean":
                aggregated_elements[key] = torch.mean(stacked, dim=0)
            elif method == "median":
                aggregated_elements[key] = torch.median(stacked, dim=0).values
            else:
                raise ValueError(f"Unknown aggregation method: {method}")
        else:
            # Broadcast (M, B) mask to match this field's shape (M, B, ...)
            extra_dims = stacked.ndim - mask_stacked.ndim
            mask_broad = mask_stacked.reshape(*mask_stacked.shape, *((1,) * extra_dims))
            count_broad = count.reshape(*count.shape, *((1,) * extra_dims))
            aggregated_elements[key] = (stacked * mask_broad).sum(dim=0) / count_broad

    cls = type(outputs[0])
    out_int = outputs[0].out_interval

    logger.debug(f"Aggregated {len(outputs)} model outputs using '{method}'")
    return cls(**aggregated_elements, out_interval=out_int)


def compute_total_log_counts(
    model_output: ModelOutput,
    log_counts_include_pseudocount: bool = False,
    pseudocount: float = 1.0,
) -> torch.Tensor:
    """Computes total log counts across all channels, returning shape (B,).

    Supports ProfileCountOutput (explicit log_counts) and ProfileLogRates
    (total count derived by summing per-bin rates).

    Args:
        model_output: A ProfileCountOutput or ProfileLogRates instance.
        log_counts_include_pseudocount: If True, per-channel log_counts are in
            log(count + pseudocount) space (MSE losses). Aggregation inverts
            the transform per channel, sums, then reapplies — avoiding the
            incorrect log(n_channels * pseudocount + total) that logsumexp
            would give. If False (default, Poisson/NB losses), logsumexp
            correctly gives log(total).
        pseudocount: Offset for the pseudocount inversion. Must match the
            count_pseudocount used during training. Default 1.0.

    Returns:
        Tensor of shape (B,) with total log counts per sample.
    """
    if isinstance(model_output, ProfileCountOutput):
        log_counts = model_output.log_counts
        if log_counts.ndim == 2 and log_counts.shape[1] > 1:
            # With a pseudocount: undo log(x + pseudocount) per channel, sum
            # channels, reapply. Without one: logsumexp.
            return total_log_counts(
                log_counts,
                pseudocount,
                includes_pseudocount=log_counts_include_pseudocount,
            )
        else:
            return log_counts.flatten()

    elif isinstance(model_output, ProfileLogRates):
        log_rates = model_output.log_rates
        return torch.logsumexp(log_rates.float().flatten(start_dim=1), dim=-1)

    raise ValueError(
        f"Model output type {type(model_output)} not supported for total log counts extraction."
    )


def compute_signal(
    output: ModelOutput,
    log_counts_include_pseudocount: bool = False,
    pseudocount: float = 1.0,
) -> torch.Tensor:
    """Convert a model output to predicted signal in linear space.

    Combines the model's profile shape and magnitude heads into a single
    linear-scale tensor (predicted counts per bin for profile+count models,
    predicted rates for log-rate models).

    Supports both batched ``(B, C, L)`` and unbatched ``(C, L)`` inputs.

    Reconstruction depends on the output type:

    - :class:`ProfileCountOutput` (BPNet / Pomeranian / Dalmatian):
      ``softmax(logits, dim=-1) * total_counts``, where total_counts is
      ``exp(log_counts) - pseudocount`` when ``log_counts_include_pseudocount``
      is True, or ``exp(log_counts)`` otherwise.
    - :class:`ProfileLogRates`: ``exp(log_rates)``
    - :class:`ProfileLogits` (fallback): raw logits (no absolute scale).

    Args:
        output: Model output with profile tensors.
        log_counts_include_pseudocount: If True, ``log_counts`` are in
            ``log(count + pseudocount)`` space (MSE-family losses) and the
            pseudocount is subtracted during reconstruction.  If False
            (default, Poisson / NB losses), ``log_counts`` are in
            ``log(count)`` space and ``pseudocount`` is ignored.
            Obtain from ``get_log_count_params(model_config)``.
        pseudocount: Offset for the pseudocount inversion.  Must match the
            count_pseudocount used during training.  Default 1.0.
            Only used when ``log_counts_include_pseudocount`` is True.

    Returns:
        Tensor matching the shape of the profile tensor: ``(B, C, L)`` if
        batched, ``(C, L)`` if unbatched.
    """
    if isinstance(output, ProfileCountOutput):
        logits = output.logits.float()
        log_counts = output.log_counts.float()

        # Numerically stable softmax over the length axis (last dim)
        logits_shifted = logits - logits.max(dim=-1, keepdim=True).values
        exp_logits = torch.exp(logits_shifted)
        probs = exp_logits / exp_logits.sum(dim=-1, keepdim=True)

        if log_counts_include_pseudocount:
            total_counts = (torch.exp(log_counts) - pseudocount).clamp_min(0.0)
        else:
            total_counts = torch.exp(log_counts)

        if logits.ndim == 3:
            # Batched: logits (B, C, L), log_counts (B, C) or (B, 1)
            total_counts = total_counts.unsqueeze(-1)  # (B, C, 1)
            n_channels = logits.shape[1]
            if total_counts.shape[1] == 1 and n_channels > 1:
                total_counts = total_counts / n_channels
        else:
            # Unbatched: logits (C, L), log_counts (C,) or (1,)
            total_counts = total_counts.unsqueeze(-1)  # (C, 1)
            n_channels = logits.shape[0]
            if total_counts.shape[0] == 1 and n_channels > 1:
                total_counts = total_counts / n_channels

        return probs * total_counts

    if isinstance(output, ProfileLogRates):
        return torch.exp(output.log_rates.float())

    if hasattr(output, "logits"):
        logger.warning(
            "Model output has logits but no log_counts or log_rates. "
            "Returning raw logits — values have no absolute scale."
        )
        return output.logits  # type: ignore[union-attr]

    raise ValueError(
        f"Cannot reconstruct signal from output type {type(output).__name__}"
    )


def compute_profile_probs(
    output: ModelOutput,
) -> torch.Tensor:
    """Compute the normalized profile probability distribution.

    Returns the per-position probability distribution (sums to 1 along L)
    from any profile-producing model output.

    Supports both batched ``(B, C, L)`` and unbatched ``(C, L)`` inputs.

    - :class:`ProfileCountOutput` / :class:`ProfileLogits`:
      ``softmax(logits, dim=-1)``
    - :class:`ProfileLogRates`:
      ``exp(log_rates) / exp(log_rates).sum(dim=-1, keepdim=True)``

    Args:
        output: Model output with profile tensors.

    Returns:
        Tensor matching the shape of the profile tensor: ``(B, C, L)`` if
        batched, ``(C, L)`` if unbatched.  Sums to 1.0 along the last
        dimension.
    """
    if isinstance(output, ProfileCountOutput) or isinstance(output, ProfileLogits):
        return torch.softmax(output.logits.float(), dim=-1)

    if isinstance(output, ProfileLogRates):
        rates = torch.exp(output.log_rates.float())
        return rates / rates.sum(dim=-1, keepdim=True)

    raise ValueError(
        f"Cannot compute profile probs from output type {type(output).__name__}"
    )


def compute_channel_log_counts(
    output: ModelOutput,
    log_counts_include_pseudocount: bool = False,
    pseudocount: float = 1.0,
) -> torch.Tensor:
    """Compute per-channel total counts in log space.

    Returns the per-channel predicted total count, keeping each channel
    separate (unlike :func:`compute_total_log_counts` which aggregates
    across channels).

    Supports both batched and unbatched inputs.

    - :class:`ProfileCountOutput`: returns ``log_counts`` directly (already
      per-channel log-space).  If ``log_counts`` is global ``(B, 1)`` with
      multi-channel logits, distributes equally and returns ``(B, C)``.
    - :class:`ProfileLogRates`:
      ``logsumexp(log_rates, dim=-1)`` → ``(B, C)``

    Args:
        output: Model output.
        log_counts_include_pseudocount: If True, ``log_counts`` are in
            ``log(count + pseudocount)`` space.  Currently passed through
            unchanged since the return value is in the same space as the
            model's ``log_counts``.  Provided for API consistency.
        pseudocount: The pseudocount value.  Currently unused (reserved
            for API consistency with other ``compute_*`` functions).

    Returns:
        Tensor of shape ``(B, C)`` if batched, ``(C,)`` if unbatched.
    """
    if isinstance(output, ProfileCountOutput):
        log_counts = output.log_counts.float()
        logits = output.logits.float()

        # Determine number of channels from logits
        if logits.ndim == 3:
            n_channels = logits.shape[1]
        else:
            n_channels = logits.shape[0]

        # If log_counts is global (1 channel) but model has C > 1 channels,
        # distribute equally: log(total/C) = log(total) - log(C)
        if log_counts.shape[-1] == 1 and n_channels > 1:
            import math

            log_counts = log_counts.expand(
                *log_counts.shape[:-1], n_channels
            ) - math.log(n_channels)

        return log_counts

    if isinstance(output, ProfileLogRates):
        # Sum rates along length axis in log-space
        return torch.logsumexp(output.log_rates.float(), dim=-1)

    raise ValueError(
        f"Cannot compute channel log counts from output type {type(output).__name__}"
    )


def compute_obs_total_log_counts(
    raw_counts: torch.Tensor,
    target_scale: float,
    log_counts_include_pseudocount: bool,
    pseudocount: float = 0.0,
) -> torch.Tensor:
    """Computes observed total log-counts from raw target counts.

    Applies target_scale to raw counts (to match the training target space),
    then applies the appropriate log transform matching the loss function.

    Args:
        raw_counts: Raw observed counts, shape (B, C, L).
        target_scale: Multiplicative scaling factor from data_config.
        log_counts_include_pseudocount: If True (MSE losses), uses
            log(total + pseudocount).  If False (Poisson/NB), uses
            log(total) with a clamp floor of 1.0 to avoid log(0).
        pseudocount: The scaled pseudocount value (from ``get_log_count_params``).

    Returns:
        Tensor of shape (B,) with observed total log-counts.
    """
    obs_total = observed_counts(raw_counts, per_task=False) * target_scale
    if log_counts_include_pseudocount:
        return torch.log(obs_total + pseudocount)
    else:
        return torch.log(obs_total.clamp_min(1.0))


# ---------------------------------------------------------------------------
# Output contracts: the type a model returns, and the types a loss or a metric
# collection reads. Checked before training (``cerberus.module.CerberusModule``).
# ---------------------------------------------------------------------------


def declared_output(model: type | object) -> type | None:
    """The :class:`ModelOutput` type a model returns, from its ``forward`` annotation.

    Every model of ``cerberus.models`` annotates the return type of ``forward``, so the
    contract is read from the model itself and no model has to declare it twice. A wrapper
    that returns whatever it wraps (a bias wrapper around another model) says so with
    ``output_type``, a class attribute naming the attribute that holds the wrapped model, or
    with the type directly.

    Returns:
        The output type, or ``None`` when the model does not annotate one (a model from
        outside this package, or one annotated with a plain tensor).
    """
    cls = model if isinstance(model, type) else type(model)
    declared = getattr(cls, "output_type", None)
    if isinstance(declared, type) and issubclass(declared, ModelOutput):
        return declared
    if isinstance(declared, str):  # the attribute that holds the wrapped model
        wrapped = getattr(model, declared, None)
        return declared_output(wrapped) if wrapped is not None else None
    forward = getattr(cls, "forward", None)
    if forward is None:
        return None
    try:
        annotation = inspect.signature(forward).return_annotation
    except (ValueError, TypeError):  # pragma: no cover - a builtin or a C function
        return None
    if isinstance(annotation, str):
        module = sys.modules.get(cls.__module__)
        annotation = vars(module).get(annotation) if module is not None else None
    return (
        annotation
        if isinstance(annotation, type) and issubclass(annotation, ModelOutput)
        else None
    )


def output_consumer(part: object) -> object:
    """Follow a loss or metric's declared wrappers to the part reading the output."""
    while isinstance(forwards := getattr(part, "accepts_from", None), str):
        part = getattr(part, forwards, None)
    return part


def accepted_outputs(part: object) -> tuple[type, ...] | None:
    """The output types a loss or a metric collection reads, or ``None`` when it says
    nothing.

    A part declares ``accepts``, a tuple of :class:`ModelOutput` types. A wrapper that
    forwards to another part (``UncertaintyWeightedLoss``, ``ComposedLoss``) declares
    ``accepts_from``, the attribute that holds the part it wraps.
    """
    accepts = getattr(output_consumer(part), "accepts", None)
    if accepts is None:
        return None
    types = tuple(accepts) if isinstance(accepts, (tuple, list)) else (accepts,)
    return types if all(isinstance(one, type) for one in types) else None


def check_output_contract(
    model: object, loss: object = None, metrics: object = None
) -> type | None:
    """Refuse a combination whose parts do not read the same output type.

    The type is compared exactly, not by subclass: :class:`LogCountOutput` *is* a
    :class:`PeakRegressionOutput`, but its value is a log count and the other's is a count,
    so a loss written for one reads the other on the wrong scale and trains quietly to the
    wrong thing. That is the mismatch this check exists for.

    A part that declares nothing is left alone: the check refuses a combination it knows to
    be wrong, and never one it cannot read.

    Args:
        model: The model, or its class.
        loss: The loss, if it is to be checked.
        metrics: The metric collection, if it is to be checked.

    Returns:
        The output type of the model, or ``None`` when it does not declare one.

    Raises:
        ValueError: If the loss or the metric collection does not read that type.
    """
    produced = declared_output(model)
    named = model.__name__ if isinstance(model, type) else type(model).__name__
    if produced is None:
        logger.debug("%s does not declare an output type", named)
        return None
    for name, part in (("loss", loss), ("metric collection", metrics)):
        if part is None:
            continue
        accepts = accepted_outputs(part)
        if accepts is None or produced in accepts:
            continue
        raise ValueError(
            f"{named} returns {produced.__name__}, and the {name} "
            f"{type(part).__name__} reads "
            f"{' or '.join(one.__name__ for one in accepts)}. "
            "The output types of a combination must be the same type, not a subclass of "
            "one another: the value of a subclass can be on another scale (a log count "
            "against a count), which trains without an error and without meaning."
        )
    return produced
