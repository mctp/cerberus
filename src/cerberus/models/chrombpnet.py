"""
ChromBPNet: BPNet-based bias-factorized ATAC model.

Composes an accessibility sub-network (BPNet by default, any Cerberus
profile/count model via ``accessibility_cls``) with a BPNet bias branch.
Profiles combine by logit addition; counts combine by ``logaddexp``.
Matches the forward semantics of the reference chrombpnet-pytorch
implementation.
"""

import logging
import math
from collections.abc import Iterable
from itertools import islice
from typing import Any, Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from cerberus.layers import DilatedResidualBlock
from cerberus.models.bpnet import BPNet
from cerberus.output import ProfileCountOutput
from cerberus.quantity import observed_log_counts
from cerberus.utils import accepts_keyword, resolve_model_class

logger = logging.getLogger(__name__)


# Module-level defaults are exposed (not just inlined) so users can inspect
# the architecture spec without instantiating the model, and so
# ``compute_shrinkage`` and similar helpers can be derived from the same
# constants the constructor consumes.  Mirrors the reference
# chrombpnet-pytorch architecture (filters=512/128, n_layers=8/4).
# ``_ACCESSIBILITY_DEFAULTS`` applies only when the accessibility branch is a
# BPNet; other ``accessibility_cls`` choices use their own defaults.
_ACCESSIBILITY_DEFAULTS: dict[str, Any] = {
    "filters": 512,
    "n_dilated_layers": 8,
    "conv_kernel_size": 21,
    "dil_kernel_size": 3,
    "profile_kernel_size": 75,
    "predict_total_count": True,
    "activation": "relu",
    "weight_norm": False,
    "residual_architecture": "residual_post-activation_conv",
}

_BIAS_DEFAULTS: dict[str, Any] = {
    "filters": 128,
    "n_dilated_layers": 4,
    "conv_kernel_size": 21,
    "dil_kernel_size": 3,
    "profile_kernel_size": 75,
    "predict_total_count": True,
    "activation": "relu",
    "weight_norm": False,
    "residual_architecture": "residual_post-activation_conv",
}


_DEFAULT_ACCESSIBILITY_CLS = "cerberus.models.bpnet.BPNet"


def _resolve_branch_shapes(
    branch_name: str,
    branch_tensor: torch.Tensor,
    target_tensor: torch.Tensor,
) -> torch.Tensor:
    """Broadcast a singleton-channel branch tensor over the target channels.

    Pass-through when shapes already match.  When ``branch_tensor`` has the
    same rank but a singleton channel dim (``shape[1] == 1``), expand it to
    match ``target_tensor``'s channel count.  Any other shape mismatch
    raises -- the caller has a structural bug, not a broadcastable one.

    Used by :meth:`ChromBPNet.forward` so a one-channel bias branch
    (``shared_bias=True``) can combine with a multi-task accessibility
    branch without mutating either sub-model's output contract.
    """
    if branch_tensor.shape == target_tensor.shape:
        return branch_tensor

    if branch_tensor.ndim == target_tensor.ndim and branch_tensor.shape[1] == 1:
        expand_shape = list(target_tensor.shape)
        expand_shape[0] = branch_tensor.shape[0]
        return branch_tensor.expand(*expand_shape)

    raise ValueError(
        f"{branch_name} shape {tuple(branch_tensor.shape)} is incompatible "
        f"with target shape {tuple(target_tensor.shape)}"
    )


class ChromBPNet(nn.Module):
    """
    ChromBPNet: Bias-factorized ATAC model with two BPNet sub-networks.

    Architecture (mirrors the reference chrombpnet-pytorch design):
    - Accessibility branch: large :class:`BPNet` (``filters=512``,
      ``n_dilated_layers=8``) by default.  Learns regulatory grammar.
      ``accessibility_cls`` swaps in any other profile/count model (e.g.
      :class:`~cerberus.models.pomeranian.Pomeranian` or
      :class:`~cerberus.models.cherimoya_native.CherimoyaNative`) behind
      the same bias branch, so the accessibility architecture can be
      compared with the bias, count composition and data held fixed.
    - Bias branch: smaller :class:`BPNet` (``filters=128``,
      ``n_dilated_layers=4``).  Captures Tn5 enzymatic sequence
      preference; typically loaded pre-trained and frozen via
      :attr:`ModelConfig.freeze`.
    - Profile combination: raw logit addition
      (``acc.logits + bias.logits``).
    - Accessibility count head: either the native unconstrained
      ``log_counts`` output or a direct positive ``softplus_mean`` prediction
      converted to the existing ``log(total + pseudocount)`` output contract.
    - Count combination: either ``profile_and_counts`` mode, where bias
      counts are added to accessibility counts with ``torch.logaddexp``,
      or a bpAI-TAC-style ``profile_only`` mode where the bias branch
      contributes only profile logits and final counts come directly from
      the accessibility branch.

    Returns a plain :class:`ProfileCountOutput`, unlike
    :class:`cerberus.models.dalmatian.Dalmatian` which returns the
    decomposed factorized variant for gradient routing.

    The bias branch's log-count predictions are shifted by a
    non-trainable scalar ``bias_logcount_offset`` before combination,
    mirroring chrombpnet-pytorch's bias-count calibration step (see
    :func:`estimate_bias_logcount_offset`).  In the reference the
    offset is baked into ``bias.linear.bias`` directly; here it is a
    separate buffer so the loaded bias ``state_dict`` is preserved
    intact and the calibration round-trips through
    ``ChromBPNet.state_dict``.  Update with
    ``model.bias_logcount_offset.fill_(value)``.

    Reference-equivalent training: set
    ``ModelConfig.count_pseudocount=1.0`` and
    ``DataConfig.target_scale=1.0`` to reproduce chrombpnet-pytorch's
    ``log1p(counts)`` count-head target.  Both sub-BPNets apply
    Xavier/Glorot uniform initialisation (``BPNet._tf_style_reinit``)
    matching the reference's ``tf_style_reinit``.

    Args:
        input_len (int): Length of input sequence in bp. Default: ``2114``.
        output_len (int): Length of output profile in bp. Default: ``1000``.
        output_bin_size (int): Output resolution bin size. Default: ``1``.
        input_channels (list[str]): Input channel names. Default DNA
            one-hot (``["A", "C", "G", "T"]``).
        output_channels (list[str]): Output track names. Default
            ``["signal"]`` (single-channel ATAC).
        accessibility_cls (str | type[nn.Module]): Class of the
            accessibility branch, as a dotted path (config-friendly) or the
            class itself. It must accept the shared kwargs below and return
            a :class:`ProfileCountOutput` with per-channel ``log_counts``
            (or a single total). Default: ``"cerberus.models.bpnet.BPNet"``.
        accessibility_args (dict[str, Any] | None): Optional constructor
            arguments for the accessibility branch.  For a BPNet branch
            they override the module defaults (``filters=512``,
            ``n_dilated_layers=8``, ...); other classes start from their own
            defaults.  Shared kwargs (``input_len``, ``output_len``,
            ``output_bin_size``, ``input_channels``, ``output_channels``)
            are injected automatically and override any user-supplied
            duplicates.
        bias_args (dict[str, Any] | None): Optional overrides for the
            bias :class:`BPNet`.  Same semantics as
            ``accessibility_args``.
        bias_logcount_offset: A fixed log-count shift, ``"none"`` (zero),
            or ``"adaptive"`` to fit the shift from training background at
            fit start. Defaults to zero. Inference reads the saved buffer.
        bias_calibration_max_batches: Optional positive cap for the adaptive fit.
        bias_count_mode (str): How the bias branch contributes to count
            predictions. ``"profile_and_counts"`` preserves reference
            ChromBPNet behavior by adding bias to both profile shape and count
            predictions. ``"profile_only"`` adds bias logits to profile shape
            but ignores bias log-counts, matching bpAI-TAC's treatment of Tn5
            bias as a local profile-shape effect rather than an
            accessibility/count signal. Default: ``"profile_and_counts"``.
        accessibility_count_mode (str): Interpretation of the accessibility
            branch's per-task count-head output. ``"log_counts"`` preserves
            the native BPNet log-total prediction. ``"softplus_mean"`` treats
            the dense output as a logit for a direct positive mean-accessibility
            prediction and converts it to ``log(mean * output_len +
            count_pseudocount)`` for the existing loss/output contract.
            Default: ``"log_counts"``.
        count_pseudocount (float): Pseudocount used only for the
            ``softplus_mean`` conversion. It must match the loss's count
            pseudocount. Default: ``1.0``.
        accessibility_l2 (float): Coefficient of an L2 penalty on the
            accessibility BPNet's convolution weights (``iconv`` and the
            dilated convolutions), matching DeepPBMC. Only defined for a
            BPNet accessibility branch. Default: ``0.0``.
        shared_bias (bool): If ``True``, the bias branch is built with
            ``output_channels=["bias"]`` (one channel) and broadcast
            across the accessibility branch's channels at forward time.
            Required to compose a single Tn5-bias model with a
            multi-task accessibility branch (see
            :class:`MultitaskChromBPNet`).  Default: ``False``.

    Example::

        # Pomeranian accessibility behind the shared, frozen BPNet bias
        model = ChromBPNet(
            output_channels=["B_cell", "CD14_monocyte"],
            shared_bias=True,
            accessibility_cls="cerberus.models.pomeranian.Pomeranian",
            accessibility_args={"filters": 128, "expansion": 2,
                                "predict_total_count": False, "norm": "group"},
            bias_args={"n_dilated_layers": 4},
        )
    """

    bias_logcount_offset: torch.Tensor

    def __init__(
        self,
        input_len: int = 2114,
        output_len: int = 1000,
        output_bin_size: int = 1,
        input_channels: list[str] | None = None,
        output_channels: list[str] | None = None,
        accessibility_args: dict[str, Any] | None = None,
        bias_args: dict[str, Any] | None = None,
        bias_logcount_offset: float | Literal["none", "adaptive"] = 0.0,
        bias_count_mode: str = "profile_and_counts",
        accessibility_count_mode: str = "log_counts",
        count_pseudocount: float = 1.0,
        accessibility_l2: float = 0.0,
        shared_bias: bool = False,
        accessibility_cls: str | type[nn.Module] = _DEFAULT_ACCESSIBILITY_CLS,
        bias_calibration_max_batches: int | None = None,
    ):
        super().__init__()
        allowed_bias_count_modes = {"profile_and_counts", "profile_only"}
        if bias_count_mode not in allowed_bias_count_modes:
            raise ValueError(
                "bias_count_mode must be one of "
                f"{sorted(allowed_bias_count_modes)}, got {bias_count_mode!r}"
            )
        allowed_accessibility_count_modes = {"log_counts", "softplus_mean"}
        if accessibility_count_mode not in allowed_accessibility_count_modes:
            raise ValueError(
                "accessibility_count_mode must be one of "
                f"{sorted(allowed_accessibility_count_modes)}, "
                f"got {accessibility_count_mode!r}"
            )
        if bias_logcount_offset in ("none", "adaptive"):
            bias_logcount_offset = 0.0
        elif type(bias_logcount_offset) not in (int, float) or not math.isfinite(
            bias_logcount_offset
        ):
            raise ValueError(
                "bias_logcount_offset must be none, adaptive or a finite number"
            )
        if bias_calibration_max_batches is not None and (
            type(bias_calibration_max_batches) is not int
            or bias_calibration_max_batches < 1
        ):
            raise ValueError("bias_calibration_max_batches must be a positive integer")
        if count_pseudocount < 0:
            raise ValueError("count_pseudocount must be >= 0")
        if accessibility_l2 < 0:
            raise ValueError("accessibility_l2 must be >= 0")
        if input_channels is None:
            input_channels = ["A", "C", "G", "T"]
        if output_channels is None:
            output_channels = ["signal"]

        accessibility_class = resolve_model_class(
            accessibility_cls, "accessibility_cls"
        )
        accessibility_is_bpnet = issubclass(accessibility_class, BPNet)
        if accessibility_l2 > 0 and not accessibility_is_bpnet:
            raise ValueError(
                "accessibility_l2 penalizes the BPNet accessibility convolutions "
                f"and is not defined for {accessibility_class.__name__}"
            )

        # Build sub-model kwargs: start from user overrides, then apply
        # ChromBPNet defaults via setdefault (so user values win), then inject
        # shared params via update (so they override duplicates, matching the
        # Dalmatian pattern).  The BPNet defaults apply to a BPNet branch only.
        acc_kw: dict[str, Any] = dict(accessibility_args) if accessibility_args else {}
        bias_kw: dict[str, Any] = dict(bias_args) if bias_args else {}
        if accessibility_is_bpnet:
            for key, value in _ACCESSIBILITY_DEFAULTS.items():
                acc_kw.setdefault(key, value)
        for key, value in _BIAS_DEFAULTS.items():
            bias_kw.setdefault(key, value)

        shared_kw = {
            "input_len": input_len,
            "output_len": output_len,
            "output_bin_size": output_bin_size,
            "input_channels": input_channels,
        }
        acc_kw.update(shared_kw, output_channels=output_channels)
        # shared_bias=True collapses the bias branch to a single "bias" channel
        # that broadcasts across all accessibility channels at forward time --
        # so one Tn5-bias model can serve a multi-task accessibility branch.
        bias_kw.update(
            shared_kw,
            output_channels=["bias"] if shared_bias else output_channels,
        )

        self.bias_calibration_max_batches = bias_calibration_max_batches
        self.shared_bias = shared_bias
        self.bias_count_mode = bias_count_mode
        self.accessibility_count_mode = accessibility_count_mode
        self.count_pseudocount = float(count_pseudocount)
        self.accessibility_l2 = float(accessibility_l2)
        self.output_len = output_len
        self.accessibility_model = accessibility_class(**acc_kw)
        self.bias_model = BPNet(**bias_kw)

        # register_buffer (not Parameter) keeps the offset non-trainable while
        # still moving with .to(device) and persisting in state_dict.  Mutate
        # via ``self.bias_logcount_offset.fill_(value)``.
        self.register_buffer(
            "bias_logcount_offset",
            torch.tensor(float(bias_logcount_offset), dtype=torch.float32),
        )

        acc_params = sum(p.numel() for p in self.accessibility_model.parameters())
        bias_params = sum(p.numel() for p in self.bias_model.parameters())
        logger.info(
            "ChromBPNet initialized: accessibility_model=%s (%s params), "
            "bias_model=%s params, total=%s params, bias_logcount_offset=%.4f, "
            "bias_count_mode=%s, accessibility_count_mode=%s, shared_bias=%s",
            accessibility_class.__name__,
            f"{acc_params:,}",
            f"{bias_params:,}",
            f"{acc_params + bias_params:,}",
            float(bias_logcount_offset),
            bias_count_mode,
            accessibility_count_mode,
            shared_bias,
        )

    def estimate_bias_offset(
        self,
        background: Iterable[dict[str, Any]],
        count_pseudocount: float,
        *,
        per_task: bool | None = None,
    ) -> float:
        """Use the loss's count units, or the accessibility head for manual fits.

        A scalar bias contributes to either a total or each task. Trunks without
        a total-count switch (CherimoyaNative and MultitaskFiLM) return one
        count per task.
        """
        if per_task is None:
            per_task = not getattr(
                self.accessibility_model, "predict_total_count", False
            )
        return estimate_bias_logcount_offset(
            self.bias_model,
            background,
            count_pseudocount,
            max_batches=self.bias_calibration_max_batches,
            per_task=per_task,
        )

    def accessibility_regularization_loss(self) -> torch.Tensor | None:
        """Return convolution-only accessibility L2, matching DeepPBMC."""
        if self.accessibility_l2 == 0:
            return None
        accessibility = cast(BPNet, self.accessibility_model)
        penalty = accessibility.iconv.weight.square().sum()
        for module in accessibility.res_layers:
            layer = cast(DilatedResidualBlock, module)
            penalty = penalty + layer.conv.weight.square().sum()
        return self.accessibility_l2 * penalty

    def accessibility_log_counts_from_raw(
        self, raw_counts: torch.Tensor
    ) -> torch.Tensor:
        """Return accessibility counts in the public log-total contract."""
        if self.accessibility_count_mode == "log_counts":
            return raw_counts

        predicted_means = F.softplus(raw_counts)
        return torch.log(predicted_means * self.output_len + self.count_pseudocount)

    def accessibility_log_counts(self, x: torch.Tensor) -> torch.Tensor:
        """Accessibility-branch log counts ``(B, C)``, without the bias branch.

        The values are in the same log-total contract as the combined
        ``log_counts`` (after :attr:`accessibility_count_mode` conversion),
        so they can be explained separately from the Tn5 bias, e.g. by
        :class:`cerberus.interpret.LogCountsReadout`.
        """
        return self.accessibility_log_counts_from_raw(
            self.accessibility_model(x).log_counts
        )

    def accessibility_output(self, x: torch.Tensor) -> ProfileCountOutput:
        """Accessibility-branch profile logits and log counts, without the bias branch.

        ``logits`` are the accessibility model's profile logits ``(B, C, L)`` and
        ``log_counts`` equal :meth:`accessibility_log_counts`, so a
        :class:`cerberus.quantity.Quantity` with ``branch="accessibility"`` can read
        the profile outputs as well as the log counts.
        """
        output = self.accessibility_model(x)
        return ProfileCountOutput(
            logits=output.logits,
            log_counts=self.accessibility_log_counts_from_raw(output.log_counts),
        )

    def forward(self, x) -> ProfileCountOutput:
        """
        Forward pass.

        Args:
            x (Tensor): Input sequence (Batch, Channels, Input_Len).

        Returns:
            ProfileCountOutput: Contains ``logits`` (Batch, Out_Channels,
                Output_Len) from raw logit addition and ``log_counts``
                (Batch, Out_Channels) from either ``logaddexp`` combination
                or the accessibility branch, depending on
                :attr:`bias_count_mode`. The accessibility values are first
                interpreted according to :attr:`accessibility_count_mode`.
        """
        acc_out = self.accessibility_model(x)
        bias_out = self.bias_model(x)

        # Broadcast a singleton-channel bias output over the accessibility
        # channels when shared_bias=True; pass-through otherwise.
        bias_logits = _resolve_branch_shapes(
            "bias logits",
            bias_out.logits,
            acc_out.logits,
        )
        combined_logits = acc_out.logits + bias_logits
        accessibility_log_counts = self.accessibility_log_counts_from_raw(
            acc_out.log_counts
        )
        if self.bias_count_mode == "profile_and_counts":
            bias_log_counts_raw = _resolve_branch_shapes(
                "bias log_counts",
                bias_out.log_counts,
                accessibility_log_counts,
            )

            # Deviation vs chrombpnet-pytorch: reference bakes this offset into
            # bias_model.linear.bias before training; we apply it at forward time
            # from a wrapper-level buffer.  Forward math is identical.
            offset = self.bias_logcount_offset.to(
                dtype=bias_log_counts_raw.dtype,
                device=bias_log_counts_raw.device,
            )
            bias_log_counts = bias_log_counts_raw + offset
            combined_log_counts = torch.logaddexp(
                accessibility_log_counts, bias_log_counts
            )
        else:
            combined_log_counts = accessibility_log_counts
        regularization = self.accessibility_regularization_loss()
        return ProfileCountOutput(
            logits=combined_logits,
            log_counts=combined_log_counts,
            regularization_loss=(
                None
                if regularization is None
                else regularization.expand(combined_logits.shape[0])
            ),
        )


class MultitaskChromBPNet(ChromBPNet):
    """Multi-task ChromBPNet with a reusable single-channel bias branch.

    The accessibility branch predicts one profile + one count scalar
    per task (``predict_total_count=False`` — same per-channel count
    requirement as :class:`cerberus.models.bpnet.MultitaskBPNet`).
    The bias branch stays one channel and broadcasts across tasks at
    forward time, so a stage-1 ChromBPNet bias BPNet trained on one
    normalised sample can be frozen and reused for every other task
    from the same assay (mirrors the chrombpnet-pytorch convention
    that the Tn5 bias model is dataset-wide, not per-condition).

    Pairs with :class:`cerberus.models.bpnet.MultitaskBPNetLoss` for
    absolute-counts training (each task gets independent per-channel
    profile + count losses) and with
    :class:`cerberus.loss.DifferentialCountLoss` for differential
    fine-tuning across two of the task channels (see
    ``tools/train_chrombpnet_multitask.py`` and
    ``tools/train_chrombpnet_multitask_differential.py``).

    Args:
        input_len, output_len, output_bin_size, input_channels,
        accessibility_args, bias_args, bias_logcount_offset, bias_count_mode,
        accessibility_count_mode, count_pseudocount, accessibility_l2,
        accessibility_cls, bias_calibration_max_batches: forwarded to :class:`ChromBPNet`.
            ``predict_total_count=False`` is pinned only for accessibility
            classes that take that argument; others (e.g.
            ``CherimoyaNative``) already predict one count per task.
        output_channels (list[str]): Task names; must contain at least
            two entries.

    Raises:
        ValueError: If fewer than two output channels are supplied.
    """

    def __init__(
        self,
        input_len: int = 2114,
        output_len: int = 1000,
        output_bin_size: int = 1,
        input_channels: list[str] | None = None,
        output_channels: list[str] | None = None,
        accessibility_args: dict[str, Any] | None = None,
        bias_args: dict[str, Any] | None = None,
        bias_logcount_offset: float | Literal["none", "adaptive"] = 0.0,
        bias_count_mode: str = "profile_and_counts",
        accessibility_count_mode: str = "log_counts",
        count_pseudocount: float = 1.0,
        accessibility_l2: float = 0.0,
        accessibility_cls: str | type[nn.Module] = _DEFAULT_ACCESSIBILITY_CLS,
        bias_calibration_max_batches: int | None = None,
    ):
        if output_channels is None or len(output_channels) < 2:
            raise ValueError(
                "MultitaskChromBPNet requires at least two output_channels; "
                f"got {output_channels!r}"
            )

        acc_kw: dict[str, Any] = dict(accessibility_args or {})
        bias_kw: dict[str, Any] = dict(bias_args or {})

        # Pin the two count-mode flags that define this architecture and
        # warn (rather than silently overwrite) when the caller disagrees,
        # mirroring the MultitaskBPNetLoss `_fixed` pattern.
        caller_acc_count_mode = acc_kw.pop("predict_total_count", None)
        if caller_acc_count_mode is not None and caller_acc_count_mode is not False:
            logger.warning(
                "MultitaskChromBPNet ignores accessibility_args['predict_total_count']=%r "
                "and uses False so each task has its own count head.",
                caller_acc_count_mode,
            )
        if accepts_keyword(
            resolve_model_class(accessibility_cls, "accessibility_cls"),
            "predict_total_count",
        ):
            acc_kw["predict_total_count"] = False

        # A one-channel bias model has identical state-dict shapes with either
        # count mode, but predict_total_count=True documents the stage-1 bias
        # workflow and matches tools/train_chrombpnet_bias.py.
        caller_bias_count_mode = bias_kw.pop("predict_total_count", None)
        if caller_bias_count_mode is not None and caller_bias_count_mode is not True:
            logger.warning(
                "MultitaskChromBPNet ignores bias_args['predict_total_count']=%r "
                "and uses True for the reusable one-channel bias branch.",
                caller_bias_count_mode,
            )
        bias_kw["predict_total_count"] = True

        super().__init__(
            input_len=input_len,
            output_len=output_len,
            output_bin_size=output_bin_size,
            input_channels=input_channels,
            output_channels=output_channels,
            accessibility_args=acc_kw,
            bias_args=bias_kw,
            bias_logcount_offset=bias_logcount_offset,
            bias_calibration_max_batches=bias_calibration_max_batches,
            bias_count_mode=bias_count_mode,
            accessibility_count_mode=accessibility_count_mode,
            count_pseudocount=count_pseudocount,
            accessibility_l2=accessibility_l2,
            shared_bias=True,
            accessibility_cls=accessibility_cls,
        )


@torch.no_grad()
def estimate_bias_logcount_offset(
    bias_model: nn.Module,
    dataloader: Iterable[dict[str, Any]],
    count_pseudocount: float = 1.0,
    device: torch.device | str | None = None,
    max_batches: int | None = None,
    *,
    per_task: bool = False,
) -> float:
    """Estimate the scalar bias-branch log-count calibration offset.

    Iterates ``dataloader`` and returns the mean residual between the
    observed log-counts and the bias model's predicted log-counts.
    Mirrors chrombpnet-pytorch's ``adjust_bias_model_logcounts``
    step.

    In the reference the offset is applied by mutating
    ``bias.linear.bias`` directly.  Here the returned scalar is
    intended for :attr:`ChromBPNet.bias_logcount_offset` (set via
    ``chrombpnet.bias_logcount_offset.fill_(value)``) so the bias
    model's loaded weights are preserved intact.

    Args:
        bias_model: A :class:`BPNet` (or compatible) module whose
            ``log_counts`` head produces shape ``(B, C)``.  Mode is
            saved and restored.
        dataloader: Iterable of batch dicts with ``"inputs"`` (Tensor,
            ``(B, C_in, L)``) and ``"targets"`` (Tensor,
            ``(B, C_target, L)``).
        count_pseudocount: Additive offset before
            ``log(total_counts + pc)`` on the observed counts. Default
            ``1.0`` matches the reference's ``log1p`` target.
        device: Optional override for the device on which to run the
            forward passes.  Defaults to ``next(bias_model.parameters()
            ).device``.
        max_batches: Optional cap on the number of batches consumed.
        per_task: By default compare one total per window, summing predicted
            counts across channels in log space. Set True to compare each
            task to its own prediction or to the shared scalar prediction.

    Returns:
        Mean residual ``log(observed) - log(predicted)`` across the
        consumed batches, suitable to assign to a ChromBPNet's
        ``bias_logcount_offset`` buffer.

    Raises:
        ValueError: If the bias model has no parameters, no batches
            were available, or the bias model's ``log_counts`` shape
            is not 2D.
        TypeError: If a batch's ``"inputs"`` or ``"targets"`` entry is
            not a :class:`torch.Tensor`.
    """
    try:
        first_param = next(bias_model.parameters())
    except StopIteration as exc:
        raise ValueError("bias_model has no parameters") from exc

    original_device = first_param.device
    if device is None:
        device = original_device
    device = torch.device(device)

    was_training = bias_model.training
    bias_model.eval()
    bias_model.to(device)

    total = torch.zeros((), device=device)
    count = 0
    try:
        for batch in islice(dataloader, max_batches):
            inputs, targets = batch["inputs"], batch["targets"]
            if not isinstance(inputs, torch.Tensor) or not isinstance(
                targets, torch.Tensor
            ):
                raise TypeError("Bias calibration requires tensor inputs and targets")
            predicted = bias_model(inputs.to(device)).log_counts.float()
            if predicted.ndim != 2:
                raise ValueError("Expected bias_model log_counts to have shape (B, C)")
            observed = observed_log_counts(
                targets.to(device).float(), count_pseudocount, per_task=per_task
            )
            if per_task:
                predicted = _resolve_branch_shapes(
                    "bias log_counts", predicted, observed
                )
            else:
                predicted = torch.logsumexp(predicted, dim=1)
            residual = observed - predicted
            total += residual.sum()
            count += residual.numel()
    finally:
        bias_model.train(was_training)
        if original_device != device:
            bias_model.to(original_device)

    if not count:
        raise ValueError("No batches were available to estimate bias log-count offset")
    offset = (total / count).item()
    if not math.isfinite(offset):
        raise ValueError(
            "Non-finite bias log-count offset. Check background counts and "
            "count_pseudocount (zero counts require a positive pseudocount)."
        )
    return offset
