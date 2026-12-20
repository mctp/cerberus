import logging
from typing import ClassVar, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm as _apply_weight_norm
from torchmetrics import MetricCollection

from cerberus.loss import (
    CosineMSELogLoss,
    DifferentialCountLoss,
    MSEMultinomialLoss,
    add_regularization,
    linear_counts,
)

logger = logging.getLogger(__name__)
from cerberus.contrast import standard_basis
from cerberus.layers import DilatedResidualBlock
from cerberus.metrics import (
    CountProfileMeanSquaredError,
    CountProfilePearsonCorrCoef,
    DifferentialLogCountsMeanSquaredError,
    DifferentialLogCountsPearsonCorrCoef,
    DifferentialLogCountsRootMeanSquaredError,
    LogCountsMeanSquaredError,
    LogCountsPearsonCorrCoef,
    OneVsRestLogCountsMetrics,
)
from cerberus.output import (
    FactorizedProfileCountOutput,
    PeakRegressionOutput,
    ProfileCountOutput,
)
from cerberus.quantity import (
    log_count_contrasts,
    observed_counts,
    observed_log_counts,
)


class BPNet(nn.Module):
    """
    BPNet: Base-Resolution Prediction Net.

    Architecture based on the Consensus BPNet specification:
    - Input: One-hot sequence (Batch, 4, Length)
    - Body: Initial Conv -> N Dilated Residual Blocks
    - Head 1 (Profile): Conv1D -> Logits
    - Head 2 (Counts): Global Avg Pool -> Dense -> Log(Total Counts)

    Uses 'valid' padding with center cropping to match the reference implementation.

    Args:
        input_len (int): Length of input sequence.
        output_len (int): Length of output sequence.
        output_bin_size (int): Output resolution bin size.
        input_channels (list[str]): List of input channel names.
        output_channels (list[str]): List of output channel names.
        filters (int): Number of filters in convolutional layers. Default: 64.
        n_dilated_layers (int): Number of dilated residual layers. Default: 8.
        conv_kernel_size (int): Kernel size for initial convolution. Default: 21.
        dil_kernel_size (int): Kernel size for dilated convolutions. Default: 3.
        profile_kernel_size (int): Kernel size for profile head convolution. Default: 75.
        predict_total_count (bool): If True, predicts a single total count scalar (sum of all channels).
                                    If False, predicts per-channel counts. Default: True.
        activation (str): Activation function used throughout the dilated tower. One of ``"relu"``
            or ``"gelu"``. GELU provides smoother gradients, reducing dying-neuron risk in deep
            stacks and working better with cosine LR schedules. Default: ``"relu"``.
        weight_norm (bool): If True, applies :func:`torch.nn.utils.weight_norm` to the initial
            convolution and all dilated residual block convolutions. This decouples weight magnitude
            from direction, stabilising gradient norms across the deep tower and enabling effective
            AdamW weight decay and cosine LR scheduling. Safe for DeepLIFT/DeepSHAP: weight
            normalisation is a weight reparameterisation, not an activation nonlinearity.
            Default: ``False``.
        residual_architecture (str): Residual block formulation. One of:
            ``"residual_pre-activation_conv"`` (``x + conv(act(x))``, default),
            ``"residual_post-activation_conv"`` (``x + act(conv(x))``),
            ``"activated_residual_pre-activation_conv"`` (``act(x) + conv(act(x))``).
            The initial convolution output is activated before entering the tower
            only for ``"residual_post-activation_conv"``.
            To match ``bpnet-refactor`` semantics, the two pre-activation variants
            apply an additional final ``ReLU`` after the full dilated tower.
    """

    def __init__(
        self,
        input_len: int = 2114,
        output_len: int = 1000,
        output_bin_size: int = 1,
        input_channels: list[str] | None = None,
        output_channels: list[str] | None = None,
        filters: int = 64,
        n_dilated_layers: int = 8,
        conv_kernel_size: int = 21,
        dil_kernel_size: int = 3,
        profile_kernel_size: int = 75,
        predict_total_count: bool = True,
        activation: str = "relu",
        weight_norm: bool = False,
        residual_architecture: str = "residual_pre-activation_conv",
        stem_activation: str | None = None,
        batch_norm: bool = False,
        batch_norm_momentum: float = 0.1,
        batch_norm_epsilon: float = 1e-3,
        stem_dropout: float = 0.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if input_channels is None:
            input_channels = ["A", "C", "G", "T"]
        if output_channels is None:
            output_channels = ["signal"]

        self.input_len = input_len
        self.output_len = output_len
        self.output_bin_size = output_bin_size
        self.n_input_channels = len(input_channels)
        self.n_output_channels = len(output_channels)
        self.predict_total_count = predict_total_count
        self.residual_architecture = residual_architecture
        self._activate_iconv_before_tower = (
            residual_architecture == "residual_post-activation_conv"
        )
        self._apply_final_tower_relu = residual_architecture in {
            "residual_pre-activation_conv",
            "activated_residual_pre-activation_conv",
        }
        # Use an nn.Module activation (instead of functional F.relu) so hook-based
        # attribution methods can register on this operation.
        self.final_tower_relu = nn.ReLU()

        # 1. Initial Convolution (plain — weight_norm applied after reinit if requested)
        self.iconv: nn.Conv1d = nn.Conv1d(
            self.n_input_channels,
            filters,
            kernel_size=conv_kernel_size,
            padding="valid",
            bias=not batch_norm,
        )
        self.iconv_batch_norm: nn.Module = (
            nn.BatchNorm1d(
                filters,
                eps=batch_norm_epsilon,
                momentum=batch_norm_momentum,
            )
            if batch_norm
            else nn.Identity()
        )
        self.iconv_dropout: nn.Module = (
            nn.Dropout(stem_dropout) if stem_dropout > 0 else nn.Identity()
        )

        # Activation module used for the initial conv output when the selected
        # residual architecture is post-activation.
        resolved_stem_activation = (
            activation if stem_activation is None else stem_activation
        )
        if resolved_stem_activation == "relu":
            self.iconv_act: nn.Module = nn.ReLU()
        elif resolved_stem_activation == "gelu":
            self.iconv_act = nn.GELU()
        else:
            raise ValueError(
                "BPNet: unsupported stem_activation "
                f"{resolved_stem_activation!r}. Must be 'relu' or 'gelu'."
            )

        # 2. Dilated Residual Tower (built plain — weight_norm applied after reinit if requested)
        self.res_layers = nn.ModuleList()
        for i in range(1, n_dilated_layers + 1):
            # Dilation increases exponentially: 2^1, 2^2, ...
            dilation = 2**i
            self.res_layers.append(
                DilatedResidualBlock(
                    filters,
                    dil_kernel_size,
                    dilation,
                    activation=activation,
                    weight_norm=False,
                    residual_architecture=residual_architecture,
                    batch_norm=batch_norm,
                    batch_norm_momentum=batch_norm_momentum,
                    batch_norm_epsilon=batch_norm_epsilon,
                    dropout=dropout,
                )
            )

        # 3. Profile Head
        # Predicts shape (logits)
        self.profile_conv = nn.Conv1d(
            filters,
            self.n_output_channels,
            kernel_size=profile_kernel_size,
            padding="valid",
        )

        # 4. Counts Head
        # Predicts total count (log space)
        # Global Average Pooling is performed in forward()
        # If predict_total_count is True (default), we output a single scalar (total counts)
        # regardless of the number of profile output channels, matching chrombpnet/bpnet-lite.
        num_count_outputs = 1 if self.predict_total_count else self.n_output_channels
        self.count_dense = nn.Linear(filters, num_count_outputs)

        # Xavier reinit on plain weights first, then apply weight_norm.
        # This follows PyTorch's recommended pattern: right_inverse decomposes the
        # Xavier-initialized weight into weight_g and weight_v, preserving the intent.
        self._tf_style_reinit()
        if weight_norm:
            _apply_weight_norm(self.iconv)
            for block in self.res_layers:
                if isinstance(block, DilatedResidualBlock):
                    _apply_weight_norm(block.conv)

        logger.info(
            "BPNet initialized: filters=%d, n_dilated_layers=%d, activation=%s, "
            "stem_activation=%s, batch_norm=%s, stem_dropout=%.3g, dropout=%.3g, "
            "weight_norm=%s, residual_architecture=%s, iconv_activation_before_tower=%s, "
            "final_tower_relu=%s",
            filters,
            n_dilated_layers,
            activation,
            resolved_stem_activation,
            batch_norm,
            stem_dropout,
            dropout,
            weight_norm,
            residual_architecture,
            self._activate_iconv_before_tower,
            self._apply_final_tower_relu,
        )

    @staticmethod
    def compute_shrinkage(
        conv_kernel_size: int = 21,
        n_dilated_layers: int = 8,
        dil_kernel_size: int = 3,
        profile_kernel_size: int = 75,
    ) -> int:
        """Compute total shrinkage (in bp) for BPNet's valid-padding conv stack.

        Shrinkage = stem + tower + profile_head, where each valid-padding layer
        shrinks by ``dilation * (kernel_size - 1)``.  BPNet uses exponential
        dilations ``2**i`` for ``i`` in ``1..n_dilated_layers``.

        Args:
            conv_kernel_size: Initial conv kernel size. Default: ``21``.
            n_dilated_layers: Number of dilated residual layers. Default: ``8``.
            dil_kernel_size: Dilated conv kernel size. Default: ``3``.
            profile_kernel_size: Profile head kernel size. Default: ``75``.

        Returns:
            Total input-to-output shrinkage in bp.
        """
        stem = conv_kernel_size - 1
        dilations = [2**i for i in range(1, n_dilated_layers + 1)]
        tower = sum(d * (dil_kernel_size - 1) for d in dilations)
        head = profile_kernel_size - 1
        return stem + tower + head

    def _tf_style_reinit(self):
        """Re-initialize weights using Xavier uniform (Glorot) and zero biases.

        Matches the TensorFlow/Keras default initialization used by the original
        BPNet implementation and chrombpnet-pytorch. Without this, PyTorch defaults
        to Kaiming uniform which is calibrated for deeper ReLU networks and produces
        different activation scales at initialization.

        Called before weight normalization is applied (if ``weight_norm=True``).
        PyTorch's ``right_inverse`` then decomposes the Xavier-initialized weight
        into ``weight_g`` and ``weight_v``, preserving the initialization intent.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv1d | nn.Linear):
                if m.weight is not None:
                    nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x) -> ProfileCountOutput:
        """
        Forward pass.

        Args:
            x (Tensor): Input sequence (Batch, Channels, Input_Len)

        Returns:
            ProfileCountOutput: Contains profile_logits and log_counts.
                logits: (Batch, Out_Channels, Out_Len)
                log_counts: (Batch, Out_Channels) - representing log(total_counts)
        """
        # Center-crop or reject input based on expected input_len
        if x.shape[-1] > self.input_len:
            crop = (x.shape[-1] - self.input_len) // 2
            x = x[..., crop : crop + self.input_len]
        elif x.shape[-1] < self.input_len:
            raise ValueError(
                f"Input length {x.shape[-1]} is shorter than required {self.input_len}"
            )

        # 1. Initial Conv
        # bpnet-refactor pre-activation variants pass an unactivated tensor into
        # the first dilated block. The post-activation variant applies activation here.
        x = self.iconv_batch_norm(self.iconv(x))
        if self._activate_iconv_before_tower:
            x = self.iconv_act(x)
        x = self.iconv_dropout(x)

        # 2. Residual Tower
        for layer in self.res_layers:
            x = layer(x)

        # bpnet-refactor applies a final ReLU after the dilated tower for both
        # pre-activation variants (syntax_module final activation).
        if self._apply_final_tower_relu:
            x = self.final_tower_relu(x)

        # --- Profile Head ---
        profile_logits = self.profile_conv(x)  # (B, Out_Channels, Length)

        # Crop to target output_len if needed
        # We assume output_len is set to the desired length after all valid convolutions
        # Typically bpnet expects 1000 output from 2114 input
        current_len = profile_logits.shape[-1]
        target_len = self.output_len

        if current_len > target_len:
            diff = current_len - target_len
            crop_l = diff // 2
            crop_r = diff - crop_l
            profile_logits = profile_logits[..., crop_l:-crop_r]
        elif current_len < target_len:
            raise ValueError(
                f"Output length {current_len} is smaller than requested {target_len}"
            )

        if self.output_bin_size > 1:
            # Average Pooling if binning is requested
            # Note: This reduces resolution from Input_Len to Output_Len
            profile_logits = F.avg_pool1d(
                profile_logits,
                kernel_size=self.output_bin_size,
                stride=self.output_bin_size,
            )

        # --- Counts Head ---
        # Global Average Pooling over the sequence length of the latent representation
        # x is (B, Filters, Input_Len) (or cropped length)
        x_pooled = x.mean(dim=-1)  # (B, Filters)

        log_counts = self.count_dense(x_pooled)  # (B, Out_Channels)

        return ProfileCountOutput(logits=profile_logits, log_counts=log_counts)


class BPNet1024(BPNet):
    """
    BPNet1024: A configuration of BPNet optimized for 2112 -> 1024 prediction without cropping.

    Key Features:
    - Input: 2112 bp
    - Output: 1024 bp
    - Receptive Field Shrinkage: Exactly 1088 bp (2112 - 1024), achieved via tuned kernels.
      - Initial Conv Reduction: 20 (Kernel 21)
      - Tower Reduction: 1020 (8 layers, K=3, Dilations 2^1..2^8)
      - Profile Head Reduction: 48 (Kernel 49)
      - Total: 20 + 1020 + 48 = 1088.
    - Parameter Count: ~152k (roughly 50% increase over standard BPNet).
      - Achieved by increasing filters to 77.
    """

    def __init__(
        self,
        input_len: int = 2112,
        output_len: int = 1024,
        output_bin_size: int = 1,
        input_channels: list[str] | None = None,
        output_channels: list[str] | None = None,
        filters: int = 77,
        n_dilated_layers: int = 8,
        conv_kernel_size: int = 21,
        dil_kernel_size: int = 3,
        profile_kernel_size: int = 49,
        predict_total_count: bool = True,
        activation: str = "relu",
        weight_norm: bool = False,
        residual_architecture: str = "residual_pre-activation_conv",
        stem_activation: str | None = None,
        batch_norm: bool = False,
        batch_norm_momentum: float = 0.1,
        batch_norm_epsilon: float = 1e-3,
        stem_dropout: float = 0.0,
        dropout: float = 0.0,
    ):
        super().__init__(
            input_len=input_len,
            output_len=output_len,
            output_bin_size=output_bin_size,
            input_channels=input_channels,
            output_channels=output_channels,
            filters=filters,
            n_dilated_layers=n_dilated_layers,
            conv_kernel_size=conv_kernel_size,
            dil_kernel_size=dil_kernel_size,
            profile_kernel_size=profile_kernel_size,
            predict_total_count=predict_total_count,
            activation=activation,
            weight_norm=weight_norm,
            residual_architecture=residual_architecture,
            stem_activation=stem_activation,
            batch_norm=batch_norm,
            batch_norm_momentum=batch_norm_momentum,
            batch_norm_epsilon=batch_norm_epsilon,
            stem_dropout=stem_dropout,
            dropout=dropout,
        )


class BPNetLoss(MSEMultinomialLoss):
    """
    BPNet Loss with parameters fixed to match chrombpnet-pytorch implementation.

    Objective:
      1. Profile Loss: Multinomial NLL (using logits as unnormalized log-probs).
      2. Count Loss: MSE of log(global_count).

    Weights:
      Loss = beta * profile_loss + alpha * count_loss

    Differences from MSEMultinomialLoss:
      - Profile loss is averaged over channels (instead of summed) (average_channels=True).
      - Uses alpha/beta parameterization map to count_weight/profile_weight.

    Compatibility Note:
        This loss is mathematically equivalent to the loss in `bpnet-lite` and `chrombpnet-pytorch`.

        1. Profile Loss:
           - chrombpnet-pytorch: Calculates Multinomial NLL per channel (summing over sequence length),
             resulting in a (Batch, Channels) tensor. Then takes the MEAN over all elements
             (batch and channels).
           - BPNetLoss: Sets `average_channels=True` and `flatten_channels=False`. This computes
             NLL per channel (summing over length) and then takes the MEAN over batch and channels.
             Result: Identical.

        2. Count Loss:
           - chrombpnet-pytorch: Sums target counts over all channels and length. Calculates MSE between
             predicted log-counts and log(total_counts + 1). Takes MEAN over batch.
           - BPNetLoss: Sets `count_per_channel=False`. This sums target counts over channels and length,
             computes log1p, and calculates MSE with predicted log-counts. Takes MEAN over batch.
             Result: Identical.
    """

    def __init__(self, alpha=1.0, beta=1.0, **kwargs):
        """
        Args:
            alpha (float): Weight for count loss. Default: 1.0.
            beta (float): Weight for profile loss. Default: 1.0.
            **kwargs: Other arguments passed to MSEMultinomialLoss.
        """
        # BPNetLoss enforces fixed values for chrombpnet compatibility.
        # Warn if the caller explicitly passed conflicting values.
        _fixed = {
            "average_channels": True,
            "flatten_channels": False,
            "count_per_channel": False,
            "log1p_targets": False,
            "count_weight": alpha,
            "profile_weight": beta,
        }
        for key, fixed_val in _fixed.items():
            caller_val = kwargs.pop(key, None)
            if caller_val is not None and caller_val != fixed_val:
                logger.warning(
                    f"BPNetLoss: ignoring {key}={caller_val!r}, "
                    f"using fixed value {fixed_val!r} for chrombpnet compatibility"
                )

        # chrombpnet: loss = beta * profile + alpha * count
        # MSEMultinomialLoss: loss = profile_weight * profile + count_weight * count
        # We explicitly set all parameters to ensure strict compatibility regardless of defaults
        super().__init__(
            count_weight=alpha,
            profile_weight=beta,
            average_channels=True,
            flatten_channels=False,
            count_per_channel=False,
            log1p_targets=False,
            **kwargs,
        )


class MultitaskBPNet(BPNet):
    """Multi-task BPNet: shared dilated tower with N condition-specific output channels.

    Each condition gets its own profile head channel and its own count
    head output, enabling cross-condition comparisons that are not
    confounded by separate model training runs — the architecture
    principle of bpAI-TAC (Chandra et al. 2025, bioRxiv 2025.01.24.634804).

    The model is architecturally identical to :class:`BPNet` with
    ``predict_total_count=False`` enforced.  Per-channel count prediction
    is a hard requirement: downstream differential fine-tuning with
    :class:`cerberus.loss.DifferentialCountLoss` supervises the
    *difference* of two specific count heads, so each condition must
    produce an independent scalar output.

    Args:
        output_channels: List of condition names (one per steady-state
            condition).  Must contain at least 2 entries.
        input_len: Length of input sequence. Default: 2114.
        output_len: Length of output sequence. Default: 1000.
        output_bin_size: Output resolution bin size. Default: 1.
        input_channels: Input channel names. Default: ``["A","C","G","T"]``.
        filters: Number of conv filters. Default: 64.
        n_dilated_layers: Number of dilated residual layers. Default: 8.
        conv_kernel_size: Kernel size for initial conv. Default: 21.
        dil_kernel_size: Kernel size for dilated convs. Default: 3.
        profile_kernel_size: Kernel size for profile head. Default: 75.
        activation: Activation function (``"relu"`` or ``"gelu"``). Default: ``"relu"``.
        weight_norm: Apply weight normalisation. Default: ``False``.
        residual_architecture: Residual block formulation. Default:
            ``"residual_pre-activation_conv"``.

    References:
        - bpAI-TAC: Chandra et al. (2025). *Refining sequence-to-activity
          models by increasing model resolution.* bioRxiv 2025.01.24.634804.
        - Naqvi et al. (2025). *Transfer learning reveals sequence determinants
          of the quantitative response to transcription factor dosage.*
          Cell Genomics. PMC11160683.
    """

    def __init__(
        self,
        output_channels: list[str],
        input_len: int = 2114,
        output_len: int = 1000,
        output_bin_size: int = 1,
        input_channels: list[str] | None = None,
        filters: int = 64,
        n_dilated_layers: int = 8,
        conv_kernel_size: int = 21,
        dil_kernel_size: int = 3,
        profile_kernel_size: int = 75,
        activation: str = "relu",
        weight_norm: bool = False,
        residual_architecture: str = "residual_pre-activation_conv",
    ):
        if len(output_channels) < 2:
            raise ValueError(
                f"MultitaskBPNet requires at least 2 output_channels, "
                f"got {len(output_channels)}: {output_channels!r}. "
                "Each entry represents one steady-state condition."
            )
        super().__init__(
            input_len=input_len,
            output_len=output_len,
            output_bin_size=output_bin_size,
            input_channels=input_channels,
            output_channels=output_channels,
            filters=filters,
            n_dilated_layers=n_dilated_layers,
            conv_kernel_size=conv_kernel_size,
            dil_kernel_size=dil_kernel_size,
            profile_kernel_size=profile_kernel_size,
            predict_total_count=False,
            activation=activation,
            weight_norm=weight_norm,
            residual_architecture=residual_architecture,
        )
        logger.info(
            "MultitaskBPNet initialized: n_conditions=%d, conditions=%s",
            len(output_channels),
            output_channels,
        )


class MultitaskBPNetLoss(MSEMultinomialLoss):
    """Multi-task BPNet loss: per-channel profile + count for :class:`MultitaskBPNet`.

    Applies the BPNet profile + count loss independently per condition
    channel.  Profile loss is averaged across conditions (following
    bpAI-TAC).  Count loss is computed per channel, requiring
    ``predict_total_count=False`` in the model.

    Parameters ``alpha`` and ``beta`` map to ``count_weight`` and
    ``profile_weight`` respectively, matching the :class:`BPNetLoss`
    convention.

    Args:
        alpha: Weight for per-channel count MSE loss. Default: 1.0.
        beta: Weight for per-channel profile multinomial NLL loss. Default: 1.0.
    """

    def __init__(self, alpha: float = 1.0, beta: float = 1.0, **kwargs):
        _fixed = {
            "count_per_channel": True,
            "average_channels": True,
            "flatten_channels": False,
            "log1p_targets": False,
            "count_weight": alpha,
            "profile_weight": beta,
        }
        for key, fixed_val in _fixed.items():
            caller_val = kwargs.pop(key, None)
            if caller_val is not None and caller_val != fixed_val:
                logger.warning(
                    "MultitaskBPNetLoss: ignoring %s=%r, using fixed value %r",
                    key,
                    caller_val,
                    fixed_val,
                )
        super().__init__(
            count_per_channel=True,
            average_channels=True,
            flatten_channels=False,
            log1p_targets=False,
            count_weight=alpha,
            profile_weight=beta,
            **kwargs,
        )


# The cap and the inversion live in cerberus.loss, where the composed cross-task terms
# use them as well; the names here are the ones this module has always used.
_linear_counts = linear_counts


class MultitaskBPNetCosineLoss(MultitaskBPNetLoss):
    """Multi-task BPNet loss with cross-condition count-direction supervision.

    This retains the standard per-condition profile multinomial and log-count
    MSE terms, then adds cosine distance between the observed and predicted
    *linear* total-count vectors across task channels for each region.  It is
    analogous to CREsted's multi-output cosine term: multiplying every task
    count for a region by a common scalar does not affect this component.

    ``ProfileCountOutput.log_counts`` represents
    ``log(predicted_count + count_pseudocount)`` for this MSE-family loss, so
    the linear predictions are recovered directly as
    ``exp(log_counts) - count_pseudocount`` before computing cosine
    similarity. Small negative counts after pseudocount inversion are
    intentionally preserved, matching CREsted's unconstrained regression
    output; only the exponent is capped at
    :data:`cerberus.loss.MAX_COUNT_LOG_EXPONENT` so that an overshooting count head cannot
    overflow float32 and poison training with NaN.

    Args:
        alpha: Weight for per-channel count MSE loss.
        beta: Weight for per-channel profile multinomial loss.
        cosine_weight: Independent weight for mean cosine distance. A value of
            zero is exactly equivalent to :class:`MultitaskBPNetLoss`.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.0,
        cosine_weight: float = 0.0,
        **kwargs,
    ):
        super().__init__(alpha=alpha, beta=beta, **kwargs)
        self.cosine_weight = cosine_weight

    def loss_components(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        # The parent validates the output type and the per-channel log_counts
        # shape against these same targets, so both hold from here on.
        components = super().loss_components(outputs, targets, **kwargs)
        log_counts = cast(ProfileCountOutput, outputs).log_counts.float()

        # MultitaskBPNetLoss pins log1p_targets=False, so targets are linear.
        target_counts = observed_counts(targets.float())
        predicted_counts = _linear_counts(log_counts, self.count_pseudocount)
        similarity = F.cosine_similarity(predicted_counts, target_counts, dim=-1)
        components["cosine_loss"] = (1.0 - similarity).mean()
        return components

    def forward(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        components = self.loss_components(outputs, targets, **kwargs)
        return add_regularization(
            self.profile_weight * components["profile_loss"]
            + self.count_weight * components["count_loss"]
            + self.cosine_weight * components["cosine_loss"],
            components,
        )


class MultitaskBPNetDynamicCosineLoss(MultitaskBPNetCosineLoss):
    """Profile/count loss with count-error-weighted cosine distance.

    Let ``P`` be profile MNLL, ``C`` per-channel log-count MSE, and
    ``D = 1 - cosine`` across the per-task linear-count vector. The objective
    is

    ``beta * P + count_anchor_weight * alpha * C``
    ``+ dynamic_cosine_scale * alpha * C * D``.

    ``count_anchor_weight=1`` and ``dynamic_cosine_scale=1`` retain the
    absolute-count anchor and add the dynamic term (``P + A + A*D`` for
    ``A=alpha*C``). Setting ``count_anchor_weight=0`` gives the
    DeepPBMC-style product objective ``P + dynamic_cosine_scale*A*D`` while
    keeping profile supervision outside the cosine gate.

    Unlike :class:`MultitaskBPNetCosineLoss`, the cosine coefficient remains
    in the autograd graph. Consequently the product contributes both
    ``A * grad(D)`` and ``D * grad(A)``, matching the intended coupled
    objective rather than treating the count loss as a detached scheduler.

    Args:
        alpha: Weight for per-channel count MSE loss.
        beta: Weight for per-channel profile multinomial loss.
        dynamic_cosine_scale: Multiplier on ``alpha * C * D``.
        count_anchor_weight: Multiplier on the independent ``alpha * C`` term.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.0,
        dynamic_cosine_scale: float = 1.0,
        count_anchor_weight: float = 1.0,
        **kwargs: object,
    ) -> None:
        if dynamic_cosine_scale < 0:
            raise ValueError("dynamic_cosine_scale must be non-negative")
        if count_anchor_weight < 0:
            raise ValueError("count_anchor_weight must be non-negative")
        super().__init__(
            alpha=alpha,
            beta=beta,
            cosine_weight=0.0,
            **kwargs,
        )
        self.dynamic_cosine_scale = float(dynamic_cosine_scale)
        self.count_anchor_weight = float(count_anchor_weight)

    def loss_components(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        components = super().loss_components(outputs, targets, **kwargs)
        weighted_count = self.count_weight * components["count_loss"]
        dynamic_cosine_weight = self.dynamic_cosine_scale * weighted_count
        components["weighted_count_loss"] = weighted_count
        components["dynamic_cosine_weight"] = dynamic_cosine_weight
        components["dynamic_cosine_loss"] = (
            dynamic_cosine_weight * components["cosine_loss"]
        )
        return components

    def forward(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        components = self.loss_components(outputs, targets, **kwargs)
        return add_regularization(
            self.profile_weight * components["profile_loss"]
            + self.count_anchor_weight * components["weighted_count_loss"]
            + components["dynamic_cosine_loss"],
            components,
        )


class MultitaskBPNetCosineMSELogLoss(nn.Module):
    """Apply CREsted's count-only peak-regression loss to BPNet count heads.

    The profile logits in :class:`~cerberus.output.ProfileCountOutput` are
    intentionally ignored. Predicted totals are reconstructed from the
    MSE-family log-count contract, converted to mean peak height, and passed to
    :class:`cerberus.loss.CosineMSELogLoss` with the matching mean-reduced
    targets. This makes the objective identical to CREsted's for a fixed batch
    while retaining the BPNet/ChromBPNet architecture. A model-supplied
    ``regularization_loss`` is forwarded with the reconstructed predictions,
    so ChromBPNet's accessibility-only L2 remains part of the objective.

    Args:
        max_weight: Upper clip for CREsted's dynamic cosine weight.
        multiplier: Scale inside CREsted's signed ``log1p`` transform.
        count_pseudocount: Pseudocount included in ``outputs.log_counts``.
    """

    uses_count_pseudocount: bool = True

    def __init__(
        self,
        max_weight: float = 100.0,
        multiplier: float = 1000.0,
        count_pseudocount: float = 1.0,
    ) -> None:
        super().__init__()
        self.count_pseudocount = float(count_pseudocount)
        self.criterion = CosineMSELogLoss(
            max_weight=max_weight,
            multiplier=multiplier,
        )

    def _reduce_to_peak_means(
        self, outputs: object, targets: torch.Tensor
    ) -> tuple[PeakRegressionOutput, torch.Tensor]:
        """Convert BPNet outputs and profile targets to peak-regression inputs."""
        if not isinstance(outputs, ProfileCountOutput):
            raise TypeError(
                "MultitaskBPNetCosineMSELogLoss requires ProfileCountOutput"
            )
        if targets.ndim != 3:
            raise ValueError(
                "MultitaskBPNetCosineMSELogLoss requires targets shaped "
                f"(B, C, L), got {tuple(targets.shape)}"
            )

        predicted_total = _linear_counts(
            outputs.log_counts.float(), self.count_pseudocount
        )
        peak_output = PeakRegressionOutput(
            predictions=predicted_total / targets.shape[-1],
            regularization_loss=outputs.regularization_loss,
        )
        return peak_output, targets.float().mean(dim=-1)

    def loss_components(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        peak_output, target_mean = self._reduce_to_peak_means(outputs, targets)
        return self.criterion.loss_components(peak_output, target_mean, **kwargs)

    def forward(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        peak_output, target_mean = self._reduce_to_peak_means(outputs, targets)
        return self.criterion(peak_output, target_mean, **kwargs)


class MultitaskBPNetJointDifferentialLoss(MultitaskBPNetLoss):
    """Multi-task absolute BPNet loss with an added differential count target.

    This keeps the standard per-channel absolute profile/count objective and
    adds a delta-log-count MSE term between two task channels.  By default the
    delta term receives the same weight as the absolute count term (``alpha``),
    so the two count-space objectives are calibrated as peers while the profile
    multinomial term keeps its usual ``beta`` weight.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.0,
        cond_a_idx: int = 0,
        cond_b_idx: int = 1,
        delta_weight: float | None = None,
        delta_count_pseudocount: float | None = None,
        count_pseudocount: float = 1.0,
        **kwargs,
    ):
        super().__init__(
            alpha=alpha,
            beta=beta,
            count_pseudocount=count_pseudocount,
            **kwargs,
        )
        self.delta_weight = alpha if delta_weight is None else delta_weight
        self.cond_a_idx = cond_a_idx
        self.cond_b_idx = cond_b_idx
        if delta_count_pseudocount is None:
            delta_count_pseudocount = count_pseudocount
        self.delta_count_pseudocount = delta_count_pseudocount
        self._differential_loss = DifferentialCountLoss(
            cond_a_idx=cond_a_idx,
            cond_b_idx=cond_b_idx,
            delta_count_pseudocount=self.delta_count_pseudocount,
        )

    def loss_components(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        components = super().loss_components(outputs, targets, **kwargs)
        # Use the composed loss's public interface; its forward() is exactly the
        # delta-loss scalar (profile loss disabled), so no private access needed.
        components["delta_loss"] = self._differential_loss(outputs, targets)
        return components

    def forward(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        components = self.loss_components(outputs, targets, **kwargs)
        return (
            self.profile_weight * components["profile_loss"]
            + self.count_weight * components["count_loss"]
            + self.delta_weight * components["delta_loss"]
        )


class MultitaskBPNetOneVsRestLoss(MultitaskBPNetLoss):
    """Absolute multi-task BPNet objective plus OVR differential Huber loss.

    The differential coefficient is a ratio to the absolute count coefficient,
    so the complete objective is

    ``beta * profile + alpha * (count + differential_weight * differential)``.

    Both predicted and observed contrasts operate directly in the absolute
    loss's ``log(count + count_pseudocount)`` space. Contrasts are derived from
    ordinary ``log_counts``; no model-specific output or saved matrix is used.
    The pair is :func:`cerberus.quantity.log_count_contrasts` on the one-vs-rest
    :class:`~cerberus.contrast.ContrastBasis`, the same pair
    :class:`~cerberus.metrics.OneVsRestLogCountsMetrics` reports.
    The loss averages all ``num_tasks`` redundant OVR coordinates through
    :func:`torch.nn.functional.huber_loss`'s mean reduction.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.0,
        *,
        num_tasks: int,
        differential_weight: float = 0.0,
        huber_delta: float = 1.0,
        count_pseudocount: float = 1.0,
        **kwargs: object,
    ) -> None:
        if differential_weight < 0:
            raise ValueError("differential_weight must be non-negative")
        if huber_delta <= 0:
            raise ValueError("huber_delta must be positive")
        if (
            not isinstance(num_tasks, int)
            or isinstance(num_tasks, bool)
            or num_tasks < 2
        ):
            raise ValueError("num_tasks must be an integer of at least 2")
        super().__init__(
            alpha=alpha,
            beta=beta,
            count_pseudocount=count_pseudocount,
            **kwargs,
        )
        self.num_tasks = num_tasks
        self.differential_weight = float(differential_weight)
        self.huber_delta = float(huber_delta)

    def loss_components(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        components = super().loss_components(outputs, targets, **kwargs)
        profile_count_output = cast(ProfileCountOutput, outputs)
        log_counts = profile_count_output.log_counts.float()
        if log_counts.ndim != 2 or log_counts.shape[-1] != self.num_tasks:
            raise ValueError(f"Expected log_counts shaped (batch, {self.num_tasks})")
        predicted_contrasts, target_contrasts = log_count_contrasts(
            log_counts,
            targets.float(),
            standard_basis("one_vs_rest", self.num_tasks),
            pseudocount=self.count_pseudocount,
            includes_pseudocount=True,
        )
        components["differential_loss"] = F.huber_loss(
            predicted_contrasts,
            target_contrasts,
            delta=self.huber_delta,
            reduction="mean",
        )
        return components

    def forward(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        components = self.loss_components(outputs, targets, **kwargs)
        return add_regularization(
            self.profile_weight * components["profile_loss"]
            + self.count_weight
            * (
                components["count_loss"]
                + self.differential_weight * components["differential_loss"]
            ),
            components,
        )


class MultitaskBPNetSoftmaxKLLoss(MultitaskBPNetLoss):
    """Absolute multi-task BPNet objective plus compositional softmax KL.

    The existing per-task log-count outputs act directly as condition-class
    logits; no independent classification head is learned. Observed target
    totals are transformed through the same ``log(count + pseudocount)``
    contract and both vectors are converted to probability distributions over
    tasks with a shared temperature. The auxiliary objective is therefore
    invariant to a common log-count offset while retaining the complete soft
    condition composition instead of reducing it to a hard winning task.

    The complete objective is

    ``beta * profile + alpha * (count + classification_weight * T^2 * KL)``.

    Multiplication by ``T^2`` approximately compensates for the gradient
    shrinkage caused by temperature-softening both distributions. It is
    exactly neutral at the default ``temperature=1``.

    Args:
        alpha: Weight for per-channel absolute count MSE.
        beta: Weight for per-channel profile multinomial loss.
        classification_weight: Softmax-KL weight relative to ``alpha``.
        temperature: Positive softmax temperature shared by predictions and
            targets. Values below one sharpen the winning task; values above
            one soften the composition.
        count_pseudocount: Pseudocount in the absolute log-count contract.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.0,
        *,
        classification_weight: float = 0.0,
        temperature: float = 1.0,
        count_pseudocount: float = 1.0,
        **kwargs: object,
    ) -> None:
        if classification_weight < 0:
            raise ValueError("classification_weight must be non-negative")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        super().__init__(
            alpha=alpha,
            beta=beta,
            count_pseudocount=count_pseudocount,
            **kwargs,
        )
        self.classification_weight = float(classification_weight)
        self.temperature = float(temperature)

    def loss_components(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        components = super().loss_components(outputs, targets, **kwargs)
        log_counts = cast(ProfileCountOutput, outputs).log_counts.float()
        target_log_counts = observed_log_counts(targets.float(), self.count_pseudocount)
        target_probabilities = F.softmax(
            target_log_counts / self.temperature,
            dim=-1,
        )
        predicted_log_probabilities = F.log_softmax(
            log_counts / self.temperature,
            dim=-1,
        )
        components["softmax_kl_loss"] = (
            F.kl_div(
                predicted_log_probabilities,
                target_probabilities,
                reduction="none",
            )
            .sum(dim=-1)
            .mean()
        )
        components["temperature_scaled_softmax_kl_loss"] = (
            self.temperature**2 * components["softmax_kl_loss"]
        )
        return components

    def forward(
        self, outputs: object, targets: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        components = self.loss_components(outputs, targets, **kwargs)
        return add_regularization(
            self.profile_weight * components["profile_loss"]
            + self.count_weight
            * (
                components["count_loss"]
                + self.classification_weight
                * components["temperature_scaled_softmax_kl_loss"]
            ),
            components,
        )


class BPNetMetricCollection(MetricCollection):
    """
    MetricCollection for BPNet models.
    Includes Decoupled Pearson Correlation and Decoupled MSE (operating on reconstructed counts).
    """

    #: Output types this collection reads (``cerberus.output.check_output_contract``).
    accepts: ClassVar[tuple[type, ...]] = (
        ProfileCountOutput,
        FactorizedProfileCountOutput,
    )

    def __init__(
        self,
        log1p_targets: bool = False,
        count_pseudocount: float = 1.0,
        log_counts_include_pseudocount: bool = False,
    ):
        super().__init__(
            {
                "pearson": CountProfilePearsonCorrCoef(
                    log1p_targets=log1p_targets, count_pseudocount=count_pseudocount
                ),
                "mse_profile": CountProfileMeanSquaredError(
                    log1p_targets=log1p_targets, count_pseudocount=count_pseudocount
                ),
                "mse_log_counts": LogCountsMeanSquaredError(
                    log1p_targets=log1p_targets,
                    count_pseudocount=count_pseudocount,
                    log_counts_include_pseudocount=log_counts_include_pseudocount,
                ),
                "pearson_log_counts": LogCountsPearsonCorrCoef(
                    log1p_targets=log1p_targets,
                    count_pseudocount=count_pseudocount,
                    log_counts_include_pseudocount=log_counts_include_pseudocount,
                ),
            }
        )


class DifferentialBPNetMetricCollection(MetricCollection):
    """
    MetricCollection for log-fold-change supervision (``DifferentialCountLoss``).
    Exposes ``mse_delta_log_counts``, ``rmse_delta_log_counts``, and
    ``pearson_delta_log_counts``; all three compare
    ``log((exp(log_counts[:, b]) + pc) / (exp(log_counts[:, a]) + pc))``
    against the inline-derived target ``log((sum_b + pc) / (sum_a + pc))``.
    """

    #: Output types this collection reads (``cerberus.output.check_output_contract``).
    accepts: ClassVar[tuple[type, ...]] = (
        ProfileCountOutput,
        FactorizedProfileCountOutput,
    )

    def __init__(
        self,
        cond_a_idx: int = 0,
        cond_b_idx: int = 1,
        log1p_targets: bool = False,
        delta_count_pseudocount: float = 1.0,
    ):
        super().__init__(
            {
                "mse_delta_log_counts": DifferentialLogCountsMeanSquaredError(
                    cond_a_idx=cond_a_idx,
                    cond_b_idx=cond_b_idx,
                    log1p_targets=log1p_targets,
                    delta_count_pseudocount=delta_count_pseudocount,
                ),
                "rmse_delta_log_counts": DifferentialLogCountsRootMeanSquaredError(
                    cond_a_idx=cond_a_idx,
                    cond_b_idx=cond_b_idx,
                    log1p_targets=log1p_targets,
                    delta_count_pseudocount=delta_count_pseudocount,
                ),
                "pearson_delta_log_counts": DifferentialLogCountsPearsonCorrCoef(
                    cond_a_idx=cond_a_idx,
                    cond_b_idx=cond_b_idx,
                    log1p_targets=log1p_targets,
                    delta_count_pseudocount=delta_count_pseudocount,
                ),
            }
        )


class JointBPNetMetricCollection(MetricCollection):
    """Absolute profile/count metrics plus differential log-count metrics."""

    #: Output types this collection reads (``cerberus.output.check_output_contract``).
    accepts: ClassVar[tuple[type, ...]] = (
        ProfileCountOutput,
        FactorizedProfileCountOutput,
    )

    def __init__(
        self,
        cond_a_idx: int = 0,
        cond_b_idx: int = 1,
        log1p_targets: bool = False,
        count_pseudocount: float = 1.0,
        delta_count_pseudocount: float | None = None,
        log_counts_include_pseudocount: bool = False,
    ):
        # The absolute sub-collection uses count_pseudocount; the differential
        # sub-collection uses delta_count_pseudocount. They are distinct in the
        # joint objective (e.g. a read-coverage count pc vs. a noise-floor delta
        # pc); delta defaults to the count pc only when left unset.
        if delta_count_pseudocount is None:
            delta_count_pseudocount = count_pseudocount
        super().__init__(
            [
                BPNetMetricCollection(
                    log1p_targets=log1p_targets,
                    count_pseudocount=count_pseudocount,
                    log_counts_include_pseudocount=log_counts_include_pseudocount,
                ),
                DifferentialBPNetMetricCollection(
                    cond_a_idx=cond_a_idx,
                    cond_b_idx=cond_b_idx,
                    log1p_targets=log1p_targets,
                    delta_count_pseudocount=delta_count_pseudocount,
                ),
            ]
        )


class OneVsRestBPNetMetricCollection(MetricCollection):
    """Compose absolute BPNet metrics with an atomic OVR evaluation metric.

    OVR transformation remains inside OneVsRestLogCountsMetrics even when
    this collection is flattened by another MetricCollection. Computed result
    keys remain mse_ovr_log_counts, mae_ovr_log_counts and pearson_ovr_log_counts.
    """

    #: Output types this collection reads (``cerberus.output.check_output_contract``).
    accepts: ClassVar[tuple[type, ...]] = (
        ProfileCountOutput,
        FactorizedProfileCountOutput,
    )

    def __init__(
        self,
        num_tasks: int,
        *,
        log1p_targets: bool = False,
        count_pseudocount: float = 1.0,
        log_counts_include_pseudocount: bool = True,
    ) -> None:
        absolute = BPNetMetricCollection(
            log1p_targets=log1p_targets,
            count_pseudocount=count_pseudocount,
            log_counts_include_pseudocount=log_counts_include_pseudocount,
        )
        super().__init__(
            {
                **dict(absolute.items()),
                "ovr_log_counts": OneVsRestLogCountsMetrics(
                    num_tasks=num_tasks,
                    log1p_targets=log1p_targets,
                    count_pseudocount=count_pseudocount,
                    log_counts_include_pseudocount=log_counts_include_pseudocount,
                ),
            },
            compute_groups=False,
        )
