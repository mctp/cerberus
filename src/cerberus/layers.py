import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm as _apply_weight_norm

from cerberus.contrast import standard_basis


def one_vs_rest_contrast(values: torch.Tensor) -> torch.Tensor:
    """Subtract the mean of the other tasks along the final dimension.

    This differentiable transform preserves floating-point dtype, shape and
    device and has no parameters or checkpoint state. Callers define the input's
    count/log convention; the transform neither normalizes nor detaches it.

    Equivalent to ``ContrastBasis.one_vs_rest(T).project(values)``
    (:mod:`cerberus.contrast`), which it calls.
    """
    if values.ndim == 0 or values.shape[-1] < 2:
        raise ValueError("one_vs_rest_contrast requires at least two tasks")
    return standard_basis("one_vs_rest", values.shape[-1]).project(values)


NORM_TYPES = ("rms", "group", "none")


def make_channel_norm(norm: str, channels: int, eps: float | None = None) -> nn.Module:
    """Build the normalization selected by ``norm`` for ``channels`` features.

    - ``"rms"``: :class:`torch.nn.RMSNorm` over channels, one scale per position.
    - ``"group"``: :class:`torch.nn.GroupNorm` with a single group, one scale
      per example over the whole ``(C, L)`` plane (as in ``CheriBlock``).
    - ``"none"``: identity.

    Use :func:`apply_channel_norm` to apply it to a ``(B, C, L)`` tensor.
    """
    if norm == "rms":
        return nn.RMSNorm(channels, eps=eps)
    if norm == "group":
        return nn.GroupNorm(1, channels, eps=1e-5 if eps is None else eps)
    if norm == "none":
        return nn.Identity()
    raise ValueError(f"Unknown norm {norm!r}; expected one of {NORM_TYPES}")


def apply_channel_norm(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Apply a :func:`make_channel_norm` module to ``x`` of shape ``(B, C, L)``.

    Normalization runs in float32 and the result is cast back to ``x``'s dtype.
    """
    if isinstance(module, nn.RMSNorm):
        return module(x.transpose(1, 2).float()).type_as(x).transpose(1, 2)
    if isinstance(module, nn.GroupNorm):
        return module(x.float()).type_as(x)
    return module(x)


class GRN1d(nn.Module):
    """
    ConvNeXt v2 GRN (Global Response Normalization) layer, adapted for 1d.

    This layer computes the L2 norm across the temporal dimension and divides
    by the mean norm to normalize channel responses globally.

    Reference: facebookresearch/ConvNeXt-V2
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Gx = torch.norm(x, p=2, dim=(1,), keepdim=True)
        Nx = Gx / (Gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * Nx) + self.beta + x


class ConvNeXtV2Block(nn.Module):
    """
    ConvNeXt V2 Block adapted for 1D genomic data.

    Structure:
    - Depthwise Conv1d (Spatial mixing)
    - Normalization (``norm``; default per-position RMSNorm)
    - Pointwise Conv1d (Channel expansion)
    - GELU
    - GRN (Global Response Normalization, ``grn``)
    - Pointwise Conv1d (Channel compression)
    - Residual connection

    Args:
        norm: ``"rms"`` (default; per-position RMSNorm, eps 1e-6), ``"group"``
            (one scale per example over the whole sequence) or ``"none"``.
            See :func:`make_channel_norm`.
    """

    def __init__(
        self,
        channels_in: int,
        channels_out: int,
        kernel_size: int,
        groups: bool = False,
        inv_bottleneckscale: int = 4,
        grn: bool = True,
        dilation_rate: int = 1,
        padding: str = "same",
        norm: str = "rms",
    ) -> None:
        super().__init__()
        self.res_early = channels_in == channels_out
        self.inv_bottleneckwidth = int(inv_bottleneckscale * channels_out)
        self.dwconv = nn.Conv1d(
            channels_in,
            channels_out,
            kernel_size=kernel_size,
            padding=padding,
            groups=channels_in if groups else 1,
            dilation=dilation_rate,
        )  # depthwise conv
        ## shift from original LayerNorm to more recent RMSNorm
        self.norm_type = norm
        self.norm = make_channel_norm(norm, channels_out, eps=1e-6 if norm == "rms" else None)
        self.pwconv1 = nn.Linear(
            channels_out, self.inv_bottleneckwidth
        )  # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.GELU()
        if grn:
            self.grn = GRN1d(self.inv_bottleneckwidth)
        else:
            self.grn = nn.Identity()
        self.pwconv2 = nn.Linear(self.inv_bottleneckwidth, channels_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.res_early:
            x_ = x
            x = self.dwconv(x)
        else:
            x = self.dwconv(x)
            x_ = x

        if self.norm_type == "rms":
            x = x.permute(0, 2, 1)
            x = self.norm(x.float()).type_as(x)
        else:
            x = apply_channel_norm(self.norm, x).permute(0, 2, 1)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)

        x = x.permute(0, 2, 1)

        # If residual is active but shapes differ (due to valid padding), crop the residual
        if self.res_early and x_.shape[-1] != x.shape[-1]:
            diff = x_.shape[-1] - x.shape[-1]
            if diff > 0:
                crop_l = diff // 2
                crop_r = diff - crop_l
                x_ = x_[..., crop_l:-crop_r]
            elif diff < 0:
                raise ValueError(
                    f"Output larger than input in Block? In: {x_.shape}, Out: {x.shape}"
                )

        x = x_ + x
        return x


class PGCBlock(nn.Module):
    """
    Projected Gated Convolution Block.

    Full mode (expansion >= 1):
    1. Projection (Pointwise) -> Expansion
    2. RMSNorm
    3. Split into X, V
    4. Dilated Depthwise Conv on X
    5. Gating: G = X_conv * V
    6. Projection (Pointwise) -> Compression
    7. RMSNorm
    8. Dropout
    9. Residual Connection

    Depthwise-only mode (expansion = 0):
    1. RMSNorm
    2. Dilated Depthwise Conv
    3. Dropout
    4. Residual Connection

    No pointwise projections or gating are used in depthwise-only mode.
    The tower features remain independent per-channel — useful for ablation
    studies testing whether inter-channel mixing matters.

    Ungated mode (``gate=False``, expansion >= 1): the value branch is removed,
    so step 1 projects to ``hidden_dim`` only and step 5 becomes ``GELU(X_conv)``.
    Projections, channel mixing and the depthwise convolution are unchanged.

    Both modes accept ``norm`` for every normalization in the block: ``"rms"``
    (default; one scale per position), ``"group"`` (one scale per example over
    the whole sequence) or ``"none"``. See :func:`make_channel_norm`. Gating
    without per-position normalization can grow multiplicatively with depth.

    Args:
        dim (int): Input/Output dimension.
        kernel_size (int): Kernel size for depthwise convolution.
        dilation (int): Dilation rate.
        expansion (int): Expansion factor. Internal dimension = dim * expansion.
            When set to 0, the block operates in depthwise-only mode.
        dropout (float): Dropout rate.
        padding (str): Padding mode. Default: 'same'.
        gate (bool): Multiply the convolved branch by the value branch.
            Default: True.
        norm (str): Normalization type. Default: ``"rms"``.
    """

    def __init__(
        self,
        dim: int,
        kernel_size: int,
        dilation: int,
        expansion: int = 2,
        dropout: float = 0.1,
        padding: str = "same",
        gate: bool = True,
        norm: str = "rms",
    ):
        super().__init__()

        self.dim = dim
        self.depthwise_only = expansion == 0
        self.gate = gate
        self.norm_type = norm

        if self.depthwise_only:
            # Depthwise-only: norm -> conv -> dropout -> residual
            self.norm = make_channel_norm(norm, dim)
            self.conv = nn.Conv1d(
                dim,
                dim,
                kernel_size=kernel_size,
                dilation=dilation,
                groups=dim,
                padding=padding,
            )
            self.dropout = nn.Dropout(dropout)
        else:
            self.hidden_dim = dim * expansion

            # 1. Input Projection (Expansion)
            # Gated: project to 2 * hidden_dim to split into X and V
            projected = (2 if gate else 1) * self.hidden_dim
            self.in_proj = nn.Conv1d(dim, projected, kernel_size=1)

            # 2. Norm after projection
            self.norm1 = make_channel_norm(norm, projected)

            # 3. Depthwise Conv
            # Applied to X part only (first half)
            self.conv = nn.Conv1d(
                self.hidden_dim,
                self.hidden_dim,
                kernel_size=kernel_size,
                dilation=dilation,
                groups=self.hidden_dim,  # Depthwise
                padding=padding,
            )

            # 4. Output Projection
            self.out_proj = nn.Conv1d(self.hidden_dim, dim, kernel_size=1)

            # 5. Norm & Dropout
            self.norm2 = make_channel_norm(norm, dim)
            self.act = nn.Identity() if gate else nn.GELU()
            self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        residual = x

        if self.depthwise_only:
            # Pre-norm -> depthwise conv -> dropout
            x = apply_channel_norm(self.norm, x)
            x = self.conv(x)
            x = self.dropout(x)
        else:
            # 1. Project
            x = self.in_proj(x)

            # 2. Norm
            x = apply_channel_norm(self.norm1, x)

            # 3. Split (gated only)
            if self.gate:
                x, v = torch.chunk(x, 2, dim=1)

            # 4. Depthwise Conv on X
            x = self.conv(x)

            if self.gate:
                # If valid padding reduced x size, crop v to match
                if x.shape[-1] != v.shape[-1]:
                    diff = v.shape[-1] - x.shape[-1]
                    if diff > 0:
                        crop_l = diff // 2
                        crop_r = diff - crop_l
                        v = v[..., crop_l:-crop_r]
                    elif diff < 0:
                        raise ValueError(
                            f"Conv output larger than input? {x.shape} vs {v.shape}"
                        )

                # 5. Gating
                x = x * v
            else:
                # 5. Ungated: pointwise nonlinearity instead of the product
                x = self.act(x)

            # 6. Output Project
            x = self.out_proj(x)

            # 7. Norm & Dropout
            x = apply_channel_norm(self.norm2, x)

            x = self.dropout(x)

        # Residual connection
        # If valid padding reduced x size, crop residual to match
        if x.shape[-1] != residual.shape[-1]:
            diff = residual.shape[-1] - x.shape[-1]
            if diff > 0:
                crop_l = diff // 2
                crop_r = diff - crop_l
                residual = residual[..., crop_l:-crop_r]
            elif diff < 0:
                raise ValueError(
                    f"Output larger than residual? {x.shape} vs {residual.shape}"
                )

        return residual + x


class DilatedResidualBlock(nn.Module):
    """
    Dilated Residual Block for BPNet.

    Supported residual styles:
    - ``residual_post-activation_conv``: ``x + act(conv(x))`` (current Cerberus/BPNet-lite BPNet style)
    - ``residual_pre-activation_conv``: ``x + conv(act(x))`` (BasePairNet/bpnet-refactor pre-activation style)
    - ``activated_residual_pre-activation_conv``: ``act(x) + conv(act(x))`` (bpnet-refactor post-activation style)

    Args:
        filters (int): Number of input and output channels.
        kernel_size (int): Kernel size for the dilated convolution.
        dilation (int): Dilation rate.
        activation (str): Activation function. One of ``"relu"`` or ``"gelu"``.
            Default: ``"relu"``.
        weight_norm (bool): If True, applies :func:`torch.nn.utils.weight_norm`
            to the convolution. Decouples weight magnitude from direction, which
            stabilizes gradient norms across deep dilated stacks and enables
            effective AdamW weight decay. Safe for DeepLIFT/DeepSHAP: weight
            normalization is a weight reparameterization, not an activation
            nonlinearity, so the Conv1d linear passthrough rule is unchanged.
            Default: ``False``.
        residual_architecture (str): Residual block formulation. One of
            ``"residual_post-activation_conv"``, ``"residual_pre-activation_conv"``,
            or ``"activated_residual_pre-activation_conv"``.
            Default: ``"residual_post-activation_conv"``.
    """

    def __init__(
        self,
        filters: int,
        kernel_size: int,
        dilation: int,
        activation: str = "relu",
        weight_norm: bool = False,
        residual_architecture: str = "residual_post-activation_conv",
        batch_norm: bool = False,
        batch_norm_momentum: float = 0.1,
        batch_norm_epsilon: float = 1e-3,
        dropout: float = 0.0,
    ):
        super().__init__()
        conv = nn.Conv1d(
            filters,
            filters,
            kernel_size=kernel_size,
            dilation=dilation,
            padding="valid",
            bias=not batch_norm,
        )
        if weight_norm:
            _apply_weight_norm(conv)
        self.conv = conv
        self.batch_norm = (
            nn.BatchNorm1d(
                filters,
                eps=batch_norm_epsilon,
                momentum=batch_norm_momentum,
            )
            if batch_norm
            else nn.Identity()
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        if activation == "relu":
            self.act: nn.Module = nn.ReLU()
        elif activation == "gelu":
            self.act = nn.GELU()
        else:
            raise ValueError(
                f"DilatedResidualBlock: unsupported activation {activation!r}. "
                "Must be 'relu' or 'gelu'."
            )
        valid_architectures = {
            "residual_post-activation_conv",
            "residual_pre-activation_conv",
            "activated_residual_pre-activation_conv",
        }
        if residual_architecture not in valid_architectures:
            raise ValueError(
                f"DilatedResidualBlock: unsupported residual_architecture {residual_architecture!r}. "
                "Must be one of "
                "'residual_post-activation_conv', 'residual_pre-activation_conv', "
                "'activated_residual_pre-activation_conv'."
            )
        self.residual_architecture = residual_architecture

    @staticmethod
    def _center_crop_to_length(x: torch.Tensor, target_len: int) -> torch.Tensor:
        """Center-crop tensor ``x`` along the last axis to ``target_len``."""
        diff = x.shape[-1] - target_len
        if diff < 0:
            raise ValueError(
                f"DilatedResidualBlock: cannot crop length {x.shape[-1]} to larger target {target_len}."
            )
        if diff == 0:
            return x
        crop_l = diff // 2
        crop_r = diff - crop_l
        return x[..., crop_l:-crop_r]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.residual_architecture == "residual_post-activation_conv":
            # x + act(conv(x))
            out = self.act(self.batch_norm(self.conv(x)))
            residual = self._center_crop_to_length(x, out.shape[-1])
            return self.dropout(residual + out)

        if self.residual_architecture == "residual_pre-activation_conv":
            # x + conv(act(x))
            x_act = self.act(x)
            out = self.batch_norm(self.conv(x_act))
            residual = self._center_crop_to_length(x, out.shape[-1])
            return self.dropout(residual + out)

        # activated_residual_pre-activation_conv: act(x) + conv(act(x))
        x_act = self.act(x)
        out = self.batch_norm(self.conv(x_act))
        residual = self._center_crop_to_length(x_act, out.shape[-1])
        return self.dropout(residual + out)


class SimpleResidualBlock(nn.Module):
    """Conv1d + ReLU residual block with valid padding.

    Structure: Conv1d(dim, dim, k, dilation=d) → ReLU → Dropout [+ Residual]

    With residual=True (default), the residual input is center-cropped to match
    the valid-padded output and added back. All operations are nn.Module-based
    (no ``F.relu``) for full DeepLIFT/DeepSHAP compatibility via captum.

    Args:
        dim: Number of input/output channels.
        kernel_size: Convolution kernel size.
        dilation: Dilation rate. Default: 1.
        dropout: Dropout rate. Default: 0.1.
        residual: Whether to add a residual connection. Default: True.
    """

    def __init__(
        self,
        dim: int,
        kernel_size: int,
        dilation: int = 1,
        dropout: float = 0.1,
        residual: bool = True,
    ):
        super().__init__()
        self.shrinkage = dilation * (kernel_size - 1)
        self.residual = residual
        self.conv = nn.Conv1d(dim, dim, kernel_size, dilation=dilation, padding=0)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.conv(x))
        out = self.dropout(out)
        if self.residual:
            # Center-crop residual to match valid-padded output
            if self.shrinkage > 0:
                crop = self.shrinkage // 2
                x = x[..., crop : crop + out.shape[-1]]
            return out + x
        return out


class CheriBlock(nn.Module):
    """Cherimoya's Cheri block, written in plain PyTorch on ``(B, C, L)`` input.

    Structure:
    - 3-tap dilated depthwise convolution, zero padded, no bias
    - Per-example layer normalization over the whole ``(C, L)`` plane, with
      no affine parameters (``group_norm`` with one group)
    - Pointwise expansion ``C -> expansion * C``, tanh-approximate GELU and
      pointwise contraction back to ``C``, both without bias
    - Residual connection ``x + residual_scale * mlp``

    Parameter names and shapes match the upstream ``cherimoya.CheriBlock``
    state dict (``conv_weight`` is ``(3, C)``; ``linear1``/``linear2`` are
    ``nn.Linear`` weights), so upstream weights load unchanged. The
    pointwise projections are applied as 1x1 convolutions to stay in
    channel-first layout. Upstream's Triton kernels are not reproduced; the
    function is that of its pure-PyTorch reference path.

    Args:
        n_filters: Number of channels.
        dilation: Spacing between the three depthwise taps.
        expansion: Width multiplier of the pointwise MLP. Default: 2.
        residual_scale: Fixed scale on the MLP branch. Default: 0.15.
        eps: Variance offset of the normalization. Default: 1e-3 (upstream).
        generator: Optional generator for the truncated-normal
            initialization (std 0.02), drawn in upstream order.
    """

    def __init__(
        self,
        n_filters: int,
        dilation: int,
        expansion: int = 2,
        residual_scale: float = 0.15,
        eps: float = 1e-3,
        generator: torch.Generator | None = None,
    ):
        super().__init__()
        self.n_filters = n_filters
        self.dilation = dilation
        self.residual_scale = residual_scale
        self.eps = eps
        hidden = expansion * n_filters
        self.conv_weight = nn.Parameter(torch.empty(3, n_filters))
        self.linear1 = nn.Linear(n_filters, hidden, bias=False)
        self.linear2 = nn.Linear(hidden, n_filters, bias=False)
        self.activation = nn.GELU(approximate="tanh")
        for weight in (self.conv_weight, self.linear1.weight, self.linear2.weight):
            nn.init.trunc_normal_(weight, std=0.02, generator=generator)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        depthwise = self.conv_weight.t().unsqueeze(1)  # (C, 1, 3)
        h = nn.functional.conv1d(
            x,
            depthwise,
            padding=self.dilation,
            dilation=self.dilation,
            groups=self.n_filters,
        )
        h = nn.functional.group_norm(h.float(), 1, eps=self.eps).type_as(h)
        h = nn.functional.conv1d(h, self.linear1.weight.unsqueeze(-1))
        h = self.activation(h)
        h = nn.functional.conv1d(h, self.linear2.weight.unsqueeze(-1))
        return x + h * self.residual_scale
