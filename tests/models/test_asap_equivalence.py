"""Numerical reference for Cerberus ASAP's RMSNorm stem and log-rate head."""

import pytest
import torch
import torch.nn.functional as F

from cerberus.models.asap import ConvNeXtDCNN


def _reference_log_rates(
    x: torch.Tensor, state: dict[str, torch.Tensor]
) -> torch.Tensor:
    """Compute the default model in evaluation mode using the original linear readout."""
    stem = F.conv1d(
        x,
        state["init_conv.dwconv.weight"],
        state["init_conv.dwconv.bias"],
        padding="same",
    )
    h = stem.transpose(1, 2)
    h = (
        h
        * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)
        * state["init_conv.norm.weight"]
    )
    h = F.gelu(
        F.linear(h, state["init_conv.pwconv1.weight"], state["init_conv.pwconv1.bias"])
    )
    response = h.norm(dim=1, keepdim=True)
    h = (
        h
        + state["init_conv.grn.gamma"]
        * h
        * (response / (response.mean(-1, keepdim=True) + 1e-6))
        + state["init_conv.grn.beta"]
    )
    h = F.linear(h, state["init_conv.pwconv2.weight"], state["init_conv.pwconv2.bias"])
    h = F.max_pool1d(F.pad(stem + h.transpose(1, 2), (1, 0)), 2)

    def conv(block: str, inputs: torch.Tensor, dilation: int = 1) -> torch.Tensor:
        weights = state[f"core.{block}.conv.weight"]
        y = F.conv1d(F.gelu(inputs), weights, padding="same", dilation=dilation)
        prefix = f"core.{block}.bn"
        return F.batch_norm(
            y,
            state[f"{prefix}.running_mean"],
            state[f"{prefix}.running_var"],
            state[f"{prefix}.weight"],
            state[f"{prefix}.bias"],
        )

    for i in range(11):
        residual = conv(f"dconv_blocks.{i}", h, round(1.5**i))
        h = h + conv(f"conv_blocks.{i}", residual)
    pooled = F.avg_pool1d(conv("final_conv", h), 2)
    # The original projection was Linear over channels, before the final Softplus.
    return F.linear(
        pooled.transpose(1, 2),
        state["core.linear_out.weight"].squeeze(-1),
        state["core.linear_out.bias"],
    ).transpose(1, 2)


@torch.no_grad()
def test_convnext_dcnn_equivalence():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = ConvNeXtDCNN(input_len=2048, output_len=2048, output_bin_size=4).eval()
        # At initialization the residual branches and GRN gates are zero.
        for i in range(11):
            model.get_parameter(f"core.conv_blocks.{i}.bn.weight").fill_(0.5)
        model.get_parameter("init_conv.grn.gamma").fill_(0.2)
        x = torch.randn(2, 4, 2048)
        actual = model(x).log_rates
        assert actual.shape == (2, 1, 512)
        torch.testing.assert_close(
            actual, _reference_log_rates(x, model.state_dict()), atol=1e-5, rtol=0
        )


def test_convnext_dcnn_unknown_kwargs():
    with pytest.raises(ValueError, match="Unknown ConvNeXtDCNN arguments"):
        ConvNeXtDCNN(input_len=2048, output_len=2048, output_bin_size=4, filtr0=256)
