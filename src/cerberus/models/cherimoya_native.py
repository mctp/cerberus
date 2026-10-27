"""Native PyTorch reimplementation of the Cherimoya architecture."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from torch import nn

from cerberus.layers import CheriBlock
from cerberus.output import ProfileCountOutput

logger = logging.getLogger(__name__)

# Upstream Kendall loss weights live on the model; Cerberus keeps them on the
# loss (``UncertaintyWeightedLoss``), so they are not model parameters here.
_UPSTREAM_LOSS_WEIGHT_KEYS = ("lw0", "lw1")


class CherimoyaNative(nn.Module):
    """Cherimoya's architecture built from Cerberus components.

    Structure (upstream defaults):
    - Stem: Conv1d(4 -> n_filters, kernel 21, same padding) + tanh GELU
    - Body: ``n_layers`` :class:`~cerberus.layers.CheriBlock` units with
      dilations ``1, 2, 4, ..., 2**(n_layers - 1)``
    - Profile head: Conv1d(n_filters -> n_outputs, kernel 75, same padding),
      symmetrically trimmed to ``output_len``
    - Count head: mean of the trimmed trunk features, then Linear to one
      ``log(total + 1)`` prediction per output channel

    Parameter names, shapes and the seeded initialization order match
    upstream ``cherimoya.Cherimoya`` with unstranded signal groups and no
    control tracks, so ``random_state`` reproduces the upstream initial
    weights and :meth:`from_upstream_checkpoint` loads trained upstream
    weights. The training recipe (learned loss weights, Muon/AdamW, EMA,
    warmup-cosine schedule, count-Pearson selection) is not part of the
    model; each piece is a separate Cerberus training option.

    Args:
        input_len: Input length. Default: 2114.
        output_len: Output length; ``input_len - output_len`` must be even.
            Default: 1000.
        output_bin_size: Must be 1.
        input_channels: Must be ``["A", "C", "G", "T"]``.
        output_channels: One unstranded channel per name.
        n_filters: Trunk width. Default: 128.
        n_layers: Number of Cheri blocks. Default: 9.
        expansion: MLP width multiplier in each block. Default: 2.
        residual_scale: Fixed residual scale in each block. Default: 0.15.
        random_state: Seed for a local generator used for every weight draw.
    """

    def __init__(
        self,
        input_len: int = 2114,
        output_len: int = 1000,
        output_bin_size: int = 1,
        input_channels: list[str] | None = None,
        output_channels: list[str] | None = None,
        n_filters: int = 128,
        n_layers: int = 9,
        expansion: int = 2,
        residual_scale: float = 0.15,
        random_state: int | None = None,
    ) -> None:
        super().__init__()
        self.input_channels = list(input_channels or ["A", "C", "G", "T"])
        self.output_channels = list(output_channels or ["signal"])
        if self.input_channels != ["A", "C", "G", "T"]:
            raise ValueError("CherimoyaNative requires DNA-only A,C,G,T input channels")
        if output_bin_size != 1:
            raise ValueError("CherimoyaNative requires output_bin_size=1")
        if output_len <= 0 or input_len < output_len or (input_len - output_len) % 2:
            raise ValueError(
                "CherimoyaNative requires a positive output_len and symmetric trimming"
            )
        self.input_len = input_len
        self.output_len = output_len
        self.output_bin_size = output_bin_size
        self.trimming = (input_len - output_len) // 2
        n_outputs = len(self.output_channels)

        generator = (
            None if random_state is None else torch.Generator().manual_seed(random_state)
        )
        self.iconv = nn.Conv1d(4, n_filters, kernel_size=21, padding=10)
        self.igelu = nn.GELU(approximate="tanh")
        # Blocks draw their weights before the stem and heads, as upstream does.
        self.blocks = nn.ModuleList(
            [
                CheriBlock(
                    n_filters,
                    2**i,
                    expansion=expansion,
                    residual_scale=residual_scale,
                    generator=generator,
                )
                for i in range(n_layers)
            ]
        )
        self.fconv = nn.Conv1d(n_filters, n_outputs, kernel_size=75, padding=37)
        self.linear = nn.Linear(n_filters, n_outputs)
        for layer in (self.iconv, self.fconv, self.linear):
            nn.init.trunc_normal_(layer.weight, std=0.02, generator=generator)
        for layer in (self.iconv, self.fconv, self.linear):
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    @classmethod
    def from_upstream_checkpoint(
        cls,
        path: str | Path,
        output_channels: list[str],
        input_len: int = 2114,
        output_len: int = 1000,
    ) -> CherimoyaNative:
        """Build a model from an upstream ``Cherimoya.save`` checkpoint.

        Reads the checkpoint with ``torch.load(weights_only=True)``; the
        upstream package is not required. The upstream loss weights
        (``lw0``/``lw1``) are dropped. Checkpoints with control tracks or
        stranded signal groups are rejected.
        """
        payload = torch.load(path, map_location="cpu", weights_only=True)
        config = payload["config"]
        if (
            list(config["signal_groups"]) != [1] * len(output_channels)
            or config["n_control_tracks"] != 0
            or config["trimming"] != (input_len - output_len) // 2
        ):
            raise ValueError(
                "Checkpoint signal groups, controls or trimming differ from the model"
            )
        model = cls(
            input_len=input_len,
            output_len=output_len,
            output_channels=output_channels,
            n_filters=config["n_filters"],
            n_layers=config["n_layers"],
            expansion=config["expansion"],
            residual_scale=config["residual_scale"],
        )
        state = {
            k: v
            for k, v in payload["state_dict"].items()
            if k not in _UPSTREAM_LOSS_WEIGHT_KEYS
        }
        model.load_state_dict(state)
        logger.info("Loaded upstream Cherimoya checkpoint into native model: %s", path)
        return model

    def forward(self, x: torch.Tensor) -> ProfileCountOutput:
        if x.shape[-1] != self.input_len:
            raise ValueError(
                f"Expected input length {self.input_len}, got {x.shape[-1]}"
            )
        h = self.igelu(self.iconv(x))
        for block in self.blocks:
            h = block(h)
        start, end = self.trimming, x.shape[-1] - self.trimming
        logits = self.fconv(h)[:, :, start:end]
        log_counts = self.linear(h[:, :, start:end].float().mean(dim=2))
        return ProfileCountOutput(logits=logits, log_counts=log_counts)
