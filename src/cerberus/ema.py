"""Exponential moving average of the trained weights, as a Lightning callback."""

from __future__ import annotations

import logging
from typing import Any

import pytorch_lightning as pl
import torch
from pytorch_lightning.trainer.states import TrainerFn

logger = logging.getLogger(__name__)


class ExponentialMovingAverage(pl.Callback):
    """Validate, checkpoint and finish training with averaged weights.

    After every training batch, each trainable floating-point parameter of
    the LightningModule (model and trainable loss parameters) updates
    ``shadow = decay * shadow + (1 - decay) * parameter``. The shadow starts
    at the initial weights and has no bias correction, as in upstream
    Cherimoya.

    The shadow weights are swapped in when validation starts during fitting
    and stay in place through checkpointing; the training weights return
    before the next training batch. Checkpoints selected by
    ``ModelCheckpoint`` and the exported ``model.pt`` therefore hold the
    averaged weights, and so does the module when ``fit`` ends. The
    callback state (shadow and saved training weights) is checkpointed for
    resumption.

    Args:
        decay: Averaging factor in (0, 1). Default: 0.999 (upstream).
    """

    def __init__(self, decay: float = 0.999) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError("EMA decay must be in (0, 1)")
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {}
        self.backup: dict[str, torch.Tensor] = {}

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.accumulate_grad_batches != 1:
            raise ValueError("ExponentialMovingAverage updates once per batch; "
                             "gradient accumulation is not supported")
        params = dict(pl_module.named_parameters())
        if self.shadow:  # Restored from a checkpoint.
            self.shadow = {k: v.to(params[k].device) for k, v in self.shadow.items()}
            self.backup = {k: v.to(params[k].device) for k, v in self.backup.items()}
        else:
            self.shadow = {
                name: p.detach().clone()
                for name, p in params.items()
                if p.requires_grad and p.is_floating_point()
            }
        logger.info(
            "EMA (decay %s) tracks %d parameter tensors", self.decay, len(self.shadow)
        )

    @torch.no_grad()
    def on_train_batch_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, batch: Any, batch_idx: int
    ) -> None:
        if self.backup:
            params = dict(pl_module.named_parameters())
            for name, value in self.backup.items():
                params[name].copy_(value)
            self.backup = {}

    @torch.no_grad()
    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        params = dict(pl_module.named_parameters())
        for name, shadow in self.shadow.items():
            shadow.mul_(self.decay).add_(params[name].detach(), alpha=1.0 - self.decay)

    def on_validation_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        if trainer.state.fn == TrainerFn.FITTING:
            self._apply_shadow(pl_module)

    def on_fit_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._apply_shadow(pl_module)

    @torch.no_grad()
    def _apply_shadow(self, pl_module: pl.LightningModule) -> None:
        if self.backup:  # Already applied.
            return
        params = dict(pl_module.named_parameters())
        for name, shadow in self.shadow.items():
            self.backup[name] = params[name].detach().clone()
            params[name].copy_(shadow)

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "shadow": self.shadow, "backup": self.backup}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict["decay"] != self.decay:
            raise ValueError("Checkpoint EMA decay differs from the configured decay")
        self.shadow = dict(state_dict["shadow"])
        self.backup = dict(state_dict["backup"])
