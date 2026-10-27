"""Optimizer routing and learning-rate schedules not covered by timm.

``build_optimizer`` keeps timm's factory for the standard optimizers and
adds two capabilities:

- ``optimizer="muon_adamw"`` routes the 2-D weights of ``nn.Linear``
  modules to ``torch.optim.Muon`` and every other trainable model parameter
  to ``torch.optim.AdamW`` (the upstream Cherimoya split).
- Trainable loss parameters (e.g. :class:`~cerberus.loss.UncertaintyWeightedLoss`
  scales) get their own SGD optimizer, independent of the model optimizer.

Several optimizers are stepped as one :class:`CompositeOptimizer` so that
Lightning's automatic optimization, gradient clipping and LR schedulers
work unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, MutableMapping, Sequence
from typing import Any

import torch
from timm.optim._optim_factory import create_optimizer_v2
from torch import nn
from torch.optim.lr_scheduler import LambdaLR

from cerberus.config import TrainConfig

_MUON_OPTIONS = frozenset(
    {"muon_lr", "muon_weight_decay", "muon_momentum", "muon_exclude"}
)
_LOSS_OPTIONS = frozenset({"loss_lr", "loss_momentum", "loss_weight_decay"})


class _RoutedState(MutableMapping):
    """Per-parameter state that reads and writes the owning optimizer's state."""

    def __init__(self, optimizers: Sequence[torch.optim.Optimizer]) -> None:
        self._optimizers = optimizers

    def _owner(self, param: Any) -> torch.optim.Optimizer:
        for optimizer in self._optimizers:
            for group in optimizer.param_groups:
                if any(param is p for p in group["params"]):
                    return optimizer
        raise KeyError(param)

    def __getitem__(self, param: Any) -> Any:
        return self._owner(param).state[param]

    def __setitem__(self, param: Any, value: Any) -> None:
        self._owner(param).state[param] = value

    def __delitem__(self, param: Any) -> None:
        del self._owner(param).state[param]

    def __iter__(self) -> Iterator[Any]:
        for optimizer in self._optimizers:
            yield from optimizer.state

    def __len__(self) -> int:
        return sum(len(optimizer.state) for optimizer in self._optimizers)


class CompositeOptimizer(torch.optim.Optimizer):
    """Step several optimizers, each owning a disjoint set of parameters, as one.

    ``param_groups`` is the concatenation of the children's groups (the same
    dictionaries), so LR schedulers and LR monitors act on every child.
    ``step`` evaluates the closure once, then steps each child in order.
    """

    def __init__(self, optimizers: Sequence[torch.optim.Optimizer]) -> None:
        if not optimizers:
            raise ValueError("CompositeOptimizer needs at least one optimizer")
        params = [
            p for optimizer in optimizers for g in optimizer.param_groups for p in g["params"]
        ]
        if len({id(p) for p in params}) != len(params):
            raise ValueError("A parameter is assigned to more than one optimizer")
        super().__init__(params, defaults={})
        self.optimizers = list(optimizers)
        self._sync_groups()

    def _sync_groups(self) -> None:
        self.param_groups = [g for optimizer in self.optimizers for g in optimizer.param_groups]
        self.state = _RoutedState(self.optimizers)  # type: ignore[assignment]

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        if hasattr(self, "optimizers"):
            raise NotImplementedError("Add parameter groups to a child optimizer")
        super().add_param_group(param_group)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)

    def step(self, closure: Any = None) -> Any:  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for optimizer in self.optimizers:
            optimizer.step()
        return loss

    def state_dict(self) -> dict[str, Any]:  # type: ignore[override]
        return {"optimizers": [optimizer.state_dict() for optimizer in self.optimizers]}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:  # type: ignore[override]
        states = state_dict["optimizers"]
        if len(states) != len(self.optimizers):
            raise ValueError("Saved state has a different number of optimizers")
        for optimizer, state in zip(self.optimizers, states, strict=True):
            optimizer.load_state_dict(state)
        # Loading replaces the children's group dictionaries.
        self._sync_groups()


def split_muon_parameters(
    model: nn.Module, exclude: Sequence[str] = ()
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split trainable parameters into Muon matrices and the rest.

    Muon receives the weight of every ``nn.Linear`` module except those in
    ``exclude`` (exact module names, including their submodules; list output
    heads here). Everything else, including convolution weights, biases and
    raw parameters, goes to the second list. Frozen parameters are skipped.
    """
    model = getattr(model, "_orig_mod", model)
    modules = dict(model.named_modules())
    unknown = [name for name in exclude if name not in modules]
    if unknown:
        raise ValueError(f"muon_exclude names no module: {unknown}")

    def excluded(name: str) -> bool:
        return any(name == e or name.startswith(e + ".") for e in exclude)

    matrices = {
        id(module.weight)
        for name, module in modules.items()
        if isinstance(module, nn.Linear) and not excluded(name)
    }
    muon, other = [], []
    for param in model.parameters():
        if param.requires_grad:
            (muon if id(param) in matrices else other).append(param)
    return muon, other


def build_optimizer(
    model: nn.Module, criterion: object, train_config: TrainConfig
) -> torch.optim.Optimizer:
    """Build the optimizer for ``model`` and any trainable loss parameters.

    ``train_config.optimizer_args`` holds the options that do not fit the
    shared fields:

    - ``muon_adamw``: ``muon_lr`` and ``muon_weight_decay`` (required),
      ``muon_momentum`` (default 0.95) and ``muon_exclude`` (module names
      kept on AdamW). AdamW uses ``learning_rate``, ``weight_decay`` and
      ``adam_eps``.
    - Loss parameters, any optimizer: ``loss_lr`` (default 1e-3),
      ``loss_momentum`` (default 0.9) and ``loss_weight_decay`` (default 0),
      for SGD; these defaults are upstream Cherimoya's.

    Param groups are named ``"muon"``, ``"adamw"`` and ``"loss_weights"``
    where these optimizers are used.
    """
    options = dict(train_config.optimizer_args)
    name = train_config.optimizer.lower()
    allowed = _LOSS_OPTIONS | (_MUON_OPTIONS if name == "muon_adamw" else frozenset())
    unknown = sorted(set(options) - allowed)
    if unknown:
        raise ValueError(f"Unsupported optimizer_args for {name!r}: {unknown}")
    loss_params = (
        [p for p in criterion.parameters() if p.requires_grad]
        if isinstance(criterion, nn.Module)
        else []
    )

    optimizers: list[torch.optim.Optimizer]
    if name == "muon_adamw":
        missing = [k for k in ("muon_lr", "muon_weight_decay") if k not in options]
        if missing:
            raise ValueError(f"muon_adamw requires optimizer_args {missing}")
        matrices, other = split_muon_parameters(model, options.get("muon_exclude", ()))
        if not matrices:
            raise ValueError("muon_adamw found no nn.Linear weights to route to Muon")
        optimizers = [
            torch.optim.Muon(
                [{"params": matrices, "name": "muon"}],
                lr=options["muon_lr"],
                weight_decay=options["muon_weight_decay"],
                momentum=options.get("muon_momentum", 0.95),
            ),
            torch.optim.AdamW(
                [{"params": other, "name": "adamw"}],
                lr=train_config.learning_rate,
                weight_decay=train_config.weight_decay,
                eps=train_config.adam_eps,
            ),
        ]
    else:
        optimizers = [
            create_optimizer_v2(
                model,
                opt=train_config.optimizer,
                lr=train_config.learning_rate,
                weight_decay=train_config.weight_decay,
                filter_bias_and_bn=train_config.filter_bias_and_bn,
                eps=train_config.adam_eps,
            )
        ]
    if loss_params:
        optimizers.append(
            torch.optim.SGD(
                [{"params": loss_params, "name": "loss_weights"}],
                lr=options.get("loss_lr", 1e-3),
                momentum=options.get("loss_momentum", 0.9),
                weight_decay=options.get("loss_weight_decay", 0.0),
            )
        )
    return optimizers[0] if len(optimizers) == 1 else CompositeOptimizer(optimizers)


def warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    steps_per_epoch: int,
    max_epochs: int,
    warmup_epochs: float = 0.0,
    start_factor: float = 0.01,
    min_lr: float = 0.0,
    constant_groups: Sequence[str] = (),
) -> LambdaLR:
    """Per-step linear warmup followed by cosine decay, per param group.

    Each group warms up linearly from ``start_factor`` times its initial LR
    over ``warmup_epochs`` epochs, then decays along a half cosine to the
    absolute ``min_lr`` over the remaining epochs (at least one).
    Groups named in ``constant_groups`` stay at their initial LR after
    warmup. This is the closed form of upstream Cherimoya's
    ``LinearLR -> CosineAnnealingLR`` (``ConstantLR`` for the loss weights).
    """
    if not 0 < start_factor <= 1:
        raise ValueError("start_factor must be in (0, 1]")
    names = {g.get("name") for g in optimizer.param_groups}
    unknown = sorted(set(constant_groups) - names)
    if unknown:
        raise ValueError(f"constant_groups names no param group: {unknown}")
    warmup = round(steps_per_epoch * warmup_epochs)
    decay = steps_per_epoch * max(1, max_epochs - warmup_epochs)

    def schedule(group: dict[str, Any]):
        floor = min_lr / group["lr"]
        constant = group.get("name") in constant_groups

        def factor(step: int) -> float:
            if step < warmup:
                return start_factor + (1.0 - start_factor) * step / warmup
            if constant:
                return 1.0
            progress = (step - warmup) / decay
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

        return factor

    return LambdaLR(optimizer, [schedule(g) for g in optimizer.param_groups])
