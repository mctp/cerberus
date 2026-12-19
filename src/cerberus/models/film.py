"""FiLM conditioning: the task is an input of one shared model.

A multi-task model usually shares a trunk and gives each task an output channel of the heads.
:class:`MultitaskFiLM` is another task structure: one trunk with a single output channel, every
weight of it shared, runs once per task, and a learned task embedding scales and shifts its
residual stream (feature-wise linear modulation, Perez et al. 2018).

- The trunk is any profile + count model of the library, built with one output channel
  (``trunk_cls``, ``trunk_args``).
- The conditioning enters at ``sites``: sub-modules of the trunk, by the path that
  ``named_modules()`` gives them (the paths ``freeze`` and ``pretrained`` use). The output of
  each site becomes ``y * (1 + gamma) + beta`` with one ``(gamma, beta)`` pair per task and
  channel, read from the task embedding by one linear layer per site.
- The output is that of a multi-task model, ``logits`` ``(B, T, L)`` and ``log_counts``
  ``(B, T)``, so the Tn5 bias wrapper, the losses, the metrics and the attribution code
  take it without change.

Example, as a model and as the accessibility branch of a bias-factorized model::

    model_config:
      model_cls: cerberus.models.film.MultitaskFiLM
      model_args:
        trunk_cls: cerberus.models.pomeranian.Pomeranian
        trunk_args: {norm: group}
        sites: [stem.0, stem.1, layers]

    model_config:
      model_cls: cerberus.models.chrombpnet.MultitaskChromBPNet
      model_args:
        accessibility_cls: cerberus.models.film.MultitaskFiLM
        accessibility_args:
          trunk_cls: cerberus.models.pomeranian.Pomeranian
          sites: [stem.0, stem.1, layers]
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from functools import partial
from typing import Any

import torch
from torch import nn

from cerberus.output import ProfileCountOutput
from cerberus.utils import accepts_keyword, resolve_model_class

logger = logging.getLogger(__name__)

_EMBEDDING_STD = 0.1


class MultitaskFiLM(nn.Module):
    """One single-output trunk, run once per task and conditioned on a task embedding.

    Args:
        input_len: Length of the input sequence.
        output_len: Length of the output profile.
        output_bin_size: Output bin size.
        input_channels: Input channel names. Default: ``["A", "C", "G", "T"]``.
        output_channels: Task names, at least two. Output channel ``t`` is task ``t``.
        trunk_cls: The trunk: a class, or its dotted path, of a model that returns
            :class:`~cerberus.output.ProfileCountOutput` and is built from ``input_len``,
            ``output_len``, ``output_bin_size``, ``input_channels`` and ``output_channels``
            (``BPNet``, ``Pomeranian``, ``PomeranianK5``, ``CherimoyaNative``).
        trunk_args: Further arguments of the trunk. The five above are set here, and the
            trunk gets one output channel.
        sites: Where the conditioning enters: paths of sub-modules of the trunk, as in
            ``trunk.named_modules()``. The output of each must be the ``(B, C, L)`` stream
            that the rest of the trunk reads, and each must run once per forward pass. A path
            that names an ``nn.ModuleList`` stands for each of its members. The first site
            to run must take the stream as its one argument.
        embedding_dim: Size of the task embedding.

    At the first site of the forward pass one row per sequence becomes one row per (sequence,
    task): what runs before that site runs once per sequence, and the site and what follows
    once per task. A forward pass therefore costs about ``T`` passes of the trunk from that
    site on, in training, prediction and attribution alike. Later first sites cost less.

    The rows are added to the input of the first site, not to its output, so every module of
    the trunk returns as many rows as it receives. Tools that hook modules rely on that: the
    DeepLIFT rescale rule compares the input and the output of each activation.

    At initialization the linear layers that give ``gamma`` and ``beta`` are zero: every task
    gets the prediction of the unconditioned trunk. The embedding is learned from the tasks
    of the run; a task that was not trained has no row.

    Attributes:
        trunk: The trunk. Its parameters keep the names of the trunk class, so the weights
            of a trained one-task trunk load into it.
        embedding: ``nn.Embedding(T, embedding_dim)``.
        generators: One ``nn.Linear(embedding_dim, 2 * C)`` per site, in forward order.
        sites: The paths of the sites, in forward order.
        tasks: The task names.

    Raises:
        ValueError: If fewer than two tasks are given, a site is not a sub-module of the
            trunk, does not run exactly once or does not return a ``(B, C, L)`` tensor, the
            first site takes more than the stream, or the trunk does not return a
            one-channel :class:`~cerberus.output.ProfileCountOutput`.
    """

    def __init__(
        self,
        input_len: int,
        output_len: int,
        output_bin_size: int = 1,
        input_channels: list[str] | None = None,
        output_channels: list[str] | None = None,
        *,
        trunk_cls: str | type[nn.Module],
        sites: Sequence[str],
        trunk_args: dict[str, Any] | None = None,
        embedding_dim: int = 16,
    ) -> None:
        super().__init__()
        if output_channels is None or len(output_channels) < 2:
            raise ValueError(
                "MultitaskFiLM conditions one trunk on the task and needs at least two "
                f"output_channels; got {output_channels!r}"
            )
        if input_channels is None:
            input_channels = ["A", "C", "G", "T"]
        self.tasks = list(output_channels)

        trunk_class = resolve_model_class(trunk_cls, "trunk_cls")
        trunk_kw: dict[str, Any] = dict(trunk_args or {})
        if accepts_keyword(trunk_class, "predict_total_count"):
            # One channel has one count either way; this is the per-task count head.
            trunk_kw.setdefault("predict_total_count", False)
        trunk_kw.update(
            input_len=input_len,
            output_len=output_len,
            output_bin_size=output_bin_size,
            input_channels=input_channels,
            output_channels=["task"],
        )
        self.trunk = trunk_class(**trunk_kw)

        # One pass of the unconditioned trunk gives the order in which the sites run and
        # the number of channels at each.
        probe = torch.zeros(1, len(input_channels), input_len)
        channels = _probe_sites(self.trunk, _site_paths(self.trunk, sites), probe)
        self.sites = tuple(channels)

        self.embedding = nn.Embedding(len(self.tasks), embedding_dim)
        nn.init.normal_(self.embedding.weight, std=_EMBEDDING_STD)
        self.generators = nn.ModuleList(
            nn.Linear(embedding_dim, 2 * n_channels) for n_channels in channels.values()
        )
        for generator in self.generators:
            assert isinstance(generator, nn.Linear)
            nn.init.zeros_(generator.weight)
            nn.init.zeros_(generator.bias)

        # The trunk is left as its class builds it: the conditioning is a forward hook on
        # each site, and the rows per task are added by a hook on the input of the first.
        # A hook is a method of this module (not a closure), so that a copy of the model
        # conditions on its own embedding.
        modules = dict(self.trunk.named_modules())
        modules[self.sites[0]].register_forward_pre_hook(self._expand)
        for index, site in enumerate(self.sites):
            modules[site].register_forward_hook(partial(self._modulate, index))

        logger.info(
            "MultitaskFiLM initialized: trunk=%s, tasks=%d, sites=%d (first: %s), "
            "embedding_dim=%d, trunk params=%s, conditioning params=%s",
            trunk_class.__name__,
            len(self.tasks),
            len(self.sites),
            self.sites[0],
            embedding_dim,
            f"{sum(p.numel() for p in self.trunk.parameters()):,}",
            f"{sum(p.numel() for m in (self.embedding, self.generators) for p in m.parameters()):,}",
        )

    def modulations(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """``(gamma, beta)`` of every site in forward order, each ``(T, C)``."""
        return [self._modulation(index) for index in range(len(self.generators))]

    def _modulation(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        gamma, beta = self.generators[index](self.embedding.weight).chunk(2, dim=-1)
        return gamma, beta

    def _expand(
        self, _module: nn.Module, args: tuple[torch.Tensor]
    ) -> tuple[torch.Tensor]:
        """Forward pre-hook of the first site: each row of its input, once per task.

        Rows are ordered (sequence, task) from here to the output of the trunk.
        """
        (stream,) = args
        return (stream.repeat_interleave(len(self.tasks), dim=0),)

    def _modulate(
        self, index: int, _module: nn.Module, _args: Any, output: torch.Tensor
    ) -> torch.Tensor:
        """Forward hook of site ``index``: ``y * (1 + gamma) + beta``, by the task of the row."""
        gamma, beta = self._modulation(index)
        stream = output.unflatten(0, (-1, len(self.tasks)))
        stream = stream * (1 + gamma)[None, :, :, None] + beta[None, :, :, None]
        return stream.flatten(0, 1)

    def forward(self, x: torch.Tensor) -> ProfileCountOutput:
        output = self.trunk(x)  # one channel, one row per (sequence, task)
        rows = (-1, len(self.tasks))
        return ProfileCountOutput(
            logits=output.logits.unflatten(0, rows).squeeze(2),
            log_counts=output.log_counts.unflatten(0, rows).squeeze(2),
        )


def _site_paths(trunk: nn.Module, sites: Sequence[str]) -> list[str]:
    """The sub-module paths that ``sites`` name, a ``ModuleList`` given as its members."""
    if isinstance(sites, str) or not sites:
        raise ValueError(f"sites must be a list of sub-module paths, got {sites!r}")
    modules = dict(trunk.named_modules())
    paths: list[str] = []
    for site in sites:
        module = modules.get(site) if site else None
        if module is None:
            raise ValueError(
                f"{type(trunk).__name__} has no sub-module {site!r}. Its sub-modules are "
                f"{[name for name, _ in trunk.named_children()]}, and theirs by a dotted "
                f"path (named_modules())"
            )
        if isinstance(module, nn.ModuleList):
            paths += [f"{site}.{member}" for member in range(len(module))]
        else:
            paths.append(site)
    repeated = sorted({path for path in paths if paths.count(path) > 1})
    if repeated:
        raise ValueError(f"sites name {repeated} more than once")
    nested = [(a, b) for a in paths for b in paths if b.startswith(a + ".")]
    if nested:
        raise ValueError(
            f"Site {nested[0][0]!r} contains site {nested[0][1]!r}: the output of the "
            f"inner one would be conditioned twice in a row"
        )
    return paths


def _probe_sites(
    trunk: nn.Module, paths: Sequence[str], probe: torch.Tensor
) -> dict[str, int]:
    """Run the trunk once on ``probe`` and return ``{site: channels}`` in forward order.

    Checks what :class:`MultitaskFiLM` relies on: every site runs once and returns a
    ``(B, C, L)`` tensor, the first one takes the stream as its one argument, and the trunk
    returns a one-channel :class:`~cerberus.output.ProfileCountOutput`.
    """
    seen: list[tuple[str, tuple[Any, ...], Any]] = []
    modules = dict(trunk.named_modules())
    handles = [
        modules[path].register_forward_hook(
            lambda _module, args, output, path=path: seen.append((path, args, output))
        )
        for path in paths
    ]
    was_training = trunk.training
    trunk.eval()  # no dropout, and no update of batch statistics
    try:
        with torch.no_grad():
            output = trunk(probe)
    finally:
        for handle in handles:
            handle.remove()
        trunk.train(was_training)

    name = type(trunk).__name__
    if not (
        isinstance(output, ProfileCountOutput)
        and tuple(output.logits.shape[:2]) == (1, 1)
        and tuple(output.log_counts.shape) == (1, 1)
    ):
        raise ValueError(
            f"MultitaskFiLM needs a trunk that returns a one-channel ProfileCountOutput; "
            f"{name} returned {type(output).__name__}"
        )
    channels: dict[str, int] = {}
    for path, arguments, value in seen:
        if path in channels:
            raise ValueError(
                f"Site {path!r} of {name} runs more than once in a forward pass"
            )
        if not (isinstance(value, torch.Tensor) and value.ndim == 3):
            shape = tuple(value.shape) if isinstance(value, torch.Tensor) else None
            raise ValueError(
                f"Site {path!r} of {name} must return the (B, C, L) stream; it returned "
                f"{type(value).__name__}{'' if shape is None else f' of shape {shape}'}"
            )
        if not channels and not (
            len(arguments) == 1 and isinstance(arguments[0], torch.Tensor)
        ):
            raise ValueError(
                f"Site {path!r} of {name} is the first to run and must take the stream "
                f"as its one argument (the rows per task are added to it); it takes "
                f"{[type(argument).__name__ for argument in arguments]}"
            )
        channels[path] = value.shape[1]
    missing = [path for path in paths if path not in channels]
    if missing:
        raise ValueError(f"Sites {missing} of {name} do not run in its forward pass")
    return channels
