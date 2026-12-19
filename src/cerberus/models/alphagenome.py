"""AlphaGenome 1 fine-tuning: the pretrained trunk with a per-task count head.

The trunk comes from the ``alphagenome-pytorch`` port of AlphaGenome 1
(``pip install cerberus[alphagenome]``); the architecture is imported, not
re-implemented. Only the path to the 128 bp embeddings is kept: sequence
encoder, organism embedding, the 9-block Transformer tower (with its pair
updates) and the 128 bp output embedder. The 1 bp decoder, the pair output
embedder and the released assay heads are dropped, as in the JAX fine-tuning
runs this replaces.

Readout: the 128 bp embeddings, ``(B, L / 128, 3072)``, are flattened bin-major
and mapped by one linear layer to one value per task, plus a fixed per-task
``offset``. With natural-log1p count targets the prediction is the per-task log
count.

Precision is a property of the trunk, set by ``precision``:

* ``"bf16"`` (default): parameters float32, computation and the embeddings
  bfloat16 (``params=float32,compute=bfloat16,output=bfloat16``). This is
  AlphaGenome's own policy and the one every earlier AlphaGenome result in this
  project used.
* ``"fp32"``: float32 throughout.

The head always runs in float32 on the embeddings cast to float32, whatever
the trunk precision. Running the module under an outer ``torch.autocast``
(Lightning ``bf16-mixed``) would also put the head in bfloat16; keep the
trainer at ``32-true`` to reproduce the policy above.

Pretrained RMS batch-norm statistics are buffers and stay fixed in training;
their scale and offset are trainable. The port has no dropout, so ``train()``
and ``eval()`` compute the same function.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn

from cerberus.output import LogCountOutput

logger = logging.getLogger(__name__)

#: Version of ``alphagenome-pytorch`` this wrapper was written and tested against.
SUPPORTED_PORT_VERSION = "0.3.1"
#: Width of the 128 bp embeddings.
EMBEDDING_DIM = 3072
#: Input lengths must be a multiple of the pair-activation resolution.
INPUT_MULTIPLE = 2048
PRECISIONS = ("bf16", "fp32")
#: The only input the pretrained encoder reads: one-hot DNA in this order.
DNA_CHANNELS = ["A", "C", "G", "T"]

_RETAINED = ("encoder", "organism_embed", "tower", "embedder_128bp")


def _port():
    try:
        import alphagenome_pytorch  # pyright: ignore[reportMissingImports]
        import alphagenome_pytorch.config as port_config  # pyright: ignore[reportMissingImports]
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError(
            "AlphaGenomeFinetune needs the alphagenome-pytorch package: "
            "pip install 'cerberus[alphagenome]'"
        ) from error
    return alphagenome_pytorch, port_config.DtypePolicy


def dtype_policy(precision: str):
    """The port's ``DtypePolicy`` for ``precision`` (``"bf16"`` or ``"fp32"``)."""
    _, policy = _port()
    if precision == "bf16":
        return policy.mixed_precision()
    if precision == "fp32":
        return policy.full_float32()
    raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")


class AlphaGenomeFinetune(nn.Module):
    """AlphaGenome 1 trunk (128 bp path) with a linear per-task head.

    The first five arguments are the ones every cerberus model takes, so the
    class can be named in ``ModelConfig.model_cls`` and built by
    :func:`~cerberus.module.instantiate_model`.

    Args:
        input_len: Input length in bp; a positive multiple of 2048.
        output_len: Accepted for the cerberus model interface and stored. The
            output is one value per task, so it does not change the model.
        output_bin_size: As ``output_len``: stored, does not change the model.
        input_channels: Must be ``["A", "C", "G", "T"]`` (the default). The
            pretrained encoder reads one-hot DNA only, so extra input tracks
            are rejected.
        output_channels: One output per name.
        weights: Released weights (``.safetensors`` or ``.pth``) for the full
            port model, e.g. ``model_fold_1.safetensors``. ``None`` keeps the
            random initialization (tests only).
        precision: Trunk precision, ``"bf16"`` or ``"fp32"`` (module docstring).
        organism_index: 0 for human, 1 for mouse.
        gradient_checkpointing: Recompute encoder and Transformer blocks in the
            backward pass to save memory.

    Input: one-hot DNA ``(B, 4, input_len)`` in A, C, G, T order.
    Output: :class:`~cerberus.output.LogCountOutput` (a
    :class:`~cerberus.output.PeakRegressionOutput` whose values are log counts)
    with ``predictions`` ``(B, len(output_channels))`` in float32.
    """

    offset: torch.Tensor
    policy: Any  # alphagenome_pytorch.config.DtypePolicy

    def __init__(
        self,
        input_len: int = 2048,
        output_len: int = 1,
        output_bin_size: int = 1,
        input_channels: list[str] | None = None,
        output_channels: list[str] | None = None,
        weights: str | Path | None = None,
        precision: str = "bf16",
        organism_index: int = 0,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if input_len <= 0 or input_len % INPUT_MULTIPLE:
            raise ValueError(f"input_len must be a positive multiple of {INPUT_MULTIPLE}, got {input_len}")
        input_channels = list(input_channels or DNA_CHANNELS)
        if input_channels != DNA_CHANNELS:
            raise ValueError(f"input_channels must be {DNA_CHANNELS} (one-hot DNA only), got {input_channels}")
        if organism_index not in (0, 1):
            raise ValueError(f"organism_index must be 0 (human) or 1 (mouse), got {organism_index}")
        port, _ = _port()
        policy = dtype_policy(precision)
        version = getattr(port, "__version__", None)
        if version is not None and version != SUPPORTED_PORT_VERSION:
            logger.warning("alphagenome-pytorch %s is installed; this wrapper was tested with %s",
                           version, SUPPORTED_PORT_VERSION)
        if weights is None:
            logger.debug("AlphaGenome trunk left at random initialization")
            full = port.AlphaGenome(dtype_policy=policy)
        else:
            logger.info("Loading AlphaGenome weights from %s (precision %s)", weights, precision)
            full = port.AlphaGenome.from_pretrained(str(weights), dtype_policy=policy)

        self.input_channels = input_channels
        self.output_channels = list(output_channels or ["signal"])
        self.input_len = int(input_len)
        self.output_len = int(output_len)
        self.output_bin_size = int(output_bin_size)
        self.n_bins = self.input_len // 128
        self.precision = precision
        self.organism_index = int(organism_index)
        self.policy = policy
        self.weights = None if weights is None else str(weights)

        # The retained path (``_RETAINED``); the rest of ``full`` is dropped.
        self.encoder: nn.Module = full.encoder
        self.organism_embed: nn.Module = full.organism_embed
        self.tower: nn.Module = full.tower
        self.embedder_128bp: nn.Module = full.embedder_128bp
        del full
        # The port's own switch (plain attributes, not submodules).
        object.__setattr__(self.encoder, "gradient_checkpointing", gradient_checkpointing)
        object.__setattr__(self.tower, "gradient_checkpointing", gradient_checkpointing)

        self.head = nn.Linear(self.n_bins * EMBEDDING_DIM, len(self.output_channels))
        self.register_buffer("offset", torch.zeros(len(self.output_channels)))

    @property
    def compute_dtype(self) -> torch.dtype:
        """Dtype of the trunk's arithmetic (recorded with results)."""
        return self.policy.compute_dtype

    def trunk_parameters(self) -> list[nn.Parameter]:
        """Parameters of the retained AlphaGenome path (everything but the head)."""
        return [p for name in _RETAINED for p in getattr(self, name).parameters()]

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """128 bp embeddings ``(B, L / 128, 3072)`` in the policy's output dtype.

        Mirrors ``alphagenome_pytorch.AlphaGenome._compute_embeddings_ncl`` up
        to the 128 bp output embedder, without the pair output embedder. As in
        the port's ``predict`` (0.3.1) and ``encode`` (later releases), bfloat16
        compute is the policy's explicit casts inside ``torch.autocast``; the
        port's layers do not cast float32 weights themselves.
        """
        if x.ndim != 3 or x.shape[1] != 4:
            raise ValueError(f"Expected one-hot input (B, 4, L), got {tuple(x.shape)}")
        if x.shape[2] != self.input_len:
            raise ValueError(f"Expected input length {self.input_len}, got {x.shape[2]}")
        organism = torch.full((x.shape[0],), self.organism_index, dtype=torch.long, device=x.device)
        compute = self.policy.compute_dtype
        with torch.autocast(device_type=x.device.type, dtype=compute, enabled=compute != torch.float32):
            dna = self.policy.cast_to_compute(x.transpose(1, 2))  # the port's encoder takes (B, L, 4)
            trunk, _ = self.encoder(dna)
            trunk = trunk.transpose(1, 2) + self.organism_embed(organism).unsqueeze(1)
            trunk, _ = self.tower(trunk, compute_dtype=compute)
            embeddings = self.embedder_128bp(trunk.transpose(1, 2), organism, channels_last=False)
        return self.policy.cast_to_output(embeddings).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> LogCountOutput:
        embeddings = self.embed(x).float().reshape(x.shape[0], -1)
        return LogCountOutput(predictions=self.head(embeddings) + self.offset)
