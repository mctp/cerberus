"""Pydantic V2 configuration schemas for Cerberus.

All configuration types are frozen ``BaseModel`` classes with ``extra="forbid"``.
Fields are accessed via attribute access (``config.key``).  Mutations produce
new instances via ``config.model_copy(update={...})``.

The top-level ``CerberusConfig`` aggregates all sections and performs
cross-validation (padded_size vs input_len, channel matching) at
construction time.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class GenomeConfig(BaseModel):
    """Configuration for the genome assembly.

    Attributes:
        name: Name of the genome assembly (e.g. ``'hg38'``).
        fasta_path: Path to the FASTA file.
        exclude_intervals: Mapping of names to BED files of regions to exclude.
        allowed_chroms: Chromosome names to include.
        chrom_sizes: Mapping of chromosome names to their lengths in bp.
            Must contain exactly the chromosomes listed in ``allowed_chroms``.
        fold_type: Strategy for creating folds — ``'chrom_partition'`` (whole
            chromosomes split into ``k`` size-balanced folds) or
            ``'bed_partition'`` (region-level folds read from a BED file).
        fold_args: Arguments for the fold strategy.
            ``'chrom_partition'``: ``k`` (int), ``test_fold`` (int | None),
            ``val_fold`` (int | None).
            ``'bed_partition'``: ``k`` (int), ``path`` (str — a 4-column
            ``(chrom, start, end, fold_id)`` BED, optionally gzipped;
            ``fold_id`` may be an int or a ``fold<N>`` label), plus the same
            ``test_fold`` / ``val_fold``.  ``cerberus.fold_bed_path('human' |
            'mouse')`` returns packaged Borzoi 8-fold definitions.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    fasta_path: Path
    exclude_intervals: dict[str, Path]
    allowed_chroms: list[str]
    chrom_sizes: dict[str, int]
    fold_type: str
    fold_args: dict[str, Any]

    @model_validator(mode="after")
    def check_chrom_sizes_complete(self) -> GenomeConfig:
        """Every allowed_chrom must have an entry in chrom_sizes."""
        missing = set(self.allowed_chroms) - set(self.chrom_sizes)
        if missing:
            raise ValueError(
                f"chrom_sizes missing entries for allowed_chroms: {missing}"
            )
        return self


class SamplerConfig(BaseModel):
    """Configuration for data samplers.

    Attributes:
        sampler_type: Sampler kind — ``'interval'``, ``'sliding_window'``,
            ``'random'``, ``'complexity_matched'``, ``'peak'``, or
            ``'negative_peak'``.
        padded_size: Length of intervals yielded by the sampler (after
            padding/centering).
        sampler_args: Sampler-specific keyword arguments (schema depends on
            ``sampler_type``).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    sampler_type: str
    padded_size: int = Field(gt=0)
    sampler_args: dict[str, Any]


class DataConfig(BaseModel):
    """Configuration for input/output data handling.

    Attributes:
        inputs: Mapping of input channel names to bigWig file paths.
        targets: Mapping of target channel names to bigWig file paths.
        input_len: Length of the input sequence window in bp.
        output_len: Length of the output signal window in bp.
        max_jitter: Maximum random shift applied to the interval center
            during training.
        output_bin_size: Bin size for signal aggregation (1 = raw signal).
        encoding: DNA encoding strategy (e.g. ``'ACGT'``).
        log_transform: Whether to apply ``log(x + 1)`` to signal.
        reverse_complement: Whether to apply reverse-complement augmentation.
        reverse_complement_mode: ``"random"`` samples one orientation per
            region and epoch; ``"paired"`` presents explicit forward and
            reverse-complement examples for every training region.
        reverse_complement_input_channel_pairs: Input signal channel name pairs
            to swap after reverse-complementing, e.g. ``[("plus", "minus")]``.
            Indices are resolved after DNA sequence channels.
        reverse_complement_target_channel_pairs: Target channel name pairs
            to swap after reverse-complementing, e.g. ``[("plus", "minus")]``.
        use_sequence: Whether to include one-hot sequence as input.
        target_scale: Multiplicative scaling factor applied to targets.
        target_fit: Completion record for normalized tracks, including any fit split.
        target_fit_id: Identity of the normalization that produced these targets.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    inputs: dict[str, Path]
    targets: dict[str, Path]
    input_len: int = Field(gt=0)
    output_len: int = Field(gt=0)
    max_jitter: int = Field(ge=0)
    output_bin_size: int = Field(gt=0)
    encoding: str
    log_transform: bool
    reverse_complement: bool
    reverse_complement_mode: Literal["random", "paired"] = "random"
    reverse_complement_input_channel_pairs: list[tuple[str, str]] = Field(
        default_factory=list
    )
    reverse_complement_target_channel_pairs: list[tuple[str, str]] = Field(
        default_factory=list
    )
    use_sequence: bool
    target_scale: float = Field(gt=0)
    target_fit: Path | None = None
    target_fit_id: str | None = None

    def validate_target_fit(
        self, genome: GenomeConfig, split: tuple[int, int] | None
    ) -> None:
        """Require a completed normalization and, for train fits, the same split."""
        if self.target_fit is None:
            return
        try:
            meta = json.loads(self.target_fit.read_text())
        except FileNotFoundError:
            raise ValueError(
                f"Incomplete normalization: missing {self.target_fit}"
            ) from None
        if meta.get("fit_id") != self.target_fit_id:
            raise ValueError(
                f"Stale normalization configuration for {self.target_fit}. "
                "Use the current data_config.yaml or rerun prepare_multitask."
            )
        if self.target_fit_id is not None:
            # A YAML overlay can retain tasks from a previous fit even when
            # it replaces the ID. Allow subsets and the JSON channel spelling.
            directory = self.target_fit.resolve().parent
            tracks = {directory / f"{group}.bw": group for group in meta["groups"]}
            selected = {path.resolve(): name for name, path in self.targets.items()}
            if len(selected) != len(self.targets) or any(
                path not in tracks
                or name not in (tracks[path], tracks[path].replace(" ", "_"))
                for path, name in selected.items()
            ):
                raise ValueError(
                    f"Target tracks do not match {self.target_fit}. "
                    "Replace data_config.targets as a whole or use the current data_config.yaml."
                )
        if meta["fit_peaks"] == "all":
            return
        if split is None:
            raise ValueError(
                "Targets fitted on training folds cannot be reused with run.multi. "
                "Prepare and train each split in a separate directory."
            )
        from .genome import partition_fingerprint

        test, val = split
        expected = {
            "fit_peaks": "train",
            "fold_type": genome.fold_type,
            "num_folds": genome.fold_args["k"],
            "test_fold": test,
            "val_fold": val,
        }
        if genome.fold_type == "bed_partition":
            expected["fold_assignment"] = "peak_center"
        expected["partition_fingerprint"] = partition_fingerprint(
            genome.chrom_sizes, genome.fold_type, genome.fold_args
        )
        for key, value in expected.items():
            if meta.get(key) != value:
                raise ValueError(
                    f"{self.target_fit} has {key}={meta.get(key)!r}, expected {value!r}. "
                    "Prepare targets on this training split before training."
                )

    @model_validator(mode="after")
    def check_rc_requires_sequence(self) -> DataConfig:
        if self.reverse_complement and not self.use_sequence:
            raise ValueError(
                "reverse_complement=True requires use_sequence=True. "
                "Reverse complement operates on DNA sequence channels."
            )
        return self

    @model_validator(mode="after")
    def check_paired_rc_is_enabled(self) -> DataConfig:
        if self.reverse_complement_mode == "paired" and not self.reverse_complement:
            raise ValueError(
                "reverse_complement_mode='paired' requires reverse_complement=True"
            )
        return self

    @model_validator(mode="after")
    def check_rc_channel_pairs(self) -> DataConfig:
        """Reject misconfigured RC channel-pair lists.

        A swap of a channel with itself is a no-op, and reusing a channel name
        across multiple pairs would scramble channels under the cumulative
        sequence of in-place swaps in :class:`~cerberus.transform.ReverseComplement`.
        Either case is almost certainly a config bug.
        """
        for field_name, pairs in (
            (
                "reverse_complement_input_channel_pairs",
                self.reverse_complement_input_channel_pairs,
            ),
            (
                "reverse_complement_target_channel_pairs",
                self.reverse_complement_target_channel_pairs,
            ),
        ):
            seen_names: set[str] = set()
            for left, right in pairs:
                if left == right:
                    raise ValueError(
                        f"{field_name} contains a self-pair {(left, right)!r}: "
                        "a channel cannot be reverse-complement-swapped with itself."
                    )
                for name in (left, right):
                    if name in seen_names:
                        raise ValueError(
                            f"{field_name} reuses channel {name!r} across multiple "
                            "pairs. Overlapping swaps would scramble channels."
                        )
                    seen_names.add(name)
        return self


class TrainConfig(BaseModel):
    """Configuration for training hyperparameters.

    Attributes:
        batch_size: Batch size for training and validation.
        max_epochs: Maximum number of training epochs.
        learning_rate: Base learning rate.
        weight_decay: Weight decay for the optimizer.
        patience: Early-stopping patience (epochs without improvement).
        optimizer: Optimizer name (``'adam'``, ``'adamw'``, ``'sgd'``).
        scheduler_type: Learning-rate scheduler name (``'default'`` to disable).
        scheduler_args: Scheduler-specific keyword arguments.
        filter_bias_and_bn: Exclude bias and batch-norm parameters from
            weight decay.
        reload_dataloaders_every_n_epochs: How often to reload data loaders.
        adam_eps: Epsilon for Adam/AdamW numerical stability.
        gradient_clip_val: Maximum gradient norm for clipping (``None`` to
            disable).
        optimizer_args: Optimizer options beyond the shared fields, e.g. the
            Muon settings of ``optimizer="muon_adamw"`` and the SGD settings
            for trainable loss parameters (see :func:`cerberus.optim.build_optimizer`).
        ema_decay: Decay of an exponential moving average of the weights used
            for validation, checkpoints and the final model (``None`` to
            disable; see :class:`cerberus.ema.ExponentialMovingAverage`).
        checkpoint_monitor: Logged metric that selects the best checkpoint
            and drives early stopping.
        checkpoint_mode: ``'min'`` or ``'max'`` for ``checkpoint_monitor``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    batch_size: int = Field(gt=0)
    max_epochs: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    patience: int = Field(ge=0)
    optimizer: str
    scheduler_type: str
    scheduler_args: dict[str, Any]
    filter_bias_and_bn: bool
    reload_dataloaders_every_n_epochs: int = Field(ge=0)
    adam_eps: float = Field(gt=0)
    gradient_clip_val: float | None = Field(default=None, gt=0)
    optimizer_args: dict[str, Any] = Field(default_factory=dict)
    ema_decay: float | None = Field(default=None, gt=0, lt=1)
    checkpoint_monitor: str = "val_loss"
    checkpoint_mode: Literal["min", "max"] = "min"


class PretrainedConfig(BaseModel):
    """Configuration for loading pretrained weights into a model sub-module.

    Parameter freezing is handled separately via :class:`FreezeSpec` on
    ``ModelConfig.freeze`` — this class only describes *loading*.

    Attributes:
        weights_path: Path to a ``.pt`` state-dict file.
        source: Sub-module prefix to extract from the source state dict
            (``None`` uses all keys).
        target: Named sub-module to load into (``None`` loads into the
            whole model).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    weights_path: str
    source: str | None
    target: str | None


class FreezeSpec(BaseModel):
    """Declarative freeze rule applied after model instantiation.

    Patterns are exact paths into the model's named hierarchy — not
    globs.  Exactly one of the following must hold:

    - ``pattern`` equals the name of a module in ``named_modules()``
      (e.g. ``"bias_model"``, ``"res_layers.0"``) — freezes every
      parameter in that subtree and, if ``eval_mode`` is ``True``,
      calls ``.eval()`` on the module root so that Dropout / BatchNorm
      descendants stop firing / drifting.
    - ``pattern`` equals the name of a parameter in
      ``named_parameters()`` (e.g. ``"iconv.weight"``) — freezes that
      single parameter.  ``eval_mode`` is ignored for parameter-only
      matches.

    A zero-match pattern raises at ``apply_freeze`` time so typos
    cannot silently become no-ops.

    Attributes:
        pattern: Exact module or parameter path to freeze.
        eval_mode: If ``True`` (default), call ``.eval()`` on the
            matched module root. Ignored when ``pattern`` names a
            parameter rather than a module.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    pattern: str
    eval_mode: bool = True


class ModelConfig(BaseModel):
    """Configuration for the model architecture.

    Attributes:
        name: Human-readable model name.
        model_cls: Fully qualified class name of the model.
        loss_cls: Fully qualified class name of the loss.
        loss_args: Loss constructor keyword arguments.
        metrics_cls: Fully qualified class name of the metric collection.
        metrics_args: Metrics constructor keyword arguments.
        model_args: Model constructor keyword arguments.
        pretrained: List of pretrained-weight configs to apply after
            instantiation.  Empty list means train from scratch.
        freeze: List of freeze rules applied after the model is built
            and pretrained weights (if any) are loaded.  Empty list
            means all parameters remain trainable.  See
            :class:`FreezeSpec` for pattern semantics.
        count_pseudocount: Additive offset before log-transforming count
            targets, in scaled units (raw coverage × ``target_scale``).
            Set to ``0.0`` for losses that do not use a pseudocount
            (Poisson / NB).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    model_cls: str
    loss_cls: str
    loss_args: dict[str, Any]
    metrics_cls: str
    metrics_args: dict[str, Any]
    model_args: dict[str, Any]
    pretrained: list[PretrainedConfig] = Field(default_factory=list)
    freeze: list[FreezeSpec] = Field(default_factory=list)
    # TODO(future-breaking-change): rename ``count_pseudocount`` to
    # ``count_log_offset``.  This field plugs into two distinct count
    # losses with different roles: an additive offset in
    # ``log(count + pc)`` (a Laplace-style pseudocount) and a shrinkage
    # parameter in ``log((c_b + pc) / (c_a + pc))`` (edgeR's
    # ``prior.count``).  The current name is accurate only for the
    # first role; ``count_log_offset`` is role-neutral and
    # mathematically correct for both.  Deferred because the rename
    # touches every shipped tool's CLI surface and ``hparams.yaml``
    # serialisation; land it as a single breaking-change commit with
    # a migration note.  See ``cerberus.pseudocount`` for helpers
    # whose names already reflect the role distinction.
    count_pseudocount: float = Field(default=0.0, ge=0)


class CerberusConfig(BaseModel):
    """Combined configuration for Cerberus.

    Aggregates all sub-configs and performs cross-validation at construction
    time (padded_size vs input_len + jitter, output channel matching).

    Note:
        The ``model_config_`` attribute uses the alias ``"model_config"``
        because Pydantic V2 reserves the bare name.  In YAML / dict
        serialization the key is ``"model_config"``; in Python code use
        ``cerberus_config.model_config_``.
    """

    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    train_config: TrainConfig
    genome_config: GenomeConfig
    data_config: DataConfig
    sampler_config: SamplerConfig
    model_config_: ModelConfig = Field(alias="model_config")

    @model_validator(mode="after")
    def cross_validate(self) -> CerberusConfig:
        """Cross-validate data/sampler and data/model compatibility."""
        input_len = self.data_config.input_len
        max_jitter = self.data_config.max_jitter
        padded_size = self.sampler_config.padded_size
        required_size = input_len + 2 * max_jitter
        if padded_size < required_size:
            raise ValueError(
                f"Sampler padded_size ({padded_size}) is smaller than required size "
                f"({required_size} = input_len {input_len} + 2 * max_jitter {max_jitter}). "
                "Please increase padded_size or decrease input_len/max_jitter."
            )

        model_args = self.model_config_.model_args
        if "output_channels" in model_args:
            target_channels = set(self.data_config.targets.keys())
            model_outputs = set(model_args["output_channels"])
            if target_channels != model_outputs:
                raise ValueError(
                    f"Model output channels {model_outputs} do not match "
                    f"data targets {target_channels}"
                )
        if "input_channels" in model_args:
            input_tracks = set(self.data_config.inputs.keys())
            model_inputs = set(model_args["input_channels"])
            if not input_tracks.issubset(model_inputs):
                missing = input_tracks - model_inputs
                raise ValueError(
                    f"Data inputs {missing} are not in model input channels"
                )

        return self
