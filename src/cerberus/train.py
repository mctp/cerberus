import json
import logging
import warnings
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
import torch
from lightning_fabric.utilities.rank_zero import rank_zero_only
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import ModelCheckpoint

from .config import (
    CerberusConfig,
    DataConfig,
    GenomeConfig,
    ModelConfig,
    SamplerConfig,
    TrainConfig,
)
from .datamodule import CerberusDataModule
from .freeze import apply_freeze, maybe_promote_ddp_strategy
from .genome import partition_fingerprint, resolve_folds
from .model_ensemble import parse_hparams_config, update_ensemble_metadata
from .module import configure_callbacks, instantiate
from .pretrained import load_pretrained_weights
from .pseudocount import resolve_noise_floor_pseudocount
from .utils import input_revisions

logger = logging.getLogger(__name__)


def _barrier_if_distributed() -> None:
    """Synchronize ranks when running under ``torch.distributed``.

    DDP runs the same Python control flow on every rank. Callers may consume
    rank-0-only outputs such as ``model.pt`` immediately after ``train_*``
    returns, so returning before rank 0 has finished writing those files can
    race non-rank-0 workers into ``FileNotFoundError`` on the next pipeline
    stage.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


def compute_counts_loss_weight(median_counts: float, scale: float = 10.0) -> float:
    """
    Compute the count loss weight (alpha) from training data statistics.

    Implements the formula from chrombpnet-pytorch:
        alpha = median_total_counts / scale    (default scale=10)

    The profile loss (full multinomial NLL) scales linearly with peak depth N,
    while the count loss (MSE of log-counts) scales as (log N)^2. Without a
    data-derived weight, the profile term increasingly dominates as depth grows.
    Linear scaling of alpha with N counteracts this. See
    docs/internal/adaptive_counts_loss_weight.md for the full derivation.

    Args:
        median_counts: Median total signal counts per peak from the training fold,
            already scaled by data_config.target_scale. Obtain from
            CerberusDataModule.compute_median_counts().
        scale: Divisor. Default 10 matches chrombpnet-pytorch. Use a smaller value
            for stronger count supervision, larger for stronger profile supervision.

    Returns:
        Count loss weight to pass as loss_args["alpha"] or loss_args["count_weight"].

    Raises:
        ValueError: If median_counts is not positive.
    """
    if median_counts <= 0:
        raise ValueError(f"median_counts must be positive, got {median_counts}")
    return median_counts / scale


def resolve_adaptive_loss_args(
    model_config: ModelConfig,
    datamodule: CerberusDataModule,
    n_samples: int = 2000,
) -> ModelConfig:
    """
    Resolve "adaptive" sentinel values in loss_args to data-derived floats.

    Any loss_args entry whose value is the string "adaptive" is replaced with
    compute_counts_loss_weight(datamodule.compute_median_counts()). This allows
    users to write model configs like:

        loss_args = {"alpha": "adaptive"}           # BPNetLoss
        loss_args = {"count_weight": "adaptive"}    # MSEMultinomialLoss / PoissonMultinomialLoss

    and have the weight computed from the actual training data rather than a
    hard-coded constant. The datamodule must already be setup (setup() called).

    An optional loss_args.noise_floor mapping requests a count pseudocount
    from this fold's training samples. The loss and metrics inherit that value
    unless a separate delta_count_pseudocount is specified. Only the resolved
    number goes into the checkpoint. The input config is never modified.

    Args:
        model_config: ModelConfig, possibly containing "adaptive" in loss_args.
        datamodule: A setup CerberusDataModule for the current fold.
        n_samples: Number of training intervals to sample when computing the median.

    Returns:
        A new ModelConfig with all "adaptive" values in loss_args replaced by floats.
    """
    loss_args = model_config.loss_args
    if "noise_floor" in loss_args:
        loss_args = loss_args.copy()
        settings = loss_args.pop("noise_floor")
        value = resolve_noise_floor_pseudocount(
            datamodule, seed=datamodule.seed, **settings
        )
        model_config = model_config.model_copy(
            update={"count_pseudocount": value, "loss_args": loss_args}
        )
    adaptive_keys = [k for k, v in loss_args.items() if v == "adaptive"]
    if not adaptive_keys:
        return model_config

    median_counts = datamodule.compute_median_counts(n_samples=n_samples)
    weight = compute_counts_loss_weight(median_counts)
    logger.info(
        f"Resolved adaptive loss_args {adaptive_keys} → {weight:.4f} "
        f"(median_counts={median_counts:.1f} / 10)"
    )
    resolved_loss_args = {
        k: (weight if v == "adaptive" else v) for k, v in loss_args.items()
    }
    return model_config.model_copy(update={"loss_args": resolved_loss_args})


def _save_model_pt(trainer: pl.Trainer, root_dir: str | Path) -> bool:
    """
    Save the best model weights as a plain PyTorch state dict (.pt file).

    Loads the best checkpoint written by ModelCheckpoint and strips the
    ``model.`` prefix added by CerberusModule, producing a file that can
    be loaded with ``model.load_state_dict(torch.load("model.pt"))``
    without requiring PyTorch Lightning.

    If the model was compiled with ``torch.compile``, the internal
    ``_orig_mod.`` prefix is also stripped so the output matches the
    original uncompiled module's state dict.

    Args:
        trainer: Fitted Trainer whose checkpoint_callback holds the best path.
        root_dir: Directory in which to write ``model.pt``.
    """
    ckpt_callback = trainer.checkpoint_callback
    if (
        not isinstance(ckpt_callback, ModelCheckpoint)
        or not ckpt_callback.best_model_path
    ):
        logger.warning("No best checkpoint found; skipping model.pt export.")
        return False

    best_path = ckpt_callback.best_model_path
    ckpt = torch.load(best_path, map_location="cpu", weights_only=False)

    # CerberusModule stores the backbone under self.model → keys are "model.*"
    prefix = "model."
    state_dict = {
        k[len(prefix) :]: v
        for k, v in ckpt["state_dict"].items()
        if k.startswith(prefix)
    }

    # torch.compile wraps the module and adds an internal "_orig_mod." prefix
    compile_prefix = "_orig_mod."
    if state_dict and all(k.startswith(compile_prefix) for k in state_dict):
        state_dict = {k[len(compile_prefix) :]: v for k, v in state_dict.items()}

    pt_path = Path(root_dir) / "model.pt"
    torch.save(state_dict, pt_path)
    logger.info(f"Saved model state dict (best checkpoint) to {pt_path}")
    return True


def resume_checkpoint(
    root_dir: str | Path | None, resume: bool | str | Path
) -> str | None:
    """The checkpoint an interrupted run continues from, or ``None`` to train from scratch.

    The default callback writes ``last.ckpt`` after every epoch with the weights,
    the optimizer, the schedulers and the epoch. ``resume=True`` continues from the newest
    one under ``root_dir``, and starts fresh only in a fold without trained weights. The command
    can be run again after an interruption without being edited. A path resumes from that
    checkpoint and fails if it is not there.

    Args:
        root_dir: The directory of the run (``fold_k``), where Lightning writes its logs.
        resume: ``False`` (train from scratch), ``True`` (the newest ``last.ckpt``), or the
            path of a checkpoint.

    Raises:
        FileNotFoundError: If the requested checkpoint is missing, including an
            automatic resume from a fold containing only inference weights.
    """
    if not resume:
        return None
    if resume is not True:
        path = Path(resume)
        if not path.is_file():
            raise FileNotFoundError(f"No checkpoint to resume from: {path}")
        logger.info("Resuming from %s", path)
        return str(path)
    if root_dir is None:
        return None
    found = sorted(
        Path(root_dir).glob("lightning_logs/version_*/checkpoints/last.ckpt"),
        key=lambda path: path.stat().st_mtime,
    )
    if not found:
        if (Path(root_dir) / "model.pt").is_file():
            raise FileNotFoundError(
                f"{root_dir} has model.pt but no last.ckpt. Cannot resume from inference "
                "weights. Restore the training checkpoint or choose a new run directory."
            )
        logger.info("Nothing to resume from in %s; training from scratch", root_dir)
        return None
    return str(found[-1])


@lru_cache(maxsize=16)
def _checkpoint_settings(
    path: Path, revision: tuple[int, ...]
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Share only lightweight checkpoint metadata between preflight and training."""
    checkpoint = torch.load(path, map_location="meta", weights_only=True, mmap=True)
    return checkpoint.get("cerberus_resume", {}), checkpoint.get("hyper_parameters")


def _training_revisions(genome: GenomeConfig, data: DataConfig, sampler: SamplerConfig):
    """Training files only. Evaluation candidates can change between invocations."""

    def regions(args: dict[str, Any]) -> Iterator[Path]:
        for key, value in args.items():
            if isinstance(value, dict):
                yield from regions(value)
            elif key in {"intervals_path", "background_intervals_path"}:
                yield Path(value)

    paths = {
        genome.fasta_path,
        *genome.exclude_intervals.values(),
        *data.inputs.values(),
        *data.targets.values(),
        *regions(sampler.sampler_args),
    }
    if data.target_fit is not None:
        paths.add(data.target_fit)
    return input_revisions(sorted(paths))


def check_resume_config(
    path: Path, config: CerberusConfig, seed: int, *, accumulate_grad_batches: int = 1
) -> CerberusConfig:
    """Verify the split, inputs, objective and optimizer before restoring or skipping."""
    genome = config.genome_config
    model = config.model_config_
    stat = path.stat()
    revision = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    saved, hparams = _checkpoint_settings(path.resolve(), revision)
    version = path.parent.parent
    previous = (
        CerberusConfig.model_validate(hparams)
        if hparams is not None
        else parse_hparams_config(version / "hparams.yaml")
    )
    original = previous.genome_config
    if resolve_folds(original) != resolve_folds(genome):
        raise ValueError(f"Test or validation fold differs from {path}")
    fingerprint = saved.get("partition_fingerprint")
    if fingerprint is None:
        # Old exports can prove a BED partition only for their own version.
        receipt = version.parent.parent / "model.json"
        if receipt.is_file():
            export = json.loads(receipt.read_text())
            if export["version"] == version.name:
                fingerprint = export.get("partition_fingerprint")
        if fingerprint is None:
            if original.fold_type == "bed_partition":
                raise ValueError(f"Cannot verify the original BED partition of {path}")
            fingerprint = partition_fingerprint(
                original.chrom_sizes, original.fold_type, original.fold_args
            )
    if fingerprint != partition_fingerprint(
        genome.chrom_sizes, genome.fold_type, genome.fold_args
    ):
        raise ValueError(f"Genome partition differs from {path}")
    if not saved and (prior := version.parent.parent / "train.yaml").is_file():
        # Old checkpoints lack the seed and original adaptive loss settings.
        from .experiment import load_experiment, resolve_references

        run = resolve_references(load_experiment([prior]))
        saved = {
            "seed": run["seed"],
            "model_config": ModelConfig.model_validate(run["model_config"]).model_dump(
                mode="json"
            ),
        }
    if saved:
        if saved["seed"] != seed or saved["model_config"] != model.model_dump(
            mode="json"
        ):
            raise ValueError(f"Seed or model configuration differs from {path}")
    elif previous.model_config_ != model:
        raise ValueError(f"Cannot verify original model configuration of {path}")

    if (
        original.fasta_path != genome.fasta_path
        or original.exclude_intervals != genome.exclude_intervals
        or previous.data_config != config.data_config
        or previous.sampler_config != config.sampler_config
    ):
        raise ValueError(
            f"Training inputs or sampler differ from {path}. Use pretrained weights for a new run."
        )

    if saved.get("accumulate_grad_batches", 1) != accumulate_grad_batches:
        raise ValueError(f"accumulate_grad_batches differs from {path}")
    if "input_revisions" in saved and saved["input_revisions"] != _training_revisions(
        genome, config.data_config, config.sampler_config
    ):
        raise ValueError(f"Training files changed since {path}. Start a new run.")

    # Only a schedule tied to both budgets may change its horizon on resume.
    old, new = previous.train_config, config.train_config
    settings = old.model_dump(exclude={"max_epochs"})
    if (
        old.scheduler_type in ("default", "cosine")
        and old.scheduler_args.get("num_epochs") == old.max_epochs
        and new.scheduler_args.get("num_epochs") == new.max_epochs
    ):
        settings["scheduler_args"]["num_epochs"] = new.max_epochs
    if settings != new.model_dump(exclude={"max_epochs"}):
        raise ValueError(
            f"Training or optimizer settings differ from {path}. Use pretrained weights for a new run."
        )
    return previous


def _train(
    model_config: ModelConfig,
    data_config: DataConfig,
    datamodule: CerberusDataModule,
    train_config: TrainConfig,
    compile: bool = False,
    genome_config: GenomeConfig | None = None,
    sampler_config: SamplerConfig | None = None,
    callbacks: list[pl.Callback] | None = None,
    num_workers: int = 0,
    in_memory: bool = False,
    matmul_precision: str = "highest",
    precision: Any = "32-true",
    root_dir: str | Path | None = None,
    val_batch_size: int | None = None,
    resume: bool | str | Path = False,
    **trainer_kwargs,
) -> pl.Trainer:
    """
    Train a Cerberus model from configuration.

    Handles the full training lifecycle in order:
      1. Datamodule setup (loads datasets, sets batch_size / num_workers).
      2. Adaptive loss weight resolution — any "adaptive" sentinel in loss_args
         is replaced with compute_counts_loss_weight(datamodule.compute_median_counts())
         before the module is instantiated.
      3. Module instantiation with the resolved model_config (which internally
         calls instantiate_metrics_and_loss to inject scaled count_pseudocount
         into loss_args and metrics_args).
      4. Pretrained weight loading + declarative freezing (``model_config.freeze``);
         DDP strategy is promoted to ``ddp_find_unused_parameters_true`` if any
         parameter was frozen and the requested strategy was the ``_false`` variant.
      5. trainer.fit().

    Keeping setup before instantiation ensures that loss weights derived from
    training data statistics are always concrete floats by the time the loss
    object is constructed.

    Args:
        model_config: Model architecture configuration. loss_args values may be
            the string "adaptive"; see resolve_adaptive_loss_args().
        data_config: Data inputs/outputs configuration.
        datamodule: A CerberusDataModule (not yet setup).
        train_config: Training hyperparameters.
        compile: Whether to compile the model with torch.compile (default: False).
        genome_config: Genome configuration; passed through to the module for
            hparam logging.
        sampler_config: Sampler configuration; passed through to the module for
            hparam logging.
        callbacks: Optional list of additional PyTorch Lightning callbacks.
            Added to the default set (LearningRateMonitor, ModelCheckpoint,
            EarlyStopping) unless a callback of the same type is already present.
        num_workers: Number of DataLoader workers (default: 0).
        in_memory: Whether to load data into memory (default: False).
        matmul_precision: Precision for float32 matrix multiplication.
            Options: 'highest', 'high', 'medium'. (default: 'highest').
        precision: Mixed precision setting passed to pl.Trainer.
            Options: '32-true', '16-mixed', 'bf16-mixed', etc. (default: '32-true').
        root_dir: Root directory for saving logs and checkpoints.
            If provided, it overrides 'default_root_dir' in trainer_kwargs.
        **trainer_kwargs: Additional arguments passed directly to pl.Trainer.

    Returns:
        The fitted PyTorch Lightning Trainer object.
    """

    # Suppress spurious PL model summary warning for mixed precision modes.
    # The summary uses 32-bit for size estimation regardless — training is unaffected.
    warnings.filterwarnings(
        "ignore",
        message="Precision .* is not supported by the model summary",
        module="pytorch_lightning",
    )

    # Set float32 matmul precision
    torch.set_float32_matmul_precision(matmul_precision)

    # Determine logger status
    # Logic matches what we do below for creating default logger
    use_logger = trainer_kwargs.get("logger") is not False

    # Determine checkpointing status
    enable_checkpointing = trainer_kwargs.get("enable_checkpointing", True)

    # Prepare callbacks
    current_callbacks = configure_callbacks(
        train_config,
        callbacks,
        enable_checkpointing=enable_checkpointing,
        use_logger=use_logger,
    )

    # Handle root_dir convenience argument
    if root_dir is not None:
        trainer_kwargs["default_root_dir"] = str(root_dir)

    # Explicitly use CSVLogger if none provided.
    if trainer_kwargs.get("logger") is True or trainer_kwargs.get("logger") is None:
        save_dir = trainer_kwargs.get("default_root_dir", ".")
        if save_dir is None:
            save_dir = "."
        trainer_kwargs["logger"] = pl_loggers.CSVLogger(save_dir=str(save_dir))

    checkpoint = resume_checkpoint(root_dir, resume)
    if checkpoint and genome_config is not None:
        requested = CerberusConfig.model_construct(
            genome_config=genome_config,
            model_config_=model_config,
            data_config=data_config,
            sampler_config=sampler_config,
            train_config=train_config,
        )
        check_resume_config(
            Path(checkpoint),
            requested,
            datamodule.seed,
            accumulate_grad_batches=trainer_kwargs.get("accumulate_grad_batches", 1),
        )

    # 1. Pre-compute and cache complexity metrics (rank 0 only in DDP).
    datamodule.prepare_data()

    # 2. Setup DataModule — must happen before adaptive resolution and instantiation.
    datamodule.setup(
        batch_size=train_config.batch_size,
        val_batch_size=val_batch_size,
        num_workers=num_workers,
        in_memory=in_memory,
    )

    # 3. Resolve any "adaptive" sentinels in loss_args to data-derived floats.
    # Returns a new ModelConfig; the input is not modified so train_multi can
    # safely reuse the same model_config across folds.
    requested_model = model_config
    model_config = resolve_adaptive_loss_args(model_config, datamodule)

    # 4. Instantiate module with the resolved model_config.
    # Note: instantiate_metrics_and_loss is called inside instantiate(), which
    # is the single owner of pseudocount injection into loss_args/metrics_args.
    module = instantiate(
        model_config=model_config,
        data_config=data_config,
        train_config=train_config,
        compile=compile,
        genome_config=genome_config,
        sampler_config=sampler_config,
    )

    # 5. Load pretrained weights if specified in model_config
    pretrained = model_config.pretrained
    if pretrained:
        load_pretrained_weights(module.model, pretrained)

    # 6. Apply declarative freeze rules. Runs after weight loading so
    #    patterns can target anything in the final model graph, and
    #    before Trainer construction so the DDP strategy can be promoted
    #    if any parameter is frozen.
    if model_config.freeze:
        freeze_report = apply_freeze(module.model, model_config.freeze)
        trainer_kwargs = maybe_promote_ddp_strategy(trainer_kwargs, freeze_report)

    # 7. Initialize Trainer
    trainer = pl.Trainer(
        max_epochs=train_config.max_epochs,
        callbacks=current_callbacks,
        precision=precision,
        reload_dataloaders_every_n_epochs=train_config.reload_dataloaders_every_n_epochs,
        gradient_clip_val=train_config.gradient_clip_val,
        **trainer_kwargs,
    )

    # Capture the actual split before the first checkpoint, including runs
    # that never reach the final model export.
    if genome_config is not None:
        module.resume_metadata = {
            "partition_fingerprint": partition_fingerprint(
                genome_config.chrom_sizes,
                genome_config.fold_type,
                genome_config.fold_args,
            ),
            "seed": datamodule.seed,
            "accumulate_grad_batches": trainer.accumulate_grad_batches,
            "input_revisions": _training_revisions(
                genome_config, data_config, datamodule.sampler_config
            ),
            "model_config": requested_model.model_dump(mode="json"),
        }
    trainer.fit(module, datamodule=datamodule, ckpt_path=checkpoint)

    # Lightning broadcasts log_dir. All ranks must read it before rank-zero export.
    log_dir = trainer.log_dir
    # 9. Save clean state dict for inference (best checkpoint, no Lightning overhead)
    if root_dir is not None and trainer.is_global_zero:
        if _save_model_pt(trainer, root_dir) and genome_config is not None and log_dir:
            # A retry after the final epoch can publish without training.
            # Its new, empty log version did not produce the last checkpoint.
            version = Path(log_dir)
            callback = trainer.checkpoint_callback
            if (
                checkpoint
                and isinstance(callback, ModelCheckpoint)
                and callback.last_model_path
            ):
                progress = Path(callback.last_model_path).parent.parent
                if progress.parent.resolve() == version.parent.resolve():
                    version = progress
            export = {
                "version": version.name,
                "partition_fingerprint": module.resume_metadata[
                    "partition_fingerprint"
                ],
            }
            (Path(root_dir) / "model.json").write_text(json.dumps(export, indent=2))

    # 10. Save interval manifests for reproducible evaluation (rank-0 only)
    if root_dir is not None and trainer.is_global_zero:
        datamodule.save_interval_manifests(Path(root_dir))

    # 11. Hold all ranks here until rank 0 finishes writing model.pt and
    #     interval manifests; downstream callers may glob those files
    #     immediately after train_* returns.
    _barrier_if_distributed()

    return trainer


def train_single(
    genome_config: GenomeConfig,
    data_config: DataConfig,
    sampler_config: SamplerConfig,
    model_config: ModelConfig,
    train_config: TrainConfig,
    test_fold: int | None = None,
    val_fold: int | None = None,
    compile: bool = False,
    num_workers: int = 0,
    in_memory: bool = False,
    matmul_precision: str = "highest",
    precision: str = "32-true",
    root_dir: str | Path = ".",
    val_batch_size: int | None = None,
    run_test: bool = False,
    seed: int = 42,
    resume: bool | str | Path = False,
    **trainer_kwargs,
) -> pl.Trainer:
    """
    Train a single model for a specific fold from configurations.

    Acts as a high-level entrypoint that constructs the CerberusDataModule and
    delegates to _train(), which handles datamodule setup, adaptive loss weight
    resolution, module instantiation, and trainer.fit() in that order.

    Args:
        genome_config: Genome configuration containing fold definitions.
        data_config: Data inputs/outputs configuration.
        sampler_config: Sampler configuration.
        model_config: Model architecture configuration.
        train_config: Training hyperparameters.
        test_fold: Fold index to use for testing. Default: ``test_fold`` in
            ``genome_config.fold_args``, or 0 when that is not set.
        val_fold: Fold index to use for validation. Default: ``val_fold`` in
            ``genome_config.fold_args``, or the fold after the test fold when that is not
            set (see :func:`resolve_folds`).
        compile: Whether to compile the model (default: False).
        num_workers: Number of DataLoader workers (default: 0).
        in_memory: Whether to load data into memory (default: False).
        matmul_precision: Precision for float32 matrix multiplication.
        precision: Mixed precision setting passed to pl.Trainer.
        root_dir: Root directory for saving logs and checkpoints.
        run_test: If True, run ``trainer.test()`` on the test fold immediately
            after training using the best checkpoint. Metrics are logged to the
            same logger as training (default: False).
        resume: Continue an interrupted run from its last checkpoint
            (:func:`resume_checkpoint`): ``True`` takes the newest ``last.ckpt`` of this
            fold and trains from scratch when there is none, so the same command can be
            run again after an interruption; a path takes that checkpoint. With
            ``run.multi`` the runner checks each split before continuing an
            unfinished fold or skipping a completed export.
        seed: Random seed for data sampling. Must be deterministic across DDP
            ranks (default: 42).
        **trainer_kwargs: Additional arguments passed to pl.Trainer.

    Returns:
        The fitted PyTorch Lightning Trainer object.
    """
    # Before anything is written, so a wrong index leaves no fold directory behind.
    test_fold, val_fold = resolve_folds(genome_config, test_fold, val_fold)
    data_config.validate_target_fit(genome_config, (test_fold, val_fold))

    root_path = Path(root_dir)
    fold_dir = root_path / f"fold_{test_fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    # 1. Instantiate DataModule for this fold
    datamodule = CerberusDataModule(
        genome_config=genome_config,
        data_config=data_config,
        sampler_config=sampler_config,
        test_fold=test_fold,
        val_fold=val_fold,
        seed=seed,
    )

    # Update genome_config to reflect the actual folds used
    # This ensures hparams.yaml logged by Lightning matches the directory structure
    genome_config = genome_config.model_copy(
        update={
            "fold_args": {
                **genome_config.fold_args,
                "test_fold": test_fold,
                "val_fold": val_fold,
            }
        }
    )

    # 2. Train (setup → adaptive resolution → instantiate → fit happen inside _train)
    trainer = _train(
        model_config=model_config,
        data_config=data_config,
        datamodule=datamodule,
        train_config=train_config,
        compile=compile,
        genome_config=genome_config,
        sampler_config=sampler_config,
        num_workers=num_workers,
        in_memory=in_memory,
        matmul_precision=matmul_precision,
        precision=precision,
        root_dir=fold_dir,
        val_batch_size=val_batch_size,
        resume=resume,
        **trainer_kwargs,
    )

    # Publish a fold only after training and checkpoint export have succeeded.
    if rank_zero_only.rank == 0 and (fold_dir / "model.pt").is_file():
        update_ensemble_metadata(root_dir, test_fold)

    # 3. Optionally evaluate on the held-out test fold using the best checkpoint.
    # The datamodule was set up inside _train() so test_dataloader() is ready.
    # Guard: skip if no ModelCheckpoint was configured or no checkpoint was saved
    # (e.g. enable_checkpointing=False), since ckpt_path="best" would raise a
    # MisconfigurationException in that case.
    if run_test:
        ckpt_callback = trainer.checkpoint_callback
        if isinstance(ckpt_callback, ModelCheckpoint) and ckpt_callback.best_model_path:
            logger.info(
                f"Running test evaluation for fold {test_fold} (best checkpoint)..."
            )
            trainer.test(datamodule=datamodule, ckpt_path="best")
        else:
            logger.warning(
                f"run_test=True but no best checkpoint is available for fold {test_fold}; "
                "skipping test evaluation. Ensure enable_checkpointing is not disabled."
            )

    return trainer


def fold_pairs(k: int) -> list[tuple[int, int]]:
    """Test and validation indices in the order used by multi-fold training."""
    return [(i, (i + 1) % k) for i in range(k)]


def train_multi(
    genome_config: GenomeConfig,
    data_config: DataConfig,
    sampler_config: SamplerConfig,
    model_config: ModelConfig,
    train_config: TrainConfig,
    compile: bool = False,
    num_workers: int = 0,
    in_memory: bool = False,
    matmul_precision: str = "highest",
    precision: str = "32-true",
    root_dir: str | Path = ".",
    val_batch_size: int | None = None,
    run_test: bool = False,
    seed: int = 42,
    resume: bool | str | Path = False,
    **trainer_kwargs,
) -> list[pl.Trainer]:
    """
    Train multiple models using k-fold cross-validation.

    This function iterates through all folds defined in the genome configuration,
    training a separate model for each fold where that fold is used as the test set.

    Args:
        genome_config: Genome configuration containing fold definitions.
        data_config: Data inputs/outputs configuration.
        sampler_config: Sampler configuration.
        model_config: Model architecture configuration.
        train_config: Training hyperparameters.
        compile: Whether to compile the model (default: False).
        num_workers: Number of DataLoader workers (default: 0).
        in_memory: Whether to load data into memory (default: False).
        matmul_precision: Precision for float32 matrix multiplication.
        precision: Mixed precision setting passed to pl.Trainer.
        root_dir: Root directory for saving logs and checkpoints.
                  Each fold will be saved in a subdirectory 'fold_{i}'.
        run_test: If True, run ``trainer.test()`` after each fold's training
            using the best checkpoint (default: False).
        seed: Random seed for data sampling. Must be deterministic across DDP
            ranks (default: 42).
        resume: Continue each fold from its own last checkpoint (``True``). A path is
            refused: one checkpoint cannot continue several folds, and the fold it came
            from has seen the held-out regions of the others.
        **trainer_kwargs: Additional arguments passed to pl.Trainer.

    Returns:
        List of fitted PyTorch Lightning Trainer objects (one per fold).
    """
    k = genome_config.fold_args["k"]
    data_config.validate_target_fit(genome_config, None)
    trainers = []

    if resume is not True and resume:
        raise ValueError(
            "train_multi resumes each fold from its own last checkpoint; a path would "
            "continue every fold from one checkpoint, which has seen the held-out regions "
            "of the others. Use resume=True"
        )
    for test_fold, val_fold in fold_pairs(k):
        logger.info(f"Starting training for Fold {test_fold} (Val: {val_fold})...")

        trainer = train_single(
            genome_config=genome_config,
            data_config=data_config,
            sampler_config=sampler_config,
            model_config=model_config,
            train_config=train_config,
            test_fold=test_fold,
            val_fold=val_fold,
            compile=compile,
            num_workers=num_workers,
            in_memory=in_memory,
            matmul_precision=matmul_precision,
            precision=precision,
            root_dir=root_dir,
            val_batch_size=val_batch_size,
            run_test=run_test,
            seed=seed,
            resume=resume,
            **trainer_kwargs,
        )

        trainers.append(trainer)

    return trainers
