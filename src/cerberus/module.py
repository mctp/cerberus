import inspect
import logging
import math
from typing import TYPE_CHECKING, Any, cast

import pytorch_lightning as pl
import torch
import torch.nn as nn
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from timm.scheduler.scheduler_factory import create_scheduler_v2
from torchmetrics import MetricCollection

from cerberus.config import (
    DataConfig,
    GenomeConfig,
    ModelConfig,
    SamplerConfig,
    TrainConfig,
)
from cerberus.datamodule import CerberusDataModule
from cerberus.ema import ExponentialMovingAverage
from cerberus.loss import CerberusLoss
from cerberus.optim import build_optimizer, warmup_cosine_scheduler
from cerberus.output import check_output_contract, output_consumer
from cerberus.plots import save_count_scatter
from cerberus.utils import import_class

if TYPE_CHECKING:
    from cerberus.models.chrombpnet import ChromBPNet

logger = logging.getLogger(__name__)


class CerberusModule(pl.LightningModule):
    """
    PyTorch Lightning Module for Sequence-to-Function models.

    Assumes CerberusDataset structure:
    - inputs: (Batch, Channels, Length). First 4 channels are one-hot sequence.
    - targets: (Batch, Target_Channels, Length).
    """

    # Validation-end scatter dispatch.  Ordered: first matching Pearson key
    # in val_metrics wins.  Differential collections (log-fold-change) precede
    # the absolute one so a differential collection scatters in its native space.
    _SCATTER_DISPATCH: tuple[tuple[str, dict[str, str]], ...] = (
        (
            "pearson_delta_log_counts",
            {
                "x_label": "True delta log counts",
                "y_label": "Predicted delta log counts",
                "title": "Val delta log counts",
                "filename_prefix": "val_delta_log_counts_scatter",
            },
        ),
        (
            "pearson_log_counts",
            {
                "x_label": "True log counts",
                "y_label": "Predicted log counts",
                "title": "Val counts",
                "filename_prefix": "val_count_scatter",
            },
        ),
    )

    def __init__(
        self,
        model: nn.Module,
        criterion: CerberusLoss,
        metrics: MetricCollection,
        train_config: TrainConfig | None = None,
        # Optional logging configuration
        genome_config: GenomeConfig | None = None,
        data_config: DataConfig | None = None,
        sampler_config: SamplerConfig | None = None,
        model_config: ModelConfig | None = None,
    ):
        """
        Args:
            model: The main model to train.
            train_config: Training configuration (TrainConfig).
            criterion: Loss function. Required.
            metrics: MetricCollection for evaluation. Required.
            genome_config: Genome configuration for logging.
            data_config: Data configuration for logging.
            sampler_config: Sampler configuration for logging.
            model_config: Model configuration for logging.
        """
        super().__init__()

        # Save serialized configurations for checkpoint reproducibility
        self.save_hyperparameters(
            {
                "train_config": train_config.model_dump(mode="json")
                if train_config is not None
                else None,
                "genome_config": genome_config.model_dump(mode="json")
                if genome_config is not None
                else None,
                "data_config": data_config.model_dump(mode="json")
                if data_config is not None
                else None,
                "sampler_config": sampler_config.model_dump(mode="json")
                if sampler_config is not None
                else None,
                "model_config": model_config.model_dump(mode="json")
                if model_config is not None
                else None,
            }
        )

        check_output_contract(model, criterion, metrics)
        check_task_count(model, criterion, metrics)

        self.model = model
        self.train_config = train_config
        self.resume_metadata: dict[str, Any] = {}
        self._extend_cosine = False

        self.criterion = criterion

        self.train_metrics = metrics.clone(prefix="train_")
        self.val_metrics = metrics.clone(prefix="val_")
        self.test_metrics = metrics.clone(prefix="test_")
        self.test_metric_names: list[str] = []

        logger.info(
            f"Initialized CerberusModule with model: {model.__class__.__name__}"
        )

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        # Travels with an interrupted or copied checkpoint, independently of model.pt.
        checkpoint["cerberus_resume"] = self.resume_metadata

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Keep the new cosine horizon when Lightning restores the old optimizer."""
        if self.train_config is None or self.train_config.scheduler_type != "cosine":
            return
        previous = checkpoint["hyper_parameters"]["train_config"]
        if previous["scheduler_args"].get(
            "num_epochs"
        ) != self.train_config.scheduler_args.get("num_epochs"):
            # timm restores by updating its attributes. Preserve the freshly
            # constructed schedule, including warmup and any noise range.
            checkpoint["lr_schedulers"][0] = {}
            self._extend_cosine = True

    def on_fit_start(self) -> None:
        """Resolve the requested bias shift after weights load and before logging."""
        config = self.hparams["model_config"]
        if not config or "bias_logcount_offset" not in config["model_args"]:
            return

        wrapper = cast("ChromBPNet", self.model)
        if wrapper.bias_count_mode == "profile_only":
            return
        args = config["model_args"]
        offset = wrapper.bias_logcount_offset
        requested = args["bias_logcount_offset"]
        if not self.trainer.ckpt_path and requested == "adaptive":
            # Only rank zero reads background. Use the already loaded branch
            # on its assigned device and leave the training RNG untouched.
            value = 0.0
            if self.trainer.is_global_zero:
                data = getattr(self.trainer, "datamodule", None)
                if not isinstance(data, CerberusDataModule):
                    raise ValueError(
                        "Adaptive bias calibration requires a CerberusDataModule"
                    )
                loss = output_consumer(self.criterion)
                # Raw log-count losses (Poisson, NB) have no pseudocount.
                pc = 0.0
                if getattr(loss, "uses_count_pseudocount", False):
                    pc = getattr(loss, "count_pseudocount", config["count_pseudocount"])
                with torch.random.fork_rng(devices=[]):
                    value = wrapper.estimate_bias_offset(
                        data.train_background_dataloader(),
                        pc,
                        per_task=getattr(loss, "count_per_channel", None),
                    )
            offset.fill_(self.trainer.strategy.broadcast(value))
        elif not self.trainer.ckpt_path:
            # An explicit shift also takes precedence over a whole-model warm start.
            offset.fill_(0.0 if requested == "none" else float(requested))

        # On resume Lightning has already restored the calibrated buffer.
        args["bias_logcount_offset"] = offset.item()
        self.save_hyperparameters({"model_config": config})
        logger.info("Using bias log-count offset %.6g", args["bias_logcount_offset"])

    def on_train_start(self) -> None:
        if self._extend_cosine:
            # The optimizer still holds the old LR before the first resumed step.
            self.lr_scheduler_step(self.trainer.lr_scheduler_configs[0].scheduler, 0)

    def configure_optimizers(self):  # type: ignore[override]
        if self.train_config is None:
            raise RuntimeError("Cannot configure optimizers: train_config is missing.")

        # timm optimizers, or the routed Muon/AdamW split; trainable loss
        # parameters get their own optimizer (see cerberus.optim).
        optimizer = build_optimizer(self.model, self.criterion, self.train_config)

        optim_conf = {
            "optimizer": optimizer,
            "monitor": "val_loss",
        }

        scheduler_type = self.train_config.scheduler_type
        scheduler_args = self.train_config.scheduler_args

        if scheduler_type == "warmup_cosine":
            max_epochs = self.train_config.max_epochs
            steps_per_epoch = math.ceil(
                self.trainer.estimated_stepping_batches / max_epochs
            )
            optim_conf["lr_scheduler"] = {
                "scheduler": warmup_cosine_scheduler(
                    optimizer, steps_per_epoch, max_epochs, **scheduler_args
                ),
                "interval": "step",
                "frequency": 1,
            }
        elif scheduler_type != "default":
            # Create scheduler using timm
            scheduler, _ = create_scheduler_v2(
                optimizer, sched=scheduler_type, **scheduler_args
            )

            optim_conf["lr_scheduler"] = {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            }

        return optim_conf

    def lr_scheduler_step(
        self, scheduler: Any, optimizer_idx: int, metric: float | None = None
    ) -> None:  # type: ignore[override]
        if hasattr(scheduler, "step_update"):
            scheduler.step(epoch=self.current_epoch, metric=metric)
            scheduler.step_update(num_updates=self.global_step)
        else:
            if metric is None:
                scheduler.step()
            else:
                scheduler.step(metric)

    def _shared_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int, prefix: str
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]

        # Forward pass
        outputs = self.model(inputs)

        # Calculate loss and log named components
        batch_context = {
            k: v for k, v in batch.items() if k not in ("inputs", "targets")
        }
        batch_size = inputs.shape[0]
        # The epoch values of the held-out splits are averaged over the DDP ranks.
        sync_dist = prefix != "train_"

        loss = self.criterion(outputs, targets, **batch_context)
        self.log(
            f"{prefix}loss",
            loss,
            prog_bar=True,
            batch_size=batch_size,
            sync_dist=sync_dist,
        )
        components = self.criterion.loss_components(outputs, targets, **batch_context)
        for name, value in components.items():
            self.log(
                f"{prefix}{name}", value, batch_size=batch_size, sync_dist=sync_dist
            )

        # Metrics
        metric_collection = {
            "train_": self.train_metrics,
            "val_": self.val_metrics,
            "test_": self.test_metrics,
        }[prefix]

        if isinstance(outputs, tuple | list):
            outputs_detached = tuple(o.detach() for o in outputs)
        else:
            outputs_detached = outputs.detach()

        metric_collection.update(outputs_detached, targets.detach())

        return loss

    def training_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        return self._shared_step(batch, batch_idx, "train_")

    def validation_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        return self._shared_step(batch, batch_idx, "val_")

    def test_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """The loss terms and the metric collection on one batch of a held-out fold.

        The computation of :meth:`validation_step`, logged under ``test_``. ``trainer.test``
        runs it: at the end of training with ``train_single(run_test=True)``, and on a
        finished run with ``tools/export_metrics.py``.
        """
        return self._shared_step(batch, batch_idx, "test_")

    def on_test_epoch_end(self) -> None:
        metrics = self.test_metrics.compute()
        self.test_metric_names = sorted(key.removeprefix("test_") for key in metrics)
        self.log_dict(metrics, sync_dist=True)
        self.test_metrics.reset()

    def on_after_backward(self) -> None:
        # Losses with trainable state may need gradients before Lightning
        # clears them for validation (see UncertaintyWeightedLoss).
        hook = getattr(self.criterion, "on_after_backward", None)
        if callable(hook):
            hook()

    def on_train_epoch_end(self):
        # Log aggregated metrics
        metrics = self.train_metrics.compute()
        self.log_dict(metrics, sync_dist=True)
        self.train_metrics.reset()
        # Losses with trainable state (e.g. UncertaintyWeightedLoss) may
        # update it at epoch boundaries.
        hook = getattr(self.criterion, "on_train_epoch_end", None)
        if callable(hook):
            hook()

    def _resolve_val_scatter_spec(self) -> tuple[Any, dict[str, str]] | None:
        """Return the Pearson metric + ``save_count_scatter`` kwargs to use.

        First matching key in :attr:`_SCATTER_DISPATCH` wins.  Queries
        ``val_metrics`` by bare name only -- ``MetricCollection.clone(
        prefix="val_")``'s ``__contains__`` rejects the prefixed form.
        Returns ``None`` when no dispatched key is present (silent skip).
        """
        for key, kwargs in self._SCATTER_DISPATCH:
            if key in self.val_metrics:
                return self.val_metrics[key], kwargs
        return None

    def on_validation_epoch_end(self) -> None:
        # Capture Pearson preds/targets *before* compute()/reset() clears
        # accumulator state.  Dispatch picks the absolute-or-differential
        # scatter based on which Pearson key the metric collection exposes.
        scatter_preds = None
        scatter_targets = None
        scatter_kwargs: dict[str, str] = {}
        if self.trainer.is_global_zero and not self.trainer.sanity_checking:
            spec = self._resolve_val_scatter_spec()
            if spec is not None:
                pearson_metric, scatter_kwargs = spec
                preds_list = pearson_metric.preds_list  # type: ignore[union-attr]
                targets_list = pearson_metric.targets_list  # type: ignore[union-attr]
                if isinstance(preds_list, torch.Tensor):
                    # DDP reduce with dist_reduce_fx="cat" pre-concatenates.
                    scatter_preds = preds_list.cpu().float().numpy()
                    scatter_targets = targets_list.cpu().float().numpy()  # type: ignore[union-attr]
                elif preds_list:
                    scatter_preds = torch.cat(preds_list).cpu().float().numpy()  # type: ignore[arg-type]
                    scatter_targets = torch.cat(targets_list).cpu().float().numpy()  # type: ignore[arg-type]

        # Log aggregated metrics, then reset.
        metrics = self.val_metrics.compute()
        self.log_dict(metrics, sync_dist=True)
        self.val_metrics.reset()

        # Write scatter plot (after metric bookkeeping).
        if scatter_preds is not None and scatter_targets is not None:
            trainer_log_dir = getattr(self.trainer.logger, "log_dir", None)
            save_dir = trainer_log_dir or self.trainer.default_root_dir or "."
            save_count_scatter(
                scatter_preds,
                scatter_targets,
                save_dir,
                self.current_epoch,
                **scatter_kwargs,
            )


class _FoldCheckpoint(ModelCheckpoint):
    """Keep the best score across log versions and save progress every epoch."""

    @property
    def state_key(self) -> str:
        # Keep Lightning's ModelCheckpoint key so an existing run restores
        # the same monitor, mode and ranking when the save policy changes.
        return super().state_key.replace(
            type(self).__qualname__, ModelCheckpoint.__qualname__, 1
        )

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # Lightning drops the ranking when CSVLogger allocates a new version.
        # Keep the original best path. New files belong to this invocation.
        super().load_state_dict({**state_dict, "dirpath": self.dirpath})

    def on_train_epoch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        # Lightning attaches this flag dynamically during Trainer setup.
        if getattr(trainer, "fast_dev_run", False):
            return
        super().on_train_epoch_end(trainer, pl_module)
        # Lightning's save_last may only run when the monitored score improves.
        self.last_model_path = self.format_checkpoint_name({}, filename="last")
        trainer.save_checkpoint(self.last_model_path)


def configure_callbacks(
    train_config: TrainConfig,
    existing_callbacks: list[pl.Callback] | None = None,
    enable_checkpointing: bool = True,
    use_logger: bool = True,
) -> list[pl.Callback]:
    """
    Helper to configure default callbacks (LearningRateMonitor, ModelCheckpoint,
    EarlyStopping, and ExponentialMovingAverage when ``ema_decay`` is set).
    Checkpoint selection and early stopping follow
    ``train_config.checkpoint_monitor`` / ``checkpoint_mode``.

    Args:
        train_config: Training configuration.
        existing_callbacks: List of user-provided callbacks.
        enable_checkpointing: Whether to enable checkpointing.
        use_logger: Whether to enable logging.

    Returns:
        List of configured callbacks.
    """
    current_callbacks = list(existing_callbacks) if existing_callbacks else []
    existing_types = {type(c) for c in current_callbacks}

    def add_if_missing(callback_cls, **kwargs):
        if callback_cls not in existing_types:
            current_callbacks.append(callback_cls(**kwargs))

    # 1. LearningRateMonitor
    if use_logger:
        add_if_missing(LearningRateMonitor, logging_interval="step")

    # 2. ModelCheckpoint
    if enable_checkpointing and not any(
        isinstance(cb, ModelCheckpoint) for cb in current_callbacks
    ):
        current_callbacks.append(
            _FoldCheckpoint(
                monitor=train_config.checkpoint_monitor,
                mode=train_config.checkpoint_mode,
                filename="checkpoint-{epoch:02d}-{val_loss:.4f}",
            )
        )

    # 3. EarlyStopping
    add_if_missing(
        EarlyStopping,
        monitor=train_config.checkpoint_monitor,
        patience=train_config.patience,
        mode=train_config.checkpoint_mode,
    )

    # 4. Exponential moving average of the weights
    if train_config.ema_decay is not None:
        add_if_missing(ExponentialMovingAverage, decay=train_config.ema_decay)

    return current_callbacks


def instantiate_model(
    model_config: ModelConfig,
    data_config: DataConfig,
    compile: bool = False,
) -> torch.nn.Module:
    """
    Instantiates just the user model (backbone) from configurations.
    """
    # derived arguments
    input_len = data_config.input_len
    output_len = data_config.output_len
    output_bin_size = data_config.output_bin_size

    # Instantiate user model
    model_cls_name = model_config.model_cls
    model_cls = import_class(model_cls_name)
    model_args = model_config.model_args

    logger.debug(f"Instantiating model {model_cls_name} with args: {model_args}")

    model = model_cls(
        input_len=input_len,
        output_len=output_len,
        output_bin_size=output_bin_size,
        **model_args,
    )

    if compile:
        model = torch.compile(model)

    return model  # type: ignore


def instantiate(
    model_config: ModelConfig,
    data_config: DataConfig,
    train_config: TrainConfig | None = None,
    compile: bool = False,
    genome_config: GenomeConfig | None = None,
    sampler_config: SamplerConfig | None = None,
) -> "CerberusModule":
    """
    Factory function to instantiate a CerberusModule from configurations.

    This function bridges the gap between static configurations and the runtime model.
    It extracts standard model arguments (input_len, output_len, output_bin_size) from
    the data configuration and instantiates the user's model class.

    Args:
        model_config: Model architecture configuration. Must contain model_cls, loss_cls, metrics_cls.
        data_config: Data inputs/outputs configuration.
        train_config: Training hyperparameters.
        compile: Whether to compile the model using torch.compile (default: False).
        genome_config: Genome configuration for logging.
        sampler_config: Sampler configuration for logging.

    Returns:
        Initialized CerberusModule ready for training.
    """
    model = instantiate_model(model_config, data_config, compile)

    # Instantiate criterion and metrics (injects count_pseudocount at construction time)
    metrics, criterion = instantiate_metrics_and_loss(model_config)

    logger.info(
        f"Instantiated CerberusModule (Model: {model_config.name}, Loss: {model_config.loss_cls})"
    )

    return CerberusModule(
        model=model,
        train_config=train_config,
        criterion=criterion,
        metrics=metrics,
        genome_config=genome_config,
        data_config=data_config,
        sampler_config=sampler_config,
        model_config=model_config,
    )


def check_task_count(model: object, *parts: object) -> int | None:
    """Refuse a loss or a metric collection built for another number of tasks.

    A part that is told the number of tasks (``num_tasks``) is built before the first batch,
    so a value that does not match the model's ``n_output_channels`` is found at the first
    step at best, and quietly projects the wrong contrasts at worst. The model's own task
    count is the one that counts.

    Args:
        model: The model, or anything with ``n_output_channels``.
        parts: The loss and the metric collection, or whatever declares ``num_tasks``.

    Returns:
        The number of tasks of the model, or ``None`` when it does not name them.

    Raises:
        ValueError: If a part was built for another number.
    """
    tasks = getattr(model, "n_output_channels", None)
    if not isinstance(tasks, int) or isinstance(tasks, bool):
        return None
    for part in parts:
        declared = getattr(part, "num_tasks", None)
        if (
            isinstance(declared, int)
            and not isinstance(declared, bool)
            and declared != tasks
        ):
            raise ValueError(
                f"{type(part).__name__} was built for {declared} tasks, and "
                f"{type(model).__name__} predicts {tasks}. Write num_tasks as the "
                "number of targets, or leave it out where the class reads it from the "
                "model"
            )
    return tasks


def _constructor_accepts(cls: type, name: str) -> bool:
    """Whether ``cls`` or any ancestor declares ``name`` as an explicit __init__
    parameter.

    Walks the MRO so a parameter forwarded through ``**kwargs`` to a base class
    (e.g. ``BPNetLoss(alpha, beta, **kwargs)`` -> ``MSEMultinomialLoss(...,
    count_pseudocount)``) still counts as accepted, while a ``**kwargs`` that
    only feeds an unrelated base (e.g. a torchmetrics ``Metric``) does not.
    """
    keyword_kinds = (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )
    for klass in cls.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        try:
            param = inspect.signature(init).parameters.get(name)
        except (ValueError, TypeError):
            continue
        if param is not None and param.kind in keyword_kinds:
            return True
    return False


def instantiate_metrics_and_loss(
    model_config: ModelConfig, device: torch.device | None = None
) -> tuple[MetricCollection, CerberusLoss]:
    """
    Instantiates metrics and loss functions from model configuration.

    Injects ``count_pseudocount`` from ``model_config`` into both the loss and
    metrics constructor arguments, and sets ``log_counts_include_pseudocount``
    on the metrics based on whether the loss class uses the pseudocount.

    Args:
        model_config: Model configuration (Pydantic ModelConfig).
        device: Optional device to move metrics and loss to.

    Returns:
        tuple: (metrics, criterion)
    """
    metrics, criterion, _ = configured_objective(model_config, device)
    return metrics, criterion


def configured_objective(
    model_config: ModelConfig,
    device: torch.device | None = None,
) -> tuple[MetricCollection, CerberusLoss, dict[str, Any]]:
    """Build the objective and expose the exact metric arguments used for scoring."""
    loss_cls = import_class(model_config.loss_cls)
    metrics_cls = import_class(model_config.metrics_cls)

    # Capability-based injection: pass each pseudocount only to a constructor
    # that declares it, via setdefault (explicit loss_args/metrics_args win).
    count_pseudocount = model_config.count_pseudocount
    # delta defaults to the model count pseudocount so loss and metrics shrink
    # the log-ratio identically; an explicit loss_args value overrides.
    delta_count_pseudocount = model_config.loss_args.get(
        "delta_count_pseudocount", count_pseudocount
    )
    pseudocount_defaults = {
        "count_pseudocount": count_pseudocount,
        "delta_count_pseudocount": delta_count_pseudocount,
        "log_counts_include_pseudocount": loss_cls.uses_count_pseudocount,
    }

    def _with_pseudocounts(cls: type, base_args: dict[str, Any]) -> dict[str, Any]:
        args = dict(base_args)
        for name, value in pseudocount_defaults.items():
            if _constructor_accepts(cls, name):
                args.setdefault(name, value)
        return args

    criterion = loss_cls(**_with_pseudocounts(loss_cls, model_config.loss_args))
    metric_args = _with_pseudocounts(metrics_cls, model_config.metrics_args)
    metrics = metrics_cls(**metric_args)
    if device is not None:
        metrics = metrics.to(device)
        criterion = criterion.to(device)
    return metrics, criterion, metric_args
