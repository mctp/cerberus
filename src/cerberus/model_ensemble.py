import dataclasses
import itertools
import json
import logging
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, cast

import torch
import yaml
from torch import nn

from cerberus.config import (
    CerberusConfig,
    DataConfig,
    GenomeConfig,
    ModelConfig,
)
from cerberus.dataset import CerberusDataset
from cerberus.genome import create_genome_folds, partition_fingerprint, resolve_folds
from cerberus.interval import Interval
from cerberus.module import instantiate_model
from cerberus.output import (
    ModelOutput,
    aggregate_intervals,
    aggregate_models,
    unbatch_modeloutput,
)
from cerberus.samplers import owning_fold

logger = logging.getLogger(__name__)


def parse_hparams_config(path: str | Path) -> CerberusConfig:
    """Parse a ``hparams.yaml`` file into a validated :class:`CerberusConfig`.

    Args:
        path: Path to the YAML file (typically written by Lightning's
            ``save_hyperparameters``).

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValidationError: If the YAML content fails schema validation.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"hparams file not found at: {p}")
    with open(p) as f:
        data = yaml.safe_load(f)
    return CerberusConfig.model_validate(data)


def find_latest_hparams(search_root: Path | str) -> Path:
    """Find the most recently modified hparams.yaml under the given root."""
    root = Path(search_root)
    candidates = list(root.rglob("hparams.yaml"))
    if not candidates:
        raise FileNotFoundError(f"No hparams.yaml found in {root}")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def trained_folds(run_dir: Path, fold: int | None = None) -> list[int | str]:
    """The trained folds of a run directory, or ``[fold]`` when that fold is one of them.

    Raises:
        FileNotFoundError: If ``run_dir`` has no ``ensemble_metadata.yaml``.
        ValueError: If ``fold`` is not a trained fold of the run.
    """
    metadata = run_dir / "ensemble_metadata.yaml"
    if not metadata.is_file():
        raise FileNotFoundError(
            f"{metadata} not found: {run_dir} is not a run directory"
        )
    # A legacy ensemble can have a named fold such as "single".
    record = cast(dict[str, list[int | str]], yaml.safe_load(metadata.read_text()))
    trained = [int(i) if str(i).isdigit() else i for i in record["folds"]]
    if fold is None:
        return trained
    if fold not in trained:
        raise ValueError(f"--fold {fold} is not a trained fold of {run_dir}: {trained}")
    return [fold]


def _fold_version(directory: Path) -> tuple[Path, dict[str, str] | None]:
    """Resolve the exported version once for prediction, reports and comparisons."""
    logs = directory / "lightning_logs"
    receipt = directory / "model.json"
    if receipt.is_file():
        export = json.loads(receipt.read_text())
        return logs / export["version"], export
    latest = max(
        logs.glob("version_*/hparams.yaml"),
        key=lambda p: int(p.parent.name.removeprefix("version_")),
        default=None,
    )
    return (latest or find_latest_hparams(directory)).parent, None


def fold_log_dir(directory: Path) -> Path:
    """Lightning log directory of the fold's published model."""
    return _fold_version(directory)[0]


def load_fold_config(
    directory: Path, *, expected_genome: GenomeConfig | None = None
) -> CerberusConfig:
    """Read the configuration that produced model.pt, even during an extension.

    A published version records its original partition. For an older model,
    compare the genome in hparams to the requested split when one is given.
    """
    logs, export = _fold_version(directory)
    config = parse_hparams_config(logs / "hparams.yaml")
    if export is not None:
        original = export["partition_fingerprint"]
    else:
        if expected_genome is None:
            return config
        source = config.genome_config
        original = partition_fingerprint(
            source.chrom_sizes, source.fold_type, source.fold_args
        )
    genome = expected_genome or config.genome_config
    if original != partition_fingerprint(
        genome.chrom_sizes, genome.fold_type, genome.fold_args
    ):
        raise ValueError(f"Genome partition differs from the model in {directory}")
    return config


def _parse_val_loss(path: Path) -> float:
    match = re.search(r"val_loss[=_](\d+\.?\d*)", path.name)
    if match is None:
        return float("inf")
    try:
        return float(match.group(1))
    except ValueError:
        return float("inf")


def select_best_checkpoint(checkpoints: list[Path]) -> Path:
    """Select the best checkpoint by lowest val_loss in filename."""
    if not checkpoints:
        raise ValueError("No checkpoints provided.")
    return sorted(checkpoints, key=lambda p: (_parse_val_loss(p), p.name))[0]


def _extract_backbone_state_dict_from_lightning(
    raw_state: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Strip Lightning/Cerberus prefixes and keep only backbone weights."""
    state_dict: dict[str, torch.Tensor] = {}
    for key, value in raw_state.items():
        if not key.startswith("model."):
            continue
        new_key = key[6:]
        if new_key.startswith("_orig_mod."):
            new_key = new_key[10:]
        state_dict[new_key] = value
    return state_dict


def load_backbone_weights_from_checkpoint(
    model: nn.Module,
    checkpoint_path: Path | str,
    device: torch.device | str,
    strict: bool = True,
) -> None:
    """Load backbone weights from either a clean ``model.pt`` or Lightning ``.ckpt``."""
    if isinstance(device, str):
        device = torch.device(device)
    checkpoint_path = Path(checkpoint_path)

    if checkpoint_path.suffix == ".pt":
        logger.info("Loading clean state dict: %s", checkpoint_path)
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict, strict=strict)
        return

    if checkpoint_path.suffix != ".ckpt":
        raise ValueError(
            f"Unsupported checkpoint format '{checkpoint_path.suffix}' for {checkpoint_path}"
        )

    logger.info("Loading Lightning checkpoint: %s", checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    raw_state = checkpoint.get("state_dict")
    if not isinstance(raw_state, dict):
        raise ValueError(f"Checkpoint missing 'state_dict' mapping: {checkpoint_path}")

    state_dict = _extract_backbone_state_dict_from_lightning(raw_state)
    if not state_dict:
        raise ValueError(
            f"No 'model.'-prefixed weights found in checkpoint: {checkpoint_path}"
        )

    model.load_state_dict(state_dict, strict=strict)


def load_backbone_weights_from_fold_dir(
    model: nn.Module,
    fold_dir: Path | str,
    device: torch.device | str,
    strict: bool = True,
) -> Path:
    """Load a model from ``fold_dir`` by preferring ``model.pt`` then best ``.ckpt``."""
    fold_dir = Path(fold_dir)
    pt_path = fold_dir / "model.pt"
    if pt_path.exists():
        load_backbone_weights_from_checkpoint(
            model=model,
            checkpoint_path=pt_path,
            device=device,
            strict=strict,
        )
        return pt_path

    checkpoints = list(fold_dir.glob("*.ckpt"))
    if not checkpoints:
        checkpoints = list(fold_dir.rglob("*.ckpt"))
    if not checkpoints:
        raise FileNotFoundError(
            f"No model.pt or .ckpt files found in fold directory: {fold_dir}"
        )

    ckpt_path = select_best_checkpoint(checkpoints)
    load_backbone_weights_from_checkpoint(
        model=model,
        checkpoint_path=ckpt_path,
        device=device,
        strict=strict,
    )
    return ckpt_path


class ModelEnsemble(nn.ModuleDict):
    """
    Wraps a dictionary of models (fold_idx -> model) and manages
    selection based on genomic intervals.
    """

    def __init__(
        self,
        checkpoint_path: Path | str,
        model_config: ModelConfig | None = None,
        data_config: DataConfig | None = None,
        genome_config: GenomeConfig | None = None,
        device: torch.device | str | None = None,
        fold: int | None = None,
    ):
        """
        Args:
            checkpoint_path: Training root directory containing
                ``ensemble_metadata.yaml`` and ``fold_N/`` subdirs.
            model_config / data_config / genome_config: Optional overrides
                of the values parsed from the training-root ``hparams.yaml``.
            device: Inference device. Auto-selects CUDA → CPU if ``None``.
            fold: Load only this specific fold's model. When ``None`` (default),
                load every fold in ``ensemble_metadata.yaml``. Useful for
                per-fold tools (attribution, TF-MoDISco export) that would
                otherwise waste memory loading unused folds.
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            device = torch.device(device)

        path = Path(checkpoint_path)
        if not path.is_dir():
            raise ValueError(f"checkpoint_path must be a directory: {path}")

        overrides = {}
        if model_config is not None:
            overrides["model_config_"] = model_config
        if data_config is not None:
            overrides["data_config"] = data_config
        if genome_config is not None:
            overrides["genome_config"] = genome_config

        # Published folds can have distinct fitted model settings. Resolve each
        # from its own export before loading weights, keeping a single routing split.
        configs: dict[int | str, CerberusConfig] = {}
        splits: dict[str, tuple[int, int]] = {}
        indices = []
        if (path / "ensemble_metadata.yaml").is_file():
            indices = trained_folds(path, fold)
            routing = None
            for index in indices:
                directory = path / f"fold_{index}"
                if (directory / "model.json").is_file() or any(
                    directory.rglob("hparams.yaml")
                ):
                    config = load_fold_config(directory, expected_genome=routing)
                    if routing is None:
                        routing = config.genome_config
                    if config.genome_config.fold_args.get("test_fold") is not None:
                        splits[str(index)] = resolve_folds(config.genome_config)
                    configs[index] = config.model_copy(update=overrides)
        if configs:
            self.cerberus_config = next(iter(configs.values()))
        else:
            # Old runs may only have one shared hparams.yaml at the root.
            self.cerberus_config = load_fold_config(path).model_copy(update=overrides)
        for index in indices:
            configs.setdefault(index, self.cerberus_config)

        model_config = self.cerberus_config.model_config_
        data_config = self.cerberus_config.data_config
        genome_config = self.cerberus_config.genome_config

        loader = _ModelManager(
            path,
            model_config,
            data_config,
            genome_config,
            device,
            fold=fold,
            configs=configs,
        )
        models, folds = loader.load_models_and_folds()

        super().__init__(models)
        self.folds = folds
        # Shared legacy hparams have no per-model split. Only those use rotation.
        self._splits = {
            key: splits[key]
            if key in splits
            else resolve_folds({"k": len(folds)}, int(key))
            for key in models
            if folds and key.isdecimal()
        }
        self.device = device

    def _resolve_use_folds(self, use_folds: list[str] | None) -> list[str]:
        """
        Resolves the default folds to use if not provided.
        Default logic:
        - If single-fold model (1 loaded model): use ["train", "test", "val"] (all)
        - If multi-fold model: use ["test", "val"]
        """
        if use_folds is not None:
            return use_folds

        if len(self) == 1:
            return ["train", "test", "val"]
        else:
            return ["test", "val"]

    def forward(
        self,
        x: torch.Tensor,
        intervals: list[Interval] | None = None,
        use_folds: list[str] | None = None,
        aggregation: str = "model",  # "model", "interval+model"
    ) -> ModelOutput:
        """
        Runs the forward pass on selected models and aggregates their outputs.

        This method identifies which models to run based on the provided `intervals` (using the
        fold configuration) and the `use_folds` filter. It then aggregates the results according
        to the specified `aggregation` strategy.

        Args:
            x (torch.Tensor): Input tensor of shape (Batch, Channels, Length). The length must
                match the model's expected input length.
            intervals (list[Interval] | None): Optional list of genomic intervals corresponding to
                the inputs in `x`. Used to determine which fold-specific models to execute.
                If provided, must have the same length as the batch dimension of `x`.
                If None, all loaded models run without interval routing.
            use_folds (list[str] | None): List of fold roles to include in the ensemble. Allowed values
                are 'train', 'test', 'val'. Defaults to None (resolves based on ensemble size).
            aggregation (str): Strategy for aggregating model outputs.
                - "model": Aggregates outputs across models for the same input (returns batched output).
                - "interval+model": Aggregates across models AND merges overlapping intervals (returns single unbatched output).
                Defaults to "model".

        Returns:
            ModelOutput: The aggregated model output. The exact type depends on the models used.

        Raises:
            RuntimeError: If no models are selected for execution.
            ValueError: If `aggregation` is invalid or if `intervals` are missing when required.
        """
        # 1. Run models -> list[ModelOutput] (one per model, batched)
        batch_outputs, masks = self._forward_models(x, intervals, use_folds)

        if not batch_outputs:
            raise RuntimeError("No model outputs generated.")

        if aggregation == "model":
            # Aggregate over models, return batched [aggregated]
            return aggregate_models(batch_outputs, method="mean", masks=masks)

        if aggregation == "interval+model":
            if intervals is None:
                raise ValueError("Intervals are required for interval aggregation.")

            # Center intervals to output length
            centered_intervals = [
                i.center(self.cerberus_config.data_config.output_len) for i in intervals
            ]

            # Aggregate over models
            aggregated_batch = aggregate_models(
                batch_outputs, method="mean", masks=masks
            )
            output_cls = type(aggregated_batch)

            # Unbatch
            unbatched = unbatch_modeloutput(aggregated_batch, len(centered_intervals))

            # Merge over intervals
            merged = aggregate_intervals(
                unbatched,
                centered_intervals,
                output_len=self.cerberus_config.data_config.output_len,
                output_bin_size=self.cerberus_config.data_config.output_bin_size,
                output_cls=output_cls,
            )
            return merged

        raise ValueError(
            f"Unknown aggregation mode: {aggregation} (supported: 'model', 'interval+model')"
        )

    def _models_for_interval(self, interval: Interval, roles: list[str]) -> list[str]:
        """Route by the same unique center owner used when building the datasets."""
        owner = owning_fold(self.folds, interval.chrom, interval.start, interval.end)
        if owner is None:
            raise ValueError(f"No fold owns the center of {interval}")
        keys = []
        for key, (test, val) in self._splits.items():
            if (
                (owner == test and "test" in roles)
                or (owner == val and "val" in roles)
                or (owner not in (test, val) and "train" in roles)
            ):
                keys.append(key)
        if not keys:
            raise ValueError(
                f"No trained model for {roles} at {interval} (fold {owner})"
            )
        return keys

    def _forward_models(
        self,
        x: torch.Tensor,
        intervals: list[Interval] | None = None,
        use_folds: list[str] | None = None,
    ) -> tuple[list[ModelOutput], list[torch.Tensor] | None]:
        """Run the forward pass, routing each sample to the correct fold models.

        When *intervals* are provided and a subset of roles is requested,
        each sample is routed to its fold-appropriate model(s) based on its
        interval.  Models that do not see a given sample produce zeros for
        that position, and a boolean mask is returned so the caller can
        average only over models that contributed to each sample.

        Args:
            x: Input tensor ``(Batch, Channels, Length)``.
            intervals: Optional per-sample intervals for fold routing.
            use_folds: Fold roles to include (``'train'``, ``'test'``,
                ``'val'``).

        Returns:
            ``(outputs, masks)`` where *outputs* is one ``ModelOutput`` per
            model (full-batch shaped) and *masks* is a parallel list of
            ``(B,)`` bool tensors indicating which samples each model
            contributed to.  *masks* is ``None`` when every model sees
            every sample (no intervals, all roles, or no folds).
        """
        use_folds = self._resolve_use_folds(use_folds)
        batch_size = x.shape[0]

        if (
            not intervals
            or not self.folds
            or {"train", "val", "test"} <= set(use_folds)
        ):
            # No routing needed — run all models on full batch
            batch_outputs = []
            with torch.no_grad():
                for model in self.values():
                    batch_outputs.append(model(x))
            return batch_outputs, None

        # -- Per-sample routing --
        # Map each model index to the list of sample indices it should process
        model_to_samples: dict[str, list[int]] = defaultdict(list)
        for i, interval in enumerate(intervals):
            for key in self._models_for_interval(interval, use_folds):
                model_to_samples[key].append(i)

        # -- Run each model on its sub-batch and scatter back --
        batch_outputs: list[ModelOutput] = []
        masks: list[torch.Tensor] = []

        with torch.no_grad():
            for key, sample_indices in model_to_samples.items():
                idx_tensor = torch.tensor(
                    sample_indices, device=x.device, dtype=torch.long
                )

                sub_x = x[idx_tensor]
                sub_out = self[key](sub_x)

                # Scatter sub_out into full-batch-shaped output.
                # Non-participating positions are filled with zeros.  The fill
                # value is irrelevant: aggregate_models() multiplies by the
                # boolean mask (0.0 for non-contributing positions) before
                # summing, so any fill value × 0.0 = 0.0 — it never reaches
                # the output.  Zero is used because torch.zeros is cheap and
                # the masks (returned alongside) are the authoritative record
                # of which samples each model contributed to.
                full_out_fields: dict[str, Any] = {}
                for field in dataclasses.fields(sub_out):
                    val = getattr(sub_out, field.name)
                    if isinstance(val, torch.Tensor):
                        full = torch.zeros(
                            (batch_size, *val.shape[1:]),
                            dtype=val.dtype,
                            device=val.device,
                        )
                        full[idx_tensor] = val
                        full_out_fields[field.name] = full
                    else:
                        full_out_fields[field.name] = val

                output_cls = type(sub_out)
                batch_outputs.append(output_cls(**full_out_fields))

                mask = torch.zeros(batch_size, dtype=torch.bool, device=x.device)
                mask[idx_tensor] = True
                masks.append(mask)

        return batch_outputs, masks

    def predict_intervals_batched(
        self,
        intervals: Iterable[Interval],
        dataset: CerberusDataset,
        use_folds: list[str] | None = None,
        aggregation: str = "model",
        batch_size: int = 64,
    ) -> Iterator[tuple[ModelOutput, list[Interval]]]:
        """
        Runs prediction for a sequence of intervals in batches, yielding results as they are computed.

        This method is a generator that duplicates the batch processing logic of `predict_intervals`
        but returns each batch immediately instead of aggregating everything at the end.

        Args:
            intervals: Iterable of genomic intervals.
            dataset: Dataset for input retrieval.
            use_folds: List of folds to use. Defaults to None (resolves based on ensemble size).
            aggregation: Aggregation mode ("model" or "interval+model").
            batch_size: Batch size.

        Yields:
            tuple[ModelOutput, list[Interval]]: A tuple containing the batch output and the list of
            intervals in that batch.

            If aggregation="model", ModelOutput is batched.
            If aggregation="interval+model", ModelOutput is merged/unbatched for that batch's spatial extent.
        """
        use_folds = self._resolve_use_folds(use_folds)
        input_len = dataset.data_config.input_len

        if aggregation not in ["model", "interval+model"]:
            raise ValueError(
                f"aggregation must be 'model' or 'interval+model', got '{aggregation}'"
            )

        for batch_intervals_tuple in itertools.batched(intervals, batch_size):
            batch_intervals = list(batch_intervals_tuple)

            # 1. Validate Interval Lengths
            for interval in batch_intervals:
                if len(interval) != input_len:
                    raise ValueError(
                        f"Interval length {len(interval)} does not match model input length {input_len}. "
                        f"Interval: {interval}"
                    )

            # 2. Prepare Batch Data
            inputs_list = []
            for interval in batch_intervals:
                data = dataset.get_interval(interval)
                inputs_list.append(data["inputs"])

            # Stack into (Batch, Channels, Length)
            batch_inputs = torch.stack(inputs_list).to(self.device)

            # 3. Run Models
            batched_output = self.forward(
                batch_inputs,
                intervals=batch_intervals,
                use_folds=use_folds,
                aggregation=aggregation,
            )

            yield batched_output, batch_intervals

    def predict_intervals(
        self,
        intervals: Iterable[Interval],
        dataset: CerberusDataset,
        use_folds: list[str] | None = None,
        aggregation: str = "model",
        batch_size: int = 64,
    ) -> ModelOutput:
        """
        Runs prediction for a sequence of intervals, batching them efficiently.

        This method iterates over the provided intervals, fetches input data from the dataset,
        runs the model ensemble, and aggregates the results into a single unified output.

        Input Constraints:
        - All intervals must have a length exactly equal to ``dataset.data_config.input_len``.
        - The `dataset` must be configured to provide "inputs".

        Args:
            intervals (Iterable[Interval]): An iterable of genomic intervals to predict on.
                Each interval must match the model's input length.
            dataset (CerberusDataset): The dataset used to retrieve input sequences/signals
                for the intervals.
            use_folds (list[str] | None): Folds to use (e.g., ["test"]). Defaults to None (resolves based on ensemble size).
            aggregation (str): Aggregation mode ("model" or "interval+model"). Defaults to "model".
            batch_size (int): Number of intervals to process in a single batch. Defaults to 64.

        Returns:
            ModelOutput: A single aggregated ModelOutput object containing the merged predictions
            for all provided intervals.

        Raises:
            RuntimeError: If no results are generated (e.g., input `intervals` was empty).
        """
        use_folds = self._resolve_use_folds(use_folds)
        output_len = dataset.data_config.output_len

        results = []
        output_cls = None

        for batched_output, batch_intervals in self.predict_intervals_batched(
            intervals, dataset, use_folds, aggregation, batch_size
        ):
            output_cls = type(batched_output)

            if aggregation == "interval+model":
                # Result is already merged for the batch
                out_dict = dataclasses.asdict(batched_output)
                out_int = batched_output.out_interval
                results.append((out_dict, out_int))
            else:
                # Result is batched
                unbatched = unbatch_modeloutput(batched_output, len(batch_intervals))
                for interval, output in zip(batch_intervals, unbatched, strict=True):
                    output_interval = interval.center(output_len)
                    results.append((output, output_interval))

        # 4. Final Aggregation
        if not results:
            raise RuntimeError("No results generated.")

        outputs_list = [r[0] for r in results]
        intervals_list = [r[1] for r in results]

        merged = aggregate_intervals(
            outputs_list,
            intervals_list,
            output_len=output_len,
            output_bin_size=self.cerberus_config.data_config.output_bin_size,
            output_cls=output_cls,
        )
        return merged

    def predict_output_intervals(
        self,
        intervals: Iterable[Interval],
        dataset: CerberusDataset,
        stride: int | None = None,
        use_folds: list[str] | None = None,
        aggregation: str = "model",
        batch_size: int = 64,
    ) -> list[ModelOutput]:
        """
        Predicts outputs for arbitrary target intervals by tiling them with fixed-length inputs.

        For each target interval in `intervals`, this method generates a series of overlapping
        input intervals (of length `input_len`) that cover the target, respecting the
        configured `stride`. It then runs predictions and merges the results.

        Args:
            intervals (Iterable[Interval]): An iterable of target genomic intervals. These can be
                of arbitrary length (typically larger than the model output length).
            dataset (CerberusDataset): The dataset used to retrieve data. Must have `input_len`
                and `output_len` in `data_config`.
            stride (int | None): The stride/step size for tiling input intervals.
                If None, defaults to output_len // 2.
            use_folds (list[str] | None): Folds to use. Defaults to None (resolves based on ensemble size).
            aggregation (str): Aggregation mode. Defaults to "model".
            batch_size (int): Batch size for processing tiles. Defaults to 64.

        Returns:
            list[ModelOutput]: A list of ModelOutput objects, one for each interval in `intervals`.
        """
        use_folds = self._resolve_use_folds(use_folds)
        input_len = dataset.data_config.input_len
        output_len = dataset.data_config.output_len

        if stride is None:
            stride = output_len // 2

        offset = (input_len - output_len) // 2

        results = []

        for target in intervals:
            target_input_intervals = []
            current_start = target.start

            while current_start < target.end:
                # Calculate input interval corresponding to output window at current_start
                input_start = current_start - offset
                input_end = input_start + input_len

                target_input_intervals.append(
                    Interval(target.chrom, input_start, input_end, target.strand)
                )

                current_start += stride

            if target_input_intervals:
                prediction = self.predict_intervals(
                    target_input_intervals,
                    dataset,
                    use_folds=use_folds,
                    aggregation=aggregation,
                    batch_size=batch_size,
                )
                results.append(prediction)

        return results


class _ModelManager:
    """
    Manages loading and caching of models for different folds.

    Prefers clean ``model.pt`` state dicts (written by training since the
    pretrained-weight-loading update) and falls back to Lightning ``.ckpt``
    checkpoints for backward compatibility with older training runs.
    """

    def __init__(
        self,
        checkpoint_path: Path | str,
        model_config: ModelConfig,
        data_config: DataConfig,
        genome_config: GenomeConfig,
        device: torch.device,
        fold: int | None = None,
        configs: dict[int | str, CerberusConfig] | None = None,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.model_config = model_config
        self.data_config = data_config
        self.genome_config = genome_config
        self.device = device

        self.cache: dict[str, nn.Module] = {}

        self.fold_indices = (
            list(configs) if configs else trained_folds(self.checkpoint_path, fold)
        )
        self.configs = {f"fold_{i}": c for i, c in (configs or {}).items()}

        # Create fold mappings for routing
        self.folds = create_genome_folds(
            genome_config.chrom_sizes,
            genome_config.fold_type,
            genome_config.fold_args,
        )

    def load_models_and_folds(self) -> tuple[dict[str, nn.Module], list]:
        """
        Loads models and fold configuration.

        Prefers ``model.pt`` (clean state dict) when available, falling back
        to the best Lightning ``.ckpt`` checkpoint otherwise.
        """
        models_dict = {}

        for fold_idx in self.fold_indices:
            fold_dir = self.checkpoint_path / f"fold_{fold_idx}"
            key = f"fold_{fold_idx}"
            if not fold_dir.is_dir():
                logger.warning(
                    "Fold directory missing for fold %s: %s", fold_idx, fold_dir
                )
                continue
            try:
                models_dict[str(fold_idx)] = self._load_model_from_fold(key, fold_dir)
            except FileNotFoundError:
                logger.warning(
                    "No checkpoint found for fold %s in %s", fold_idx, fold_dir
                )

        return models_dict, self.folds

    def _load_model_from_fold(self, key: str, fold_dir: Path) -> nn.Module:
        """
        Load one fold model, caching by key for repeated use.
        """
        if key in self.cache:
            return self.cache[key]

        config = self.configs.get(key)
        model = instantiate_model(
            model_config=config.model_config_ if config else self.model_config,
            data_config=config.data_config if config else self.data_config,
        )
        checkpoint_path = load_backbone_weights_from_fold_dir(
            model=model,
            fold_dir=fold_dir,
            device=self.device,
            strict=True,
        )
        logger.info("Loaded model for %s from %s", key, checkpoint_path)
        model.to(self.device)
        model.eval()

        self.cache[key] = model
        return model


def update_ensemble_metadata(root_dir: Path | str, fold: int):
    """
    Updates or creates ensemble_metadata.yaml in the root directory
    to include the specified fold.
    """
    path = Path(root_dir)
    path.mkdir(parents=True, exist_ok=True)
    meta_path = path / "ensemble_metadata.yaml"

    existing_folds: set[int] = set()
    if meta_path.exists():
        with open(meta_path) as f:
            try:
                meta = yaml.safe_load(f)
                if meta and "folds" in meta:
                    existing_folds = set(meta["folds"])
            except yaml.YAMLError:
                logger.warning(
                    f"Corrupt ensemble metadata at {meta_path}; "
                    "existing fold information will be lost"
                )

    existing_folds.add(fold)

    with open(meta_path, "w") as f:
        yaml.dump({"folds": sorted(list(existing_folds))}, f)
