#!/usr/bin/env python
"""Export attribution arrays for TF-MoDISco from a trained Cerberus model.

This script:
1. Loads a trained Cerberus model (prefer ``model.pt``, fallback ``.ckpt``).
2. Builds a datamodule from the training ``hparams.yaml``.
3. Collects one-hot DNA inputs (``ohe.npz``) and sequence attributions
   (``shap.npz``) using Captum Integrated Gradients (default), Captum
   DeepLiftShap, or mutation-based in-silico mutagenesis (ISM), with optional
   off-simplex gradient correction for Integrated Gradients attributions.

Notes
-----
- NPZ outputs are written using the default ``arr_0`` key, matching
  ``modisco motifs`` expectations.
- For ``peak`` samplers, this tool defaults to positive intervals only
  (``IntervalSampler`` source), which is generally preferred for motif discovery.
- This tool only exports attribution inputs. Run TF-MoDISco separately with
  ``tools/run_tfmodisco.py`` or the upstream ``modisco`` CLI.

The readout (the scalar that is attributed) is named in one of two ways:

- ``--target-mode`` with ``--target-channel`` / ``--target-cond-a`` / ``--target-cond-b``:
  nine named reductions, tasks by position.
- ``--quantity`` with ``--branch``, ``--basis`` and ``--basis-row``: the two parts of a
  readout by name, as the library defines them. ``--quantity`` is the value read per task
  (:class:`cerberus.quantity.Quantity`); ``--basis`` is how the tasks are combined
  (:class:`cerberus.contrast.ContrastBasis`: ``absolute``, ``one_vs_rest``, ``pairwise``, or
  the file of a saved lineage, PCA or custom basis); ``--basis-row`` is one of its rows, by
  task name (``B_cell``, ``B_cell_vs_rest``, ``B_cell_minus_T_cell``)::

      python tools/export_tfmodisco_inputs.py --run-dir runs/x --output-dir out \\
          --quantity log_counts --basis one_vs_rest --basis-row B_cell_vs_rest
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from _readout_cli import (
    NamedReadout,
    add_expected_ig_arguments,
    add_readout_arguments,
    named_readout,
)
from _step_cli import StepParser
from torch.utils.data import DataLoader

import cerberus
from cerberus.config import CerberusConfig
from cerberus.datamodule import CerberusDataModule
from cerberus.dataset import CerberusDataset
from cerberus.interpret import (
    TARGET_REDUCTIONS,
    AttributionTarget,
    ReadoutBackend,
    compute_ism_attributions,
    compute_taylor_ism_attributions,
    expected_integrated_gradients,
    input_x_gradient,
    mean_center_attributions,
    resolve_ism_span,
    saliency,
    shuffled_references,
)
from cerberus.model_ensemble import ModelEnsemble
from cerberus.utils import resolve_device

logger = logging.getLogger(__name__)

_INTERVAL_WITH_STRAND_RE = re.compile(r"^([^:]+):(\d+)-(\d+)\(([+-])\)$")
_INTERVAL_NO_STRAND_RE = re.compile(r"^([^:]+):(\d+)-(\d+)$")
_DELTA_TARGET_MODES = frozenset({"delta_log_counts", "delta_profile_window_sum"})
# The flags that name the readout the --target-mode way, and those that belong to --quantity.
_TARGET_MODE_FLAGS = (
    "target_mode",
    "target_channel",
    "target_cond_a",
    "target_cond_b",
    "bin_index",
    "chrombpnet_accessibility_only",
)
_QUANTITY_FLAGS = ("branch", "basis", "basis_row")


def _check_readout_flags(args: argparse.Namespace, written: frozenset[str]) -> None:
    """A readout named both ways is refused.

    ``--target-mode`` and ``--quantity`` each name the whole readout, so a command line
    that gives ``--quantity`` together with a ``--target-mode`` flag would leave one of
    them unused without notice. That happens when two configuration files are merged:
    merging keeps the keys of both, and a step drops a flag by setting it to ``null``.
    """

    def spelled(flags: Sequence[str]) -> str:
        return ", ".join("--" + flag.replace("_", "-") for flag in flags)

    given = [flag for flag in _TARGET_MODE_FLAGS if flag in written]
    if args.quantity is None:
        orphans = [flag for flag in _QUANTITY_FLAGS if getattr(args, flag) is not None]
        if orphans:
            raise ValueError(
                f"{spelled(orphans)} belong(s) to --quantity, which is not given"
            )
    elif given:
        raise ValueError(
            f"--quantity names the whole readout, and so does {spelled(given)}. Give one "
            "of the two (in a step of an experiment configuration, a flag set to null is "
            "left out). With --quantity the branch is --branch and one bin is "
            "--window-start i --window-end i+1"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = StepParser(
        description=(
            "Export TF-MoDISco-compatible inputs (ohe.npz + shap.npz) from a trained "
            "Cerberus model."
        )
    )

    parser.add_argument(
        "--run-dir",
        "--checkpoint-dir",
        dest="checkpoint_dir",
        type=Path,
        required=True,
        help=(
            "Training root directory containing ensemble_metadata.yaml, "
            "hparams.yaml, and fold_N/ subdirectories "
            "(the standard ModelEnsemble layout). --checkpoint-dir is the same flag "
            "under its earlier name."
        ),
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=0,
        help="Fold index to load from the ensemble.",
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test", "all"],
        default="test",
        help=(
            "Dataset split to draw intervals from. ``all`` iterates the full "
            "sampler interval set without fold splitting (ignores any "
            "test_fold / val_fold in genome_config.fold_args)."
        ),
    )
    parser.add_argument(
        "--intervals-path",
        type=Path,
        default=None,
        help=(
            "Optional peak/interval BED(narrowPeak) path override. "
            "Replaces sampler_config.sampler_args['intervals_path'] from hparams.yaml, "
            "allowing TF-MoDISco exports on custom interval sets (e.g. shared/unique peaks)."
        ),
    )
    parser.add_argument(
        "--intervals-as-simple-sampler",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "When --intervals-path is provided, replace the training sampler with "
            "a plain IntervalSampler over that file. Useful for interpretation on an "
            "already-materialised positive-split BED because it avoids rebuilding "
            "peak/background samplers."
        ),
    )
    parser.add_argument(
        "--n-examples",
        type=int,
        default=2000,
        help="Number of examples to export.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for attribution/export.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader workers for export.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help=(
            "Random seed for datamodule sampling. "
            "Use the same value as training script --seed (default: 42)."
        ),
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: auto, cpu, cuda, cuda:0, mps, ...",
    )

    parser.add_argument(
        "--chrombpnet-accessibility-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "For ChromBPNet / MultitaskChromBPNet checkpoints, attribute the "
            "accessibility branch only (the accessibility_model sub-module). "
            "Excludes the frozen bias branch from the scalar target so motif "
            "discovery captures regulatory grammar without Tn5 bias "
            "contamination. Default: auto -- use the accessibility_model branch "
            "when the checkpoint exposes it."
        ),
    )
    parser.add_argument(
        "--attribution-method",
        choices=[
            "integrated_gradients",
            "expected_ig",
            "saliency",
            "input_x_gradient",
            "deep_lift_shap",
            "ism",
            "taylor_ism",
        ],
        default="integrated_gradients",
        help=(
            "Attribution method. 'integrated_gradients' uses Captum from a zero "
            "baseline; 'expected_ig' integrates from --n-references shuffled "
            "references instead and writes the complete allocation "
            "(cerberus.interpret.expected_integrated_gradients); 'saliency' is the raw "
            "input gradient and 'input_x_gradient' that gradient times the sequence "
            "(both from Captum); 'deep_lift_shap' uses Captum DeepLiftShap; "
            "'ism' computes mutation deltas via 3*L forward passes per batch; "
            "'taylor_ism' is a first-order Taylor approximation of 'ism' "
            "(one forward + one backward per batch, ~100x faster at peak widths, "
            "bit-identical to 'ism' on linear models; see Sasse et al. 2024). "
            "The three estimators of cerberus.interpret (expected_ig, saliency, "
            "input_x_gradient) need the readout named by --quantity."
        ),
    )
    # --ig-steps is the step count of both integrated_gradients and expected_ig here; the
    # default is the one this tool has always used.
    add_expected_ig_arguments(parser, steps=64, group="")
    parser.add_argument(
        "--ig-internal-batch-size",
        type=int,
        default=None,
        help="Optional internal batch size for Integrated Gradients.",
    )
    parser.add_argument(
        "--dls-n-baselines",
        type=int,
        default=20,
        help="Number of baselines per sequence for DeepLiftShap.",
    )
    parser.add_argument(
        "--dls-baseline-strategy",
        choices=["shuffle", "zero"],
        default="shuffle",
        help="DeepLiftShap baseline strategy: mononucleotide shuffle or all-zero baselines.",
    )
    parser.add_argument(
        "--dls-warning-threshold",
        type=float,
        default=1e-3,
        help="Warn when DeepLiftShap max |convergence delta| exceeds this threshold.",
    )
    parser.add_argument(
        "--ism-start",
        type=int,
        default=None,
        help=(
            "Inclusive input-base start index for ISM / Taylor-ISM mutations. "
            "Default: 0 (full-length ISM)."
        ),
    )
    parser.add_argument(
        "--ism-end",
        type=int,
        default=None,
        help=(
            "Exclusive input-base end index for ISM / Taylor-ISM mutations. "
            "Default: input length (full-length ISM)."
        ),
    )
    parser.add_argument(
        "--off-simplex-gradient-correction",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Apply off-simplex correction to Integrated Gradients attributions: "
            "subtract, at each input position, the mean attribution across "
            "nucleotides (for arrays shaped (N, 4, L): "
            "attrs -= attrs.mean(axis=1, keepdims=True)). Ignored for ISM."
        ),
    )

    parser.add_argument(
        "--target-mode",
        choices=sorted(TARGET_REDUCTIONS),
        default="log_counts",
        help="Scalar output target used for attribution.",
    )
    parser.add_argument(
        "--target-channel",
        type=int,
        default=0,
        help="Target channel index (absolute-target modes).",
    )
    parser.add_argument(
        "--target-cond-a",
        type=int,
        default=0,
        help=(
            "Condition A channel index for delta_log_counts / "
            "delta_profile_window_sum. Delta is condition B minus condition A."
        ),
    )
    parser.add_argument(
        "--target-cond-b",
        type=int,
        default=1,
        help=(
            "Condition B channel index for delta_log_counts / "
            "delta_profile_window_sum. Delta is condition B minus condition A."
        ),
    )
    parser.add_argument(
        "--bin-index",
        type=int,
        default=None,
        help="Output bin index for *_bin target modes (default: center bin).",
    )
    parser.add_argument(
        "--window-start",
        type=int,
        default=None,
        help="Start bin (inclusive) for *_window_sum target modes.",
    )
    parser.add_argument(
        "--window-end",
        type=int,
        default=None,
        help="End bin (exclusive) for *_window_sum target modes.",
    )
    add_readout_arguments(
        parser,
        default_quantity=None,
        window=False,
        note="Name the readout by its parts instead of --target-mode. ",
    )

    parser.add_argument(
        "--include-sources",
        type=str,
        default=None,
        help=(
            "Comma-delimited interval_source filters (from dataset['interval_source']). "
            "Example: IntervalSampler. If omitted and sampler_type=peak, defaults "
            "to the positive source inferred from the split sampler."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write ohe.npz and shap.npz.",
    )
    parser.add_argument(
        "--ohe-name",
        type=str,
        default="ohe.npz",
        help="Output filename for one-hot sequences.",
    )
    parser.add_argument(
        "--attr-name",
        type=str,
        default="shap.npz",
        help="Output filename for attributions.",
    )
    parser.add_argument(
        "--intervals-name",
        type=str,
        default="intervals.tsv",
        help=(
            "Output filename for exported interval metadata TSV "
            "(one row per example, aligned to NPZ row order)."
        ),
    )
    parser.add_argument(
        "--meta-name",
        type=str,
        default="attribution_meta.json",
        help="Output filename for export metadata JSON.",
    )

    parser.add_check(_check_readout_flags)
    parser.add_check(_check_estimator_flags)
    return parser


#: Estimators of :mod:`cerberus.interpret`, which take the readout and its weights apart.
_LIBRARY_ESTIMATORS = ("expected_ig", "saliency", "input_x_gradient")


def _check_estimator_flags(args: argparse.Namespace, written: frozenset[str]) -> None:
    """The estimators of the library read the readout by name, and only ``expected_ig``
    integrates."""
    if args.attribution_method in _LIBRARY_ESTIMATORS and args.quantity is None:
        raise ValueError(
            f"--attribution-method {args.attribution_method} needs the readout named by "
            "--quantity (with --branch, --basis and --basis-row), not --target-mode"
        )
    if args.attribution_method != "expected_ig":
        for flag in ("n_references", "ig_engine"):
            if flag in written:
                raise ValueError(
                    f"--{flag.replace('_', '-')} belongs to --attribution-method "
                    "expected_ig"
                )
    elif args.n_references < 1:
        raise ValueError("--n-references must be at least 1")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line. A readout named both ways is refused."""
    return build_parser().parse_args(argv)


def _parse_include_sources(
    include_sources: str | None,
    sampler_type: str,
    peak_positive_source: str | None = None,
) -> set[str] | None:
    if include_sources is not None:
        return {x.strip() for x in include_sources.split(",") if x.strip()}

    # Peak sampler mixes positives + matched negatives. Default to positives.
    if sampler_type == "peak":
        if peak_positive_source is not None:
            return {peak_positive_source}
        # Backward-compatible fallback if sampler introspection is unavailable.
        return {"IntervalSampler", "ListSampler"}

    return None


def _infer_peak_positive_source(loader: object) -> str | None:
    dataset = getattr(loader, "dataset", None)
    if dataset is None:
        return None
    sampler = getattr(dataset, "sampler", None)
    if sampler is None:
        return None
    sub_samplers = getattr(sampler, "samplers", None)
    if not sub_samplers:
        return None
    return type(sub_samplers[0]).__name__


def _select_loader(datamodule: CerberusDataModule, split: str):
    if split == "train":
        return datamodule.train_dataloader()
    if split == "val":
        return datamodule.val_dataloader()
    if split == "test":
        return datamodule.test_dataloader()
    raise ValueError(f"Unsupported split: {split}")


def _build_all_intervals_loader(
    cfg: CerberusConfig, args: argparse.Namespace
) -> DataLoader:
    """Build a deterministic loader over the full sampler index space.

    Bypasses :class:`CerberusDataModule` (and therefore fold splitting) so
    ``--split all`` produces every interval the sampler would generate, not
    just the slice belonging to one fold.

    DataLoader kwargs mirror the DataModule's val/test loaders (``shuffle``,
    ``pin_memory``, ``worker_init_fn``, ``persistent_workers``,
    ``multiprocessing_context``) so worker seeding and host→device copies
    behave identically to the per-split paths.

    Note:
        Skipping the DataModule also skips ``prepare_data()``, so cached
        :class:`ComplexityMatchedSampler` metrics are not threaded through.
        For complexity-matched configs this means metrics are recomputed
        inline on first use — same intervals, slower start.
    """
    dataset = CerberusDataset(
        genome_config=cfg.genome_config,
        data_config=cfg.data_config,
        sampler_config=cfg.sampler_config,
        in_memory=False,
        is_train=False,
        seed=args.seed,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=CerberusDataModule._worker_init_fn,
        persistent_workers=args.num_workers > 0,
    )


def _generate_dls_baselines(
    x: torch.Tensor, n_baselines: int, strategy: str, rng: np.random.Generator
) -> torch.Tensor:
    """Generate DeepLiftShap baselines for a single sample x (shape: 1 x C x L)."""
    if x.ndim != 3 or x.shape[0] != 1:
        raise ValueError(
            f"Expected x shape (1, C, L) for DeepLiftShap baselines, got {tuple(x.shape)}"
        )
    if n_baselines < 2:
        raise ValueError(
            f"DeepLiftShap requires >=2 baselines; got dls_n_baselines={n_baselines}"
        )

    _, n_channels, seq_len = x.shape
    if strategy == "zero":
        return torch.zeros(
            (n_baselines, n_channels, seq_len), device=x.device, dtype=x.dtype
        )

    if strategy == "shuffle":
        refs: list[torch.Tensor] = []
        for _ in range(n_baselines):
            perm = torch.as_tensor(
                rng.permutation(seq_len), device=x.device, dtype=torch.long
            )
            refs.append(x[0, :, perm])
        return torch.stack(refs, dim=0)

    raise ValueError(f"Unsupported DeepLiftShap baseline strategy: {strategy}")


def _parse_interval_string(interval_repr: str) -> tuple[str, int, int, str]:
    match = _INTERVAL_WITH_STRAND_RE.match(interval_repr)
    if match is not None:
        chrom = match.group(1)
        start = int(match.group(2))
        end = int(match.group(3))
        strand = match.group(4)
        return chrom, start, end, strand

    match = _INTERVAL_NO_STRAND_RE.match(interval_repr)
    if match is not None:
        chrom = match.group(1)
        start = int(match.group(2))
        end = int(match.group(3))
        return chrom, start, end, "+"

    raise ValueError(
        f"Could not parse interval string '{interval_repr}'. "
        "Expected 'chrom:start-end(strand)' or 'chrom:start-end'."
    )


def _resolve_target_channels(args: argparse.Namespace) -> int | tuple[int, int]:
    """Return a single channel or a (cond_a, cond_b) pair based on target mode."""
    if args.target_mode in _DELTA_TARGET_MODES:
        return (args.target_cond_a, args.target_cond_b)
    return args.target_channel


def _resolve_chrombpnet_accessibility_model(model: object) -> torch.nn.Module | None:
    """Return the bias-stripped ChromBPNet branch when a loaded model exposes one.

    ChromBPNet / MultitaskChromBPNet expose the accessibility branch as
    ``accessibility_model``; non-ChromBPNet models do not, so this returns
    ``None`` for them.
    """
    return getattr(model, "accessibility_model", None)


def _export_arrays(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    IntegratedGradients = None
    DeepLiftShap = None
    if args.attribution_method == "integrated_gradients":
        try:
            from captum.attr import IntegratedGradients as _IntegratedGradients
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "captum is required for integrated_gradients. "
                "Install with: pip install captum or pip install -e .[extras]"
            ) from exc
        IntegratedGradients = _IntegratedGradients
    elif args.attribution_method == "deep_lift_shap":
        try:
            from captum.attr import DeepLiftShap as _DeepLiftShap
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "captum is required for deep_lift_shap. "
                "Install with: pip install captum or pip install -e .[extras]"
            ) from exc
        DeepLiftShap = _DeepLiftShap

    device = resolve_device(args.device)
    logger.info("Using device: %s", device)

    ensemble = ModelEnsemble(
        args.checkpoint_dir.resolve(), device=device, fold=args.fold
    )
    cfg = ensemble.cerberus_config
    if not cfg.data_config.use_sequence:
        raise ValueError(
            "data_config.use_sequence is False; sequence attributions unavailable."
        )

    if args.intervals_path is not None:
        intervals_path = args.intervals_path.resolve()
        if not intervals_path.exists():
            raise FileNotFoundError(f"--intervals-path not found: {intervals_path}")
        if args.intervals_as_simple_sampler:
            cfg = cfg.model_copy(
                update={
                    "sampler_config": cfg.sampler_config.model_copy(
                        update={
                            "sampler_type": "interval",
                            "sampler_args": {"intervals_path": intervals_path},
                        }
                    )
                }
            )
            logger.info("Using simple IntervalSampler over: %s", intervals_path)
        else:
            sampler_args = dict(cfg.sampler_config.sampler_args)
            if "intervals_path" not in sampler_args:
                raise ValueError(
                    "--intervals-path override is not supported for this sampler config: "
                    "sampler_args does not define 'intervals_path'."
                )
            sampler_args["intervals_path"] = intervals_path
            cfg = cfg.model_copy(
                update={
                    "sampler_config": cfg.sampler_config.model_copy(
                        update={"sampler_args": sampler_args}
                    )
                }
            )
            logger.info("Overriding sampler intervals_path with: %s", intervals_path)

    model = ensemble[str(args.fold)]

    # The readout, named one of two ways. ``readout_record`` is set for --quantity only.
    readout_record: dict[str, Any] | None = None
    target_channels: int | tuple[int, int] | None = None
    named: NamedReadout | None = None
    if args.quantity is not None:
        named = named_readout(
            args,
            model,
            tasks=sorted(cfg.data_config.targets),
            n_bins=cfg.data_config.output_len // cfg.data_config.output_bin_size,
        )
        target_model, model = named.target, named.attributed
        readout_record = named.record
        use_chrombpnet_accessibility_only = (
            readout_record["quantity"]["branch"] == "accessibility"
        )
        pred_count_target = args.quantity == "pred_count_window_sum"
        target_model = target_model.to(device)
    else:
        # ChromBPNet routing: when the loaded model exposes an accessibility
        # sub-model (``accessibility_model``), default to attributing only that
        # branch so motif discovery captures regulatory grammar without Tn5-bias
        # contamination.
        accessibility_model = _resolve_chrombpnet_accessibility_model(model)
        use_chrombpnet_accessibility_only = args.chrombpnet_accessibility_only
        if use_chrombpnet_accessibility_only is None:
            use_chrombpnet_accessibility_only = accessibility_model is not None

        if use_chrombpnet_accessibility_only:
            if accessibility_model is None:
                raise ValueError(
                    "--chrombpnet-accessibility-only was requested, but the loaded "
                    f"model ({model.__class__.__name__}) does not expose an "
                    "'accessibility_model' branch."
                )
            model = accessibility_model
            logger.info(
                "Attributing ChromBPNet accessibility-only branch: %s",
                model.__class__.__name__,
            )

        target_channels = _resolve_target_channels(args)
        pred_count_target = args.target_mode in {
            "pred_count_bin",
            "pred_count_window_sum",
        }
        target_model = AttributionTarget(
            model=model,
            reduction=args.target_mode,
            channels=target_channels,
            bin_index=args.bin_index,
            window_start=args.window_start,
            window_end=args.window_end,
        ).to(device)
    target_model.eval()

    if args.split == "all":
        loader = _build_all_intervals_loader(cfg, args)
    else:
        datamodule = CerberusDataModule(
            genome_config=cfg.genome_config,
            data_config=cfg.data_config,
            sampler_config=cfg.sampler_config,
            test_fold=cfg.genome_config.fold_args.get("test_fold"),
            val_fold=cfg.genome_config.fold_args.get("val_fold"),
            seed=args.seed,
        )
        datamodule.prepare_data()
        datamodule.setup(
            batch_size=args.batch_size,
            val_batch_size=args.batch_size,
            num_workers=args.num_workers,
            in_memory=False,
        )
        loader = _select_loader(datamodule, args.split)
    peak_positive_source = None
    if args.include_sources is None and cfg.sampler_config.sampler_type == "peak":
        peak_positive_source = _infer_peak_positive_source(loader)
        if peak_positive_source is not None:
            logger.info(
                "Auto-detected positive interval_source for peak sampler: %s",
                peak_positive_source,
            )

    include_sources = _parse_include_sources(
        args.include_sources,
        cfg.sampler_config.sampler_type,
        peak_positive_source=peak_positive_source,
    )
    if include_sources is not None:
        logger.info("Filtering interval_source in: %s", sorted(include_sources))

    attribution = None
    if args.attribution_method == "integrated_gradients":
        assert IntegratedGradients is not None
        attribution = IntegratedGradients(target_model)
    elif args.attribution_method == "deep_lift_shap":
        assert DeepLiftShap is not None
        if pred_count_target:
            raise ValueError(
                "target-mode pred_count_* is not supported with deep_lift_shap yet. "
                "Use log_counts/profile_* target modes or integrated_gradients."
            )
        if args.dls_n_baselines < 2:
            raise ValueError("--dls-n-baselines must be >= 2 for deep_lift_shap.")
        model_name = model.__class__.__name__.lower()
        if "bpnet" not in model_name:
            raise ValueError(
                f"deep_lift_shap is currently limited to BPNet models; got {model.__class__.__name__}."
            )
        if any(isinstance(m, torch.nn.GELU) for m in model.modules()):
            raise ValueError(
                "deep_lift_shap currently requires ReLU-only BPNet paths. "
                "Detected GELU modules; use integrated_gradients instead."
            )
        attribution = DeepLiftShap(target_model)
        logger.info(
            "DeepLiftShap enabled with baseline strategy '%s' and %d baselines per sequence.",
            args.dls_baseline_strategy,
            args.dls_n_baselines,
        )
    elif args.attribution_method not in {"ism", "taylor_ism", *_LIBRARY_ESTIMATORS}:
        raise ValueError(f"Unsupported attribution method: {args.attribution_method}")

    if args.attribution_method in _LIBRARY_ESTIMATORS and cfg.data_config.inputs:
        # They attribute the sequence alone (and expected_ig shuffles it); a run that reads
        # input tracks next to it would fail in the readout with a shape error.
        raise ValueError(
            f"--attribution-method {args.attribution_method} attributes the sequence, and "
            f"this run reads the input tracks {sorted(cfg.data_config.inputs)} next to it. "
            "Use ism, taylor_ism or integrated_gradients, which attribute every channel"
        )
    backend = None
    if args.attribution_method == "expected_ig":
        assert (
            named is not None
        )  # the parser refused the other way of naming the readout
        backend = ReadoutBackend(named.readout, device, args.batch_size)
    eig_residuals: list[float] = []

    ohe_batches: list[np.ndarray] = []
    attr_batches: list[np.ndarray] = []
    interval_rows: list[tuple[int, str, int, int, str, str]] = []
    exported = 0
    logged_ism_span = False
    dls_rng = np.random.default_rng(args.seed)
    dls_delta_abs_sum = 0.0
    dls_delta_abs_max = 0.0
    dls_delta_count = 0

    logger.info("Beginning export: target %d examples", args.n_examples)
    apply_off_simplex_correction = (
        args.off_simplex_gradient_correction
        and args.attribution_method == "integrated_gradients"
    )
    if apply_off_simplex_correction:
        logger.info(
            "Enabled off-simplex gradient correction (subtract mean across "
            "nucleotide channels at each position)."
        )
    elif args.off_simplex_gradient_correction:
        logger.info(
            "Off-simplex gradient correction requested, but attribution method "
            "is '%s'; skipping correction.",
            args.attribution_method,
        )

    for batch_idx, batch in enumerate(loader):
        inputs = batch["inputs"].float()
        intervals_raw = batch.get("intervals")
        if intervals_raw is None:
            intervals = []
        else:
            intervals = list(intervals_raw)
        if not intervals:
            raise RuntimeError(
                "Batch is missing 'intervals' metadata; cannot align exported NPZ rows."
            )
        if len(intervals) != inputs.shape[0]:
            raise RuntimeError(
                f"Batch interval count mismatch: len(intervals)={len(intervals)} vs "
                f"batch_size={inputs.shape[0]}."
            )

        sources_raw = batch.get("interval_source")
        if sources_raw is not None:
            sources = [str(src) for src in list(sources_raw)]
            if len(sources) != inputs.shape[0]:
                raise RuntimeError(
                    f"Batch interval_source count mismatch: len(interval_source)={len(sources)} "
                    f"vs batch_size={inputs.shape[0]}."
                )
        else:
            sources = ["unknown"] * inputs.shape[0]

        if include_sources is not None:
            keep_mask = torch.tensor(
                [src in include_sources for src in sources], dtype=torch.bool
            )
            if not keep_mask.any():
                continue
            inputs = inputs[keep_mask]
            keep_mask_list = keep_mask.tolist()
            intervals = [
                interval
                for interval, keep in zip(intervals, keep_mask_list, strict=True)
                if keep
            ]
            sources = [
                src for src, keep in zip(sources, keep_mask_list, strict=True) if keep
            ]

        if inputs.numel() == 0:
            continue

        if exported >= args.n_examples:
            break

        remaining = args.n_examples - exported
        if inputs.shape[0] > remaining:
            inputs = inputs[:remaining]
            intervals = intervals[:remaining]
            sources = sources[:remaining]

        inputs = inputs.to(device)

        if args.attribution_method == "integrated_gradients":
            assert attribution is not None
            baseline = torch.zeros((1, inputs.shape[1], inputs.shape[2]), device=device)
            attributions = attribution.attribute(
                inputs,
                baselines=baseline,
                n_steps=args.ig_steps,
                internal_batch_size=args.ig_internal_batch_size,
            )
        elif args.attribution_method == "deep_lift_shap":
            assert attribution is not None
            attrs_per_example: list[torch.Tensor] = []
            for i in range(inputs.shape[0]):
                x_i = inputs[i : i + 1]
                baselines = _generate_dls_baselines(
                    x_i,
                    n_baselines=args.dls_n_baselines,
                    strategy=args.dls_baseline_strategy,
                    rng=dls_rng,
                )
                attr_i, delta_i = attribution.attribute(
                    x_i,
                    baselines=baselines,
                    return_convergence_delta=True,
                )
                attrs_per_example.append(attr_i)
                delta_abs = delta_i.detach().abs()
                dls_delta_abs_sum += float(delta_abs.sum().item())
                dls_delta_abs_max = max(
                    dls_delta_abs_max, float(delta_abs.max().item())
                )
                dls_delta_count += int(delta_abs.numel())
            attributions = torch.cat(attrs_per_example, dim=0)
        elif args.attribution_method in _LIBRARY_ESTIMATORS:
            assert named is not None
            values = inputs[:, :4, :].detach().cpu().numpy().astype(np.float32)
            if args.attribution_method == "saliency":
                scores = saliency(named.readout, values, named.weights, device=device)
            elif args.attribution_method == "input_x_gradient":
                scores = input_x_gradient(
                    named.readout, values, named.weights, device=device
                )
            else:
                assert backend is not None
                per_sequence = []
                for i, value in enumerate(values):
                    # The references of a sequence follow its index, so a rerun on the same
                    # split and seed draws the same ones.
                    result = expected_integrated_gradients(
                        backend,
                        value,
                        shuffled_references(
                            value, args.n_references, seed=args.seed + exported + i
                        ),
                        named.weights,
                        args.ig_steps,
                        engine=args.ig_engine,
                    )
                    per_sequence.append(result.expected_ig)
                    eig_residuals.append(result.scaled_residual)
                scores = np.stack(per_sequence)
            attributions = torch.as_tensor(scores, device=inputs.device)
        elif args.attribution_method == "ism":
            if not logged_ism_span:
                span_start, span_end = resolve_ism_span(
                    inputs.shape[-1], (args.ism_start, args.ism_end)
                )
                span_len = span_end - span_start
                logger.info(
                    "ISM span [%d, %d) over input length %d (%d positions); "
                    "per batch this runs %d forward passes (%d mutants/position).",
                    span_start,
                    span_end,
                    inputs.shape[-1],
                    span_len,
                    span_len + 1,
                    inputs.shape[0] * 4,
                )
                logged_ism_span = True
            attributions = compute_ism_attributions(
                target_model=target_model,
                inputs=inputs,
                span=(args.ism_start, args.ism_end),
            )
        else:  # taylor_ism
            if not logged_ism_span:
                span_start, span_end = resolve_ism_span(
                    inputs.shape[-1], (args.ism_start, args.ism_end)
                )
                logger.info(
                    "Taylor-ISM span [%d, %d) over input length %d (%d positions); "
                    "per batch this runs 1 forward + 1 backward pass.",
                    span_start,
                    span_end,
                    inputs.shape[-1],
                    span_end - span_start,
                )
                logged_ism_span = True
            attributions = compute_taylor_ism_attributions(
                target_model=target_model,
                inputs=inputs,
                span=(args.ism_start, args.ism_end),
            )

        # TF-MoDISco sequences and attribution files should both be (N, 4, L).
        ohe = inputs[:, :4, :].detach().cpu().numpy().astype(np.float32)
        attrs = attributions[:, :4, :].detach().cpu().numpy().astype(np.float32)
        if apply_off_simplex_correction:
            attrs = mean_center_attributions(attrs)

        if len(intervals) != ohe.shape[0]:
            raise RuntimeError(
                f"Export row mismatch: intervals={len(intervals)} vs batch_examples={ohe.shape[0]}"
            )
        if len(sources) != ohe.shape[0]:
            raise RuntimeError(
                f"Export row mismatch: interval_source={len(sources)} vs batch_examples={ohe.shape[0]}"
            )
        batch_export_start = exported
        for i, (interval_repr, source) in enumerate(
            zip(intervals, sources, strict=True)
        ):
            chrom, start, end, strand = _parse_interval_string(str(interval_repr))
            interval_rows.append(
                (batch_export_start + i, chrom, start, end, strand, str(source))
            )

        ohe_batches.append(ohe)
        attr_batches.append(attrs)
        exported += ohe.shape[0]

        if (batch_idx + 1) % 5 == 0 or exported >= args.n_examples:
            logger.info("Exported %d / %d examples", exported, args.n_examples)
            if args.attribution_method == "deep_lift_shap" and dls_delta_count > 0:
                logger.info(
                    "DeepLiftShap |delta| so far: mean=%.3e max=%.3e",
                    dls_delta_abs_sum / dls_delta_count,
                    dls_delta_abs_max,
                )

        if exported >= args.n_examples:
            break

    if exported == 0:
        raise RuntimeError(
            "No examples exported. Check split/source filters and dataset size."
        )

    ohe_all = np.concatenate(ohe_batches, axis=0)
    attr_all = np.concatenate(attr_batches, axis=0)

    if ohe_all.shape != attr_all.shape:
        raise RuntimeError(
            f"Shape mismatch: ohe {ohe_all.shape} vs attrs {attr_all.shape}"
        )

    if args.attribution_method == "deep_lift_shap" and dls_delta_count > 0:
        dls_delta_abs_mean = dls_delta_abs_sum / dls_delta_count
        logger.info(
            "DeepLiftShap convergence |delta| summary: mean=%.3e max=%.3e n=%d",
            dls_delta_abs_mean,
            dls_delta_abs_max,
            dls_delta_count,
        )
        if dls_delta_abs_max > args.dls_warning_threshold:
            logger.warning(
                "DeepLiftShap max |delta| (%.3e) exceeded warning threshold (%.3e). "
                "Interpret attributions cautiously or prefer integrated_gradients.",
                dls_delta_abs_max,
                args.dls_warning_threshold,
            )

    output_dir: Path = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    ohe_path = output_dir / args.ohe_name
    attr_path = output_dir / args.attr_name
    intervals_path = output_dir / args.intervals_name
    meta_path = output_dir / args.meta_name

    # Save with default key arr_0 for modisco compatibility.
    np.savez_compressed(ohe_path, ohe_all)
    np.savez_compressed(attr_path, attr_all)
    if len(interval_rows) != exported:
        raise RuntimeError(
            f"interval row count mismatch: expected {exported}, got {len(interval_rows)}"
        )
    with intervals_path.open("w", encoding="utf-8") as f:
        f.write("index\tchrom\tstart\tend\tstrand\tinterval_source\n")
        for index, chrom, start, end, strand, source in interval_rows:
            f.write(f"{index}\t{chrom}\t{start}\t{end}\t{strand}\t{source}\n")

    attribution_meta = {
        "checkpoint_dir": str(args.checkpoint_dir),
        "fold": args.fold,
        "split": args.split,
        "seed": args.seed,
        "device": str(device),
        "n_examples_requested": args.n_examples,
        "n_examples_exported": int(exported),
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "intervals_path_override": (
            str(args.intervals_path.resolve())
            if args.intervals_path is not None
            else None
        ),
        "intervals_as_simple_sampler": bool(args.intervals_as_simple_sampler),
        "include_sources": sorted(include_sources)
        if include_sources is not None
        else None,
        "attribution_method": args.attribution_method,
        "chrombpnet_accessibility_only": bool(use_chrombpnet_accessibility_only),
        "window_start": args.window_start,
        "window_end": args.window_end,
        "off_simplex_gradient_correction": bool(args.off_simplex_gradient_correction),
        "ig_steps": args.ig_steps,
        "ig_internal_batch_size": args.ig_internal_batch_size,
        "n_references": args.n_references
        if args.attribution_method == "expected_ig"
        else None,
        "ig_engine": args.ig_engine
        if args.attribution_method == "expected_ig"
        else None,
        "dls_n_baselines": args.dls_n_baselines,
        "dls_baseline_strategy": args.dls_baseline_strategy,
        "dls_warning_threshold": args.dls_warning_threshold,
        "ism_start": args.ism_start,
        "ism_end": args.ism_end,
        "ohe_name": args.ohe_name,
        "attr_name": args.attr_name,
        "intervals_name": args.intervals_name,
    }
    if readout_record is not None:
        # Named by --quantity: the score_config.readout record of cerberus.components.
        attribution_meta["readout"] = readout_record
    else:
        attribution_meta |= {
            "target_mode": args.target_mode,
            "target_channel": args.target_channel,
            "target_channels": (
                list(target_channels)
                if isinstance(target_channels, tuple)
                else [target_channels]
            ),
            "target_cond_a": args.target_cond_a,
            "target_cond_b": args.target_cond_b,
            "bin_index": args.bin_index,
        }
    if eig_residuals:
        # Completeness of each map, as cerberus.interpret scales it. A large value means the
        # integration is too coarse for this model: check it with check_attributions.py.
        attribution_meta["expected_ig_scaled_residual"] = {
            "mean": float(np.mean(eig_residuals)),
            "max": float(np.max(eig_residuals)),
            "n": len(eig_residuals),
        }
    if args.attribution_method == "deep_lift_shap" and dls_delta_count > 0:
        attribution_meta["deep_lift_shap_convergence_abs_delta"] = {
            "mean": dls_delta_abs_sum / dls_delta_count,
            "max": dls_delta_abs_max,
            "n": dls_delta_count,
        }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(attribution_meta, f, indent=2, sort_keys=True)
        f.write("\n")

    logger.info("Saved sequences: %s  shape=%s", ohe_path, ohe_all.shape)
    logger.info("Saved attrs:     %s  shape=%s", attr_path, attr_all.shape)
    logger.info("Saved intervals: %s  rows=%d", intervals_path, len(interval_rows))
    logger.info("Saved metadata:  %s", meta_path)

    return output_dir, ohe_path, attr_path


def main(argv: Sequence[str] | None = None) -> None:
    cerberus.setup_logging()
    args = _parse_args(argv)

    _, ohe_path, attr_path = _export_arrays(args)
    logger.info(
        "Attribution export complete. Use tools/run_tfmodisco.py for aggregation."
    )
    logger.info("ohe:  %s", ohe_path)
    logger.info("attr: %s", attr_path)
    logger.info("intervals: %s", args.output_dir.resolve() / args.intervals_name)
    logger.info("meta:      %s", args.output_dir.resolve() / args.meta_name)


if __name__ == "__main__":
    main()
