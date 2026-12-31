#!/usr/bin/env python
"""
Multitask-Differential BPNet Training Tool.

Two-phase training for comparing chromatin accessibility between two conditions:

  Phase 1 — Multi-task absolute model (MultitaskBPNet + MultitaskBPNetLoss)
    Jointly trains a shared BPNet trunk on both conditions so the shared
    latent representation encodes cross-condition sequence grammar.

  Phase 2 — Differential fine-tuning (DifferentialCountLoss)
    Loads the Phase 1 checkpoint via ``ModelConfig.pretrained`` and fine-tunes
    the count heads on the per-peak log fold-change derived inline from the shared
    two-channel targets tensor (no offline precompute, no wrapper dataset).

  Interpretation (optional --interpret)
    Runs DeepLIFTSHAP through AttributionTarget(reduction="delta_log_counts")
    on the test-fold peaks and pipes the result into TF-MoDISco.

Usage:
    python tools/train_multitask_differential_bpnet.py \\
        --bigwig-a LNCAP.rpm.bw      --peaks-a LNCAP-macs2.bed.gz  \\
        --bigwig-b 22Rv1.rpm.bw      --peaks-b 22Rv1-macs2.bed.gz  \\
        --name-a LNCAP --name-b 22Rv1 \\
        --output-dir models/foxa1_differential \\
        --stable --interpret
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path
from pprint import pformat

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from _differential_cli import check_phase_split, phase2_objective, phase2_precision
from _fold_cli import add_fold_cli_args, fold_args_from_args
from _multitask_inputs import prepare_peaks
from lightning_fabric.utilities.rank_zero import rank_zero_only

from cerberus import (
    CerberusDataModule,
    setup_logging,
)
from cerberus.config import (
    CerberusConfig,
    DataConfig,
    GenomeConfig,
    ModelConfig,
    PretrainedConfig,
    SamplerConfig,
    TrainConfig,
)
from cerberus.download import download_human_reference
from cerberus.genome import create_genome_config
from cerberus.interpret.references import dinucleotide_references
from cerberus.model_ensemble import fold_log_dir
from cerberus.models.bpnet import MultitaskBPNet
from cerberus.pseudocount import resolve_read_coverage_pseudocount
from cerberus.train import fold_pairs, train_multi, train_single
from cerberus.utils import get_precision_kwargs

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def _parse_alpha(value: str) -> float | str:
    if value == "adaptive":
        return "adaptive"
    try:
        return float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--alpha must be a float or 'adaptive', got: {value!r}"
        ) from None


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Two-phase multitask-differential BPNet training.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Input data ---
    grp = p.add_argument_group("Input data")
    grp.add_argument("--bigwig-a", required=True, help="Depth-normalised bigwig for condition A")
    grp.add_argument(
        "--peaks", help="Use this shared BED unchanged for both conditions"
    )
    grp.add_argument("--peaks-a", help="Peaks BED/narrowPeak for condition A")
    grp.add_argument(
        "--name-a", help="Condition A (default: saved label on reuse, otherwise cond_a)"
    )
    grp.add_argument("--bigwig-b", required=True, help="Depth-normalised bigwig for condition B")
    grp.add_argument("--peaks-b", help="Peaks BED/narrowPeak for condition B")
    grp.add_argument(
        "--name-b", help="Condition B (default: saved label on reuse, otherwise cond_b)"
    )

    # --- Genome ---
    grp = p.add_argument_group("Genome")
    grp.add_argument("--genome", default="hg38")
    grp.add_argument("--species", default="human")
    grp.add_argument("--fasta", default=None)
    grp.add_argument("--blacklist", default=None)
    grp.add_argument("--gaps", default=None)
    grp.add_argument("--data-dir", default="data", help="Directory for genome downloads")

    # --- Output ---
    grp = p.add_argument_group("Output")
    grp.add_argument("--output-dir", required=True)

    # --- Hardware ---
    grp = p.add_argument_group("Hardware")
    grp.add_argument("--accelerator", default="auto", choices=["auto", "gpu", "cpu", "mps"])
    grp.add_argument("--devices", default="auto")
    grp.add_argument(
        "--precision", default="bf16", choices=["bf16", "mps", "full"],
        help="'bf16': NVIDIA bf16-mixed (default); 'mps': Apple fp16-mixed; 'full': float32"
    )
    grp.add_argument("--num-workers", type=int, default=8)
    grp.add_argument("--seed", type=int, default=42)
    grp.add_argument("--silent", action="store_true")

    # --- Fold / cross-validation ---
    grp = p.add_argument_group("Cross-validation")
    grp.add_argument("--multi", action="store_true", help="Multi-fold CV")
    add_fold_cli_args(grp)

    # --- Architecture ---
    grp = p.add_argument_group("Model architecture")
    grp.add_argument("--input-len", type=int, default=2114)
    grp.add_argument("--output-len", type=int, default=1000)
    grp.add_argument("--filters", type=int, default=64)
    grp.add_argument("--n-layers", type=int, default=8)
    grp.add_argument(
        "--stable", action="store_true",
        help="weight_norm + GELU + AdamW/cosine — required for reliable DeepLIFTSHAP"
    )
    grp.add_argument(
        "--residual-architecture", default="residual_pre-activation_conv",
        choices=[
            "residual_post-activation_conv",
            "residual_pre-activation_conv",
            "activated_residual_pre-activation_conv",
        ],
    )

    # --- Phase 1 hyperparameters ---
    grp = p.add_argument_group("Phase 1 (MultitaskBPNet)")
    grp.add_argument("--jitter", type=int, default=256)
    grp.add_argument("--alpha", type=_parse_alpha, default="adaptive",
                     help="Count loss weight: float or 'adaptive'")
    grp.add_argument("--count-pseudocount", type=float, default=150.0,
                     help="Offset in raw coverage units before target scaling.")
    grp.add_argument("--pseudocount-reads", type=float,
                     help="Read-equivalent offset, overrides --count-pseudocount.")
    grp.add_argument("--read-length", type=int, default=150, help="Bases per read or fragment.")
    grp.add_argument("--input-scale", choices=["raw", "cpm"], default="raw")
    grp.add_argument("--total-reads", type=float,
                     help="Library size for --pseudocount-reads with CPM tracks.")
    grp.add_argument("--target-scale", type=float, default=1.0)
    grp.add_argument("--batch-size", type=int, default=64)
    grp.add_argument("--phase1-epochs", type=int, default=50)
    grp.add_argument("--phase1-lr", type=float, default=1e-3)
    grp.add_argument("--weight-decay", type=float, default=0.0)
    grp.add_argument("--patience", type=int, default=10)
    grp.add_argument("--optimizer", default="adam")
    grp.add_argument("--scheduler-type", default="default")
    grp.add_argument("--warmup-epochs", type=int, default=0)
    grp.add_argument("--min-lr", type=float, default=1e-6)

    # --- Phase 2 hyperparameters ---
    #
    # Phase 2's pseudocount plays a different role than Phase 1's: it is an
    # empirical-Bayes shrinkage prior on ``log((c_b + pc) / (c_a + pc))`` --
    # pulling the per-peak log fold-change toward zero whenever both
    # per-condition totals are at or below the noise floor.  Default behaviour
    # derives it from training data as the 10th-percentile-per-channel of
    # length-summed counts (max-combined across channels so the deeper-coverage
    # condition still gets shrunk).  Scale-correct across raw / CPM bigWigs
    # and library depths.  Override with --phase2-pseudocount-override.
    grp = p.add_argument_group("Phase 2 (DifferentialCountLoss)")
    grp.add_argument("--phase2-epochs", type=int, default=20)
    grp.add_argument("--phase2-lr", type=float, default=1e-4)
    grp.add_argument("--phase2-batch-size", type=int, default=64)
    grp.add_argument("--phase2-patience", type=int, default=7)
    grp.add_argument("--phase2-pseudocount-quantile", type=float, default=0.10,
                     help="Quantile of training-region per-condition total counts "
                     "used as the Phase 2 shrinkage pseudocount.  Default 0.10.")
    grp.add_argument("--phase2-pseudocount-samples", type=int, default=2000,
                     help="Training intervals sampled to compute the quantile pseudocount.")
    grp.add_argument("--phase2-pseudocount-override", type=float, default=None,
                     help="Explicit Phase 2 pseudocount in scaled units; bypasses "
                     "the data-derived quantile when set.")

    # --- Workflow control ---
    grp = p.add_argument_group("Workflow control")
    grp.add_argument("--skip-phase1", action="store_true",
                     help="Skip Phase 1; load existing model from --phase1-dir")
    grp.add_argument(
        "--phase1-dir",
        default=None,
        help="Existing Phase 1 directory holding fold_<test-fold>/model.pt "
        "(one checkpoint per fold with --multi), or the directory that "
        "holds model.pt (used with --skip-phase1)",
    )
    grp.add_argument(
        "--skip-phase2",
        action="store_true",
        help="Stop after Phase 1, or reuse the saved Phase 2 model with --interpret",
    )

    # --- Interpretation ---
    grp = p.add_argument_group("Interpretation (DeepLIFTSHAP + TF-MoDISco)")
    grp.add_argument("--interpret", action="store_true")
    grp.add_argument("--n-interp", type=int, default=2000,
                     help="Number of test peaks for attribution")
    grp.add_argument("--interp-batch-size", type=int, default=32)
    grp.add_argument(
        "--dls-n-baselines",
        type=int,
        default=20,
        help="Number of baselines per sequence",
    )
    grp.add_argument(
        "--dls-reference",
        choices=("blocks", "dinucleotide"),
        default="blocks",
        help="Shuffle non-overlapping pairs (historical default) or preserve all adjacent dinucleotide counts",
    )
    grp.add_argument("--meme-db", default=None,
                     help="MEME database for TF-MoDISco motif matching")
    grp.add_argument("--modisco-window", type=int, default=400)
    grp.add_argument("--max-seqlets", type=int, default=2000)

    args = p.parse_args()
    if not args.peaks and not (args.peaks_a and args.peaks_b):
        p.error("Provide --peaks or both --peaks-a and --peaks-b")
    return args


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _condition_indices(args: argparse.Namespace) -> tuple[int, int]:
    """Map the requested B - A contrast to the extractor's sorted channel order."""
    channels = sorted((args.name_a, args.name_b))
    if not channels[0] or channels[0] == channels[1]:
        raise ValueError("--name-a and --name-b must be distinct, non-empty labels")
    return channels.index(args.name_a), channels.index(args.name_b)


def _model_args(args: argparse.Namespace) -> dict:
    """Build the same BPNet for both phases and for bare weights."""
    activation = "gelu" if args.stable else "relu"
    return {
        "output_channels": sorted((args.name_a, args.name_b)),
        "filters": args.filters,
        "n_dilated_layers": args.n_layers,
        "conv_kernel_size": 21,
        "dil_kernel_size": 3,
        "profile_kernel_size": 75,
        "activation": activation,
        "weight_norm": args.stable,
        "residual_architecture": args.residual_architecture,
    }


def _reuse_conditions(args: argparse.Namespace, source: CerberusConfig | None) -> None:
    """Recover the trained B minus A direction before using either head."""
    if source is None:
        if args.name_a is None or args.name_b is None:
            raise ValueError("Weights without hparams require --name-a and --name-b")
        _condition_indices(args)
        return

    model = source.model_config_
    channels = model.model_args["output_channels"]
    if args.skip_phase2:
        if args.name_a is None or args.name_b is None:
            loss = model.loss_args
            if {loss.get("cond_a_idx"), loss.get("cond_b_idx")} != {0, 1}:
                raise ValueError(
                    "Missing Phase 2 contrast. Supply --name-a and --name-b."
                )
            if args.name_a is None:
                args.name_a = channels[loss["cond_a_idx"]]
            if args.name_b is None:
                args.name_b = channels[loss["cond_b_idx"]]
    else:
        # Phase 1 has no contrast. Preserve the identity of both pretrained heads.
        names = {
            path.resolve(): name for name, path in source.data_config.targets.items()
        }

        def label(track: str, requested: str | None) -> str:
            saved = names.get(Path(track).resolve())
            if requested is None:
                if saved is None:
                    raise ValueError(
                        "New Phase 1 track paths require --name-a and --name-b"
                    )
                return saved
            if saved is not None and requested != saved:
                raise ValueError(
                    f"{track} belongs to {saved!r} in Phase 1, not {requested!r}"
                )
            return requested

        args.name_a = label(args.bigwig_a, args.name_a)
        args.name_b = label(args.bigwig_b, args.name_b)
    _condition_indices(args)
    if sorted((args.name_a, args.name_b)) != channels:
        raise ValueError(f"Requested conditions do not match saved channels {channels}")


def _find_phase1_checkpoint(phase1_dir: Path, fold: int) -> Path:
    """Find the ``model.pt`` of test fold ``fold`` under ``phase1_dir``.

    ``train_single`` and ``train_multi`` write ``fold_<test_fold>/model.pt``.
    ``phase1_dir`` is that fold directory or a directory above it, and a
    directory above it can hold other folds from earlier runs, so only a
    ``model.pt`` inside ``fold_<fold>/`` is taken. A directory that holds
    ``model.pt`` itself and is not named ``fold_*`` (a copied checkpoint given
    as ``--phase1-dir``) names no fold and is taken as it is.
    """
    root = phase1_dir.absolute()
    fold_name = f"fold_{fold}"
    if (root / "model.pt").is_file() and not root.name.startswith("fold_"):
        return root / "model.pt"
    direct = root / fold_name / "model.pt"
    if direct.is_file():
        return direct
    candidates = [
        path
        for path in root.rglob("model.pt")
        if fold_name in (root.name, *path.relative_to(root).parts)
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No model.pt of test fold {fold} ({fold_name}/) found under {phase1_dir}"
        )
    if len(candidates) > 1:
        raise ValueError(
            f"Multiple checkpoints for {fold_name} under {root}. Select a single run directory."
        )
    return candidates[0]


# ---------------------------------------------------------------------------
# Phase 1
# ---------------------------------------------------------------------------


def run_phase1(args: argparse.Namespace, merged_peaks: Path, output_dir: Path,
               genome_config: GenomeConfig, data_dir: Path) -> Path:
    """Train Phase 1 MultitaskBPNet.  Returns the fold directory."""
    phase1_dir = output_dir / "phase1"
    if args.multi:
        phase1_dir = phase1_dir / "multi-fold"
    else:
        phase1_dir = phase1_dir / "single-fold"
    phase1_dir.mkdir(parents=True, exist_ok=True)

    # Stable-mode overrides
    optimizer = args.optimizer
    weight_decay = args.weight_decay
    scheduler_type = args.scheduler_type
    warmup_epochs = args.warmup_epochs
    min_lr = args.min_lr
    if args.stable:
        if optimizer == "adam":
            optimizer = "adamw"
        if weight_decay == 0.0:
            weight_decay = 0.01
        if scheduler_type == "default":
            scheduler_type = "cosine"
        if warmup_epochs == 0:
            warmup_epochs = 5

    input_len = args.input_len
    output_len = args.output_len
    max_jitter = args.jitter
    padded_size = input_len + 2 * max_jitter

    data_config = DataConfig(
        inputs={},
        targets={
            args.name_a: args.bigwig_a,
            args.name_b: args.bigwig_b,
        },
        input_len=input_len,
        output_len=output_len,
        max_jitter=max_jitter,
        output_bin_size=1,
        encoding="ACGT",
        log_transform=False,
        reverse_complement=True,
        use_sequence=True,
        target_scale=args.target_scale,
    )

    sampler_config = SamplerConfig(
        sampler_type="peak",
        padded_size=padded_size,
        sampler_args={
            "intervals_path": str(merged_peaks),
            "background_ratio": 0.0,
        },
    )

    train_config = TrainConfig(
        batch_size=args.batch_size,
        max_epochs=args.phase1_epochs,
        learning_rate=args.phase1_lr,
        weight_decay=weight_decay,
        patience=args.patience,
        optimizer=optimizer,
        filter_bias_and_bn=True,
        reload_dataloaders_every_n_epochs=0,
        scheduler_type=scheduler_type,
        scheduler_args={
            "num_epochs": args.phase1_epochs,
            "warmup_epochs": warmup_epochs,
            "min_lr": min_lr,
        },
        adam_eps=1e-7,
        gradient_clip_val=None,
    )

    pseudocount = args.count_pseudocount * args.target_scale
    if args.pseudocount_reads is not None:
        pseudocount = resolve_read_coverage_pseudocount(
            reads_equiv=args.pseudocount_reads,
            read_length=args.read_length,
            bin_size=data_config.output_bin_size,
            target_scale=args.target_scale,
            input_scale=args.input_scale,
            total_reads=args.total_reads,
        )

    model_config = ModelConfig(
        name="MultitaskBPNet",
        model_cls="cerberus.models.bpnet.MultitaskBPNet",
        loss_cls="cerberus.models.bpnet.MultitaskBPNetLoss",
        loss_args={"alpha": args.alpha, "beta": 1.0},
        metrics_cls="cerberus.models.bpnet.BPNetMetricCollection",
        metrics_args={},
        model_args=_model_args(args),
        pretrained=[],
        count_pseudocount=pseudocount,
    )

    accelerator = args.accelerator
    if accelerator == "auto" and torch.backends.mps.is_available():
        accelerator = "mps"

    precision_kwargs = get_precision_kwargs(args.precision, accelerator, args.devices)

    logger.info("Phase 1 config:\n%s", pformat(model_config))

    train_fn = train_multi if args.multi else train_single
    # A single-fold run trains on the folds the flags name; train_multi
    # walks every fold and takes neither.
    fold_kwargs = (
        {}
        if args.multi
        else {"test_fold": args.test_fold, "val_fold": args.val_fold}
    )
    train_fn(
        genome_config=genome_config,
        data_config=data_config,
        sampler_config=sampler_config,
        model_config=model_config,
        train_config=train_config,
        num_workers=args.num_workers,
        in_memory=False,
        root_dir=str(phase1_dir),
        enable_checkpointing=True,
        log_every_n_steps=10,
        val_batch_size=args.batch_size * 4,
        enable_progress_bar=not args.silent,
        seed=args.seed,
        **fold_kwargs,
        **precision_kwargs,
    )

    return phase1_dir


# ---------------------------------------------------------------------------
# Phase 2
# ---------------------------------------------------------------------------


def _plot_phase2_losses(fold_dir: Path, plots_dir: Path) -> None:
    """Plot only the Lightning version that produced this fold's weights."""
    if not (fold_dir / "model.json").is_file():
        logger.warning("No published Phase 2 model at %s", fold_dir)
        return
    csv_path = fold_log_dir(fold_dir) / "metrics.csv"
    if not csv_path.is_file():
        logger.warning("Phase 2 metrics not found at %s", csv_path)
        return
    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, col, label in [
        (axes[0], "train_delta_loss", "Train delta loss"),
        (axes[1], "val_delta_loss",   "Val delta loss"),
    ]:
        if col in df.columns:
            vals = df[col].dropna()
            steps = df.loc[vals.index, "step"] if "step" in df.columns else vals.index
            ax.plot(steps, vals, lw=1.5)
            ax.set_xlabel("Step")
            ax.set_ylabel("MSE delta loss")
            ax.set_title(label)
            ax.grid(True, alpha=0.3)
        else:
            ax.set_visible(False)

    fig.suptitle("Phase 2: Differential fine-tuning losses", fontsize=12)
    fig.tight_layout()

    plots_dir.mkdir(exist_ok=True)
    out_path = plots_dir / "phase2_losses.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Phase 2 loss plot saved to %s", out_path)


def run_phase2(
    args: argparse.Namespace,
    phase1_model_path: Path,
    merged_peaks: Path,
    output_dir: Path,
    genome_config: GenomeConfig,
) -> Path:
    """Fine-tune with DifferentialCountLoss via the standard cerberus pipeline.

    Phase 2 calls ``train_single`` for each matching Phase 1 fold with a
    :class:`DifferentialCountLoss` ``ModelConfig`` that lists the Phase 1
    checkpoint under ``pretrained=[PretrainedConfig(...)]``. The per-peak
    log fold-change target is derived inline inside the loss from the two-channel
    ``(B, 2, L)`` targets tensor Phase 1 already supervised against — no
    offline precompute, no dataset wrapper, no bespoke PL module.
    """
    phase2_dir = output_dir / "phase2"
    if args.multi:
        phase2_dir = phase2_dir / "multi-fold"
    else:
        phase2_dir = phase2_dir / "single-fold"
    phase2_dir.mkdir(parents=True, exist_ok=True)

    # 1. Phase 2 data config: no jitter, peaks only, same bigwigs as Phase 1.
    data_config = DataConfig(
        inputs={},
        targets={
            args.name_a: args.bigwig_a,
            args.name_b: args.bigwig_b,
        },
        input_len=args.input_len,
        output_len=args.output_len,
        max_jitter=0,          # no jitter — stable differential targets
        output_bin_size=1,
        encoding="ACGT",
        log_transform=False,
        reverse_complement=True,
        use_sequence=True,
        target_scale=args.target_scale,
    )
    sampler_config = SamplerConfig(
        sampler_type="peak",
        padded_size=args.input_len,   # no padding needed (jitter=0)
        sampler_args={
            "intervals_path": str(merged_peaks),
            "background_ratio": 0.0,  # peaks only
        },
    )

    a, b = _condition_indices(args)

    # Phase 2 model: same architecture as Phase 1, loaded from the Phase 1
    #    checkpoint via ``pretrained=[PretrainedConfig(...)]``.
    model_config = ModelConfig(
        name="MultitaskBPNet_Phase2",
        model_cls="cerberus.models.bpnet.MultitaskBPNet",
        model_args=_model_args(args),
        pretrained=[
            PretrainedConfig(
                weights_path=str(phase1_model_path),
                source=None,
                target=None,
            )
        ],
        **phase2_objective(
            a,
            b,
            override=args.phase2_pseudocount_override,
            quantile=args.phase2_pseudocount_quantile,
            n_samples=args.phase2_pseudocount_samples,
        ),
    )

    # 4. Phase 2 training hyperparameters.
    optimizer = "adamw" if args.stable else args.optimizer
    weight_decay = 0.01 if args.stable else args.weight_decay
    scheduler_type = "cosine" if args.stable else args.scheduler_type
    warmup_epochs = args.warmup_epochs if args.warmup_epochs > 0 else (
        5 if args.stable else 0
    )

    train_config = TrainConfig(
        batch_size=args.phase2_batch_size,
        max_epochs=args.phase2_epochs,
        learning_rate=args.phase2_lr,
        weight_decay=weight_decay,
        patience=args.phase2_patience,
        optimizer=optimizer,
        filter_bias_and_bn=True,
        reload_dataloaders_every_n_epochs=0,
        scheduler_type=scheduler_type,
        scheduler_args={
            "num_epochs": args.phase2_epochs,
            "warmup_epochs": warmup_epochs,
            "min_lr": args.min_lr,
        },
        adam_eps=1e-7,
        gradient_clip_val=None,
    )

    accelerator = args.accelerator
    if accelerator == "auto" and torch.backends.mps.is_available():
        accelerator = "mps"

    precision_kwargs = phase2_precision(args.precision, accelerator, args.devices)

    logger.info("Phase 2 config:\n%s", pformat(model_config))

    train_single(
        test_fold=args.test_fold,
        val_fold=args.val_fold,
        genome_config=genome_config,
        data_config=data_config,
        sampler_config=sampler_config,
        model_config=model_config,
        train_config=train_config,
        num_workers=args.num_workers,
        in_memory=False,
        root_dir=str(phase2_dir),
        enable_checkpointing=True,
        log_every_n_steps=10,
        val_batch_size=args.phase2_batch_size * 4,
        enable_progress_bar=not args.silent,
        seed=args.seed,
        **precision_kwargs,
    )

    if rank_zero_only.rank == 0:
        fold_dir = phase2_dir / f"fold_{args.test_fold}"
        _plot_phase2_losses(fold_dir, (fold_dir if args.multi else phase2_dir) / "plots")

    return _find_phase1_checkpoint(phase2_dir, args.test_fold)


# ---------------------------------------------------------------------------
# Interpretation: DeepLIFTSHAP + TF-MoDISco
# ---------------------------------------------------------------------------


def _block_shuffle(
    seq_1hot: np.ndarray, n: int, rng: np.random.Generator
) -> np.ndarray:
    """Shuffle disjoint two-base blocks, preserving the historical baseline.

    Returns (n, 4, L) shuffled sequences.
    """
    L = seq_1hot.shape[1]
    # Decode to string
    bases = "ACGT"
    seq_str = "".join(bases[seq_1hot[:, i].argmax()] for i in range(L))

    shuffled = np.zeros((n, 4, L), dtype=np.float32)
    for k in range(n):
        # Collect dinucleotide pairs and shuffle their order
        pairs = [seq_str[i : i + 2] for i in range(0, L - 1, 2)]
        rng.shuffle(pairs)
        shuffled_str = "".join(pairs)
        if len(shuffled_str) < L:
            shuffled_str += seq_str[-1]  # append last base if odd length
        for i, b in enumerate(shuffled_str[:L]):
            shuffled[k, bases.index(b), i] = 1.0
    return shuffled


def run_interpretation(
    args: argparse.Namespace,
    phase2_model_path: Path,
    merged_peaks: Path,
    output_dir: Path,
    genome_config: GenomeConfig,
    source: CerberusConfig | None = None,
) -> None:
    """Compute DeepLIFTSHAP attributions and run TF-MoDISco."""
    try:
        from captum.attr import DeepLiftShap
    except ImportError:
        logger.error(
            "captum is not installed. Run: pip install captum\n"
            "Skipping interpretation."
        )
        return

    from cerberus.interpret import AttributionTarget

    interp_dir = output_dir / "interpretation"
    if args.multi:
        interp_dir /= f"fold_{args.test_fold}"
    interp_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    logger.info("Interpretation device: %s", device)

    # Reuse the saved architecture as well as its channel order.
    if source is not None:
        model_args = source.model_config_.model_args
        input_len, output_len = (
            source.data_config.input_len,
            source.data_config.output_len,
        )
    else:
        model_args = _model_args(args)
        input_len, output_len = args.input_len, args.output_len
    model = MultitaskBPNet(input_len=input_len, output_len=output_len, **model_args)
    state_dict = torch.load(phase2_model_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval().to(device)

    # 2. AttributionTarget(delta_log_counts): outputs log_counts_B − log_counts_A
    diff_target = AttributionTarget(
        model=model,
        reduction="delta_log_counts",
        channels=_condition_indices(args),
    )
    diff_target.eval().to(device)

    # 3. DeepLiftShap
    dls = DeepLiftShap(diff_target)

    # 4. Load test-set sequences via a CerberusDataModule (test fold)
    data_config = DataConfig(
        inputs={},
        targets={
            args.name_a: args.bigwig_a,
            args.name_b: args.bigwig_b,
        },
        input_len=input_len,
        output_len=output_len,
        max_jitter=0,
        output_bin_size=1,
        encoding="ACGT",
        log_transform=False,
        reverse_complement=False,  # no RC augmentation for attribution
        use_sequence=True,
        target_scale=args.target_scale,
    )
    sampler_config = SamplerConfig(
        sampler_type="peak",
        padded_size=input_len,
        sampler_args={
            "intervals_path": str(merged_peaks),
            "background_ratio": 0.0,
        },
    )
    datamodule = CerberusDataModule(
        genome_config=genome_config,
        data_config=data_config,
        sampler_config=sampler_config,
        test_fold=args.test_fold,
        val_fold=args.val_fold,
        seed=args.seed,
    )
    datamodule.prepare_data()
    datamodule.setup(
        "test", val_batch_size=args.interp_batch_size, num_workers=args.num_workers
    )

    # 5. Collect attributions
    rng = np.random.default_rng(args.seed)
    all_ohe: list[np.ndarray] = []
    all_attr: list[np.ndarray] = []
    n_done = 0

    logger.info("Computing DeepLIFTSHAP for up to %d test peaks…", args.n_interp)
    for batch in datamodule.test_dataloader():
        if n_done >= args.n_interp:
            break

        inputs = batch["inputs"].to(device)  # (B, 4, L)
        ohe = inputs[:, :4, :]               # one-hot part only

        batch_attrs: list[torch.Tensor] = []
        for i in range(ohe.shape[0]):
            if n_done >= args.n_interp:
                break
            seq_np = ohe[i].cpu().numpy()  # (4, L)
            if args.dls_reference == "dinucleotide":
                baselines_np = dinucleotide_references(
                    seq_np, n=args.dls_n_baselines, seed=args.seed + n_done
                )
            else:
                baselines_np = _block_shuffle(seq_np, args.dls_n_baselines, rng)

            # DeepLiftShap pairs each input with every baseline and averages
            # the results. Expanding the input here repeats that work n times.
            with torch.enable_grad():
                attr = dls.attribute(
                    ohe[i : i + 1], baselines=torch.from_numpy(baselines_np).to(device)
                )
            batch_attrs.append(attr.detach())
            all_ohe.append(seq_np[np.newaxis])
            n_done += 1

        if batch_attrs:
            all_attr.append(torch.cat(batch_attrs, dim=0).detach().cpu().numpy())

    if not all_ohe:
        logger.warning("No sequences collected for interpretation — skipping.")
        return

    ohe_arr = np.concatenate(all_ohe, axis=0)   # (N, 4, L)
    attr_arr = np.concatenate(all_attr, axis=0)  # (N, 4, L)

    ohe_path = interp_dir / "ohe.npz"
    attr_path = interp_dir / "attr.npz"
    np.savez(ohe_path, arr_0=ohe_arr)
    np.savez(attr_path, arr_0=attr_arr)
    logger.info("Saved OHE (%s) and attributions (%s)", ohe_path, attr_path)

    # 6. Run TF-MoDISco
    modisco_out = interp_dir / "modisco_results.h5"
    report_dir = interp_dir / "report"
    tfmodisco_script = Path(__file__).parent / "run_tfmodisco.py"

    cmd = [
        sys.executable, str(tfmodisco_script),
        "--ohe-path", str(ohe_path),
        "--attr-path", str(attr_path),
        "--modisco-output", str(modisco_out),
        "--modisco-window", str(args.modisco_window),
        "--max-seqlets", str(args.max_seqlets),
        "--run-report",
        "--report-dir", str(report_dir),
    ]
    if args.meme_db:
        cmd += ["--meme-db", str(args.meme_db)]

    logger.info("Running TF-MoDISco: %s", " ".join(cmd))
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        logger.error("TF-MoDISco exited with code %d", result.returncode)
    else:
        logger.info("TF-MoDISco complete. Report at %s", report_dir)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    setup_logging()
    args = get_args()
    reuse_phase2 = args.skip_phase2 and args.interpret
    if not (args.skip_phase1 or reuse_phase2):
        args.name_a = "cond_a" if args.name_a is None else args.name_a
        args.name_b = "cond_b" if args.name_b is None else args.name_b
        _condition_indices(args)

    data_dir = Path(args.data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Genome reference ---
    if not args.fasta:
        if args.genome == "hg38":
            genome_files = download_human_reference(data_dir / "genome", name="hg38")
            fasta_path = genome_files["fasta"]
            blacklist_path = args.blacklist or genome_files.get("blacklist")
            gaps_path = args.gaps or genome_files.get("gaps")
        else:
            raise ValueError(f"--fasta required for genome {args.genome!r}")
    else:
        fasta_path = Path(args.fasta)
        blacklist_path = Path(args.blacklist) if args.blacklist else None
        gaps_path = Path(args.gaps) if args.gaps else None

    exclude_intervals: dict = {}
    if blacklist_path:
        exclude_intervals["blacklist"] = blacklist_path
    if gaps_path:
        exclude_intervals["gaps"] = gaps_path

    genome_config = create_genome_config(
        name=args.genome,
        fasta_path=fasta_path,
        species=args.species,
        fold_type=args.fold_type,
        fold_args=fold_args_from_args(args),
        exclude_intervals=exclude_intervals,
    )

    merged_bed = prepare_peaks(args.peaks, [args.peaks_a, args.peaks_b], output_dir)
    logger.info("Shared regions: %s", merged_bed)

    if reuse_phase2:
        source = output_dir / "phase2" / ("multi-fold" if args.multi else "single-fold")
    elif args.skip_phase1:
        if not args.phase1_dir:
            raise ValueError("--phase1-dir required when --skip-phase1 is set")
        source = Path(args.phase1_dir)
    else:
        source = run_phase1(args, merged_bed, output_dir, genome_config, data_dir)

    if args.skip_phase2 and not args.interpret:
        return
    pairs = (
        fold_pairs(args.num_folds) if args.multi else [(args.test_fold, args.val_fold)]
    )
    phase = 2 if args.skip_phase2 else 1
    if args.multi and (source / "model.pt").is_file():
        raise ValueError(
            f"--multi needs a separate Phase {phase} checkpoint in each fold directory"
        )
    folds = []
    for test, val in pairs:
        fold = argparse.Namespace(**vars(args))
        fold.test_fold, fold.val_fold = test, val
        path = _find_phase1_checkpoint(source, test)
        saved = None
        if reuse_phase2 or args.skip_phase1:
            saved = check_phase_split(
                path, genome_config, test, val, multi=args.multi, phase=phase
            )
            _reuse_conditions(fold, saved)
        folds.append((fold, path, saved))
    if len({(fold.name_a, fold.name_b) for fold, _, _ in folds}) != 1:
        raise ValueError("The requested folds disagree on the B minus A contrast")
    for fold, path, saved in folds:
        logger.info(
            "Fold %d contrast: %s minus %s", fold.test_fold, fold.name_b, fold.name_a
        )
        if not reuse_phase2:
            path = run_phase2(fold, path, merged_bed, output_dir, genome_config)
        if args.interpret and rank_zero_only.rank == 0:
            run_interpretation(
                fold,
                path,
                merged_bed,
                output_dir,
                genome_config,
                saved if reuse_phase2 else None,
            )

    logger.info("=== Pipeline complete. Output: %s ===", output_dir)


if __name__ == "__main__":
    main()
