#!/usr/bin/env python
"""
Multi-task Dalmatian Training Tool.

Trains a multi-task Dalmatian model on multiple BigWig targets (e.g. cell-type
pseudobulk tracks from scATAC-seq).  Target channels are specified via a JSON
file mapping channel names to ``{"bigwig": "path.bw", "peaks": "path.bed"}``
pairs.

With ``--shared-bias``, BiasNet has a single output channel (capturing
sequence-dependent Tn5 insertion bias shared across all cell types) while
SignalNet has one channel per target.

Usage:
    python tools/train_dalmatian_multitask.py \
        --targets-json targets.json \
        --peaks merged_peaks.bed \
        --output-dir models/multitask \
        --shared-bias --pretrained-bias bias_model.pt --freeze-bias
"""

import argparse
import logging
from pathlib import Path
from pprint import pformat

import torch
from _fold_cli import add_fold_cli_args
from _multitask_inputs import multitask_inputs
from _pseudocount_cli import (
    add_pseudocount_cli_args,
    resolve_count_pseudocount_from_args,
)
from lightning_fabric.utilities.rank_zero import rank_zero_only

import cerberus
from cerberus.config import (
    FreezeSpec,
    ModelConfig,
    PretrainedConfig,
    TrainConfig,
)
from cerberus.train import train_multi, train_single
from cerberus.utils import get_precision_kwargs


def get_args():
    parser = argparse.ArgumentParser(
        description="Train multi-task Dalmatian models from a JSON target specification"
    )

    # --- Multi-task target specification ---
    parser.add_argument(
        "--targets-json",
        type=str,
        required=True,
        help='JSON file mapping channel names to {"bigwig": ..., "peaks": ...} dicts',
    )
    parser.add_argument(
        "--peaks",
        type=str,
        default=None,
        help="Pre-merged peaks BED for the sampler. If omitted, per-channel "
        "peaks from the JSON are merged into a consensus.",
    )

    # Genome arguments
    parser.add_argument(
        "--genome", type=str, default="hg38", help="Genome name (default: hg38)"
    )
    parser.add_argument(
        "--species", type=str, default="human", help="Species (default: human)"
    )
    parser.add_argument(
        "--fasta",
        type=str,
        help="Path to genome FASTA file (if not provided, will try to download for hg38)",
    )
    parser.add_argument("--blacklist", type=str, help="Path to blacklist file")
    parser.add_argument("--gaps", type=str, help="Path to gaps file")

    # Script arguments
    parser.add_argument(
        "--data-dir",
        type=str,
        default="tests/data",
        help="Directory to store/load data (e.g., genome reference)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Root directory for logs and checkpoints",
    )
    parser.add_argument(
        "--num-workers", type=int, default=8, help="Number of dataloader workers"
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Batch size per device"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for data sampling (default: 42)",
    )
    parser.add_argument(
        "--max-epochs", type=int, default=50, help="Maximum number of epochs"
    )
    parser.add_argument(
        "--silent",
        action="store_true",
        help="Disable tqdm progress bar during training",
    )

    # Mode arguments
    parser.add_argument(
        "--multi",
        action="store_true",
        help="Run multi-fold cross-validation instead of single fold",
    )
    add_fold_cli_args(parser)

    # Hyperparameters
    parser.add_argument(
        "--input-len", type=int, default=2112, help="Input sequence length"
    )
    parser.add_argument(
        "--output-len", type=int, default=1024, help="Output signal length"
    )
    parser.add_argument(
        "--jitter",
        type=int,
        default=256,
        help="Maximum jitter for data augmentation (half-width)",
    )
    parser.add_argument(
        "--background-ratio",
        type=float,
        default=1.0,
        help="Ratio of background (negative) intervals to peaks",
    )
    parser.add_argument(
        "--target-scale",
        type=float,
        help="Override the scale from normalized targets. Raw tracks default to 1.0.",
    )
    add_pseudocount_cli_args(parser, default_count_pseudocount=1.0)

    # Loss arguments
    parser.add_argument(
        "--base-loss",
        type=str,
        default="mse",
        choices=["mse", "poisson"],
        help="Base loss function for DalmatianLoss (default: mse)",
    )
    parser.add_argument(
        "--bias-weight",
        type=float,
        default=1.0,
        help="Weight for bias-only reconstruction term",
    )

    # BiasNet overrides
    parser.add_argument(
        "--bias-filters",
        type=int,
        default=12,
        help="BiasNet filter count (default: 12)",
    )
    parser.add_argument(
        "--bias-dropout", type=float, default=0.1, help="BiasNet dropout rate"
    )

    # SignalNet overrides
    parser.add_argument(
        "--signal-preset",
        type=str,
        default="standard",
        choices=["large", "standard"],
        help="SignalNet preset: 'standard' (f=64, ~150K) or 'large' (f=256, ~3.9M)",
    )
    parser.add_argument(
        "--signal-filters",
        type=int,
        default=None,
        help="SignalNet model dimension (overrides preset)",
    )
    parser.add_argument(
        "--signal-dropout", type=float, default=0.1, help="SignalNet dropout rate"
    )

    # shared_bias
    parser.add_argument(
        "--shared-bias",
        action="store_true",
        help="Use single-channel BiasNet shared across all output channels",
    )

    # Pretrained weights
    parser.add_argument(
        "--pretrained-bias",
        type=str,
        default=None,
        help="Path to pretrained BiasNet model.pt for weight initialization",
    )
    parser.add_argument(
        "--freeze-bias",
        action="store_true",
        help="Freeze BiasNet weights after loading (requires --pretrained-bias)",
    )

    # Training parameters
    parser.add_argument(
        "--learning-rate", type=float, default=1e-3, help="Learning rate"
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Patience for early stopping",
    )
    parser.add_argument("--optimizer", type=str, default="adamw", help="Optimizer type")
    parser.add_argument(
        "--scheduler-type",
        type=str,
        default="default",
        help="Learning rate scheduler type (default = constant)",
    )
    parser.add_argument(
        "--warmup-epochs", type=int, default=0, help="Number of warmup epochs"
    )
    parser.add_argument(
        "--min-lr", type=float, default=5e-6, help="Minimum learning rate"
    )

    # Hardware arguments
    parser.add_argument(
        "--accelerator",
        type=str,
        default="auto",
        choices=["auto", "gpu", "cpu", "mps"],
        help="Accelerator type",
    )
    parser.add_argument(
        "--devices", type=str, default="auto", help="Number of devices or 'auto'"
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="bf16",
        choices=["bf16", "mps", "full"],
        help="Precision strategy: 'bf16' for NVIDIA bf16-mixed (default), "
        "'mps' for Apple Silicon fp16-mixed, "
        "'full' for safest float32 (32-true, matmul=highest, no compile)",
    )

    return parser.parse_args()


def main():
    cerberus.setup_logging()
    logging.info("Starting multi-task Dalmatian training tool...")

    args = get_args()

    if args.freeze_bias and not args.pretrained_bias:
        raise SystemExit("--freeze-bias requires --pretrained-bias")

    output_dir = Path(args.output_dir).resolve() / (
        "multi-fold" if args.multi else "single-fold"
    )
    genome_config, data_config, sampler_config = multitask_inputs(
        args, output_dir
    )
    output_channels = list(data_config.targets)
    target_scale = data_config.target_scale
    output_bin_size = data_config.output_bin_size

    train_config = TrainConfig(
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        optimizer=args.optimizer,
        filter_bias_and_bn=True,
        reload_dataloaders_every_n_epochs=0,
        scheduler_type=args.scheduler_type,
        scheduler_args={
            "num_epochs": args.max_epochs,
            "warmup_epochs": args.warmup_epochs,
            "min_lr": args.min_lr,
        },
        adam_eps=1e-8,
        gradient_clip_val=None,
    )

    # Model Config
    bias_args: dict[str, object] = {
        "filters": args.bias_filters,
        "dropout": args.bias_dropout,
    }
    signal_args: dict[str, object] = {
        "dropout": args.signal_dropout,
    }
    if args.signal_filters is not None:
        signal_args["filters"] = args.signal_filters

    model_args: dict[str, object] = {
        "input_channels": ["A", "C", "G", "T"],
        "output_channels": output_channels,
        "signal_preset": args.signal_preset,
        "bias_args": bias_args,
        "signal_args": signal_args,
        "shared_bias": args.shared_bias,
    }

    if args.base_loss == "poisson":
        base_loss_cls = "cerberus.loss.PoissonMultinomialLoss"
        base_loss_args: dict[str, object] = {"count_per_channel": True}
    else:
        base_loss_cls = "cerberus.loss.MSEMultinomialLoss"
        base_loss_args = {"count_per_channel": True}

    loss_args: dict[str, object] = {
        # ``count_pseudocount`` is intentionally omitted here:
        # ``instantiate_metrics_and_loss`` unconditionally overrides
        # ``loss_args["count_pseudocount"]`` with the scaled
        # ``ModelConfig.count_pseudocount`` value below, so any entry
        # here would be silently discarded.
        "base_loss_cls": base_loss_cls,
        "base_loss_args": base_loss_args,
        "bias_weight": args.bias_weight,
    }

    # Freezing the bias branch uses ModelConfig.freeze with eval_mode=True
    # so Dropout/BatchNorm stop firing inside the frozen subtree.
    pretrained: list[PretrainedConfig] = []
    freeze: list[FreezeSpec] = []
    if args.pretrained_bias:
        pretrained.append(
            PretrainedConfig(
                weights_path=args.pretrained_bias,
                source=None,
                target="bias_model",
            )
        )
        if args.freeze_bias:
            freeze.append(FreezeSpec(pattern="bias_model", eval_mode=True))

    model_config = ModelConfig(
        name="Dalmatian",
        model_cls="cerberus.models.dalmatian.Dalmatian",
        loss_cls="cerberus.loss.DalmatianLoss",
        loss_args=loss_args,
        metrics_cls="cerberus.models.pomeranian.PomeranianMetricCollection",
        metrics_args={},
        model_args=model_args,
        pretrained=pretrained,
        freeze=freeze,
        count_pseudocount=resolve_count_pseudocount_from_args(
            args, bin_size=output_bin_size, target_scale=target_scale,
        ),
    )

    # 3. Training
    accelerator = args.accelerator
    num_workers = args.num_workers

    if accelerator == "auto" and torch.backends.mps.is_available():
        accelerator = "mps"

    if accelerator == "mps":
        logging.info("Using Apple Silicon (MPS) acceleration.")
        if num_workers > 0:
            logging.warning(
                "num_workers=%d may cause instability on MPS. "
                "Recommend setting --num-workers 0.",
                num_workers,
            )

    precision_args = get_precision_kwargs(args.precision, accelerator, args.devices)

    logging.info("Configurations:")
    logging.info("Genome Config:\n%s", pformat(genome_config))
    logging.info("Data Config:\n%s", pformat(data_config))
    logging.info("Sampler Config:\n%s", pformat(sampler_config))
    logging.info("Train Config:\n%s", pformat(train_config))
    logging.info("Model Config:\n%s", pformat(model_config))
    logging.info("Precision and Hardware Args:\n%s", pformat(precision_args))

    if args.multi:
        logging.info("Starting Multi-Fold Training (train_multi)...")
        train_multi(
            genome_config=genome_config,
            data_config=data_config,
            sampler_config=sampler_config,
            model_config=model_config,
            train_config=train_config,
            num_workers=args.num_workers,
            in_memory=False,
            root_dir=str(output_dir),
            enable_checkpointing=True,
            log_every_n_steps=10,
            val_batch_size=args.batch_size * 4,
            enable_progress_bar=not args.silent,
            seed=args.seed,
            **precision_args,
        )
    else:
        logging.info("Starting Single Fold Training (train_single)...")
        # A single-fold run trains on the folds the flags name; train_multi
        # walks every fold and takes neither.
        train_single(
            genome_config=genome_config,
            data_config=data_config,
            sampler_config=sampler_config,
            model_config=model_config,
            train_config=train_config,
            num_workers=args.num_workers,
            in_memory=False,
            root_dir=str(output_dir),
            enable_checkpointing=True,
            log_every_n_steps=10,
            val_batch_size=args.batch_size * 4,
            enable_progress_bar=not args.silent,
            seed=args.seed,
            test_fold=args.test_fold,
            val_fold=args.val_fold,
            **precision_args,
        )

    if rank_zero_only.rank == 0:
        logging.info(
            f"Training finished. Logs and checkpoints are in subdirectories of {output_dir}"
        )


if __name__ == "__main__":
    main()
