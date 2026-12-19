#!/usr/bin/env python
"""
BPNet Training Tool.

This script implements a generic training tool for BPNet models, allowing
users to provide any BigWig and BED file for training.

Models:
- BPNet (Default): Standard BPNet (Kernel 21, dilations 2^1..2^8). Input 2114bp -> Output 1000bp.
- BPNet1024 (--1024): Tuned variant matching Pomeranian I/O dimensions. Input 2112bp -> Output 1024bp.

Usage:
    python tools/train_bpnet.py --bigwig path/to/signal.bw --peaks path/to/peaks.narrowPeak --output-dir models/my_model
    python tools/train_bpnet.py --plus-bigwig path/to/plus.bw --minus-bigwig path/to/minus.bw --peaks path/to/peaks.bed --output-dir models/my_stranded_model
    python tools/train_bpnet.py --bigwig path/to/signal.bw --peaks path/to/peaks.bed --output-dir models/chrombpnet_sized_bpnet \
        --filters 512 --n-layers 8 --conv-kernel-size 21 --dil-kernel-size 3 --profile-kernel-size 75 \
        --residual-architecture residual_post-activation_conv
"""

import argparse
import logging
import os
from pathlib import Path
from pprint import pformat

import torch

# Cerberus imports
import cerberus
from cerberus.config import (
    DataConfig,
    ModelConfig,
    PretrainedConfig,
    SamplerConfig,
    TrainConfig,
)
from cerberus.download import download_human_reference
from cerberus.genome import create_genome_config
from cerberus.train import train_multi, train_single
from cerberus.utils import get_precision_kwargs

from _fold_cli import add_fold_cli_args, fold_args_from_args
from _pseudocount_cli import (
    add_pseudocount_cli_args,
    resolve_count_pseudocount_from_args,
)


def _parse_alpha(value: str) -> "float | str":
    """Accept a float or the literal string 'adaptive' for --alpha."""
    if value == "adaptive":
        return "adaptive"
    try:
        return float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--alpha must be a float or 'adaptive', got: {value!r}"
        ) from None


def get_args():
    parser = argparse.ArgumentParser(
        description="Train BPNet models with Cerberus using any BigWig and BED file"
    )

    # Input files
    parser.add_argument(
        "--bigwig", type=str, help="Path to an unstranded BigWig file (signal)"
    )
    parser.add_argument(
        "--plus-bigwig",
        type=str,
        help="Path to plus-strand BigWig file for stranded BPNet training",
    )
    parser.add_argument(
        "--minus-bigwig",
        type=str,
        help="Path to minus-strand BigWig file for stranded BPNet training",
    )
    parser.add_argument(
        "--peaks",
        type=str,
        required=True,
        help="Path to the BED/narrowPeak file (training regions)",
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
        "--max-epochs", type=int, default=50, help="Maximum number of epochs"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for data sampling (default: 42)",
    )
    parser.add_argument(
        "--silent",
        action="store_true",
        help="Disable tqdm progress bar during training",
    )
    parser.add_argument(
        "--no-reverse-complement",
        action="store_true",
        help=(
            "Disable reverse-complement augmentation. In stranded mode, the default "
            "reverse-complement path also swaps plus/minus target channels."
        ),
    )

    # Mode arguments
    parser.add_argument(
        "--multi",
        action="store_true",
        help="Run multi-fold cross-validation instead of single fold",
    )
    parser.add_argument(
        "--val-fold",
        type=int,
        default=1,
        help="Validation fold (for single-fold training)",
    )
    parser.add_argument("--test-fold", type=int, default=0, help="Test fold")
    add_fold_cli_args(parser)

    # Model variants
    parser.add_argument(
        "--1024",
        dest="use_1024",
        action="store_true",
        help="Use BPNet1024 (2112bp -> 1024bp, tuned kernels and filters)",
    )

    # Hyperparameters
    parser.add_argument(
        "--input-len",
        type=int,
        default=2114,
        help="Input sequence length (ignored when --1024 is set)",
    )
    parser.add_argument(
        "--output-len",
        type=int,
        default=1000,
        help="Output signal length (ignored when --1024 is set)",
    )
    parser.add_argument(
        "--filters",
        type=int,
        default=64,
        help="Number of convolution filters for standard BPNet (ignored when --1024 is set)",
    )
    parser.add_argument(
        "--n-layers",
        type=int,
        default=8,
        help="Number of dilated residual layers for standard BPNet (ignored when --1024 is set)",
    )
    parser.add_argument(
        "--conv-kernel-size",
        type=int,
        default=21,
        help="Initial convolution kernel size for standard BPNet (ignored when --1024 is set)",
    )
    parser.add_argument(
        "--dil-kernel-size",
        type=int,
        default=3,
        help="Dilated residual block kernel size for standard BPNet (ignored when --1024 is set)",
    )
    parser.add_argument(
        "--profile-kernel-size",
        type=int,
        default=75,
        help="Profile head convolution kernel size for standard BPNet (ignored when --1024 is set)",
    )
    parser.add_argument(
        "--jitter",
        type=int,
        default=256,
        help="Maximum jitter for data augmentation (half-width)",
    )
    parser.add_argument(
        "--alpha",
        type=_parse_alpha,
        default="adaptive",
        help="Weight for count loss. Use 'adaptive' (default) to compute from training data "
        "(alpha = median_total_counts / 10), or a float to set explicitly.",
    )
    parser.add_argument(
        "--loss",
        type=str,
        default="bpnet",
        choices=["bpnet", "poisson", "nb"],
        help="Loss function to use",
    )
    parser.add_argument(
        "--total-count",
        type=float,
        default=10.0,
        help="Total count (dispersion) parameter for NB loss",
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
        default=1.0,
        help="Multiplicative scaling factor for targets (e.g., 1000 for fractional BigWig values)",
    )
    add_pseudocount_cli_args(parser, default_count_pseudocount=150.0)

    # Pretrained weights
    parser.add_argument(
        "--pretrained",
        type=str,
        default=None,
        help="Path to pretrained model.pt for warm-start / fine-tuning",
    )

    # Training parameters
    # BPNet defaults: plain Adam with no weight decay, constant LR, eps=1e-7 (matching TF/Keras defaults).
    # Cosine decay with warmup is generally not used for BPNet since the un-normalized network needs
    # a stable LR to settle. Set --scheduler-type cosine to override if desired.
    parser.add_argument(
        "--learning-rate", type=float, default=1e-3, help="Learning rate"
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
        help="Weight decay (default 0: BPNet has no normalization layers)",
    )
    parser.add_argument(
        "--patience", type=int, default=10, help="Patience for early stopping"
    )
    parser.add_argument("--optimizer", type=str, default="adam", help="Optimizer type")
    parser.add_argument(
        "--scheduler-type",
        type=str,
        default="default",
        help="Learning rate scheduler type",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=0,
        help="Number of warmup epochs (for cosine scheduler)",
    )
    parser.add_argument(
        "--min-lr",
        type=float,
        default=1e-6,
        help="Minimum learning rate (for cosine scheduler)",
    )

    # Stable training mode
    parser.add_argument(
        "--stable",
        action="store_true",
        help=(
            "Enable stable training mode: weight normalization + GELU activation in the "
            "dilated tower (AdamW optimizer and cosine LR schedule are set as defaults). "
            "Compatible with DeepLIFT/DeepSHAP via captum."
        ),
    )
    parser.add_argument(
        "--residual-architecture",
        type=str,
        default="residual_pre-activation_conv",
        choices=[
            "residual_post-activation_conv",
            "residual_pre-activation_conv",
            "activated_residual_pre-activation_conv",
        ],
        help=(
            "Residual block formulation for BPNet tower: "
            "'residual_post-activation_conv' (x + act(conv(x))), "
            "'residual_pre-activation_conv' (x + conv(act(x))), "
            "'activated_residual_pre-activation_conv' (act(x) + conv(act(x)))."
        ),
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
        default="full",
        choices=["bf16", "mps", "full"],
        help="Precision strategy: 'full' for safest float32 (32-true, default), "
        "'bf16' for NVIDIA bf16-mixed, "
        "'mps' for Apple Silicon fp16-mixed, "
        "with full mode using matmul=highest and no compile",
    )

    return parser.parse_args()


def main():
    # Setup logging
    cerberus.setup_logging()
    logging.info("Starting Generic BPNet training tool...")

    args = get_args()

    has_unstranded = args.bigwig is not None
    has_plus = args.plus_bigwig is not None
    has_minus = args.minus_bigwig is not None
    has_stranded = has_plus or has_minus
    if has_unstranded == has_stranded:
        raise ValueError(
            "Specify either --bigwig for unstranded training or both "
            "--plus-bigwig and --minus-bigwig for stranded training."
        )
    if has_stranded and not (has_plus and has_minus):
        raise ValueError(
            "Stranded training requires both --plus-bigwig and --minus-bigwig."
        )

    if has_stranded:
        targets = {
            "minus": Path(args.minus_bigwig),
            "plus": Path(args.plus_bigwig),
        }
        output_channels = sorted(targets)
        rc_target_channel_pairs = [("plus", "minus")]
        logging.info(
            "Using stranded targets with reverse-complement plus/minus swaps: %s",
            output_channels,
        )
    else:
        targets = {"signal": Path(args.bigwig)}
        output_channels = ["signal"]
        rc_target_channel_pairs = []

    # Stable mode: override optimizer/scheduler defaults when user has not set them explicitly.
    # Individual flags still take precedence (e.g. --optimizer sgd --stable keeps sgd).
    if args.stable:
        if args.optimizer == "adam":
            args.optimizer = "adamw"
        if args.weight_decay == 0.0:
            args.weight_decay = 0.01
        if args.scheduler_type == "default":
            args.scheduler_type = "cosine"
        if args.warmup_epochs == 0:
            args.warmup_epochs = 5
        if args.min_lr == 1e-6:
            args.min_lr = 1e-5
        logging.info(
            "Stable mode enabled: weight_norm=True, activation=gelu, "
            "optimizer=%s, weight_decay=%s, scheduler=%s, warmup_epochs=%d, min_lr=%s",
            args.optimizer,
            args.weight_decay,
            args.scheduler_type,
            args.warmup_epochs,
            args.min_lr,
        )

    # Setup directories
    data_dir = Path(args.data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)

    output_dir = Path(args.output_dir).resolve()
    if args.multi:
        output_dir = output_dir / "multi-fold"
    else:
        output_dir = output_dir / "single-fold"
    output_dir.mkdir(parents=True, exist_ok=True)

    logging.info(f"Data Directory: {data_dir}")
    logging.info(f"Output Directory: {output_dir}")

    # 1. Genome Reference
    if not args.fasta:
        if args.genome == "hg38":
            logging.info("Downloading/Checking Human Reference (hg38)...")
            genome_files = download_human_reference(data_dir / "genome", name="hg38")
            fasta_path = genome_files["fasta"]
            blacklist_path = args.blacklist or genome_files["blacklist"]
            gaps_path = args.gaps or genome_files["gaps"]
        else:
            raise ValueError(
                f"Fasta path must be provided for genome {args.genome} if not hg38"
            )
    else:
        fasta_path = Path(args.fasta)
        blacklist_path = Path(args.blacklist) if args.blacklist else None
        gaps_path = Path(args.gaps) if args.gaps else None

    # 2. Configuration

    # Build exclude_intervals dict, filtering out None values
    exclude_intervals = {}
    if blacklist_path:
        exclude_intervals["blacklist"] = blacklist_path
    if gaps_path:
        exclude_intervals["gaps"] = gaps_path

    # Genome Config
    genome_config = create_genome_config(
        name=args.genome,
        fasta_path=fasta_path,
        species=args.species,
        fold_type=args.fold_type,
        fold_args=fold_args_from_args(args),
        exclude_intervals=exclude_intervals,
    )

    # Data Config
    # When --1024 is set, use BPNet1024 fixed dimensions; otherwise use CLI args.
    if args.use_1024:
        input_len = 2112
        output_len = 1024
    else:
        input_len = args.input_len
        output_len = args.output_len
    output_bin_size = 1
    max_jitter = args.jitter
    target_scale = args.target_scale
    reverse_complement = not args.no_reverse_complement

    data_config = DataConfig(
        inputs={},
        targets=targets,
        input_len=input_len,
        output_len=output_len,
        max_jitter=max_jitter,
        output_bin_size=output_bin_size,
        encoding="ACGT",
        log_transform=False,  # BPNet uses raw counts for multinomial loss
        reverse_complement=reverse_complement,  # Augmentation
        reverse_complement_target_channel_pairs=(
            rc_target_channel_pairs if reverse_complement else []
        ),
        use_sequence=True,
        target_scale=target_scale,
    )

    # Sampler Config - Peak Intervals
    padded_size = input_len + 2 * max_jitter
    logging.info(
        f"Using Peak Sampler (Positives + Negatives) with padded_size={padded_size}..."
    )

    sampler_config = SamplerConfig(
        sampler_type="peak",
        padded_size=padded_size,
        sampler_args={
            "intervals_path": args.peaks,
            "background_ratio": args.background_ratio,
        },
    )

    # Train Config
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
        adam_eps=1e-7,  # Matches TensorFlow/Keras default epsilon
        gradient_clip_val=None,
    )

    # Model Config
    activation = "gelu" if args.stable else "relu"
    use_weight_norm = args.stable
    logging.info("Residual architecture: %s", args.residual_architecture)

    if args.use_1024:
        logging.info("Using BPNet1024 (2112bp -> 1024bp) Model...")
        model_args = {
            "input_channels": ["A", "C", "G", "T"],
            "output_channels": output_channels,
            "filters": 77,
            "n_dilated_layers": 8,
            "conv_kernel_size": 21,
            "dil_kernel_size": 3,
            "profile_kernel_size": 49,
            "predict_total_count": True,
            "activation": activation,
            "weight_norm": use_weight_norm,
            "residual_architecture": args.residual_architecture,
        }
        model_cls_name = "cerberus.models.bpnet.BPNet1024"
        model_name = "BPNet1024"
    else:
        logging.info(
            "Using BPNet (Standard, %dbp -> %dbp) Model with filters=%d, "
            "n_layers=%d, conv_kernel_size=%d, dil_kernel_size=%d, "
            "profile_kernel_size=%d...",
            input_len,
            output_len,
            args.filters,
            args.n_layers,
            args.conv_kernel_size,
            args.dil_kernel_size,
            args.profile_kernel_size,
        )
        model_args = {
            "input_channels": ["A", "C", "G", "T"],
            "output_channels": output_channels,
            "filters": args.filters,
            "n_dilated_layers": args.n_layers,
            "conv_kernel_size": args.conv_kernel_size,
            "dil_kernel_size": args.dil_kernel_size,
            "profile_kernel_size": args.profile_kernel_size,
            "predict_total_count": True,
            "activation": activation,
            "weight_norm": use_weight_norm,
            "residual_architecture": args.residual_architecture,
        }
        model_cls_name = "cerberus.models.bpnet.BPNet"
        model_name = "BPNet"

    if args.loss == "poisson":
        loss_cls = "cerberus.loss.PoissonMultinomialLoss"
        loss_args = {"count_weight": args.alpha}
        if has_stranded:
            loss_args["flatten_channels"] = True
            loss_args["count_per_channel"] = False
        logging.info(
            "Using PoissonMultinomialLoss (count_weight=%s, stranded=%s)...",
            args.alpha,
            has_stranded,
        )
    elif args.loss == "nb":
        loss_cls = "cerberus.loss.NegativeBinomialMultinomialLoss"
        loss_args = {"count_weight": args.alpha, "total_count": args.total_count}
        if has_stranded:
            loss_args["flatten_channels"] = True
            loss_args["count_per_channel"] = False
        logging.info(
            "Using NegativeBinomialMultinomialLoss "
            "(count_weight=%s, total_count=%s, stranded=%s)...",
            args.alpha,
            args.total_count,
            has_stranded,
        )
    elif has_stranded:
        loss_cls = "cerberus.loss.MSEMultinomialLoss"
        loss_args = {
            "count_weight": args.alpha,
            "profile_weight": 1.0,
            "flatten_channels": True,
            "count_per_channel": False,
        }
        logging.info(
            "Using MSEMultinomialLoss for stranded BPNet "
            "(count_weight=%s, flatten_channels=True, count_per_channel=False)...",
            args.alpha,
        )
    else:
        loss_cls = "cerberus.models.bpnet.BPNetLoss"
        loss_args = {"alpha": args.alpha}
        logging.info("Using BPNetLoss (alpha=%s)...", args.alpha)

    pretrained: list[PretrainedConfig] = []
    if args.pretrained:
        pretrained.append(
            PretrainedConfig(
                weights_path=args.pretrained,
                source=None,
                target=None,
            )
        )

    model_config = ModelConfig(
        name=model_name,
        model_cls=model_cls_name,
        loss_cls=loss_cls,
        loss_args=loss_args,
        metrics_cls="cerberus.models.bpnet.BPNetMetricCollection",
        metrics_args={},
        model_args=model_args,
        pretrained=pretrained,
        count_pseudocount=resolve_count_pseudocount_from_args(
            args, bin_size=output_bin_size, target_scale=target_scale,
        ),
    )

    # 3. Training
    # Handle devices argument
    devices = args.devices
    if devices != "auto":
        try:
            devices = int(devices)
        except ValueError:
            pass

    # Hardware-specific optimization
    accelerator = args.accelerator
    num_workers = args.num_workers

    # Auto-detect Apple Silicon (MPS)
    if accelerator == "auto" and torch.backends.mps.is_available():
        accelerator = "mps"

    if accelerator == "mps":
        logging.info("Using Apple Silicon (MPS) acceleration.")
        if num_workers > 0:
            logging.warning(
                "num_workers=%d may cause instability on MPS. Recommend setting --num-workers 0.",
                num_workers,
            )

    precision_args = get_precision_kwargs(args.precision, accelerator, devices)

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

    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        logging.info(
            f"Training finished. Logs and checkpoints are in subdirectories of {output_dir}"
        )


if __name__ == "__main__":
    main()
