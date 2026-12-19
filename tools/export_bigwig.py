#!/usr/bin/env python
"""Export model predictions to a BigWig file (genome-wide or specific regions).

Usage:
    # Genome-wide
    python tools/export_bigwig.py --run-dir path/to/model_dir --output predictions.bw

    # Single region
    python tools/export_bigwig.py path/to/model_dir --output predictions.bw --region chr1:1000000-2000000

    # Regions from a BED file
    python tools/export_bigwig.py path/to/model_dir --output predictions.bw --regions-bed peaks.bed
"""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from _step_cli import StepParser, add_run_dir_argument

import cerberus
from cerberus.dataset import CerberusDataset
from cerberus.interval import Interval, resolve_interval
from cerberus.model_ensemble import ModelEnsemble
from cerberus.predict_bigwig import predict_to_bigwig
from cerberus.utils import parse_use_folds, resolve_device

logger = logging.getLogger(__name__)


def _parse_bed(bed_path: str) -> list[Interval]:
    """Parse a BED file into a list of Intervals (supports .gz)."""
    import gzip

    path = Path(bed_path)
    if not path.exists():
        raise FileNotFoundError(f"BED file not found: {bed_path}")

    opener = gzip.open if path.suffix == ".gz" else open
    regions: list[Interval] = []
    with opener(path, "rt") as f:  # type: ignore[call-overload]
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("track"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            chrom, start, end = parts[0], int(parts[1]), int(parts[2])
            regions.append(Interval(chrom, start, end, "+"))

    if not regions:
        raise ValueError(f"No regions found in BED file: {bed_path}")
    return regions


def _check_regions(args: argparse.Namespace, written: frozenset[str]) -> None:
    if args.region and args.regions_bed:
        raise ValueError("--region and --regions-bed are mutually exclusive.")


def build_parser() -> argparse.ArgumentParser:
    parser = StepParser(
        description="Export genome-wide model predictions to a BigWig file."
    )
    add_run_dir_argument(parser, "model_path", "Path to the trained model directory.")
    parser.add_argument(
        "--output",
        type=str,
        default="predictions.bw",
        help="Output BigWig filename (default: predictions.bw).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Stride for sliding window predictions. Defaults to output_len // 2.",
    )
    parser.add_argument(
        "--batch-size",
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for prediction (default: 64).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda/mps/cpu). Auto-detected if not specified.",
    )
    parser.add_argument(
        "--use-folds",
        "--use_folds",
        type=str,
        default=None,
        help="Folds to use (e.g. 'test', 'test+val', 'all'). Default depends on model type.",
    )
    parser.add_argument(
        "--region",
        type=str,
        default=None,
        help="Single region to predict (e.g. 'chr1:1000000-2000000').",
    )
    parser.add_argument(
        "--regions-bed",
        type=str,
        default=None,
        help="BED file with regions to predict (columns: chrom, start, end).",
    )
    parser.add_argument(
        "--channel-index",
        type=int,
        default=0,
        help=(
            "Output channel index to export. BigWig is single-track, so "
            "multi-channel models must be exported one channel at a time "
            "(default: 0)."
        ),
    )
    parser.add_check(_check_regions)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    cerberus.setup_logging()

    # 1. Resolve device
    device = resolve_device(args.device)
    logger.info(f"Using device: {device}")

    # 2. Load Model Ensemble
    logger.info(f"Loading model from {args.model_path}...")
    ensemble = ModelEnsemble(args.model_path, device=device)

    # 3. Parse use_folds
    use_folds = parse_use_folds(args.use_folds)
    logger.info(f"Using folds configuration: {use_folds if use_folds else 'Default'}")

    # 4. Configure Dataset
    logger.info("Configuring dataset...")
    cerberus_config = ensemble.cerberus_config
    data_config = cerberus_config.data_config
    genome_config = cerberus_config.genome_config

    # No observed targets needed for bigwig export — avoid loading target extractors.
    # data_config is frozen, so use model_copy to clear targets.
    data_config = data_config.model_copy(update={"targets": {}})

    dataset = CerberusDataset(
        genome_config=genome_config,
        data_config=data_config,
        sampler_config=None,
        in_memory=False,
        is_train=False,
    )

    # 5. Parse regions (if any)
    regions: list[Interval] | None = None
    if args.region:
        regions = [resolve_interval(args.region)]
        logger.info(f"Predicting single region: {regions[0]}")
    elif args.regions_bed:
        regions = _parse_bed(args.regions_bed)
        logger.info(f"Predicting {len(regions)} regions from {args.regions_bed}")

    # 6. Run prediction and write BigWig
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = f"{len(regions)} region(s)" if regions else "genome-wide"
    logger.info(
        f"Starting {mode} prediction (stride={args.stride}, batch_size={args.batch_size})..."
    )

    predict_to_bigwig(
        output_path=output_path,
        dataset=dataset,
        model_ensemble=ensemble,
        stride=args.stride,
        use_folds=use_folds,
        batch_size=args.batch_size,
        regions=regions,
        channel_index=args.channel_index,
    )

    logger.info(f"BigWig written to {output_path}")
    logger.info("Done.")


if __name__ == "__main__":
    main()
