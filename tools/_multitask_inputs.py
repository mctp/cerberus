"""Read named targets and keep the exact peak intervals used by a run."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from _fold_cli import fold_args_from_args
from _tracks_cli import merge_peaks

from cerberus.config import DataConfig, GenomeConfig, SamplerConfig
from cerberus.download import download_human_reference
from cerberus.experiment import read_experiment_files
from cerberus.genome import create_genome_config

logger = logging.getLogger(__name__)


def load_targets_json(path: str | Path) -> tuple[dict[str, Any], list[str]]:
    """Return the data fragment in extractor order, and any per-task peak paths."""
    logger.info("Reading multi-task targets from %s", path)
    with Path(path).open() as handle:
        spec = json.load(handle)
    if not isinstance(spec, dict) or not spec:
        raise ValueError("--targets-json must contain a non-empty object")
    targets: dict[str, str] = {}
    peaks: list[str] = []
    configs: set[Path] = set()
    channels = sorted((name.replace(" ", "_"), name) for name in spec)
    for channel, name in channels:
        if channel in targets:
            raise ValueError(f"Duplicate sanitised channel name {channel!r}")
        entry = spec[name]
        if isinstance(entry, str):
            targets[channel] = entry
        elif isinstance(entry, dict) and "bigwig" in entry:
            targets[channel] = entry["bigwig"]
            if "data_config" in entry:
                configs.add(Path(entry["data_config"]))
            if "peaks" in entry:
                peaks.append(entry["peaks"])
        else:
            raise ValueError(
                f"Expected a BigWig string or an object with a 'bigwig' key for {name!r}"
            )
    if len(targets) < 2:
        raise ValueError("Multi-task training requires at least two targets")
    # Older normalization runs wrote the pair beside targets.json, without a link.
    source = Path(path)
    if (
        not configs
        and source.name == "targets.json"
        and (
            source.with_name("normalization_metadata.json").is_file()
            or source.with_name("normalization_summary.tsv").is_file()
        )
    ):
        configs.add(source.with_name("data_config.yaml"))
    if not configs:
        return {"targets": targets}, peaks
    if len(configs) != 1:
        raise ValueError("Cannot combine target sets from different normalization fits")
    config = configs.pop()
    if not config.with_name("normalization_metadata.json").is_file():
        raise ValueError(f"Incomplete normalization for {config}")
    data = read_experiment_files([config])["data_config"]
    fitted = data["targets"]
    if any(
        name not in fitted
        or Path(fitted[name]).resolve() != Path(targets[channel]).resolve()
        for channel, name in channels
    ):
        raise ValueError(f"Target tracks do not match {config}")
    return {**data, "targets": targets}, peaks


def prepare_peaks(peaks: str | None, paths: list[str], directory: Path) -> Path:
    """Use the shared regions as given, or prepare one consensus for all folds."""
    if peaks:
        return Path(peaks)
    return merge_peaks(
        [Path(path) for path in paths], directory.resolve(), out_name=None
    )


def prepare_targets(
    spec: str | Path, peaks: str | None, directory: Path
) -> tuple[dict[str, Any], str]:
    """An explicit BED overrides the optional peak files in the target specification."""
    data, paths = load_targets_json(spec)
    if not peaks and not paths:
        raise ValueError(
            "No peaks provided: use --peaks or include 'peaks' in --targets-json"
        )
    return data, str(prepare_peaks(peaks, paths, directory))


def multitask_inputs(
    args: argparse.Namespace,
    output_dir: Path,
    *,
    reverse_complement_mode: str = "random",
) -> tuple[GenomeConfig, DataConfig, SamplerConfig]:
    """Translate the shared multi-task input flags into training configurations."""
    tracks, peaks = prepare_targets(args.targets_json, args.peaks, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    reference = {}
    if not args.fasta:
        if args.genome != "hg38":
            raise ValueError(f"--fasta required for genome {args.genome!r}")
        reference = download_human_reference(data_dir / "genome", name="hg38")
    exclusions = {
        name: Path(path)
        for name in ("blacklist", "gaps")
        if (path := getattr(args, name) or reference.get(name))
    }
    genome = create_genome_config(
        name=args.genome,
        fasta_path=Path(args.fasta or reference["fasta"]),
        species=args.species,
        fold_type=args.fold_type,
        fold_args=fold_args_from_args(args),
        exclude_intervals=exclusions,
    )
    if args.target_scale is not None:
        tracks["target_scale"] = args.target_scale
    tracks.setdefault("target_scale", 1.0)
    data = DataConfig(
        **tracks,
        inputs={},
        input_len=args.input_len,
        output_len=args.output_len,
        max_jitter=args.jitter,
        output_bin_size=1,
        encoding="ACGT",
        log_transform=False,
        reverse_complement=True,
        reverse_complement_mode=reverse_complement_mode,
        use_sequence=True,
    )
    sampler = SamplerConfig(
        sampler_type="peak",
        padded_size=args.input_len + 2 * args.jitter,
        sampler_args={
            "intervals_path": peaks,
            "background_ratio": args.background_ratio,
        },
    )
    return genome, data, sampler
