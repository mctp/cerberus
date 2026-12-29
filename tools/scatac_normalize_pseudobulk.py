#!/usr/bin/env python
"""Normalize scATAC pseudobulk BigWigs with CPM plus constitutive-peak scaling.

This is a companion preprocessing step for ``tools/scatac_pseudobulk.py``.  It
expects a pseudobulk output directory containing one ``<group>.bw`` per cell
type/sample group and, usually, per-group ``.narrowPeak.bed.gz`` files plus a
``bulk_merge.narrowPeak.bed.gz`` consensus peak set.

The normalization has two stages:

1. Convert raw pseudobulk signal to CPM using group library sizes.
2. Fit a CREsted-style baseline-accessibility scalar.  For each group, the tool
   takes that group's most accessible peaks, keeps the low-Gini peaks among
   them (strong but broadly accessible across groups), averages their CPM
   signal, and rescales groups so these constitutive anchors match a reference
   anchor level.  With ``--anchor-set shared``, every group is instead averaged
   over the same peaks: those that are anchors in all groups.

The weights are fitted on training peaks only.  The fold arguments are the ones
the ``train_*`` tools take (``--fold-type``, ``--num-folds``, ``--fold-bed``,
``--val-fold``, ``--test-fold``, ``--species``) with the same defaults, so the
peaks of the validation and test folds never enter the fit.  Pass the split
the model will be trained with.  ``--fit-peaks all`` uses every peak given.

The output BigWigs are on the CPM scale.  ``normalization_metadata.json``
records ``target_scale`` (mean library size / 1e6), which puts the targets back
on a count-like scale at training time without a second set of BigWigs.

``data_config.yaml`` hands the result to training: it holds the normalized
tracks, the completion record and any known ``target_scale`` in an experiment
configuration, so ``tools/run_experiment.py`` takes it as a configuration file
and nothing is copied by hand (``docs/experiment_components.md``)::

    cfg=examples/configs
    python tools/run_experiment.py "$cfg"/{data,sampler,model,train,run}.yaml \\
        "$cfg/inputs/hg38.yaml" path/to/pseudobulk_cpm_constitutive/data_config.yaml \\
        --set sampler_config.sampler_args.intervals_path=path/to/pseudobulk/bulk_merge.narrowPeak.bed.gz \\
        --set run.dir=runs/normalized

The ``train_*`` tools take the same value as ``--target-scale``.

Output layout:
    output_dir/
        <group>.bw                         # CPM + constitutive-scaled BigWigs
        <group>.narrowPeak.bed.gz          # copied when present
        bulk_merge.narrowPeak.bed.gz       # copied when present
        normalization_summary.tsv
        normalization_metadata.json
        constitutive_anchor_peaks.tsv
        specific_peaks.bed                 # with --specific-gini-std
        data_config.yaml                   # tracks + target_fit + known scale, for run_experiment.py
        targets.json                       # multi-task training convenience

Usage:
    python tools/scatac_normalize_pseudobulk.py \\
        path/to/pseudobulk path/to/pseudobulk_cpm_constitutive \\
        --group-summary path/to/group_summary.tsv

    # Region-level folds (for example AlphaGenome FOLD_1 on the Borzoi regions):
    python tools/scatac_normalize_pseudobulk.py \\
        path/to/pseudobulk path/to/pseudobulk_cpm_constitutive \\
        --fold-type bed_partition --fold-bed sequences_human.bed.gz \\
        --num-folds 8 --val-fold 3 --test-fold 4

    # If the input BigWigs were already generated with --normalization CPM:
    python tools/scatac_normalize_pseudobulk.py \\
        path/to/pseudobulk_cpm path/to/pseudobulk_cpm_constitutive \\
        --input-scale cpm
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import reduce
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import numpy as np
import pybigtools
from _fold_cli import add_fold_cli_args, fold_args_from_args

from cerberus.utils import input_revisions

logger = logging.getLogger(__name__)

ReferenceStrategy = Literal["max", "median", "mean"]
AnchorSet = Literal["per-group", "shared"]

_DEFAULT_EXCLUDED_BIGWIGS = {"bulk.bw"}
_PEAK_SUFFIXES = (
    ".narrowPeak.bed.gz",
    ".narrowPeak.bed.gz.tbi",
    ".narrowPeak.bed",
    ".bed.gz",
    ".bed.gz.tbi",
    ".bed",
)


@dataclass(frozen=True)
class PeakRegion:
    index: int
    chrom: str
    start: int
    end: int
    score_start: int
    score_end: int
    summit: int | None = None


@dataclass(frozen=True)
class GroupTrack:
    group: str
    bigwig: Path
    peaks: Path | None


@dataclass(frozen=True)
class GroupNormalization:
    group: str
    input_bigwig: str
    output_bigwig: str
    input_scale: str
    library_size: float | None
    library_size_source: str
    cpm_scale: float
    constitutive_mean: float
    anchor_peaks: int
    used_anchor_fallback: bool
    baseline_weight: float
    final_scale: float


def _group_summary(args: argparse.Namespace) -> Path | None:
    """Resolve the library-size input once, only when computing CPM from raw tracks."""
    if args.input_scale == "cpm" or args.library_size_source == "bigwig-sum":
        return None
    if args.group_summary is not None:
        return args.group_summary
    for directory in (args.pseudobulk_dir, args.pseudobulk_dir.parent):
        path = directory / "group_summary.tsv"
        if path.is_file() and path.stat().st_size:
            return path
    if args.library_size_source == "summary":
        raise FileNotFoundError(
            "--library-size-source summary was requested, but no group summary "
            "was found. Pass --group-summary."
        )
    return None


def _load_library_sizes(
    path: Path,
    group_column: str,
    library_size_column: str,
) -> dict[str, float]:
    sizes: dict[str, float] = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"Empty group summary: {path}")
        missing = {group_column, library_size_column} - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"Missing column(s) {sorted(missing)} in {path}; "
                f"available columns: {reader.fieldnames}"
            )
        for row in reader:
            group = row[group_column]
            try:
                size = float(row[library_size_column])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid library size for group {group!r}: "
                    f"{row[library_size_column]!r}"
                ) from exc
            if size <= 0:
                raise ValueError(f"Library size must be positive for group {group!r}")
            sizes[group] = size
    return sizes


def _bigwig_sum(path: Path) -> float:
    bw = pybigtools.open(str(path))
    try:
        info = bw.info()
    finally:
        bw.close()
    try:
        return float(info["summary"]["sum"])
    except KeyError as exc:
        raise ValueError(f"BigWig summary lacks total sum: {path}") from exc


def _discover_group_tracks(
    pseudobulk_dir: Path,
    groups: Sequence[str] | None,
    include_bulk: bool,
) -> list[GroupTrack]:
    if groups:
        bw_paths = [pseudobulk_dir / f"{group}.bw" for group in groups]
        missing = [path for path in bw_paths if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing requested group BigWig(s): "
                + ", ".join(str(path) for path in missing)
            )
    else:
        bw_paths = sorted(pseudobulk_dir.glob("*.bw"))
        if not include_bulk:
            bw_paths = [
                path for path in bw_paths if path.name not in _DEFAULT_EXCLUDED_BIGWIGS
            ]

    tracks: list[GroupTrack] = []
    for bw_path in bw_paths:
        group = bw_path.name.removesuffix(".bw")
        peaks = _find_group_peaks(pseudobulk_dir, group)
        tracks.append(GroupTrack(group=group, bigwig=bw_path, peaks=peaks))

    if not tracks:
        raise ValueError(f"No pseudobulk BigWigs found in {pseudobulk_dir}")
    return tracks


def _find_group_peaks(pseudobulk_dir: Path, group: str) -> Path | None:
    for suffix in _PEAK_SUFFIXES:
        if suffix.endswith(".tbi"):
            continue
        candidate = pseudobulk_dir / f"{group}{suffix}"
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    return None


def _resolve_consensus_peaks(pseudobulk_dir: Path, peaks: Path | None) -> Path:
    if peaks is not None:
        if not peaks.exists() or peaks.stat().st_size == 0:
            raise FileNotFoundError(f"Peak file is missing or empty: {peaks}")
        return peaks

    candidate = pseudobulk_dir / "bulk_merge.narrowPeak.bed.gz"
    if candidate.exists() and candidate.stat().st_size > 0:
        return candidate
    raise FileNotFoundError(
        "No --peaks was supplied and bulk_merge.narrowPeak.bed.gz was not found "
        f"in {pseudobulk_dir}"
    )


def _load_peak_regions(
    peaks: Path,
    chrom_sizes: dict[str, int],
    target_region_width: int | None,
) -> list[PeakRegion]:
    from cerberus.interval import iter_peak_rows, peak_center

    regions: list[PeakRegion] = []
    for fields, start, end, offset in iter_peak_rows(peaks):
        chrom = fields[0]
        if chrom not in chrom_sizes or end <= start:
            continue
        score_start, score_end = _score_interval(
            chrom, start, end, peak_center(start, end, offset), chrom_sizes, target_region_width
        )
        regions.append(
            PeakRegion(len(regions), chrom, start, end, score_start, score_end, offset)
        )
    if not regions:
        raise ValueError(f"No usable peak intervals found in {peaks}")
    return regions


def _training_peak_mask(
    regions: Sequence[PeakRegion],
    chrom_sizes: dict[str, int],
    fold_type: str,
    fold_args: dict[str, Any],
) -> np.ndarray:
    """Mark the peaks that belong to the training folds.

    Folds are built with :func:`cerberus.genome.create_genome_folds` on the
    species' standard chromosomes and each peak is routed by the fold that
    owns its original summit or midpoint, as
    :func:`cerberus.samplers.partition_intervals_by_fold` does in training.
    Peaks owned by the validation or test fold, and peaks owned by no fold
    (other chromosomes, gaps between region-level folds), are left out.
    """
    from cerberus.genome import create_genome_folds
    from cerberus.interval import peak_center
    from cerberus.samplers import owning_fold

    folds = create_genome_folds(chrom_sizes, fold_type, fold_args)
    held_out = {fold_args["test_fold"], fold_args["val_fold"]}
    mask = np.zeros(len(regions), dtype=bool)
    for idx, region in enumerate(regions):
        center = peak_center(region.start, region.end, region.summit)
        owner = owning_fold(folds, region.chrom, center, center + 1)
        mask[idx] = owner is not None and owner not in held_out
    return mask


def _score_interval(
    chrom: str,
    start: int,
    end: int,
    center: int,
    chrom_sizes: dict[str, int],
    target_region_width: int | None,
) -> tuple[int, int]:
    if target_region_width is None or target_region_width <= 0:
        return max(0, start), min(chrom_sizes[chrom], end)

    width = target_region_width
    half_left = width // 2
    score_start = center - half_left
    score_end = score_start + width
    if score_start < 0:
        score_start = 0
        score_end = min(chrom_sizes[chrom], width)
    if score_end > chrom_sizes[chrom]:
        score_end = chrom_sizes[chrom]
        score_start = max(0, score_end - width)
    if score_end <= score_start:
        score_start = max(0, min(start, chrom_sizes[chrom] - 1))
        score_end = min(chrom_sizes[chrom], score_start + 1)
    return score_start, score_end


def _write_scoring_bed(regions: Sequence[PeakRegion], path: Path) -> None:
    with path.open("w") as handle:
        for region in regions:
            handle.write(
                f"{region.chrom}\t{region.score_start}\t{region.score_end}\t"
                f"peak_{region.index}\n"
            )


def _chrom_sizes_from_bigwig(path: Path) -> dict[str, int]:
    bw = pybigtools.open(str(path))
    try:
        chroms = bw.chroms()
    finally:
        bw.close()
    return {str(chrom): int(size) for chrom, size in chroms.items()}


def _extract_peak_matrix(
    tracks: Sequence[GroupTrack],
    scoring_bed: Path,
    signal_stat: str,
) -> np.ndarray:
    columns: list[np.ndarray] = []
    for track in tracks:
        logger.info("Extracting %s signal over peaks: %s", signal_stat, track.group)
        bw = pybigtools.open(str(track.bigwig))
        try:
            values = np.fromiter(
                (float(value) for value in bw.average_over_bed(scoring_bed, stats=signal_stat)),
                dtype=np.float64,
            )
        finally:
            bw.close()
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        values[values < 0] = 0.0
        columns.append(values)

    lengths = {col.shape[0] for col in columns}
    if len(lengths) != 1:
        raise RuntimeError(f"Inconsistent peak matrix column lengths: {sorted(lengths)}")
    return np.column_stack(columns)


def _gini_per_peak(matrix: np.ndarray) -> np.ndarray:
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {matrix.shape}")
    values = np.maximum(matrix, 0.0)
    n_groups = values.shape[1]
    if n_groups == 0:
        raise ValueError("Cannot compute Gini with zero groups")
    sorted_values = np.sort(values, axis=1)
    totals = sorted_values.sum(axis=1)
    ranks = np.arange(1, n_groups + 1, dtype=np.float64)
    weighted = (sorted_values * ranks).sum(axis=1)
    gini = np.zeros(values.shape[0], dtype=np.float64)
    nonzero = totals > 0
    gini[nonzero] = (2.0 * weighted[nonzero] / (n_groups * totals[nonzero])) - (
        (n_groups + 1.0) / n_groups
    )
    return np.clip(gini, 0.0, 1.0)


def _fit_constitutive_weights(
    cpm_matrix: np.ndarray,
    groups: Sequence[str],
    *,
    top_k_percent: float,
    peak_threshold: float,
    gini_std_threshold: float,
    min_anchor_peaks: int,
    reference_strategy: ReferenceStrategy,
    allow_anchor_fallback: bool,
    max_baseline_weight: float | None,
    anchor_set: AnchorSet = "per-group",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[bool], float]:
    """Fit one constitutive-anchor baseline weight per group.

    Each group's candidate anchors are its ``top_k_percent`` strongest peaks
    that pass the shared low-Gini cutoff.  With ``anchor_set="per-group"``
    (CREsted's rule) each group averages its own anchors.  With
    ``anchor_set="shared"`` every group averages the peaks that are anchors in
    all groups, so the weights compare groups on the same regions; at least
    ``min_anchor_peaks`` such peaks are required.

    Returns ``(weights, constitutive_means, peak_gini, anchors_by_group,
    fallback_by_group, gini_threshold)``; ``anchors_by_group`` holds the peaks
    each group was averaged over (the same array for every group when shared).
    """
    if not 0 < top_k_percent <= 1:
        raise ValueError("--top-k-percent must be in the interval (0, 1]")
    if anchor_set not in ("per-group", "shared"):
        raise ValueError(f"Unsupported anchor set: {anchor_set!r}")

    peak_gini = _gini_per_peak(cpm_matrix)
    gini_threshold = float(peak_gini.mean() - gini_std_threshold * peak_gini.std())
    low_gini = peak_gini <= gini_threshold

    anchors_by_group: list[np.ndarray] = []
    fallback_by_group: list[bool] = []

    for col_idx, group in enumerate(groups):
        values = cpm_matrix[:, col_idx]
        candidate_idx = np.flatnonzero(values > peak_threshold)
        if candidate_idx.size == 0:
            raise ValueError(
                f"No peaks above --peak-threshold for group {group!r}; "
                "lower the threshold or remove this group."
            )

        n_top = max(1, int(math.ceil(candidate_idx.size * top_k_percent)))
        candidate_order = np.argsort(values[candidate_idx])[::-1]
        top_idx = candidate_idx[candidate_order[:n_top]]
        anchors = top_idx[low_gini[top_idx]]
        used_fallback = False

        if anchors.size < min_anchor_peaks:
            if not allow_anchor_fallback:
                raise ValueError(
                    f"Only {anchors.size} constitutive anchors found for {group!r}; "
                    "raise --top-k-percent, lower --min-anchor-peaks, or allow fallback."
                )
            fallback_n = min(top_idx.size, max(1, min_anchor_peaks))
            anchors = top_idx[np.argsort(peak_gini[top_idx])[:fallback_n]]
            used_fallback = True
            logger.warning(
                "Group %s had only %d low-Gini anchors; using %d lowest-Gini "
                "top peaks as fallback",
                group,
                int(low_gini[top_idx].sum()),
                anchors.size,
            )

        anchors_by_group.append(np.sort(anchors))
        fallback_by_group.append(used_fallback)

    if anchor_set == "shared":
        shared = reduce(np.intersect1d, anchors_by_group)
        logger.info(
            "Shared anchors: %d peaks are anchors in all %d groups (union %d)",
            shared.size,
            len(groups),
            np.unique(np.concatenate(anchors_by_group)).size,
        )
        if shared.size < max(1, min_anchor_peaks):
            raise ValueError(
                f"Only {shared.size} peaks are anchors in every group; raise "
                "--top-k-percent, lower --min-anchor-peaks, or use --anchor-set per-group."
            )
        anchors_by_group = [shared] * len(groups)

    constitutive_means: list[float] = []
    for col_idx, group in enumerate(groups):
        anchor_mean = float(cpm_matrix[anchors_by_group[col_idx], col_idx].mean())
        if anchor_mean <= 0:
            raise ValueError(f"Constitutive anchor mean is non-positive for {group!r}")
        constitutive_means.append(anchor_mean)

    means = np.asarray(constitutive_means, dtype=np.float64)
    if reference_strategy == "max":
        reference = float(means.max())
    elif reference_strategy == "median":
        reference = float(np.median(means))
    elif reference_strategy == "mean":
        reference = float(means.mean())
    else:
        raise ValueError(f"Unsupported reference strategy: {reference_strategy!r}")

    weights = reference / means
    if max_baseline_weight is not None:
        if max_baseline_weight <= 0:
            raise ValueError("--max-baseline-weight must be positive when set")
        weights = np.minimum(weights, max_baseline_weight)

    return (
        weights,
        means,
        peak_gini,
        anchors_by_group,
        fallback_by_group,
        gini_threshold,
    )


def _iter_scaled_bigwig_records(path: Path, scale: float):
    bw = pybigtools.open(str(path))
    try:
        chroms = bw.chroms()
        for chrom in chroms:
            for start, end, value in bw.records(chrom):
                scaled = float(value) * scale
                if scaled != 0.0:
                    yield (chrom, int(start), int(end), scaled)
    finally:
        bw.close()


def _write_scaled_bigwig(
    input_bw: Path,
    output_bw: Path,
    chrom_sizes: dict[str, int],
    scale: float,
    overwrite: bool,
) -> None:
    if output_bw.exists() and not overwrite:
        raise FileExistsError(f"Output BigWig exists; use --overwrite: {output_bw}")
    output_bw.parent.mkdir(parents=True, exist_ok=True)
    writer = pybigtools.open(str(output_bw), "w")  # type: ignore[attr-defined]
    try:
        writer.write(chrom_sizes, _iter_scaled_bigwig_records(input_bw, scale))
    finally:
        writer.close()


def _copy_peak_sidecars(
    tracks: Sequence[GroupTrack],
    pseudobulk_dir: Path,
    output_dir: Path,
) -> None:
    paths: list[Path] = []
    for track in tracks:
        if track.peaks is not None:
            paths.append(track.peaks)
            tbi = track.peaks.parent / (track.peaks.name + ".tbi")
            if tbi.exists():
                paths.append(tbi)
    for name in (
        "bulk_merge.narrowPeak.bed.gz",
        "bulk_merge.narrowPeak.bed.gz.tbi",
        "bulk_call.narrowPeak.bed.gz",
        "bulk_call.narrowPeak.bed.gz.tbi",
    ):
        path = pseudobulk_dir / name
        if path.exists() and path.stat().st_size > 0:
            paths.append(path)

    for src in paths:
        dest = output_dir / src.name
        if dest.exists():
            source, copy = src.stat(), dest.stat()
            if (source.st_size, source.st_mtime_ns) == (copy.st_size, copy.st_mtime_ns):
                continue
        shutil.copy2(src, dest)


def _write_summary(
    rows: Sequence[GroupNormalization],
    path: Path,
) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(asdict(rows[0]).keys()),
            delimiter="\t",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def _write_anchor_peaks(
    path: Path,
    groups: Sequence[str],
    regions: Sequence[PeakRegion],
    peak_gini: np.ndarray,
    cpm_matrix: np.ndarray,
    anchors_by_group: Sequence[np.ndarray],
) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            [
                "group",
                "peak_index",
                "chrom",
                "start",
                "end",
                "score_start",
                "score_end",
                "gini",
                "cpm_signal",
            ]
        )
        for col_idx, group in enumerate(groups):
            for peak_idx in anchors_by_group[col_idx]:
                region = regions[int(peak_idx)]
                writer.writerow(
                    [
                        group,
                        region.index,
                        region.chrom,
                        region.start,
                        region.end,
                        region.score_start,
                        region.score_end,
                        f"{peak_gini[int(peak_idx)]:.10g}",
                        f"{cpm_matrix[int(peak_idx), col_idx]:.10g}",
                    ]
                )


def _write_targets_json(
    tracks: Sequence[GroupTrack],
    output_dir: Path,
    copy_peaks: bool,
) -> None:
    targets: dict[str, dict[str, str]] = {}
    for track in sorted(tracks, key=lambda item: item.group):
        output_bw = output_dir / f"{track.group}.bw"
        entry = {
            "bigwig": str(output_bw.resolve()),
            "data_config": str((output_dir / _DATA_CONFIG_NAME).resolve()),
        }
        if track.peaks is not None:
            entry["peaks"] = str(
                output_dir / track.peaks.name if copy_peaks else track.peaks
            )
        targets[track.group] = entry

    with (output_dir / "targets.json").open("w") as handle:
        json.dump(targets, handle, indent=2)
        handle.write("\n")


_DATA_CONFIG_NAME = "data_config.yaml"
_DATA_CONFIG_HEADER = """\
# Written by tools/scatac_normalize_pseudobulk.py: the normalized tracks and their count
# scale. In Bash, use this file for the targets and supply the matching BED.
#
#   cfg=examples/configs
#   python tools/run_experiment.py "$cfg"/{{data,sampler,model,train,run}}.yaml \\
#       "$cfg/inputs/hg38.yaml" "{name}" \\
#       --set sampler_config.sampler_args.intervals_path=/path/to/peaks.bed \\
#       --set run.dir=runs/normalized
#
# Use the split that produced this file. Omit other dataset files to avoid merging targets.
"""


def _write_data_config(
    output_dir: Path,
    groups: Sequence[str],
    target_scale: float | None,
    fit_id: str | None,
) -> Path:
    """Write ``output_dir/data_config.yaml``, the hand-off to training.

    The file is a fragment of an experiment configuration
    (``docs/experiment_components.md``): ``data_config.targets`` names the normalized
    track of every group by its absolute path, and ``data_config.target_scale`` is the
    count scale of this normalization.  ``target_scale`` is left out when it is not
    known (``--input-scale cpm``), so the value of the protocol file stays.
    The fit ID pins the fragment to the completed normalization, even if
    a later overwrite reuses the same paths.
    """
    from cerberus.experiment import dump_experiment

    data_config: dict[str, Any] = {
        "targets": {
            group: str((output_dir / f"{group}.bw").resolve()) for group in sorted(groups)
        }
    }
    if target_scale is not None:
        data_config["target_scale"] = float(target_scale)
    data_config["target_fit"] = str((output_dir / "normalization_metadata.json").resolve())
    data_config["target_fit_id"] = fit_id
    path = output_dir / _DATA_CONFIG_NAME
    path.write_text(
        _DATA_CONFIG_HEADER.format(name=path)
        + dump_experiment({"data_config": data_config})
    )
    if target_scale is None:
        logger.warning(
            "target_scale is not known for --input-scale cpm: %s names the tracks and fit record, "
            "and data_config.target_scale stays as the configuration writes it",
            path,
        )
    logger.info("Wrote configuration fragment for training: %s", path)
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "CPM-normalize scATAC pseudobulk BigWigs and apply CREsted-style "
            "constitutive-peak baseline scaling."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "pseudobulk_dir",
        type=Path,
        help="Input directory produced by tools/scatac_pseudobulk.py.",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Output directory for normalized BigWigs and metadata.",
    )
    parser.add_argument(
        "--peaks",
        type=Path,
        default=None,
        help=(
            "Consensus peak BED/narrowPeak file. Default: "
            "<pseudobulk_dir>/bulk_merge.narrowPeak.bed.gz."
        ),
    )
    parser.add_argument(
        "--fit-peaks",
        choices=["train", "all"],
        default="train",
        help=(
            "Peaks the anchor weights are fitted on. train: only peaks of the "
            "training folds, as defined by the fold arguments below (pass the "
            "split used for training). all: every peak given. (default: train)"
        ),
    )
    parser.add_argument("--species", type=str, default="human")
    add_fold_cli_args(parser)
    parser.add_argument(
        "--groups",
        nargs="*",
        default=None,
        help="Specific pseudobulk groups to normalize. Default: all *.bw except bulk.bw.",
    )
    parser.add_argument(
        "--include-bulk",
        action="store_true",
        help="Include bulk.bw as a normalizable group. Default excludes it.",
    )
    parser.add_argument(
        "--input-scale",
        choices=["raw", "cpm"],
        default="raw",
        help=(
            "Scale of input BigWigs. Use raw for scatac_pseudobulk.py's default "
            "outputs and cpm for BigWigs already generated with --normalization CPM."
        ),
    )
    parser.add_argument(
        "--group-summary",
        type=Path,
        default=None,
        help=(
            "TSV with per-group library sizes. Default searches "
            "<pseudobulk_dir>/group_summary.tsv then parent/group_summary.tsv."
        ),
    )
    parser.add_argument(
        "--group-column",
        default="group",
        help="Group name column in --group-summary (default: group).",
    )
    parser.add_argument(
        "--library-size-column",
        default="atac_fragments",
        help="Library size column in --group-summary (default: atac_fragments).",
    )
    parser.add_argument(
        "--library-size-source",
        choices=["auto", "summary", "bigwig-sum"],
        default="auto",
        help=(
            "How to get raw-to-CPM denominators. auto uses --group-summary when "
            "available, otherwise the BigWig total signal."
        ),
    )
    parser.add_argument(
        "--signal-stat",
        choices=["sum", "mean0", "mean", "max"],
        default="sum",
        help="Peak-level BigWig statistic used to fit anchors (default: sum).",
    )
    parser.add_argument(
        "--target-region-width",
        type=int,
        default=1000,
        help=(
            "Fixed bp width centered on narrowPeak summit/region center for "
            "anchor fitting. Use 0 to score full peak intervals. (default: 1000)"
        ),
    )
    parser.add_argument(
        "--top-k-percent",
        type=float,
        default=0.01,
        help="Top fraction of accessible peaks considered per group (default: 0.01).",
    )
    parser.add_argument(
        "--peak-threshold",
        type=float,
        default=0.0,
        help="Minimum CPM peak signal before a peak can be an anchor candidate.",
    )
    parser.add_argument(
        "--gini-std-threshold",
        type=float,
        default=1.0,
        help=(
            "Low-Gini cutoff is mean(gini) - this * std(gini), matching the "
            "CREsted-style shared-accessibility filter. (default: 1.0)"
        ),
    )
    parser.add_argument(
        "--min-anchor-peaks",
        type=int,
        default=50,
        help=(
            "Minimum anchors per group. If fewer pass the Gini cutoff, the tool "
            "uses the lowest-Gini top peaks as fallback unless disabled. With "
            "--anchor-set shared, also the minimum number of shared anchors "
            "(no fallback). (default: 50)"
        ),
    )
    parser.add_argument(
        "--anchor-set",
        choices=["per-group", "shared"],
        default="per-group",
        help=(
            "Peaks each group's constitutive mean is averaged over. per-group: "
            "the group's own strong low-Gini peaks, as in CREsted. shared: the "
            "peaks that are anchors in every group, so all groups are compared "
            "on the same regions. (default: per-group)"
        ),
    )
    parser.add_argument(
        "--no-anchor-fallback",
        action="store_true",
        help="Raise an error instead of using lowest-Gini top peaks when anchors are sparse.",
    )
    parser.add_argument(
        "--reference-strategy",
        choices=["max", "median", "mean"],
        default="max",
        help=(
            "Reference constitutive mean used for baseline weights. max matches "
            "CREsted-style upscaling. (default: max)"
        ),
    )
    parser.add_argument(
        "--max-baseline-weight",
        type=float,
        default=None,
        help="Optional cap on constitutive baseline weights.",
    )
    parser.add_argument(
        "--specific-gini-std",
        type=float,
        default=None,
        help=(
            "Also write specific_peaks.bed: peaks whose Gini across groups, "
            "computed on the normalized peak heights, exceeds mean(gini) + "
            "this * std(gini). The cutoff is fitted on the fit peaks and "
            "applied to every peak (CREsted's filter_regions_on_specificity "
            "uses 1.0). (default: off)"
        ),
    )
    parser.add_argument(
        "--copy-peaks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Copy matching peak files and bulk_merge into output_dir (default: true).",
    )
    parser.add_argument(
        "--write-targets-json",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write output_dir/targets.json for multi-task training (default: true).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing normalized BigWigs and metadata.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging.")
    return parser


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    if args.fit_peaks == "train":
        args.fold_args = fold_args_from_args(args)
    return args


def _resolve_cpm_scales(
    tracks: Sequence[GroupTrack],
    args: argparse.Namespace,
    group_summary: Path | None,
) -> tuple[np.ndarray, list[float | None], list[str]]:
    if args.input_scale == "cpm":
        return (
            np.ones(len(tracks), dtype=np.float64),
            [None] * len(tracks),
            ["input-cpm"] * len(tracks),
        )

    summary_sizes: dict[str, float] = {}
    if group_summary is not None:
        logger.info("Loading library sizes from %s", group_summary)
        summary_sizes = _load_library_sizes(
            group_summary,
            group_column=args.group_column,
            library_size_column=args.library_size_column,
        )

    cpm_scales: list[float] = []
    library_sizes: list[float | None] = []
    sources: list[str] = []
    for track in tracks:
        if track.group in summary_sizes:
            library_size = summary_sizes[track.group]
            source = "summary"
        elif args.library_size_source == "summary":
            raise ValueError(
                f"Group {track.group!r} is missing from group summary; "
                "cannot compute CPM scale."
            )
        else:
            library_size = _bigwig_sum(track.bigwig)
            source = "bigwig-sum"
            logger.warning(
                "Using BigWig total signal as library size for %s: %.6g",
                track.group,
                library_size,
            )
        if library_size <= 0:
            raise ValueError(f"Library size must be positive for group {track.group!r}")
        library_sizes.append(library_size)
        sources.append(source)
        cpm_scales.append(1_000_000.0 / library_size)
    return np.asarray(cpm_scales, dtype=np.float64), library_sizes, sources


def _normalization_request(
    args: argparse.Namespace,
    tracks: Sequence[GroupTrack],
    peaks: Path,
    summary: Path | None,
) -> dict[str, Any]:
    """Record the actual inputs and settings used to fit and score the tracks."""
    train = args.fit_peaks == "train"
    fold_bed = Path(args.fold_bed) if train and args.fold_type == "bed_partition" else None
    files = [peaks, *(track.bigwig for track in tracks)]
    if fold_bed is not None:
        files.append(fold_bed)
    if summary is not None:
        files.append(summary)
    settings = {
        "input_revisions": input_revisions(files),
        "groups": [track.group for track in tracks],
        "input_scale": args.input_scale,
        "signal_stat": args.signal_stat,
        "target_region_width": max(0, args.target_region_width),
        "top_k_percent": args.top_k_percent,
        "peak_threshold": args.peak_threshold,
        "gini_std_threshold": args.gini_std_threshold,
        "min_anchor_peaks": args.min_anchor_peaks,
        "no_anchor_fallback": args.no_anchor_fallback,
        "reference_strategy": args.reference_strategy,
        "max_baseline_weight": args.max_baseline_weight,
        "anchor_set": args.anchor_set,
        "specific_gini_std": args.specific_gini_std,
        "fit_peaks": args.fit_peaks,
        "species": args.species if train else None,
        "fold_type": args.fold_type if train else None,
        "num_folds": args.num_folds if train else None,
        "test_fold": args.test_fold if train else None,
        "val_fold": args.val_fold if train else None,
        "fold_bed": str(fold_bed.resolve()) if fold_bed is not None else None,
    }
    if fold_bed is not None:
        settings["fold_assignment"] = "peak_center"
    if summary is not None:
        settings.update(
            group_column=args.group_column,
            library_size_column=args.library_size_column,
            library_size_source=args.library_size_source,
        )
    return settings


def _write_training_inputs(
    args: argparse.Namespace,
    tracks: Sequence[GroupTrack],
    target_scale: float | None,
    fit_id: str | None,
) -> None:
    """Materialize the requested hand-off files, including on a cache hit."""
    if args.copy_peaks:
        _copy_peak_sidecars(tracks, args.pseudobulk_dir, args.output_dir)
    if args.write_targets_json:
        _write_targets_json(tracks, args.output_dir, args.copy_peaks)
    _write_data_config(
        args.output_dir,
        [track.group for track in tracks],
        target_scale,
        fit_id,
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    pseudobulk_dir: Path = args.pseudobulk_dir
    output_dir: Path = args.output_dir
    if not pseudobulk_dir.exists():
        raise FileNotFoundError(f"Input pseudobulk directory does not exist: {pseudobulk_dir}")
    if pseudobulk_dir.resolve() == output_dir.resolve():
        raise ValueError(
            "Refusing to normalize in place. Choose a distinct output_dir so the "
            "raw pseudobulk BigWigs remain available."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    tracks = _discover_group_tracks(
        pseudobulk_dir,
        groups=args.groups,
        include_bulk=args.include_bulk,
    )
    groups = [track.group for track in tracks]
    expected_bigwigs = [output_dir / f"{group}.bw" for group in groups]
    metadata_path = output_dir / "normalization_metadata.json"
    specific_path = output_dir / "specific_peaks.bed"
    outputs = [
        *expected_bigwigs,
        output_dir / "normalization_summary.tsv",
        output_dir / "constitutive_anchor_peaks.tsv",
        metadata_path,
    ]
    consensus_peaks = _resolve_consensus_peaks(pseudobulk_dir, args.peaks)
    summary = _group_summary(args)
    request = _normalization_request(args, tracks, consensus_peaks, summary)
    if not args.overwrite and any(path.exists() for path in outputs):
        if any(not path.is_file() or not path.stat().st_size for path in outputs):
            raise ValueError(
                "Incomplete normalization outputs. Use a new directory or --overwrite."
            )
        recorded = json.loads(metadata_path.read_text())
        if (
            args.fit_peaks == "train" and "partition_fingerprint" not in recorded
        ) or any(recorded.get(key) != value for key, value in request.items()):
            raise ValueError(
                "Normalization inputs or settings changed, or their record is missing. "
                "Use a new directory or --overwrite."
            )
        # A valid selection may contain zero peaks.
        if args.specific_gini_std is not None and (
            not specific_path.is_file()
            or specific_path.stat().st_size != recorded.get("specific_peaks_bytes")
        ):
            raise ValueError("Incomplete specific_peaks.bed. Rerun with --overwrite.")
        logger.info("Reusing %d normalized tracks in %s", len(tracks), output_dir)
        _write_training_inputs(
            args, tracks, recorded["target_scale"], recorded.get("fit_id")
        )
        return

    chrom_sizes = _chrom_sizes_from_bigwig(tracks[0].bigwig)
    target_region_width = (
        None if args.target_region_width <= 0 else int(args.target_region_width)
    )
    regions = _load_peak_regions(consensus_peaks, chrom_sizes, target_region_width)
    logger.info("Loaded %d scoring regions from %s", len(regions), consensus_peaks)
    n_peaks = len(regions)
    all_regions = regions
    train_mask = np.ones(n_peaks, dtype=bool)
    if args.fit_peaks == "train":
        from cerberus.genome import partition_fingerprint, standard_chrom_sizes

        sizes = standard_chrom_sizes(chrom_sizes, args.species)
        train_mask = _training_peak_mask(regions, sizes, args.fold_type, args.fold_args)
        request["partition_fingerprint"] = partition_fingerprint(
            sizes, args.fold_type, args.fold_args
        )
        regions = [region for region, keep in zip(regions, train_mask, strict=True) if keep]
        logger.info(
            "Fitting anchors on %d of %d peaks: training folds of %s "
            "(k=%d, val fold %d, test fold %d)",
            len(regions),
            n_peaks,
            args.fold_type,
            args.num_folds,
            args.val_fold,
            args.test_fold,
        )
        if not regions:
            raise ValueError(
                "No peak falls in a training fold; check the fold arguments "
                "or use --fit-peaks all."
            )
    else:
        logger.info("Fitting anchors on all %d peaks (--fit-peaks all)", n_peaks)

    cpm_scales, library_sizes, library_sources = _resolve_cpm_scales(
        tracks, args, summary
    )

    with tempfile.TemporaryDirectory(prefix="cerberus_scatac_norm_") as tmpdir:
        scoring_bed = Path(tmpdir) / "scoring_regions.bed"
        _write_scoring_bed(all_regions, scoring_bed)
        raw_matrix_all = _extract_peak_matrix(tracks, scoring_bed, args.signal_stat)

    raw_matrix = raw_matrix_all[train_mask]
    cpm_matrix = raw_matrix * cpm_scales[np.newaxis, :]
    (
        baseline_weights,
        constitutive_means,
        peak_gini,
        anchors_by_group,
        fallback_by_group,
        gini_threshold,
    ) = _fit_constitutive_weights(
        cpm_matrix,
        groups,
        top_k_percent=args.top_k_percent,
        peak_threshold=args.peak_threshold,
        gini_std_threshold=args.gini_std_threshold,
        min_anchor_peaks=args.min_anchor_peaks,
        reference_strategy=args.reference_strategy,
        allow_anchor_fallback=not args.no_anchor_fallback,
        max_baseline_weight=args.max_baseline_weight,
        anchor_set=args.anchor_set,
    )

    final_scales = cpm_scales * baseline_weights
    known_sizes = [size for size in library_sizes if size is not None]
    target_scale = (
        float(np.mean(known_sizes) / 1_000_000.0)
        if len(known_sizes) == len(library_sizes)
        else None
    )
    # The metadata is the completion record. Retire it before changing any output.
    metadata_path.unlink(missing_ok=True)
    (output_dir / _DATA_CONFIG_NAME).unlink(missing_ok=True)
    specific_threshold: float | None = None
    n_specific: int | None = None
    if args.specific_gini_std is not None:
        # CREsted's filter_regions_on_specificity: Gini of the normalized peak
        # heights across groups, cutoff mean + k * SD.  The cutoff is fitted on
        # the fit peaks and applied to every peak.
        specific_gini = _gini_per_peak(raw_matrix_all * final_scales[np.newaxis, :])
        fit_gini = specific_gini[train_mask]
        specific_threshold = float(fit_gini.mean() + args.specific_gini_std * fit_gini.std())
        specific_mask = specific_gini > specific_threshold
        n_specific = int(specific_mask.sum())
        with specific_path.open("w") as handle:
            for region, gini, keep in zip(all_regions, specific_gini, specific_mask, strict=True):
                if keep:
                    row = f"{region.chrom}\t{region.start}\t{region.end}\t{gini:.6f}"
                    if region.summit is not None:
                        # Keep Gini in column 4 and the original narrowPeak offset in 10.
                        row += f"\t0\t.\t-1\t-1\t-1\t{region.summit}"
                    handle.write(row + "\n")
        logger.info(
            "Specific peaks: %d of %d have normalized Gini > %.4f (%d of %d fit peaks)",
            n_specific,
            n_peaks,
            specific_threshold,
            int(specific_mask[train_mask].sum()),
            len(regions),
        )
    elif args.overwrite:
        specific_path.unlink(missing_ok=True)
    rows: list[GroupNormalization] = []
    logger.info("Writing %d normalized BigWig(s) to %s", len(tracks), output_dir)
    for idx, track in enumerate(tracks):
        output_bw = output_dir / f"{track.group}.bw"
        _write_scaled_bigwig(
            track.bigwig,
            output_bw,
            chrom_sizes,
            scale=float(final_scales[idx]),
            overwrite=args.overwrite,
        )
        rows.append(
            GroupNormalization(
                group=track.group,
                input_bigwig=str(track.bigwig),
                output_bigwig=str(output_bw),
                input_scale=args.input_scale,
                library_size=library_sizes[idx],
                library_size_source=library_sources[idx],
                cpm_scale=float(cpm_scales[idx]),
                constitutive_mean=float(constitutive_means[idx]),
                anchor_peaks=int(anchors_by_group[idx].size),
                used_anchor_fallback=bool(fallback_by_group[idx]),
                baseline_weight=float(baseline_weights[idx]),
                final_scale=float(final_scales[idx]),
            )
        )

    _write_summary(rows, output_dir / "normalization_summary.tsv")
    _write_anchor_peaks(
        output_dir / "constitutive_anchor_peaks.tsv",
        groups,
        regions,
        peak_gini,
        cpm_matrix,
        anchors_by_group,
    )
    fit_id = uuid4().hex
    metadata = {
        **request,
        "fit_id": fit_id,
        "input_dir": str(pseudobulk_dir),
        "output_dir": str(output_dir),
        "consensus_peaks": str(consensus_peaks),
        "n_groups": len(groups),
        "n_peaks": n_peaks,
        "n_fit_peaks": len(regions),
        "target_scale": target_scale,
        "specific_gini_threshold": specific_threshold,
        "n_specific_peaks": n_specific,
        "gini_threshold": gini_threshold,
        "n_shared_anchor_peaks": int(reduce(np.intersect1d, anchors_by_group).size),
    }
    if n_specific is not None:
        metadata["specific_peaks_bytes"] = specific_path.stat().st_size
    _write_training_inputs(args, tracks, target_scale, fit_id)
    pending = metadata_path.with_suffix(".tmp")
    pending.write_text(json.dumps(metadata, indent=2) + "\n")
    pending.replace(metadata_path)

    logger.info("Wrote summary: %s", output_dir / "normalization_summary.tsv")
    if target_scale is not None:
        logger.info(
            "Output BigWigs are on the CPM scale; train with target_scale %.6f "
            "(mean library size / 1e6) for count-like targets: %s holds it, and the "
            "train_* tools take it as --target-scale",
            target_scale,
            output_dir / _DATA_CONFIG_NAME,
        )
    logger.info("Wrote anchor diagnostics: %s", output_dir / "constitutive_anchor_peaks.tsv")
    logger.info("All done.")


if __name__ == "__main__":
    main()
