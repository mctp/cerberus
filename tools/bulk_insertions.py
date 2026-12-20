#!/usr/bin/env python
"""Bulk ATAC alignments to Tn5 insertion tracks, in the layout the next steps read.

A bulk ATAC library is a BAM, not a fragment file, and what a model is trained on is where
Tn5 cut, not how much read coverage piled up. This tool reads the alignments of each group
(a cell line, a sample, a condition), keeps the reads that passed filtering, and writes the
single base each read's Tn5 insertion fell on:

    forward read: reference_start + 4        reverse read: reference_end - 5

both the centre of the 9-bp duplication Tn5 leaves, so the two strands of one cut land on the
same base. Each read of a proper pair contributes one insertion.

The output directory has the layout of ``tools/scatac_pseudobulk.py``, so
``tools/scatac_normalize_pseudobulk.py`` normalizes it and writes the ``data_config.yaml``
that training reads, without anything in between::

    <group>.bw                       raw insertion counts, one value per base
    <group>.narrowPeak.bed.gz(.tbi)  peaks of the group (--call-peaks or --peaks)
    bulk_merge.narrowPeak.bed.gz     the consensus set over the groups
    group_summary.tsv                group, atac_fragments (the library size), and its QC
    insertion_qc.json                every count of every BAM

    python tools/bulk_insertions.py tracks/ \\
        --bam LNCaP=lncap_rep1.bam --bam LNCaP=lncap_rep2.bam --bam PC3=pc3.bam \\
        --chrom-sizes hg38.chrom.sizes --blacklist hg38-blacklist.bed --call-peaks

As a step of the preprocess stage (``docs/experiment_components.md``)::

    preprocess:
      tracks:
        tool: bulk_insertions
        args: [${run.dir}/tracks]
        bam: [LNCaP=lncap.bam, PC3=pc3.bam]
        chrom-sizes: hg38.chrom.sizes
        blacklist: hg38-blacklist.bed
        call-peaks: true

- **Groups.** ``--bam NAME=FILE``, once per BAM. The insertions of the BAMs of one name are
  summed, so replicates and runs of one library pool into one track.
- **What is counted.** A read is kept when it is in a proper pair, has none of the flags
  unmapped, mate unmapped, secondary, QC fail, duplicate or supplementary (3852), and has
  mapping quality at least ``--mapq``. An insertion in a ``--blacklist`` region or off the
  end of its chromosome is dropped and counted in the QC.
- **The values are raw counts.** Normalization is the next step's work
  (``scatac_normalize_pseudobulk.py`` reads the library sizes from
  ``group_summary.tsv``), so nothing here is scaled.
- **Peaks.** ``--call-peaks`` calls them with MACS3 on the insertion sites of each group;
  ``--peaks NAME=FILE`` takes a narrowPeak file that came with the data. Either way the
  groups' peaks are merged into ``bulk_merge.narrowPeak.bed.gz``.
- **Reruns.** A group whose track is already written is skipped unless ``--overwrite``.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pybigtools
import pysam  # type: ignore
from _step_cli import StepParser, write_record
from _tracks_cli import (
    BULK_MERGE_PREFIX,
    bgzip_and_tabix,
    call_peaks_macs3,
    load_chrom_sizes,
    merge_peaks,
)

import cerberus
from cerberus.genome import standard_chrom_sizes

logger = logging.getLogger(__name__)

#: Flags of a read that is not counted: unmapped, mate unmapped, secondary, QC fail,
#: duplicate, supplementary.
EXCLUDED_FLAGS = 3852

#: Fraction of a genome MACS3 is told is mappable, when ``--macs-genome-size`` is not given.
EFFECTIVE_GENOME_FRACTION = 0.9

#: Fragment lengths counted for the nucleosome-free fraction of the QC.
MAX_FRAGMENT_LENGTH = 1000
NUCLEOSOME_FREE = 100


def build_parser() -> argparse.ArgumentParser:
    parser = StepParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Where the tracks, the peaks and the summary are written.",
    )
    parser.add_argument(
        "--bam",
        type=str,
        action="extend",
        nargs="+",
        required=True,
        metavar="NAME=FILE",
        help="A BAM and the group it belongs to. Give several, or the flag once per BAM; "
        "the BAMs of one name are pooled into one track. The BAM needs its index (.bai).",
    )
    genome = parser.add_mutually_exclusive_group(required=True)
    genome.add_argument(
        "--chrom-sizes",
        type=Path,
        help="Chromosome sizes of the genome the BAMs were aligned to (.fai or "
        ".chrom.sizes).",
    )
    genome.add_argument(
        "--species",
        choices=("human", "mouse"),
        help="Take the chromosomes and their sizes from the header of the first BAM, "
        "keeping the standard chromosomes of this species.",
    )
    parser.add_argument(
        "--chroms",
        type=str,
        nargs="+",
        default=None,
        help="Read these chromosomes only. Default: the standard chromosomes of the "
        "sizes file or the species, in its order.",
    )
    parser.add_argument(
        "--blacklist",
        type=Path,
        default=None,
        help="BED of regions whose insertions are dropped (ENCODE blacklist).",
    )
    parser.add_argument(
        "--mapq",
        type=int,
        default=30,
        help="Lowest mapping quality a read may have (default: 30).",
    )
    parser.add_argument(
        "--shift-forward",
        type=int,
        default=4,
        help="Where the insertion of a forward read is, from its start (default: 4).",
    )
    parser.add_argument(
        "--shift-reverse",
        type=int,
        default=-5,
        help="Where the insertion of a reverse read is, from its end (default: -5). The "
        "defaults put both strands on the centre of the 9-bp duplication.",
    )

    peaks = parser.add_argument_group("peaks")
    peaks.add_argument(
        "--call-peaks",
        action="store_true",
        help="Call the peaks of each group with MACS3 on its insertion sites.",
    )
    peaks.add_argument(
        "--peaks",
        type=str,
        action="extend",
        nargs="+",
        default=None,
        metavar="NAME=FILE",
        help="The peaks of a group, as a narrowPeak or BED file that came with the data. "
        "Give one per group.",
    )
    peaks.add_argument(
        "--peak-qvalue",
        type=float,
        default=0.01,
        help="MACS3 --qvalue (default: 0.01).",
    )
    peaks.add_argument(
        "--macs-genome-size",
        type=float,
        default=None,
        help="MACS3 -g. Default: 0.9 of the length of the chromosomes that are read.",
    )
    peaks.add_argument(
        "--no-merge",
        action="store_true",
        help="Do not write bulk_merge.narrowPeak.bed.gz over the groups.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Write every track again, including the ones that are already there.",
    )
    parser.add_check(_check_groups)
    return parser


def _check_groups(args: argparse.Namespace, written: frozenset[str]) -> None:
    bams = assignments(args.bam, "--bam")
    peaks = assignments(args.peaks, "--peaks")
    unknown = sorted(set(peaks) - set(bams))
    if unknown:
        raise ValueError(f"--peaks names {unknown}, which no --bam names")
    if args.call_peaks and peaks:
        raise ValueError(
            "--call-peaks calls the peaks of every group, and --peaks gives them. Give one"
        )
    if args.mapq < 0:
        raise ValueError("--mapq must not be negative")


def assignments(values: Sequence[str] | None, flag: str) -> dict[str, list[Path]]:
    """``NAME=FILE`` values as ``{name: [file, ...]}``, in the order they were given."""
    groups: dict[str, list[Path]] = {}
    for value in values or ():
        name, separator, path = value.partition("=")
        if not separator or not name or not path:
            raise ValueError(f"{flag} takes NAME=FILE, got {value!r}")
        groups.setdefault(name, []).append(Path(path))
    return groups


def read_blacklist(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """A BED as ``{chrom: (starts, ends)}``, merged and sorted."""
    raw: dict[str, list[list[int]]] = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) >= 3 and not line.startswith(("#", "track", "browser")):
            raw.setdefault(fields[0], []).append([int(fields[1]), int(fields[2])])
    merged: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for chrom, intervals in raw.items():
        intervals.sort()
        collapsed = [intervals[0]]
        for start, end in intervals[1:]:
            if start <= collapsed[-1][1]:
                collapsed[-1][1] = max(collapsed[-1][1], end)
            else:
                collapsed.append([start, end])
        array = np.asarray(collapsed, dtype=np.int64)
        merged[chrom] = (array[:, 0], array[:, 1])
    return merged


def blacklisted(
    positions: np.ndarray, regions: tuple[np.ndarray, np.ndarray] | None
) -> np.ndarray:
    """Which positions fall in a blacklist region of their chromosome."""
    if regions is None or not len(positions):
        return np.zeros(len(positions), dtype=bool)
    starts, ends = regions
    index = np.searchsorted(starts, positions, side="right") - 1
    inside = np.zeros(len(positions), dtype=bool)
    found = index >= 0
    inside[found] = positions[found] < ends[index[found]]
    return inside


def insertions(
    bam: Path,
    chrom_sizes: dict[str, int],
    args: argparse.Namespace,
    blacklist: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The insertion counts of one BAM, per chromosome, and what was left out.

    Returns:
        ``{chrom: counts}`` with one entry per base of the chromosome, and the QC of the
        file: reads kept, insertions dropped off the chromosome or in the blacklist, and the
        fraction of fragments shorter than 100 bp (nucleosome-free, the mark of a good ATAC
        library).
    """
    counts: dict[str, np.ndarray] = {}
    lengths = np.zeros(MAX_FRAGMENT_LENGTH + 1, dtype=np.int64)
    kept = off_chromosome = dropped = 0
    with pysam.AlignmentFile(str(bam), "rb") as alignments:
        present = set(alignments.references)
        missing = [chrom for chrom in chrom_sizes if chrom not in present]
        if missing:
            raise ValueError(f"{bam} has no {missing}: is it the same genome?")
        for chrom, size in chrom_sizes.items():
            positions = []
            for read in alignments.fetch(chrom):
                if (
                    not read.is_proper_pair
                    or read.flag & EXCLUDED_FLAGS
                    or read.mapping_quality < args.mapq
                ):
                    continue
                if read.is_reverse:
                    positions.append(read.reference_end + args.shift_reverse)
                else:
                    positions.append(read.reference_start + args.shift_forward)
                    length = read.template_length
                    if 0 < length:
                        lengths[min(length, MAX_FRAGMENT_LENGTH)] += 1
            found = np.asarray(positions, dtype=np.int64)
            kept += len(found)
            inside = (found >= 0) & (found < size)
            off_chromosome += int((~inside).sum())
            found = found[inside]
            bad = blacklisted(found, blacklist.get(chrom))
            dropped += int(bad.sum())
            found = found[~bad]
            track = np.zeros(size, dtype=np.float64)
            np.add.at(track, found, 1.0)
            counts[chrom] = track
    fragments = int(lengths.sum())
    qc = {
        "bam": str(bam),
        "kept_reads": kept,
        "dropped_off_chromosome": off_chromosome,
        "dropped_blacklist": dropped,
        "insertions": int(sum(track.sum() for track in counts.values())),
        "fragments": fragments,
        "frac_fragments_lt100bp": (
            float(lengths[:NUCLEOSOME_FREE].sum()) / fragments if fragments else None
        ),
    }
    logger.info("%s: %s", bam.name, qc)
    return counts, qc


def bigwig_records(counts: dict[str, np.ndarray]):
    """The insertions as ``(chrom, start, end, value)``, one record per base that has one.

    A base without an insertion is left out, so the track holds the positions Tn5 cut and
    nothing else; a reader of the BigWig sees zero everywhere else.
    """
    for chrom, track in counts.items():
        positions = np.flatnonzero(track)
        for position in positions:
            yield chrom, int(position), int(position) + 1, float(track[position])


def write_bigwig(path: Path, counts: dict[str, np.ndarray]) -> None:
    """One value per base that has an insertion, written whole or not at all."""
    partial = path.with_suffix(".partial.bw")
    writer = pybigtools.open(str(partial), "w")  # type: ignore[attr-defined]
    try:
        writer.write(
            {chrom: len(track) for chrom, track in counts.items()},
            bigwig_records(counts),
        )
    finally:
        writer.close()
    partial.replace(path)


def write_insertion_bed(path: Path, counts: dict[str, np.ndarray]) -> None:
    """The insertion sites as a BED, one line per insertion, for MACS3."""
    with path.open("w") as handle:
        for chrom, track in counts.items():
            positions = np.flatnonzero(track)
            for position, count in zip(positions, track[positions], strict=True):
                line = f"{chrom}\t{position}\t{position + 1}\t.\t1\t+\n"
                handle.write(line * int(count))


def check_bams(bams: dict[str, list[Path]]) -> None:
    """Every BAM is there and is indexed, before any of them is read.

    A chromosome is read with ``fetch``, which needs the index. A panel is hours of work, so
    a missing file or a missing ``.bai`` stops the tool at once and says which one it is.

    Raises:
        FileNotFoundError: If a BAM is missing, or has no index next to it.
    """
    for group, files in bams.items():
        for bam in files:
            if not bam.is_file():
                raise FileNotFoundError(f"{group}: no BAM at {bam}")
            with pysam.AlignmentFile(str(bam), "rb") as alignments:
                if not alignments.has_index():
                    raise FileNotFoundError(
                        f"{group}: {bam} has no index. Write one with "
                        f"`samtools index {bam}` (the BAM must be sorted by coordinate)"
                    )


def genome_chroms(args: argparse.Namespace, bam: Path) -> dict[str, int]:
    """The chromosomes that are read, and their lengths."""
    if args.chrom_sizes is not None:
        sizes = load_chrom_sizes(args.chrom_sizes)
    else:
        with pysam.AlignmentFile(str(bam), "rb") as alignments:
            sizes = dict(zip(alignments.references, alignments.lengths, strict=True))
        sizes = standard_chrom_sizes(sizes, args.species)
    if args.chroms is not None:
        missing = sorted(set(args.chroms) - set(sizes))
        if missing:
            raise ValueError(
                f"--chroms names {missing}, which the genome does not have"
            )
        sizes = {chrom: sizes[chrom] for chrom in args.chroms}
    if not sizes:
        raise ValueError("No chromosome to read")
    return sizes


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cerberus.setup_logging()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    bams = assignments(args.bam, "--bam")
    supplied = assignments(args.peaks, "--peaks")
    check_bams(bams)
    chrom_sizes = genome_chroms(args, next(iter(bams.values()))[0])
    blacklist = read_blacklist(args.blacklist) if args.blacklist else {}
    genome_size = args.macs_genome_size or EFFECTIVE_GENOME_FRACTION * sum(
        chrom_sizes.values()
    )

    qc: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    peak_files: list[Path] = []
    for group, files in bams.items():
        track_path = out_dir / f"{group}.bw"
        peak_path = out_dir / f"{group}.narrowPeak.bed.gz"
        if track_path.exists() and not args.overwrite:
            logger.info("%s is already there; --overwrite writes it again", track_path)
            if peak_path.exists():
                peak_files.append(peak_path)
            continue
        counts: dict[str, np.ndarray] | None = None
        per_bam = []
        for bam in files:
            found, one = insertions(bam, chrom_sizes, args, blacklist)
            per_bam.append(one)
            if counts is None:
                counts = found
            else:
                for chrom, track in found.items():
                    counts[chrom] += track
        assert counts is not None  # a group has at least one BAM
        total = int(sum(track.sum() for track in counts.values()))
        if total == 0:
            raise ValueError(f"{group}: no read of {files} passed the filters")
        write_bigwig(track_path, counts)
        logger.info("%s: %d insertions", track_path, total)

        if args.call_peaks:
            bed = out_dir / f"{group}.insertions.bed"
            write_insertion_bed(bed, counts)
            try:
                peak_files.append(
                    call_peaks_macs3(
                        bed,
                        out_dir,
                        group,
                        qvalue=args.peak_qvalue,
                        genome_size=genome_size,
                    )
                )
            finally:
                bed.unlink(missing_ok=True)
        elif group in supplied:
            given = supplied[group][0]
            copied = out_dir / f"{group}.narrowPeak.bed"
            copied.write_text(given.read_text())
            peak_files.append(bgzip_and_tabix(copied))

        qc[group] = per_bam
        rows.append(
            {
                "group": group,
                # The column scatac_normalize_pseudobulk reads as the library size.
                "atac_fragments": total,
                "n_bams": len(files),
                "dropped_blacklist": sum(one["dropped_blacklist"] for one in per_bam),
                "dropped_off_chromosome": sum(
                    one["dropped_off_chromosome"] for one in per_bam
                ),
                "frac_fragments_lt100bp": _pooled_nucleosome_free(per_bam),
            }
        )

    if peak_files and not args.no_merge:
        merge_peaks(peak_files, out_dir, out_name=BULK_MERGE_PREFIX)
    if rows:
        write_summary(out_dir / "group_summary.tsv", rows)
        write_record(
            out_dir / "insertion_qc.json",
            {
                "output_dir": str(out_dir),
                "mapq": args.mapq,
                "shift": [args.shift_forward, args.shift_reverse],
                "blacklist": str(args.blacklist) if args.blacklist else None,
                "chroms": list(chrom_sizes),
                "groups": qc,
            },
        )


def _pooled_nucleosome_free(per_bam: Sequence[dict[str, Any]]) -> float | None:
    """The fraction of fragments under 100 bp over the BAMs of a group."""
    fragments = sum(one["fragments"] for one in per_bam)
    if not fragments:
        return None
    short = sum(
        one["frac_fragments_lt100bp"] * one["fragments"]
        for one in per_bam
        if one["frac_fragments_lt100bp"] is not None
    )
    return short / fragments


def write_summary(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """``group_summary.tsv``: one line per group, the library size among its columns."""
    columns = list(rows[0])
    lines = ["\t".join(columns)]
    lines += [
        "\t".join("" if row[column] is None else str(row[column]) for column in columns)
        for row in rows
    ]
    path.write_text("\n".join(lines) + "\n")
    logger.info("Wrote %s", path)


if __name__ == "__main__":
    main()
