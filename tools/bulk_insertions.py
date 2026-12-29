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
    bulk_merge.inputs.json           selected peak files and their revisions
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
import json
import logging
from array import array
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
    read_peaks,
)

import cerberus
from cerberus.genome import standard_chrom_sizes

logger = logging.getLogger(__name__)

#: The insertions of a group: per chromosome, the positions that have one and how many.
#: A dense array of the genome would be 25 GB for hg38; the positions are far fewer.
Insertions = dict[str, tuple[np.ndarray, np.ndarray]]

#: Where a track is written before it is moved into place. A directory, so the next step,
#: which globs ``*.bw`` for the groups of a directory, never sees a half-written track.
PARTIAL = ".partial"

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
    parser.add_argument(
        "--chrom-sizes",
        type=Path,
        default=None,
        help="Chromosome sizes of the genome the BAMs were aligned to (.fai or "
        ".chrom.sizes). Default: the header of the first BAM.",
    )
    parser.add_argument(
        "--species",
        choices=("human", "mouse"),
        default=None,
        help="Keep the standard chromosomes of this species (1-22, X, Y for human) and "
        "leave out the alternative, unplaced and mitochondrial contigs. Give it, or "
        "--chroms, or a sizes file of the chromosomes to read: every chromosome named is "
        "read, and a genome of contigs is a lot of them.",
    )
    parser.add_argument(
        "--chroms",
        type=str,
        nargs="+",
        default=None,
        help="Read these chromosomes only, in this order. Default: every chromosome of "
        "the sizes file or the BAM header, filtered by --species when it is given.",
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
    if args.chrom_sizes is None and args.species is None and args.chroms is None:
        raise ValueError(
            "the chromosomes to read are not named: give --chrom-sizes, --species or "
            "--chroms. Without one, every contig of the BAM header would be read"
        )
    bams = assignments(args.bam, "--bam")
    peaks = assignments(args.peaks, "--peaks")
    unknown = sorted(set(peaks) - set(bams))
    if unknown:
        raise ValueError(f"--peaks names {unknown}, which no --bam names")
    several = sorted(name for name, files in peaks.items() if len(files) > 1)
    if several:
        raise ValueError(
            f"--peaks takes one file per group, and names several for {several}. Merge "
            "them first, or call the peaks of the group with --call-peaks"
        )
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
) -> tuple[Insertions, dict[str, Any]]:
    """The insertions of one BAM, per chromosome, and what was left out.

    Returns:
        Per chromosome, the positions that have an insertion and how many each has, and the
        QC of the file: reads kept, insertions dropped off the chromosome or in the
        blacklist, and the fraction of fragments shorter than 100 bp (nucleosome-free, the
        mark of a good ATAC library).
    """
    counts: Insertions = {}
    lengths = np.zeros(MAX_FRAGMENT_LENGTH + 1, dtype=np.int64)
    kept = off_chromosome = dropped = 0
    with pysam.AlignmentFile(str(bam), "rb") as alignments:
        present = set(alignments.references)
        missing = [chrom for chrom in chrom_sizes if chrom not in present]
        if missing:
            raise ValueError(f"{bam} has no {missing}: is it the same genome?")
        for chrom, size in chrom_sizes.items():
            # An array of machine integers, not a list of Python ones: a deep library has
            # tens of millions of insertions on a large chromosome.
            positions = array("q")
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
            found = np.frombuffer(positions, dtype=np.int64).copy()
            kept += len(found)
            inside = (found >= 0) & (found < size)
            off_chromosome += int((~inside).sum())
            found = found[inside]
            bad = blacklisted(found, blacklist.get(chrom))
            dropped += int(bad.sum())
            found = found[~bad]
            counts[chrom] = np.unique(found, return_counts=True)
    fragments = int(lengths.sum())
    qc = {
        "bam": str(bam),
        "kept_reads": kept,
        "dropped_off_chromosome": off_chromosome,
        "dropped_blacklist": dropped,
        "insertions": int(sum(int(counted.sum()) for _, counted in counts.values())),
        "fragments": fragments,
        "frac_fragments_lt100bp": (
            float(lengths[:NUCLEOSOME_FREE].sum()) / fragments if fragments else None
        ),
    }
    logger.info("%s: %s", bam.name, qc)
    return counts, qc


def pool(groups: Sequence[Insertions]) -> Insertions:
    """The insertions of several BAMs of one group, summed position by position."""
    pooled: Insertions = {}
    for chrom in groups[0]:
        positions = np.concatenate([found[chrom][0] for found in groups])
        counted = np.concatenate([found[chrom][1] for found in groups])
        unique, inverse = np.unique(positions, return_inverse=True)
        summed = np.zeros(len(unique), dtype=np.int64)
        np.add.at(summed, inverse, counted)
        pooled[chrom] = (unique, summed)
    return pooled


def total(counts: Insertions) -> int:
    """How many insertions a group has."""
    return int(sum(int(counted.sum()) for _, counted in counts.values()))


def bigwig_records(counts: Insertions):
    """The insertions as ``(chrom, start, end, value)``, one record per base that has one.

    A base without an insertion is left out, so the track holds the positions Tn5 cut and
    nothing else; a reader of the BigWig sees zero everywhere else.
    """
    for chrom, (positions, counted) in counts.items():
        for position, count in zip(positions.tolist(), counted.tolist(), strict=True):
            yield chrom, position, position + 1, float(count)


def write_bigwig(path: Path, counts: Insertions, chrom_sizes: dict[str, int]) -> None:
    """One value per base that has an insertion, written whole or not at all.

    The track is written in ``.partial/`` next to it and moved into place, so a run that is
    killed leaves no half-written file where the next step globs ``*.bw`` for its groups.
    """
    partial = path.parent / PARTIAL / path.name
    partial.parent.mkdir(parents=True, exist_ok=True)
    writer = pybigtools.open(str(partial), "w")  # type: ignore[attr-defined]
    try:
        writer.write(dict(chrom_sizes), bigwig_records(counts))
    finally:
        writer.close()
    partial.replace(path)


def write_insertion_bed(path: Path, counts: Insertions) -> None:
    """The insertion sites as a BED, one line per insertion, for MACS3."""
    with path.open("w") as handle:
        for chrom, (positions, counted) in counts.items():
            for position, count in zip(
                positions.tolist(), counted.tolist(), strict=True
            ):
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
    """The chromosomes that are read, and their lengths.

    The lengths come from ``--chrom-sizes`` or from the header of the first BAM.
    ``--species`` then keeps the standard chromosomes of that species and ``--chroms`` the
    ones it names, so a sizes file of a genome with alternative and unplaced contigs does
    not read them all.
    """
    if args.chrom_sizes is not None:
        sizes = load_chrom_sizes(args.chrom_sizes)
    else:
        with pysam.AlignmentFile(str(bam), "rb") as alignments:
            sizes = dict(zip(alignments.references, alignments.lengths, strict=True))
    if args.species is not None:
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

    summary_path = out_dir / "group_summary.tsv"
    qc_path = out_dir / "insertion_qc.json"
    # A rerun adds to what the earlier runs wrote instead of replacing it: the groups it
    # skips keep their row and their QC.
    rows = {} if args.overwrite else read_summary(summary_path)
    qc: dict[str, Any] = (
        {}
        if args.overwrite
        else json.loads(qc_path.read_text()).get("groups", {})
        if qc_path.is_file()
        else {}
    )
    peak_files: list[Path] = []
    for group, files in bams.items():
        track_path = out_dir / f"{group}.bw"
        peak_path = out_dir / f"{group}.narrowPeak.bed.gz"
        wants_peaks = args.call_peaks or group in supplied
        done = (
            track_path.is_file()
            and group in rows
            and (peak_path.is_file() or not wants_peaks)
        )
        if done and not args.overwrite:
            logger.info("%s is already there; --overwrite writes it again", track_path)
            if peak_path.is_file():
                peak_files.append(peak_path)
            continue
        if track_path.is_file() and not args.overwrite:
            logger.warning(
                "%s is there but %s did not finish (no %s); writing it again",
                track_path,
                group,
                "peaks" if wants_peaks and not peak_path.is_file() else "summary row",
            )
        per_bam = []
        found = []
        for bam in files:
            counted, one = insertions(bam, chrom_sizes, args, blacklist)
            found.append(counted)
            per_bam.append(one)
        counts = found[0] if len(found) == 1 else pool(found)
        del found
        insertion_count = total(counts)
        if insertion_count == 0:
            raise ValueError(f"{group}: no read of {files} passed the filters")
        write_bigwig(track_path, counts, chrom_sizes)
        logger.info("%s: %d insertions", track_path, insertion_count)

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
            copied = out_dir / f"{group}.narrowPeak.bed"
            copied.write_text(read_peaks(supplied[group][0]))
            peak_files.append(bgzip_and_tabix(copied))

        qc[group] = per_bam
        rows[group] = {
            "group": group,
            # The column scatac_normalize_pseudobulk reads as the library size.
            "atac_fragments": insertion_count,
            "n_bams": len(files),
            "dropped_blacklist": sum(one["dropped_blacklist"] for one in per_bam),
            "dropped_off_chromosome": sum(
                one["dropped_off_chromosome"] for one in per_bam
            ),
            "frac_fragments_lt100bp": _pooled_nucleosome_free(per_bam),
        }
        # Written after every group, so an interrupted run leaves the groups it finished
        # with their row and their QC, and a rerun skips them.
        write_summary(summary_path, list(rows.values()))
        write_record(
            qc_path,
            {
                "output_dir": str(out_dir),
                "mapq": args.mapq,
                "shift": [args.shift_forward, args.shift_reverse],
                "blacklist": str(args.blacklist) if args.blacklist else None,
                "chroms": list(chrom_sizes),
                "groups": qc,
            },
        )

    if peak_files and not args.no_merge:
        merge_peaks(peak_files, out_dir, out_name=BULK_MERGE_PREFIX)
    partial = out_dir / PARTIAL
    if partial.is_dir() and not any(partial.iterdir()):
        partial.rmdir()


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


def read_summary(path: Path) -> dict[str, dict[str, Any]]:
    """The rows of a ``group_summary.tsv`` an earlier run wrote, by group."""
    if not path.is_file():
        return {}
    lines = path.read_text().splitlines()
    if not lines:
        return {}
    columns = lines[0].split("\t")
    rows = [dict(zip(columns, line.split("\t"), strict=False)) for line in lines[1:]]
    return {row["group"]: row for row in rows if row.get("group")}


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
