"""The files a preprocess step writes: chromosome sizes, and the peak files beside a track.

Peaks live next to the tracks in the layout the later steps read (``scatac_normalize_pseudobulk``
and ``data_config.yaml``): one ``<group>.narrowPeak.bed.gz`` per group with its tabix index, and
one ``bulk_merge.narrowPeak.bed.gz`` over all of them. The functions here write that layout, so
every tool that produces tracks writes the same files: :func:`bgzip_and_tabix` sorts, compresses
and indexes a BED, :func:`merge_peaks` collapses the peaks of several groups into the consensus
set, and :func:`call_peaks_macs3` calls peaks on a BED of insertion sites with MACS3.

``tools/scatac_pseudobulk.py`` (fragments of a scATAC run) and ``tools/bulk_insertions.py``
(alignments of a bulk ATAC library) both write through these functions.
"""

from __future__ import annotations

import gzip
import logging
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import pysam  # type: ignore

logger = logging.getLogger(__name__)

#: Name of the consensus peak set of a track directory.
BULK_MERGE_PREFIX = "bulk_merge"


def load_chrom_sizes(path: Path) -> dict[str, int]:
    """Load chromosome sizes from a .fai or .chrom.sizes file.

    Accepts two formats:
    - FASTA index (.fai): 5 tab-separated columns, name + length in cols 0-1.
    - chrom.sizes: 2 tab-separated columns, name + length.
    """
    chrom_sizes: dict[str, int] = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                chrom_sizes[parts[0]] = int(parts[1])
    return chrom_sizes


def bgzip_and_tabix(bed_path: Path) -> Path:
    """Sort, bgzip, and tabix-index a BED file. Returns path to .bed.gz.

    The original uncompressed BED file is removed after compression.
    Uses pysam for bgzip/tabix instead of requiring external binaries.

    Args:
        bed_path: Path to an uncompressed BED file.

    Returns:
        Path to the bgzipped file (.bed.gz).
    """
    gz_path = bed_path.parent / (bed_path.name + ".gz")

    # Sort by chrom, start, end in memory then write sorted file back
    with open(bed_path) as f:
        lines = f.readlines()
    lines.sort(key=lambda line: (line.split("\t")[0], int(line.split("\t")[1])))
    with open(bed_path, "w") as f:
        f.writelines(lines)

    # bgzip and tabix via pysam (no external binaries needed)
    pysam.tabix_compress(str(bed_path), str(gz_path), force=True)  # type: ignore[attr-defined]
    bed_path.unlink()
    pysam.tabix_index(str(gz_path), preset="bed", force=True)  # type: ignore[attr-defined]

    logger.info(f"  Indexed: {gz_path}")
    return gz_path


def read_peaks(path: Path) -> str:
    """A peak file as text, gzipped or not, with the ten narrowPeak columns checked.

    :func:`merge_peaks` reads the score, the signal, the p-value, the q-value and the summit
    of every peak, so a BED of three columns would fail inside it, line by line, after the
    tracks were written.

    Raises:
        ValueError: If a line has fewer than ten columns.
    """
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:  # type: ignore[operator]
        text = handle.read()
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.startswith(("#", "track", "browser")):
            continue
        columns = line.split("\t")
        if len(columns) < 10:
            raise ValueError(
                f"{path} line {number} has {len(columns)} columns; a narrowPeak has ten "
                "(chrom, start, end, name, score, strand, signal, pValue, qValue, summit)"
            )
    return text


def merge_peaks(
    peak_files: list[Path],
    out_dir: Path,
    out_name: str = "merged",
) -> Path:
    """Merge overlapping narrowPeak peaks across groups into a single peak set.

    Overlapping peaks are collapsed into one interval spanning the union.
    The merged summit is the median absolute summit position of all
    constituent peaks (reported as offset from the merged chromStart).
    Score, signalValue, pValue, and qValue are taken as the max across
    constituents.

    Args:
        peak_files: List of bgzipped narrowPeak BED files to merge.
        out_dir: Output directory for the merged file.
        out_name: Base name for the output file (default: "merged").

    Returns:
        Path to the bgzipped+tabixed merged file.
    """
    # Read all peaks: (chrom, start, end, score, signal, pval, qval, abs_summit)
    peaks: list[tuple[str, int, int, int, float, float, float, int]] = []
    for pf in peak_files:
        with gzip.open(pf, "rt") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                chrom = parts[0]
                start = int(parts[1])
                end = int(parts[2])
                score = int(parts[4])
                signal = float(parts[6])
                pval = float(parts[7])
                qval = float(parts[8])
                summit_offset = int(parts[9])
                peaks.append(
                    (
                        chrom,
                        start,
                        end,
                        score,
                        signal,
                        pval,
                        qval,
                        start + summit_offset,
                    )
                )

    logger.info(f"Read {len(peaks)} peaks from {len(peak_files)} files for merging")
    if not peaks:
        logger.info("No peaks to merge.")
        bed_path = out_dir / f"{out_name}.narrowPeak.bed"
        bed_path.write_text("")
        return bgzip_and_tabix(bed_path)

    peaks.sort(key=lambda p: (p[0], p[1]))

    # Merge overlapping intervals
    merged: list[tuple[str, int, int, str, int, str, float, float, float, int]] = []
    cur_chrom, cur_start, cur_end = peaks[0][0], peaks[0][1], peaks[0][2]
    cur_scores = [peaks[0][3]]
    cur_signals = [peaks[0][4]]
    cur_pvals = [peaks[0][5]]
    cur_qvals = [peaks[0][6]]
    cur_summits = [peaks[0][7]]

    for chrom, start, end, score, signal, pval, qval, abs_summit in peaks[1:]:
        if chrom == cur_chrom and start <= cur_end:
            # Overlapping — extend
            cur_end = max(cur_end, end)
            cur_scores.append(score)
            cur_signals.append(signal)
            cur_pvals.append(pval)
            cur_qvals.append(qval)
            cur_summits.append(abs_summit)
        else:
            # Emit merged peak
            median_summit = int(statistics.median(cur_summits))
            merged.append(
                (
                    cur_chrom,
                    cur_start,
                    cur_end,
                    ".",
                    min(max(cur_scores), 1000),
                    ".",
                    max(cur_signals),
                    max(cur_pvals),
                    max(cur_qvals),
                    median_summit - cur_start,
                )
            )
            cur_chrom, cur_start, cur_end = chrom, start, end
            cur_scores = [score]
            cur_signals = [signal]
            cur_pvals = [pval]
            cur_qvals = [qval]
            cur_summits = [abs_summit]

    # Emit last
    median_summit = int(statistics.median(cur_summits))
    merged.append(
        (
            cur_chrom,
            cur_start,
            cur_end,
            ".",
            min(max(cur_scores), 1000),
            ".",
            max(cur_signals),
            max(cur_pvals),
            max(cur_qvals),
            median_summit - cur_start,
        )
    )

    logger.info(f"Merged into {len(merged)} peaks")

    bed_path = out_dir / f"{out_name}.narrowPeak.bed"
    with open(bed_path, "w") as f:
        for row in merged:
            f.write("\t".join(str(x) for x in row) + "\n")

    return bgzip_and_tabix(bed_path)


def call_peaks_macs3(
    bed_path: Path,
    out_dir: Path,
    name: str,
    *,
    qvalue: float = 0.01,
    genome_size: float,
    extsize: int = 150,
) -> Path:
    """Call peaks on a BED of Tn5 insertion sites with MACS3.

    The settings are the ones ATAC-seq peaks are called with when the input is cut sites
    rather than fragments: no model, each site extended to ``extsize`` bp around itself
    (``--shift -extsize/2 --extsize extsize``), duplicates kept (a position is a count, not a
    read), and ``--qvalue`` as the cutoff.

    Args:
        bed_path: BED of insertion sites, one line per site.
        out_dir: Where the peak file is written.
        name: Name of the group; the file is ``<name>.narrowPeak.bed.gz``.
        qvalue: MACS3 ``--qvalue``.
        genome_size: Effective genome size (MACS3 ``-g``).
        extsize: Width in bp each insertion stands for.

    Returns:
        The bgzipped, tabix-indexed narrowPeak file.

    Raises:
        FileNotFoundError: If MACS3 is not installed.
        subprocess.CalledProcessError: If MACS3 fails.
    """
    macs3 = shutil.which("macs3") or shutil.which(
        "macs3", path=str(Path(sys.executable).parent)
    )
    if macs3 is None:
        raise FileNotFoundError(
            "macs3 not found: install it (pip install -e '.[extras]') or give the peaks of "
            "each group with --peaks"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [
        macs3, "callpeak",
        "-t", str(bed_path),
        "-f", "BED",
        "-g", repr(genome_size),
        "-n", name,
        "--outdir", str(out_dir),
        "--nomodel",
        "--shift", str(-extsize // 2),
        "--extsize", str(extsize),
        "--keep-dup", "all",
        "--qvalue", str(qvalue),
    ]  # fmt: skip
    logger.info("MACS3: %s", " ".join(command))
    subprocess.run(command, check=True, capture_output=True, text=True)
    called = out_dir / f"{name}_peaks.narrowPeak"
    if not called.exists():
        raise FileNotFoundError(f"MACS3 wrote no peaks for {name}: {called}")
    bed = out_dir / f"{name}.narrowPeak.bed"
    called.replace(bed)
    for leftover in (f"{name}_peaks.xls", f"{name}_summits.bed"):
        (out_dir / leftover).unlink(missing_ok=True)
    return bgzip_and_tabix(bed)
