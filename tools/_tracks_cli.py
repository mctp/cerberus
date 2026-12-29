"""The files a preprocess step writes: chromosome sizes, and the peak files beside a track.

Peaks live next to the tracks in the layout the later steps read (``scatac_normalize_pseudobulk``
and ``data_config.yaml``): one ``<group>.narrowPeak.bed.gz`` per group with its tabix index, and
one ``bulk_merge.narrowPeak.bed.gz`` over all of them. The functions here write that layout, so
every tool that produces tracks writes the same files: :func:`bgzip_and_tabix` sorts, compresses
and indexes a BED, :func:`merge_peaks` collapses the peaks of several groups into the consensus
set, and :func:`call_peaks_macs3` calls peaks on a BED of insertion sites with MACS3.

``tools/scatac_pseudobulk.py`` (fragments of a scATAC run) and ``tools/bulk_insertions.py``
(alignments of a bulk ATAC library) both write through these functions.
Multi-task training uses the same consensus rules without requiring tabix.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import shutil
import statistics
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from cerberus.utils import input_revisions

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
    # Sort by chrom, start, end in memory then write sorted file back
    with open(bed_path) as f:
        lines = f.readlines()
    lines.sort(key=lambda line: (line.split("\t")[0], int(line.split("\t")[1])))
    with open(bed_path, "w") as f:
        f.writelines(lines)

    return _index_sorted_bed(bed_path)


def _index_sorted_bed(bed_path: Path) -> Path:
    import pysam  # type: ignore

    gz_path = bed_path.with_name(bed_path.name + ".gz")
    pysam.tabix_compress(str(bed_path), str(gz_path), force=True)  # type: ignore[attr-defined]
    bed_path.unlink()
    pysam.tabix_index(str(gz_path), preset="bed", force=True)  # type: ignore[attr-defined]

    logger.info(f"  Indexed: {gz_path}")
    return gz_path


def read_peaks(path: Path) -> str:
    """A peak file as text, gzipped or not, with the ten narrowPeak columns checked.

    Bulk track directories publish a narrowPeak file per group, so supplied
    peaks must have all ten columns even when their original suffix was BED.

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


class _Peak(NamedTuple):
    chrom: str
    start: int
    end: int
    score: int = 0
    signal: float = -1
    pvalue: float = -1
    qvalue: float = -1
    summit: int | None = None  # absolute coordinate


def _iter_peaks(path: Path) -> Iterator[_Peak]:
    from cerberus.interval import iter_peak_rows

    for fields, start, end, offset in iter_peak_rows(path):
        if offset is None:
            yield _Peak(fields[0], start, end)
        else:
            yield _Peak(
                fields[0],
                start,
                end,
                int(fields[4]),
                float(fields[6]),
                float(fields[7]),
                float(fields[8]),
                start + offset if offset != -1 else None,
            )


def _consensus_rows(peaks: list[_Peak], narrow: bool) -> Iterator[str]:
    """Collapse each connected set once, including intervals sharing an endpoint."""
    peaks.sort(key=lambda peak: (peak.chrom, peak.start))
    i = 0
    while i < len(peaks):
        chrom, start, end, score, signal, pvalue, qvalue, summit = peaks[i]
        summits = [] if summit is None else [summit]
        i += 1
        while i < len(peaks) and peaks[i].chrom == chrom and peaks[i].start <= end:
            peak = peaks[i]
            end = max(end, peak.end)
            score = max(score, peak.score)
            signal = max(signal, peak.signal)
            pvalue = max(pvalue, peak.pvalue)
            qvalue = max(qvalue, peak.qvalue)
            if peak.summit is not None:
                summits.append(peak.summit)
            i += 1
        row = f"{chrom}\t{start}\t{end}"
        if narrow:
            offset = int(statistics.median(summits)) - start if summits else -1
            row += f"\t.\t{min(score, 1000)}\t.\t{signal}\t{pvalue}\t{qvalue}\t{offset}"
        yield row + "\n"


def merge_peaks(
    peak_files: list[Path],
    out_dir: Path,
    out_name: str | None = "merged",
) -> Path:
    """Build one consensus from BED and narrowPeak files, plain or gzipped.

    A named track set is published as indexed narrowPeak. With no name, keep
    a content-addressed training BED. Its suffix tells IntervalSampler when
    to use the median summit. Regions without a known summit use the midpoint.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(set(peak_files))
    if out_name is not None:
        # A stable filename can outlive its group selection. Keep the inputs
        # beside it so an unchanged rerun also preserves the normalization fit.
        bed = out_dir / f"{out_name}.narrowPeak.bed"
        indexed = out_dir / f"{bed.name}.gz"
        record = out_dir / f"{out_name}.inputs.json"
        inputs = json.dumps(input_revisions(paths), indent=2) + "\n"
        if (
            indexed.is_file()
            and (out_dir / f"{indexed.name}.tbi").is_file()
            and record.is_file()
            and record.read_text() == inputs
        ):
            logger.info("Reusing consensus %s", indexed)
            return indexed

    peaks = [peak for path in paths for peak in _iter_peaks(path)]
    if out_name is not None:
        with bed.open("w") as handle:
            handle.writelines(_consensus_rows(peaks, narrow=True))
        record.unlink(missing_ok=True)
        indexed = _index_sorted_bed(bed)
        record.write_text(inputs)
        return indexed

    from cerberus.interval import is_narrowpeak

    narrow = any(is_narrowpeak(path) for path in paths) or any(
        peak.summit is not None for peak in peaks
    )
    # Publish a complete BED even when several ranks start together. Previous
    # runs can keep referencing their own BED after the input files change.
    digest = hashlib.sha256()
    with TemporaryDirectory(dir=out_dir) as tmp:
        bed = Path(tmp) / "peaks.bed"
        with bed.open("wb") as handle:
            for row in _consensus_rows(peaks, narrow):
                data = row.encode()
                digest.update(data)
                handle.write(data)
        suffix = "narrowPeak.bed" if narrow else "bed"
        path = out_dir / f"merged_peaks.{digest.hexdigest()[:16]}.{suffix}"
        if not path.exists():
            bed.replace(path)
    logger.info("Consensus of %d peaks: %s", len(peaks), path)
    return path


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
