import gzip
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from cerberus.config import GenomeConfig

logger = logging.getLogger(__name__)


@dataclass
class Interval:
    """
    Represents a genomic interval.

    This is the fundamental data structure used throughout Cerberus to define genomic regions.
    It supports 0-based, half-open coordinates [start, end), consistent with BED files and Python slicing.

    Attributes:
        chrom: Chromosome name (e.g., 'chr1', '1', 'X').
        start: Start position (0-based, inclusive).
        end: End position (0-based, exclusive).
        strand: Strand ('+' or '-'). Default is '+'.
    """

    chrom: str
    start: int
    end: int
    strand: str = "+"

    def __len__(self):
        """Returns the length of the interval (end - start)."""
        return self.end - self.start

    def __str__(self):
        """Returns a string representation: 'chrom:start-end(strand)'."""
        return f"{self.chrom}:{self.start}-{self.end}({self.strand})"

    def to_bed_row(self) -> str:
        """Return a BED-format line: chrom, start, end, strand (tab-separated)."""
        return f"{self.chrom}\t{self.start}\t{self.end}\t{self.strand}"

    def center(self, width: int) -> "Interval":
        """
        Returns a new interval of the specified width, centered within this interval.

        Args:
            width: The desired length of the new interval.

        Returns:
            A new Interval object centered on the current one.
        """
        current_len = len(self)
        offset = (current_len - width) // 2
        new_start = self.start + offset
        new_end = new_start + width
        return Interval(self.chrom, new_start, new_end, self.strand)


def peak_center(start: int, end: int, offset: int | None) -> int:
    """Position that owns this peak, independent of the width used to score it."""
    return (start + end) // 2 if offset in (None, -1) else start + offset


def is_narrowpeak(path: Path) -> bool:
    """Whether a filename explicitly declares the narrowPeak format."""
    return "narrowpeak" in path.name.lower()


def _macs_row(fields: list[str], start: int, end: int) -> bool:
    """Recognize unstranded MACS rows saved as .bed, not BED thick/block fields."""
    if len(fields) != 10 or fields[5] != ".":
        return False
    try:
        int(fields[4])
        signal, pvalue, _ = map(float, fields[6:9])
        int(fields[9])
    except ValueError:
        return False
    # Valid thickStart/thickEnd coordinates are ambiguous. Require an
    # explicit narrowPeak filename for those rows.
    return not (start <= signal <= pvalue <= end)


def iter_peak_rows(path: Path) -> Iterator[tuple[list[str], int, int, int | None]]:
    """Read fields, bounds and relative summit (-1 unknown, None for ordinary BED)."""
    narrow = is_narrowpeak(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line or line.startswith(("#", "track", "browser")):
                continue
            fields = line.split()
            if len(fields) < (10 if narrow else 3):
                kind = "narrowPeak" if narrow else "BED"
                raise ValueError(f"Invalid {kind} line {number} in {path}: {line}")
            start, end = int(fields[1]), int(fields[2])
            offset = None
            if narrow or _macs_row(fields, start, end):
                offset = int(fields[9])
                if offset != -1 and not 0 <= offset < end - start:
                    raise ValueError(f"{path} line {number}: summit outside peak")
            yield fields, start, end, offset


def write_intervals_bed(
    path: Path,
    intervals: list[Interval],
    sources: list[str],
) -> None:
    """Write intervals with source labels to a BED-like TSV file.

    Args:
        path: Output file path.
        intervals: List of genomic intervals.
        sources: List of source labels (one per interval), typically from
            :meth:`MultiSampler.get_interval_source`.
    """
    if len(intervals) != len(sources):
        raise ValueError(
            f"intervals ({len(intervals)}) and sources ({len(sources)}) must have the same length"
        )
    with open(path, "w") as f:
        f.write("chrom\tstart\tend\tstrand\tinterval_source\n")
        for iv, src in zip(intervals, sources, strict=True):
            f.write(f"{iv.to_bed_row()}\t{src}\n")
    logger.info("Wrote %d intervals to %s", len(intervals), path)


def load_intervals_bed(
    path: Path,
) -> tuple[list[Interval], list[str]]:
    """Load intervals and source labels from a BED-like TSV file.

    Transparently reads ``.gz``-compressed inputs (detected by suffix) so
    gzipped fixtures written by :func:`write_intervals_bed` followed by
    ``gzip`` can be round-tripped without a separate decompression step.

    Args:
        path: Input file path. Plain text or gzip-compressed (``.gz`` suffix).

    Returns:
        ``(intervals, sources)`` tuple.
    """
    opener = gzip.open if Path(path).suffix == ".gz" else open
    intervals: list[Interval] = []
    sources: list[str] = []
    with opener(path, "rt") as f:
        header = next(f)
        if not header.startswith("chrom\t"):
            raise ValueError(f"Unexpected header in {path}: {header!r}")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            chrom, start, end, strand, source = parts
            intervals.append(Interval(chrom, int(start), int(end), strand))
            sources.append(source)
    logger.info("Loaded %d intervals from %s", len(intervals), path)
    return intervals, sources


def resolve_interval(query: str | tuple | list | Interval) -> Interval:
    """
    Resolves a query into an Interval object.

    Supported formats:
    - Interval object: returned as is.
    - string: "chrom:start-end" (e.g. "chr1:100-200")
    - tuple: (chrom, start, end) (e.g. ("chr1", 100, 200))
    """
    if isinstance(query, Interval):
        return query

    if isinstance(query, str):
        try:
            chrom, coords = query.split(":")
            start, end = map(int, coords.split("-"))
            return Interval(chrom, start, end)
        except ValueError:
            raise ValueError(
                f"Invalid interval string format: {query}. Expected 'chrom:start-end'."
            ) from None

    if isinstance(query, tuple | list):
        if len(query) < 3:
            raise ValueError(
                f"Invalid interval tuple: {query}. Expected (chrom, start, end)."
            )
        return Interval(str(query[0]), int(query[1]), int(query[2]))

    raise TypeError(f"Unsupported interval query type: {type(query)}")


def parse_intervals(
    intervals: list[str], interval_paths: list[Path], genome_config: "GenomeConfig"
) -> list[Interval]:
    """
    Parses intervals from a list of strings and paths to BED files.

    Args:
        intervals: List of strings (e.g. ["chr1", "chr2:1000-2000"]).
        interval_paths: List of paths to BED files.
        genome_config: Genome configuration containing chromosome sizes.

    Returns:
        List of Interval objects.
    """
    parsed = []
    chrom_sizes = genome_config.chrom_sizes

    # If both lists are empty, default to whole genome
    if not intervals and not interval_paths:
        for chrom in genome_config.allowed_chroms:
            if chrom in chrom_sizes:
                parsed.append(Interval(chrom, 0, chrom_sizes[chrom]))
        logger.debug(
            f"No intervals specified, defaulting to whole genome ({len(parsed)} chromosomes)"
        )
        return parsed

    # Process intervals from strings
    for item in intervals:
        if ":" in item:
            try:
                chrom, coords = item.split(":")
                start, end = map(int, coords.split("-"))
                parsed.append(Interval(chrom, start, end))
            except ValueError:
                raise ValueError(
                    f"Invalid interval format: {item}. Expected 'chr:start-end'."
                ) from None
        else:
            chrom = item
            if chrom not in chrom_sizes:
                raise ValueError(f"Chromosome {chrom} not found in genome config.")
            parsed.append(Interval(chrom, 0, chrom_sizes[chrom]))

    # Process intervals from files
    for p in interval_paths:
        with open(p) as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 3:
                    parsed.append(Interval(parts[0], int(parts[1]), int(parts[2])))

    logger.debug(
        f"Parsed {len(parsed)} interval(s) from {len(intervals)} string(s) and {len(interval_paths)} file(s)"
    )
    return parsed


def merge_intervals(intervals: list[Interval]) -> list[Interval]:
    """
    Sorts and merges overlapping or adjacent intervals.
    """
    if not intervals:
        return []

    # Sort by chrom, then start
    sorted_intervals = sorted(intervals, key=lambda x: (x.chrom, x.start))

    merged = []
    current_interval = sorted_intervals[0]
    current_chrom = current_interval.chrom
    current_start = current_interval.start
    current_end = current_interval.end

    for i in range(1, len(sorted_intervals)):
        interval = sorted_intervals[i]
        chrom = interval.chrom
        start = interval.start
        end = interval.end

        if chrom == current_chrom and start <= current_end:
            # Overlap or adjacent, merge
            current_end = max(current_end, end)
        else:
            merged.append(Interval(current_chrom, current_start, current_end))
            current_chrom = chrom
            current_start = start
            current_end = end

    merged.append(Interval(current_chrom, current_start, current_end))
    return merged
