"""``tools/bulk_insertions.py``: bulk ATAC alignments to Tn5 insertion tracks.

The BAMs here are built read by read, so every insertion the tool writes is known in
advance. The last test holds the output to what ``tools/scatac_normalize_pseudobulk.py``
looks for, which is the reason the layout is the one of ``scatac_pseudobulk``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pybigtools
import pytest

pysam = pytest.importorskip("pysam")

_TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from tools.bulk_insertions import (  # noqa: E402
    assignments,
    bigwig_records,
    blacklisted,
    build_parser,
    insertions,
    main,
    pool,
    read_blacklist,
    total,
    write_bigwig,
)


def _positions(counts, chrom: str = "chr1") -> list[int]:
    """The positions of a chromosome that have an insertion."""
    return counts[chrom][0].tolist()


CHROM_SIZES = {"chr1": 2000, "chr2": 1000}
#: A proper pair: the forward read flag and the reverse read flag.
FORWARD, REVERSE = 99, 147


def _bam(
    path: Path,
    reads: list[tuple[int, bool, int, int]],
    chrom: str = "chr1",
) -> Path:
    """A sorted, indexed BAM of ``(start, is_reverse, mapping_quality, flag)`` reads."""
    header = {
        "HD": {"VN": "1.6", "SO": "coordinate"},
        "SQ": [{"SN": name, "LN": size} for name, size in CHROM_SIZES.items()],
    }
    unsorted = path.with_suffix(".unsorted.bam")
    with pysam.AlignmentFile(str(unsorted), "wb", header=header) as out:
        for index, (start, reverse, quality, flag) in enumerate(reads):
            read = pysam.AlignedSegment()
            read.query_name = f"read{index}"
            read.query_sequence = "A" * 50
            read.flag = flag
            read.reference_id = list(CHROM_SIZES).index(chrom)
            read.reference_start = start
            read.mapping_quality = quality
            read.cigarstring = "50M"
            read.next_reference_id = read.reference_id
            read.next_reference_start = start + 100
            read.template_length = -250 if reverse else 250
            read.query_qualities = pysam.qualitystring_to_array("I" * 50)
            out.write(read)
    pysam.sort("-o", str(path), str(unsorted))
    pysam.index(str(path))
    unsorted.unlink()
    return path


def _args(*flags: str, output: Path | None = None):
    return build_parser().parse_args(
        [str(output or "out"), "--bam", "A=a.bam", "--chrom-sizes", "sizes", *flags]
    )


# ---------------------------------------------------------------- the command line


def test_a_group_is_named_once_per_file():
    assert assignments(["A=x.bam", "B=y.bam", "A=z.bam"], "--bam") == {
        "A": [Path("x.bam"), Path("z.bam")],
        "B": [Path("y.bam")],
    }
    assert assignments(None, "--peaks") == {}
    with pytest.raises(ValueError, match="takes NAME=FILE"):
        assignments(["x.bam"], "--bam")


def test_peaks_are_given_or_called_but_not_both():
    parser = build_parser()
    with pytest.raises(SystemExit, match="2"):
        parser.parse_args(
            ["out", "--bam", "A=a.bam", "--chrom-sizes", "s", "--call-peaks",
             "--peaks", "A=a.bed"]
        )  # fmt: skip
    with pytest.raises(SystemExit, match="2"):
        parser.parse_args(
            ["out", "--bam", "A=a.bam", "--chrom-sizes", "s", "--peaks", "B=b.bed"]
        )
    with pytest.raises(SystemExit, match="2"):  # the genome is needed
        parser.parse_args(["out", "--bam", "A=a.bam"])
    assert _args("--call-peaks").call_peaks is True


def test_the_defaults_are_the_tn5_convention():
    args = _args()
    assert (args.shift_forward, args.shift_reverse) == (4, -5)
    assert (args.mapq, args.peak_qvalue) == (30, 0.01)


# ---------------------------------------------------------------- the blacklist


def test_a_blacklist_is_merged_and_searched(tmp_path: Path):
    bed = tmp_path / "blacklist.bed"
    bed.write_text("# a comment\nchr1\t100\t200\nchr1\t150\t300\nchr2\t10\t20\n")
    regions = read_blacklist(bed)
    assert [list(array) for array in regions["chr1"]] == [[100], [300]]  # merged
    found = blacklisted(np.array([99, 100, 299, 300, 5]), regions["chr1"])
    assert list(found) == [False, True, True, False, False]
    assert not blacklisted(np.array([5]), None).any()


def test_a_bam_without_an_index_is_named_before_anything_is_read(tmp_path: Path):
    """A panel is hours of work: a missing file or index stops the tool at once."""
    from tools.bulk_insertions import check_bams

    bam = _bam(tmp_path / "a.bam", [(100, False, 40, FORWARD)])
    check_bams({"A": [bam]})
    Path(str(bam) + ".bai").unlink()
    with pytest.raises(FileNotFoundError, match="has no index"):
        check_bams({"A": [bam]})
    with pytest.raises(FileNotFoundError, match="no BAM at"):
        check_bams({"B": [tmp_path / "missing.bam"]})


# ---------------------------------------------------------------- the insertions


def test_the_insertion_is_the_centre_of_the_tn5_duplication(tmp_path: Path):
    """A forward read cuts at start + 4, a reverse read at end - 5."""
    bam = _bam(
        tmp_path / "a.bam", [(100, False, 40, FORWARD), (300, True, 40, REVERSE)]
    )
    counts, qc = insertions(bam, CHROM_SIZES, _args(), {})
    assert _positions(counts) == [104, 345]
    assert len(counts["chr2"][0]) == 0
    assert (qc["kept_reads"], qc["insertions"]) == (2, 2)
    assert qc["dropped_blacklist"] == qc["dropped_off_chromosome"] == 0
    # One forward read of a pair is one fragment of 250 bp: not nucleosome-free.
    assert (qc["fragments"], qc["frac_fragments_lt100bp"]) == (1, 0.0)


def test_a_read_that_did_not_pass_filtering_is_not_counted(tmp_path: Path):
    bam = _bam(
        tmp_path / "a.bam",
        [
            (100, False, 40, FORWARD),  # kept
            (200, False, 10, FORWARD),  # mapping quality below --mapq
            (300, False, 40, FORWARD | 1024),  # duplicate
            (400, False, 40, 1),  # paired, but not a proper pair
        ],
    )
    counts, qc = insertions(bam, CHROM_SIZES, _args(), {})
    assert _positions(counts) == [104]
    assert qc["kept_reads"] == 1
    # --mapq 0 keeps the low-quality read as well.
    counts, _ = insertions(bam, CHROM_SIZES, _args("--mapq", "0"), {})
    assert _positions(counts) == [104, 204]


def test_an_insertion_in_the_blacklist_or_off_the_end_is_dropped(tmp_path: Path):
    bam = _bam(
        tmp_path / "a.bam",
        [(100, False, 40, FORWARD), (500, False, 40, FORWARD), (1995, False, 40, FORWARD)],
    )  # fmt: skip
    blacklist = {"chr1": (np.array([450]), np.array([600]))}
    counts, qc = insertions(bam, CHROM_SIZES, _args(), blacklist)
    assert _positions(counts) == [104, 1999]
    assert qc["dropped_blacklist"] == 1
    # The same read with the insertion past the end of the chromosome.
    counts, qc = insertions(bam, {"chr1": 1996}, _args(), blacklist)
    assert qc["dropped_off_chromosome"] == 1


def test_the_same_position_twice_is_counted_twice(tmp_path: Path):
    bam = _bam(tmp_path / "a.bam", [(100, False, 40, FORWARD)] * 3)
    counts, _ = insertions(bam, CHROM_SIZES, _args(), {})
    assert counts["chr1"][1].tolist() == [3]
    assert list(bigwig_records(counts)) == [("chr1", 104, 105, 3.0)]
    assert total(counts) == 3


def test_the_insertions_of_a_group_are_summed_position_by_position(tmp_path: Path):
    """Several BAMs of one group: the positions are pooled, and nothing of the size of a
    genome is held — a dense array of hg38 would be 25 GB per BAM."""
    one, _ = insertions(
        _bam(tmp_path / "one.bam", [(100, False, 40, FORWARD)]),
        CHROM_SIZES,
        _args(),
        {},
    )
    two, _ = insertions(
        _bam(tmp_path / "two.bam", [(100, False, 40, FORWARD), (200, False, 40, FORWARD)]),
        CHROM_SIZES,
        _args(),
        {},
    )  # fmt: skip
    pooled = pool([one, two])
    assert pooled["chr1"][0].tolist() == [104, 204]
    assert pooled["chr1"][1].tolist() == [2, 1]
    assert total(pooled) == 3
    assert len(pooled["chr2"][0]) == 0
    # The arrays hold the positions that have an insertion, not the chromosome.
    assert all(len(positions) <= 2 for positions, _ in pooled.values())


def test_a_bam_of_another_genome_is_refused(tmp_path: Path):
    bam = _bam(tmp_path / "a.bam", [(100, False, 40, FORWARD)])
    with pytest.raises(ValueError, match="has no \\['chr9'\\]"):
        insertions(bam, {"chr9": 100}, _args(), {})


# ---------------------------------------------------------------- the tracks


def test_only_the_bases_with_an_insertion_are_written(tmp_path: Path):
    counts = {
        "chr1": (np.array([104]), np.array([2])),
        "chr2": (np.array([7]), np.array([1])),
    }
    write_bigwig(tmp_path / "a.bw", counts, CHROM_SIZES)
    # The half-written track is not where the next step looks for its groups.
    assert sorted(path.name for path in tmp_path.glob("*.bw")) == ["a.bw"]
    reader = pybigtools.open(str(tmp_path / "a.bw"))  # type: ignore[attr-defined]
    values = np.nan_to_num(np.array(reader.values("chr1", 0, 2000)))
    assert np.flatnonzero(values).tolist() == [104] and values[104] == 2.0
    assert np.nansum(np.array(reader.values("chr2", 0, 1000))) == 1.0


# ---------------------------------------------------------------- the whole run


@pytest.mark.integration
def test_the_bams_of_a_group_are_pooled(tmp_path: Path):
    _bam(tmp_path / "one.bam", [(100, False, 40, FORWARD)])
    _bam(tmp_path / "two.bam", [(100, False, 40, FORWARD), (300, True, 40, REVERSE)])
    _bam(tmp_path / "other.bam", [(500, False, 40, FORWARD)])
    sizes = tmp_path / "sizes.txt"
    sizes.write_text("".join(f"{name}\t{size}\n" for name, size in CHROM_SIZES.items()))
    peaks = tmp_path / "A.narrowPeak"
    peaks.write_text("chr1\t50\t200\tpeak1\t100\t.\t5.0\t4.0\t3.0\t54\n")
    out = tmp_path / "tracks"

    main([
        str(out),
        "--bam", f"A={tmp_path / 'one.bam'}",
        "--bam", f"A={tmp_path / 'two.bam'}",
        "--bam", f"B={tmp_path / 'other.bam'}",
        "--chrom-sizes", str(sizes),
        "--peaks", f"A={peaks}",
    ])  # fmt: skip

    reader = pybigtools.open(str(out / "A.bw"))  # type: ignore[attr-defined]
    values = np.nan_to_num(np.array(reader.values("chr1", 0, 2000)))
    assert np.flatnonzero(values).tolist() == [104, 345]
    assert values[104] == 2.0  # one insertion from each BAM of the group

    summary = (out / "group_summary.tsv").read_text().splitlines()
    assert summary[0].split("\t")[:3] == ["group", "atac_fragments", "n_bams"]
    assert [line.split("\t")[:3] for line in summary[1:]] == [
        ["A", "3", "2"],
        ["B", "1", "1"],
    ]
    qc = json.loads((out / "insertion_qc.json").read_text())
    assert [one["insertions"] for one in qc["groups"]["A"]] == [1, 2]
    assert qc["chroms"] == list(CHROM_SIZES)

    # The peaks that came with the data are written in the layout, and merged.
    assert (out / "A.narrowPeak.bed.gz.tbi").exists()
    assert (out / "bulk_merge.narrowPeak.bed.gz").exists()

    # A rerun leaves the tracks alone unless --overwrite.
    written = (out / "A.bw").stat().st_mtime_ns
    consensus = out / "bulk_merge.narrowPeak.bed.gz"
    merged = consensus.stat().st_mtime_ns
    main([
        str(out), "--bam", f"A={tmp_path / 'one.bam'}", "--chrom-sizes", str(sizes),
    ])  # fmt: skip
    assert (out / "A.bw").stat().st_mtime_ns == written
    assert consensus.stat().st_mtime_ns == merged


@pytest.mark.integration
def test_the_layout_is_the_one_the_next_step_reads(tmp_path: Path):
    """``scatac_normalize_pseudobulk.py`` finds the track, its peaks and the library size
    of every group without being told where they are."""
    from tools import scatac_normalize_pseudobulk as normalize

    _bam(tmp_path / "a.bam", [(100, False, 40, FORWARD), (300, True, 40, REVERSE)])
    sizes = tmp_path / "sizes.txt"
    sizes.write_text("".join(f"{name}\t{size}\n" for name, size in CHROM_SIZES.items()))
    peaks = tmp_path / "A.narrowPeak"
    peaks.write_text("chr1\t50\t200\tpeak1\t100\t.\t5.0\t4.0\t3.0\t54\n")
    out = tmp_path / "tracks"
    main([
        str(out), "--bam", f"A={tmp_path / 'a.bam'}", "--chrom-sizes", str(sizes),
        "--peaks", f"A={peaks}",
    ])  # fmt: skip

    found = normalize._discover_group_tracks(out, None, include_bulk=False)
    assert [track.group for track in found] == ["A"]
    assert found[0].bigwig == out / "A.bw"
    assert found[0].peaks == out / "A.narrowPeak.bed.gz"
    args = normalize._parse_args([str(out), str(tmp_path / "normalized")])
    assert normalize._group_summary(args) == out / "group_summary.tsv"
    assert normalize._load_library_sizes(
        out / "group_summary.tsv", "group", "atac_fragments"
    ) == {"A": 2.0}
    assert normalize._resolve_consensus_peaks(out, None) == (
        out / "bulk_merge.narrowPeak.bed.gz"
    )


@pytest.mark.integration
def test_a_rerun_keeps_what_the_earlier_runs_wrote(tmp_path: Path):
    """A group that is already there is skipped, and its row and its QC stay: the summary
    is what the next step reads the library sizes from."""
    _bam(tmp_path / "a.bam", [(100, False, 40, FORWARD)])
    _bam(tmp_path / "b.bam", [(200, False, 40, FORWARD), (300, True, 40, REVERSE)])
    sizes = tmp_path / "sizes.txt"
    sizes.write_text("".join(f"{name}\t{size}\n" for name, size in CHROM_SIZES.items()))
    out = tmp_path / "tracks"

    main([str(out), "--bam", f"A={tmp_path / 'a.bam'}", "--chrom-sizes", str(sizes)])
    written = (out / "A.bw").stat().st_mtime_ns
    main([str(out), "--bam", f"B={tmp_path / 'b.bam'}", "--chrom-sizes", str(sizes)])

    assert (out / "A.bw").stat().st_mtime_ns == written  # A was not written again
    summary = (out / "group_summary.tsv").read_text().splitlines()
    assert [line.split("\t")[:2] for line in summary[1:]] == [["A", "1"], ["B", "2"]]
    assert set(json.loads((out / "insertion_qc.json").read_text())["groups"]) == {
        "A",
        "B",
    }


@pytest.mark.integration
def test_a_group_whose_run_did_not_finish_is_written_again(tmp_path: Path):
    """A track without a summary row, or without the peaks that were asked for, is what an
    interrupted run leaves; a rerun redoes that group instead of skipping it."""
    _bam(tmp_path / "a.bam", [(100, False, 40, FORWARD)])
    sizes = tmp_path / "sizes.txt"
    sizes.write_text("".join(f"{name}\t{size}\n" for name, size in CHROM_SIZES.items()))
    peaks = tmp_path / "A.narrowPeak"
    peaks.write_text("chr1\t50\t200\tpeak1\t100\t.\t5.0\t4.0\t3.0\t54\n")
    out = tmp_path / "tracks"
    command = [
        str(out), "--bam", f"A={tmp_path / 'a.bam'}", "--chrom-sizes", str(sizes),
        "--peaks", f"A={peaks}",
    ]  # fmt: skip

    main(command)
    (out / "group_summary.tsv").unlink()  # the run stopped before it wrote the row
    written = (out / "A.bw").stat().st_mtime_ns
    main(command)
    assert (out / "A.bw").stat().st_mtime_ns > written
    assert (out / "group_summary.tsv").read_text().splitlines()[1].startswith("A\t")


def test_the_peaks_of_a_group_are_one_file_with_the_narrowpeak_columns(tmp_path: Path):
    """What `merge_peaks` reads is checked where it is given, not line by line after the
    tracks were written."""
    from tools._tracks_cli import read_peaks

    parser = build_parser()
    with pytest.raises(SystemExit, match="2"):  # two files for one group
        parser.parse_args(
            ["out", "--bam", "A=a.bam", "--chrom-sizes", "s",
             "--peaks", "A=one.bed", "A=two.bed"]
        )  # fmt: skip

    narrow = tmp_path / "A.narrowPeak"
    narrow.write_text("chr1\t50\t200\tpeak1\t100\t.\t5.0\t4.0\t3.0\t54\n")
    assert read_peaks(narrow).startswith("chr1\t50")

    import gzip

    zipped = tmp_path / "A.narrowPeak.gz"
    zipped.write_bytes(gzip.compress(narrow.read_bytes()))
    assert read_peaks(zipped) == read_peaks(narrow)

    three = tmp_path / "three.bed"
    three.write_text("# a comment\nchr1\t50\t200\n")
    with pytest.raises(ValueError, match="has 3 columns"):
        read_peaks(three)
