"""Tests for the scATAC pseudobulk tool (``tools/scatac_pseudobulk.py``).

The helpers that map barcodes to metadata cell IDs are pinned in isolation.
The end-to-end tests run the SnapATAC2 pipeline on a handful of fragments and
check the BigWig records base by base, including reruns that reuse the
imported fragments; they are skipped when the optional ``snapatac2`` extra is
not installed.
"""

from __future__ import annotations

import gzip
import logging
import sys
from pathlib import Path

import pytest

pytest.importorskip("snapatac2")
pybigtools = pytest.importorskip("pybigtools")

_TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import tools.scatac_pseudobulk as pseudobulk  # noqa: E402
from tools.scatac_pseudobulk import (  # noqa: E402
    load_cell_groups,
    main,
    raw_barcodes_for_format,
)

Record = tuple[int, int, float]


def _write_fragments(path: Path, rows: list[tuple[str, int, int, str, int]]) -> None:
    with gzip.open(path, "wt") as handle:
        for row in sorted(rows):
            handle.write("\t".join(str(x) for x in row) + "\n")


def _records(path: Path) -> dict[str, list[Record]]:
    bw = pybigtools.open(str(path))
    try:
        return {
            chrom: [(int(s), int(e), float(v)) for s, e, v in bw.records(chrom)]
            for chrom in bw.chroms()
        }
    finally:
        bw.close()


def _cuts(*positions: int) -> list[Record]:
    return [(p, p + 1, 1.0) for p in positions]


# ---------------------------------------------------------------------------
# Barcode formats and metadata tables
# ---------------------------------------------------------------------------


def test_raw_barcodes_for_format_strips_prefix_and_suffix():
    cells = ["AAA___s1", "BBB___s1", "AAA___s2", "s1"]
    assert raw_barcodes_for_format(cells, "{barcode}___s1") == {
        "AAA": "AAA___s1",
        "BBB": "BBB___s1",
    }
    assert raw_barcodes_for_format(cells, "{barcode}___s2") == {"AAA": "AAA___s2"}
    # A run split over two files: the metadata barcode carries a run suffix.
    assert raw_barcodes_for_format(["AAA-1___s", "AAA-2___s"], "{barcode}-2___s") == {
        "AAA": "AAA-2___s"
    }
    # The default format is the identity.
    assert raw_barcodes_for_format(["AAA", "BBB"], "{barcode}") == {
        "AAA": "AAA",
        "BBB": "BBB",
    }


def test_raw_barcodes_for_format_requires_one_placeholder():
    with pytest.raises(ValueError, match="exactly once"):
        raw_barcodes_for_format(["AAA"], "sample")
    with pytest.raises(ValueError, match="exactly once"):
        raw_barcodes_for_format(["AAA"], "{barcode}{barcode}")


def test_load_cell_groups_reads_tsv_and_csv(tmp_path: Path):
    tsv = tmp_path / "cells.tsv"
    tsv.write_text("cell\tsample\tcell_type\nAAA\ts1\tx\nBBB\ts1\ty\n")
    assert load_cell_groups(tsv, "cell_type") == {"AAA": "x", "BBB": "y"}
    csv_gz = tmp_path / "cells.csv.gz"
    with gzip.open(csv_gz, "wt") as handle:
        handle.write("cell,cell_type\nAAA,x\n")
    assert load_cell_groups(csv_gz, "cell_type") == {"AAA": "x"}


def test_load_cell_groups_rejects_bad_tables(tmp_path: Path):
    tsv = tmp_path / "cells.tsv"
    tsv.write_text("cell\tcell_type\nAAA\tx\nAAA\ty\n")
    with pytest.raises(ValueError, match="Duplicate cell ID"):
        load_cell_groups(tsv, "cell_type")
    with pytest.raises(ValueError, match="not found"):
        load_cell_groups(tsv, "lineage")
    with pytest.raises(ValueError, match="first column"):
        load_cell_groups(tsv, "cell")


# ---------------------------------------------------------------------------
# End to end on a handful of fragments
# ---------------------------------------------------------------------------


@pytest.fixture()
def two_samples(tmp_path: Path) -> dict[str, Path]:
    """Two fragment files in which barcode AAA names two different cells."""
    chrom_sizes = tmp_path / "chrom.sizes"
    chrom_sizes.write_text("chr1\t10000\nchr2\t8000\n")
    frag_a = tmp_path / "a.fragments.tsv.gz"
    _write_fragments(
        frag_a,
        [
            ("chr1", 1000, 1100, "AAA", 1),
            ("chr1", 2000, 2300, "AAA", 1),
            ("chr1", 4900, 5100, "BBB", 1),  # right cut inside the blacklist
            ("chr1", 7000, 7100, "CCC", 1),  # unlabelled cell
            ("chr2", 100, 300, "AAA", 2),  # duplicate count is ignored
        ],
    )
    frag_b = tmp_path / "b.fragments.tsv.gz"
    _write_fragments(
        frag_b,
        [
            ("chr1", 1050, 1150, "AAA", 1),
            ("chr1", 5200, 5300, "BBB", 1),  # BBB is unlabelled in sample b
            ("chr2", 400, 500, "AAA", 1),
        ],
    )
    cells = tmp_path / "cells.tsv"
    cells.write_text("cell\tcell_type\nAAA___a\tx\nBBB___a\ty\nAAA___b\ty\n")
    blacklist = tmp_path / "blacklist.bed"
    blacklist.write_text("chr1\t5000\t5400\n")
    return {
        "chrom_sizes": chrom_sizes,
        "a": frag_a,
        "b": frag_b,
        "cells": cells,
        "blacklist": blacklist,
    }


def _run(files: dict[str, Path], out: Path, *extra: str) -> None:
    main(
        [
            str(files["a"]),
            str(files["b"]),
            str(files["cells"]),
            str(out),
            "--chrom-sizes",
            str(files["chrom_sizes"]),
            "--barcode-format",
            "{barcode}___a",
            "{barcode}___b",
            "--min-num-fragments",
            "0",
            "--n-jobs",
            "1",
            "--sequential",
            *extra,
        ]
    )


@pytest.mark.integration
def test_several_fragment_files_keep_colliding_barcodes_apart(
    two_samples: dict[str, Path], tmp_path: Path
):
    """AAA in file a is an x cell and AAA in file b is a y cell; the default
    +1 right shift puts the two cuts of a fragment on ``start`` and ``end``."""
    out = tmp_path / "out"
    _run(two_samples, out)
    assert _records(out / "x.bw") == {
        "chr1": _cuts(1000, 1100, 2000, 2300),
        "chr2": _cuts(100, 300),
    }
    assert _records(out / "y.bw") == {
        "chr1": _cuts(1050, 1150, 4900, 5100),
        "chr2": _cuts(400, 500),
    }
    bulk = _records(out / "bulk.bw")
    assert sum(v for recs in bulk.values() for _, _, v in recs) == 12.0


@pytest.mark.integration
def test_blacklist_drops_cut_sites_inside_blacklisted_regions(
    two_samples: dict[str, Path], tmp_path: Path
):
    """Insertion counting drops the cut at 5100 (inside chr1:5000-5400) and
    keeps the other end of the same fragment at 4900."""
    out = tmp_path / "out"
    _run(two_samples, out, "--blacklist", str(two_samples["blacklist"]))
    assert _records(out / "y.bw") == {
        "chr1": _cuts(1050, 1150, 4900),
        "chr2": _cuts(400, 500),
    }
    assert _records(out / "x.bw")["chr1"] == _cuts(1000, 1100, 2000, 2300)


@pytest.mark.integration
def test_single_fragment_file_with_h5ad_metadata(
    two_samples: dict[str, Path], tmp_path: Path
):
    """One fragment file whose barcodes are the cell IDs: the original path."""
    ad = pytest.importorskip("anndata")
    import numpy as np
    import pandas as pd

    obs = pd.DataFrame({"cell_type": ["x", "y"]}, index=["AAA", "BBB"])
    h5ad = tmp_path / "cells.h5ad"
    ad.AnnData(X=np.zeros((2, 1), dtype=np.float32), obs=obs).write_h5ad(h5ad)
    out = tmp_path / "out"
    main(
        [
            str(two_samples["a"]),
            str(h5ad),
            str(out),
            "--chrom-sizes",
            str(two_samples["chrom_sizes"]),
            "--min-num-fragments",
            "0",
            "--n-jobs",
            "1",
            "--sequential",
        ]
    )
    assert _records(out / "x.bw")["chr1"] == _cuts(1000, 1100, 2000, 2300)
    assert _records(out / "y.bw")["chr1"] == _cuts(4900, 5100)
    assert (out / "_snap_fragments.h5ad").exists()


# ---------------------------------------------------------------------------
# Reruns reuse the imported fragments
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_reused_store_is_labelled_from_the_current_metadata(
    two_samples: dict[str, Path], tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    """A rerun without --overwrite reuses the imported fragments but takes the
    labels of its own metadata: BBB___a moves from y to a new group z."""
    out = tmp_path / "out"
    _run(two_samples, out)
    two_samples["cells"].write_text(
        "cell\tcell_type\nAAA___a\tx\nBBB___a\tz\nAAA___b\ty\n"
    )
    with caplog.at_level(logging.INFO):
        _run(two_samples, out)
    assert "Reusing existing fragment store" in caplog.text
    assert _records(out / "z.bw")["chr1"] == _cuts(4900, 5100)
    assert _records(out / "y.bw") == {
        "chr1": _cuts(1050, 1150),
        "chr2": _cuts(400, 500),
    }


@pytest.mark.integration
def test_reused_store_takes_a_new_groupby_column(
    two_samples: dict[str, Path], tmp_path: Path
):
    """--groupby sample on a reused store reads the metadata column, not the
    key SnapATAC2 gives each fragment file of the joined store."""
    two_samples["cells"].write_text(
        "cell\tcell_type\tsample\nAAA___a\tx\ta\nBBB___a\ty\ta\nAAA___b\ty\tb\n"
    )
    out = tmp_path / "out"
    _run(two_samples, out)
    _run(two_samples, out, "--groupby", "sample")
    assert _records(out / "a.bw") == {
        "chr1": _cuts(1000, 1100, 2000, 2300, 4900, 5100),
        "chr2": _cuts(100, 300),
    }
    assert _records(out / "b.bw") == {
        "chr1": _cuts(1050, 1150),
        "chr2": _cuts(400, 500),
    }


@pytest.mark.integration
def test_reused_store_rejects_cells_missing_from_the_metadata(
    two_samples: dict[str, Path], tmp_path: Path
):
    out = tmp_path / "out"
    _run(two_samples, out)
    # BBB___a is gone and AAA___b is in a new group w, so the coverage runs again.
    two_samples["cells"].write_text("cell\tcell_type\nAAA___a\tx\nAAA___b\tw\n")
    with pytest.raises(ValueError, match="Rerun with --overwrite"):
        _run(two_samples, out)
    _run(two_samples, out, "--overwrite")
    assert _records(out / "w.bw") == {
        "chr1": _cuts(1050, 1150),
        "chr2": _cuts(400, 500),
    }


@pytest.mark.integration
def test_joined_store_without_cell_ids_is_imported_again(
    two_samples: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """A joined store that keeps no cell IDs cannot be labelled again, so the
    rerun imports the fragments again."""
    out = tmp_path / "out"
    monkeypatch.setattr(pseudobulk, "_CELL_ID_COL", "_other_cell_id")
    _run(two_samples, out)
    monkeypatch.undo()
    two_samples["cells"].write_text(
        "cell\tcell_type\nAAA___a\tx\nBBB___a\tz\nAAA___b\ty\n"
    )
    with caplog.at_level(logging.WARNING):
        _run(two_samples, out)
    assert "has no cell IDs, re-importing" in caplog.text
    assert _records(out / "z.bw")["chr1"] == _cuts(4900, 5100)


@pytest.mark.integration
def test_barcode_format_count_must_match_fragment_files(
    two_samples: dict[str, Path], tmp_path: Path
):
    with pytest.raises(SystemExit):
        main(
            [
                str(two_samples["a"]),
                str(two_samples["b"]),
                str(two_samples["cells"]),
                str(tmp_path / "out"),
                "--chrom-sizes",
                str(two_samples["chrom_sizes"]),
                "--barcode-format",
                "{barcode}___a",
                "{barcode}___b",
                "{barcode}___c",
            ]
        )


@pytest.mark.integration
def test_consensus_follows_selected_groups_on_rerun(
    two_samples: dict[str, Path], tmp_path: Path
):
    """Reuse existing calls without including stale groups or an all-cell call."""
    out = tmp_path / "out"
    _run(two_samples, out)
    for group, start in (("x", 1000), ("y", 1020), ("old", 2000), ("bulk_call", 3000)):
        path = out / f"{group}.narrowPeak.bed.gz"
        with gzip.open(path, "wt") as handle:
            handle.write(f"chr1\t{start}\t{start + 400}\t.\t1\t.\t3\t2\t1\t5\n")

    def consensus(*flags: str):
        _run(two_samples, out, "--call-peaks", *flags)
        with gzip.open(out / "bulk_merge.narrowPeak.bed.gz", "rt") as handle:
            return [line.split() for line in handle]

    both = consensus()
    assert len(both) == 1
    assert both[0][:3] == ["chr1", "1000", "1420"]
    assert both[0][-1] == "15"
    only_y = consensus("--groups", "y")
    assert only_y[0][:3] == ["chr1", "1020", "1420"]
    assert only_y[0][-1] == "5"
    assert consensus() == both
    with gzip.open(out / "y.narrowPeak.bed.gz", "wt") as handle:
        handle.write("chr1\t1020\t1550\t.\t1\t.\t3\t2\t1\t35\n")
    updated = consensus()
    assert updated[0][:3] == ["chr1", "1000", "1550"]
    assert updated[0][-1] == "30"
