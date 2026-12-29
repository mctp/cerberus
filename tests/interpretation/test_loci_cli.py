"""``tools/_loci_cli.py``: the loci that ``score_edit_panel`` and ``check_attributions`` read.

The loaders here are plain lists of batches, so the choice of loci is held to values that are
known in advance. The tools are run on a trained run through the entry in
``tests/integration/test_experiment_pipeline.py``.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import torch
from interlap import InterLap

_TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from tools._loci_cli import (  # noqa: E402
    BLOCK_SIZE,
    Locus,
    first_loci,
    listed_loci,
    peak_regions,
    specific_loci,
)

TASKS = ["a", "b", "c"]


def _one_hot(length: int = 8, seed: int = 0) -> torch.Tensor:
    bases = np.random.default_rng(seed).integers(4, size=length)
    return torch.as_tensor(np.eye(4, dtype=np.float32)[bases].T.copy())


def _batch(
    names: list[str],
    counts: Sequence[Sequence[float]],
    sources: list[str] | None = None,
    undefined: set[str] | None = None,
) -> dict[str, object]:
    """One batch: a region per name, its tracks flat at the given counts per task."""
    inputs = []
    for index, name in enumerate(names):
        x = _one_hot(seed=index)
        if name in (undefined or set()):
            x[:, 0] = 0.0  # a base the genome does not define
        inputs.append(x)
    return {
        "inputs": torch.stack(inputs),
        "targets": torch.as_tensor(
            [[[value / 4] * 4 for value in row] for row in counts], dtype=torch.float32
        ),
        "intervals": [f"{name}(+)" for name in names],
        "interval_source": sources or ["IntervalSampler"] * len(names),
    }


# ------------------------------------------------------------------ what a locus carries


def test_a_locus_names_its_block_and_its_task():
    locus = Locus("chr3:2500000-2500256", np.zeros((4, 8), dtype=np.float32), "b", 1.5)
    assert locus.block == "chr3:2"
    assert locus.record() == {
        "locus": "chr3:2500000-2500256",
        "block": "chr3:2",
        "task": "b",
        "observed_contrast": 1.5,
    }
    assert BLOCK_SIZE == 1_000_000
    # Two loci of the same megabase share a block, so a bootstrap resamples them together.
    assert Locus("chr3:2999999-3000255", locus.x).block == "chr3:2"
    assert Locus("chr3:3000000-3000256", locus.x).record() == {
        "locus": "chr3:3000000-3000256",
        "block": "chr3:3",
    }


# ------------------------------------------------------------------ which regions are read


def test_only_peaks_with_a_defined_sequence_are_read():
    loader = [
        _batch(
            ["chr1:0-8", "chr1:100-108", "chr1:200-208"],
            [[9, 1, 1], [1, 1, 1], [1, 9, 1]],
            sources=["IntervalSampler", "ComplexityMatchedSampler", "ListSampler"],
        ),
        _batch(
            ["chr1:300-308", "chr1:400-408"],
            [[1, 1, 9], [9, 1, 1]],
            undefined={"chr1:300-308"},
        ),
    ]
    assert [name for name, _, _ in peak_regions(loader)] == [
        "chr1:0-8",
        "chr1:200-208",
        "chr1:400-408",
    ]


def test_a_sampler_that_does_not_label_its_regions_yields_every_region():
    batch = _batch(["chr1:0-8", "chr1:100-108"], [[9, 1, 1], [1, 9, 1]])
    del batch["interval_source"]
    assert len(list(peak_regions([batch]))) == 2


def test_first_loci_keeps_the_order_of_the_loader():
    loader = [_batch([f"chr1:{i}00-{i}08" for i in range(1, 5)], [[9, 1, 1]] * 4)]
    assert [locus.name for locus in first_loci(loader, 3)] == [
        "chr1:100-108",
        "chr1:200-208",
        "chr1:300-308",
    ]
    assert len(first_loci(loader, 99)) == 4
    with pytest.raises(ValueError, match="no peak"):
        first_loci([], 3)


# ------------------------------------------------------------------ loci specific to a task


def test_specific_loci_are_the_strongest_contrast_of_each_task():
    """Two loci per task, most specific first; a locus goes to the task it is specific to."""
    loader = [
        _batch(
            [
                "chr1:100-108",
                "chr1:200-208",
                "chr1:300-308",
                "chr1:400-408",
                "chr1:500-508",
            ],
            [[99, 1, 1], [9, 1, 1], [1, 1, 1], [1, 99, 1], [1, 9, 1]],
        )
    ]
    loci = specific_loci(loader, TASKS, 2, pseudocount=1.0)
    assert [(locus.name, locus.task) for locus in loci] == [
        ("chr1:100-108", "a"),
        ("chr1:200-208", "a"),
        ("chr1:400-408", "b"),
        ("chr1:500-508", "b"),
    ]
    # The contrast is the observed one-vs-rest log-count contrast of that task.
    assert loci[0].contrast == pytest.approx(np.log(100) - np.log(2))
    assert (loci[0].contrast or 0) > (loci[1].contrast or 0)
    # Task c has no locus of its own: a locus is counted for one task only.
    assert [locus.task for locus in loci].count("c") == 0


def test_loci_of_the_same_contrast_are_taken_in_the_order_of_the_loader():
    """Two regions as specific as each other: the first ones the loader yields are kept, and
    nothing in the comparison may depend on the sequences themselves."""
    loader = [
        _batch(
            ["chr1:100-108", "chr1:200-208", "chr1:300-308"],
            [[9, 1, 1], [9, 1, 1], [9, 1, 1]],
        )
    ]
    loci = specific_loci(loader, TASKS, 2, pseudocount=1.0)
    assert [locus.name for locus in loci] == ["chr1:100-108", "chr1:200-208"]
    assert loci[0].contrast == loci[1].contrast


def test_a_locus_open_everywhere_is_not_specific():
    loader = [_batch(["chr1:100-108", "chr1:200-208"], [[9, 9, 9], [9, 1, 1]])]
    assert [
        locus.name for locus in specific_loci(loader, TASKS, 5, pseudocount=1.0)
    ] == ["chr1:200-208"]
    with pytest.raises(ValueError, match="specific to a task"):
        specific_loci([_batch(["chr1:1-9"], [[1, 1, 1]])], TASKS, 5, pseudocount=1.0)
    with pytest.raises(ValueError, match="one task only"):
        specific_loci(loader, ["a"], 5, pseudocount=1.0)


def test_log1p_targets_are_read_as_counts():
    """A run with log_transform yields log1p of its tracks; the contrast is of the counts."""
    counts = [[99, 1, 1], [1, 9, 1]]
    plain = specific_loci(
        [_batch(["chr1:1-9", "chr1:2-9"], counts)], TASKS, 1, pseudocount=1.0
    )
    batch = _batch(["chr1:1-9", "chr1:2-9"], counts)
    batch["targets"] = torch.log1p(torch.as_tensor(batch["targets"]))
    logged = specific_loci([batch], TASKS, 1, pseudocount=1.0, log1p_targets=True)
    assert [locus.name for locus in logged] == [locus.name for locus in plain]
    for a, b in zip(logged, plain, strict=True):
        assert a.contrast == pytest.approx(b.contrast, rel=1e-5)


# ------------------------------------------------------------------ loci from a table


class _Dataset:
    """A dataset of two folds: chr1 is fold 0, chr2 is fold 1."""

    def __init__(self) -> None:
        self.folds = [
            {"chr1": InterLap([(0, 10_000)])},
            {"chr2": InterLap([(0, 10_000)])},
        ]

    def get_interval(self, interval):
        return {
            "inputs": _one_hot(interval.end - interval.start),
            "targets": torch.zeros(3, 4),
            "intervals": f"{interval.chrom}:{interval.start}-{interval.end}(+)",
        }


def _table(tmp_path: Path, rows: list[str]) -> Path:
    path = tmp_path / "loci.tsv"
    path.write_text("chrom\tstart\tend\ttask\n" + "".join(f"{row}\n" for row in rows))
    return path


def test_a_table_is_read_around_the_centre_of_each_locus(tmp_path: Path):
    path = _table(tmp_path, ["chr1\t1000\t1200\ta", "chr1\t5000\t5000\tb"])
    loci = listed_loci(_Dataset(), path, TASKS, padded_size=64, fold=0)
    assert [(locus.name, locus.task) for locus in loci] == [
        ("chr1:1068-1132", "a"),
        ("chr1:4968-5032", "b"),
    ]
    assert loci[0].x.shape == (4, 64) and loci[0].contrast is None


def test_a_locus_outside_the_held_out_fold_is_left_out(tmp_path: Path):
    path = _table(tmp_path, ["chr1\t1000\t1200\ta", "chr2\t1000\t1200\tb"])
    assert [
        locus.name for locus in listed_loci(_Dataset(), path, TASKS, 64, fold=1)
    ] == ["chr2:1068-1132"]
    with pytest.raises(ValueError, match="No locus .* fold 0"):
        listed_loci(_Dataset(), _table(tmp_path, ["chr2\t1\t2\tb"]), TASKS, 64, fold=0)


def test_a_table_the_run_cannot_be_scored_on_is_refused(tmp_path: Path):
    with pytest.raises(ValueError, match="is not a task of the run"):
        listed_loci(_Dataset(), _table(tmp_path, ["chr1\t1\t2\tz"]), TASKS, 64, fold=0)
    missing = tmp_path / "missing.tsv"
    missing.write_text("chrom\tstart\tend\n chr1\t1\t2\n")
    with pytest.raises(ValueError, match="needs the columns"):
        listed_loci(_Dataset(), missing, TASKS, 64, fold=0)
    empty = tmp_path / "empty.tsv"
    empty.write_text("chrom\tstart\tend\ttask\n")
    with pytest.raises(ValueError, match="holds no locus"):
        listed_loci(_Dataset(), empty, TASKS, 64, fold=0)


def test_a_region_listed_twice_is_refused(tmp_path: Path):
    """Rows are paired between runs by the name of the locus, so one region cannot be
    scored for two tasks in one panel."""
    path = _table(tmp_path, ["chr1\t1000\t1200\ta", "chr1\t1050\t1150\tb"])
    with pytest.raises(ValueError, match="is listed twice"):
        listed_loci(_Dataset(), path, TASKS, 64, fold=0)


def test_a_contig_whose_name_holds_a_colon_keeps_it():
    locus = Locus(
        "HLA-A*01:01:01:01:2500000-2500256", np.zeros((4, 8), dtype=np.float32)
    )
    assert locus.block == "HLA-A*01:01:01:01:2"
