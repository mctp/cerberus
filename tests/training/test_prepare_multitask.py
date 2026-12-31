"""Tests for preparing multitask training inputs and peak consensus files."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

# Tool entry points import their siblings from the tools directory.
_TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from tools._multitask_inputs import load_targets_json, prepare_peaks, prepare_targets


def test_load_targets_json_sanitises_and_sorts(tmp_path: Path):
    """Replacing spaces changes the order relative to a hyphen."""
    spec_path = tmp_path / "targets.json"
    spec_path.write_text(
        json.dumps(
            {
                "task one": {"bigwig": "one.bw", "peaks": "one.bed"},
                "task-two": {"bigwig": "two.bw", "peaks": "two.bed"},
            }
        )
    )

    data, peaks = load_targets_json(spec_path)
    targets = data["targets"]

    assert list(targets.items()) == [("task-two", "two.bw"), ("task_one", "one.bw")]
    assert peaks == ["two.bed", "one.bed"]


def test_load_targets_json_accepts_shorthand_bigwig_string(tmp_path: Path):
    """Shorthand ``{name: "path.bw"}`` is accepted; no per-task peaks are
    emitted (caller must supply --peaks)."""
    spec_path = tmp_path / "targets.json"
    spec_path.write_text(json.dumps({"a": "a.bw", "b": "b.bw"}))
    data, peaks = load_targets_json(spec_path)
    targets = data["targets"]
    assert targets == {"a": "a.bw", "b": "b.bw"}
    assert peaks == []
    with pytest.raises(ValueError, match="No peaks provided"):
        prepare_targets(spec_path, None, tmp_path)
    assert prepare_targets(spec_path, "shared.bed", tmp_path) == (data, "shared.bed")


@pytest.mark.parametrize(
    "spec, error",
    [
        ({"only": "only.bw"}, "at least two targets"),
        ({}, "non-empty object"),
        ({"task one": "a.bw", "task_one": "b.bw"}, "Duplicate sanitised channel name"),
        ({"a": "a.bw", "b": {"peaks": "b.bed"}}, "'bigwig' key"),
    ],
)
def test_load_targets_json_rejects_invalid_targets(
    tmp_path: Path, spec: dict[str, object], error: str
):
    spec_path = tmp_path / "targets.json"
    spec_path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match=error):
        load_targets_json(spec_path)


def test_consensus_merges_duplicates_and_keeps_unique_bed_intervals(tmp_path: Path):
    a, b = tmp_path / "a.bed.gz", tmp_path / "b.bed"
    with gzip.open(a, "wt") as handle:
        handle.write("# comment\nchr2\t50\t60\nchr1\t10\t20\nchr1\t10\t20\n")
    b.write_text("track name=B\nchr1\t15\t22\nchr1\t22\t40\nchr2\t1\t3")
    merged = prepare_peaks(None, [str(a), str(b)], tmp_path)
    assert merged.read_text() == "chr1\t10\t40\nchr2\t1\t3\nchr2\t50\t60\n"
    written = merged.stat().st_mtime_ns
    assert prepare_peaks(None, [str(b), str(a)], tmp_path) == merged
    assert merged.stat().st_mtime_ns == written


def test_training_and_indexed_consensus_center_on_known_summits(tmp_path: Path):
    from cerberus.samplers import PeakSampler
    from tools._tracks_cli import merge_peaks

    a, b, c = tmp_path / "a.narrowPeak", tmp_path / "b.bed.gz", tmp_path / "c.bed"
    a.write_text(
        "chr1\t1000\t1800\tA\t30\t.\t4\t7\t1\t20\n"
        "chr1\t1100\t1900\tB\t90\t.\t3\t2\t5\t-1\n"
    )
    with gzip.open(b, "wt") as handle:
        handle.write("chr1\t1020\t1500\tC\t10\t.\t2\t4\t3\t20\n")
    c.write_text(
        "chr1\t900\t1300\nchr1\t2100\t2300\tD\t0\t+\t2100\t2300\t0\t1\t200\t0\n"
    )
    paths = [a, b, c]
    merged = prepare_peaks(None, list(map(str, paths)), tmp_path)
    assert merged.name.endswith(".narrowPeak.bed")
    rows = [row.split("\t") for row in merged.read_text().splitlines()]
    # Median of coordinates 1020 and 1040, relative to the merged start 900.
    assert rows[0] == [
        "chr1",
        "900",
        "1900",
        ".",
        "90",
        ".",
        "4.0",
        "7.0",
        "5.0",
        "130",
    ]
    assert rows[1][-1] == "-1"
    sampler = PeakSampler(
        merged, tmp_path / "unused.fa", {"chr1": 3000}, 100, background_ratio=0
    )
    assert [(iv.start, iv.end) for iv in sampler.positives] == [
        (980, 1080),
        (2150, 2250),
    ]

    pytest.importorskip("pysam")
    indexed = merge_peaks(paths, tmp_path, out_name="bulk_merge")
    assert Path(str(indexed) + ".tbi").is_file()
    with gzip.open(indexed, "rt") as handle:
        assert handle.read() == merged.read_text()


def test_shared_bed_bypasses_merging(tmp_path: Path):
    bed = tmp_path / "shared.bed"
    bed.write_text("chr1\t0\t20\nchr1\t5\t10\n")
    assert prepare_peaks(str(bed), ["missing.bed"], tmp_path / "out") == bed
    assert not (tmp_path / "out").exists()


@pytest.mark.integration
def test_prepared_inputs_survive_exit_and_keep_previous_consensus(tmp_path: Path):
    from cerberus.experiment import load_experiment
    from tools.prepare_multitask import main

    spec = tmp_path / "spec.json"
    bed_a, bed_b = tmp_path / "a.bed", tmp_path / "b.bed"
    bed_a.write_text("chr1\t1\t10")
    bed_b.write_text("chr1\t2\t11\n")
    spec.write_text(
        json.dumps(
            {
                "A B": {"bigwig": "a.bw", "peaks": str(bed_a)},
                "A0": {"bigwig": "b.bw", "peaks": str(bed_b)},
            }
        )
    )
    out = tmp_path / "run" / "tracks.yaml"
    args = ["--targets-json", str(spec), "--output", str(out)]
    main(args)
    fragment = load_experiment([out])
    assert list(fragment["data_config"]["targets"]) == ["A0", "A_B"]
    original = Path(fragment["sampler_config"]["sampler_args"]["intervals_path"])
    bed_b.write_text("chr1\t9\t23\n")
    main(args)
    assert original.read_text() == "chr1\t1\t11\n"
    changed = Path(
        load_experiment([out])["sampler_config"]["sampler_args"]["intervals_path"]
    )
    assert changed != original and changed.read_text() == "chr1\t1\t23\n"
