"""Tests for the scATAC pseudobulk normaliser's math helpers.

Pins the Gini calculation, the constitutive-anchor fit, and the
argument-parser contract in isolation.  The training-fold peak filter and
the ``target_scale`` record are checked end to end on three-chromosome
BigWigs written by the tests.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pybigtools
import pytest
import yaml
from pytest import MonkeyPatch

from cerberus.config import DataConfig, GenomeConfig
from cerberus.experiment import load_experiment

_TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from tools.scatac_normalize_pseudobulk import (  # noqa: E402
    AnchorSet,
    PeakRegion,
    _fit_constitutive_weights,
    _gini_per_peak,
    _parse_args,
    _training_peak_mask,
    _write_data_config,
    main,
)

# ---------------------------------------------------------------------------
# Gini coefficient (per-peak accessibility-distribution dispersion)
# ---------------------------------------------------------------------------


def test_gini_per_peak_zero_for_uniform_rows():
    """A row with equal values across all groups has Gini == 0 (perfectly
    even distribution); the constitutive-anchor heuristic uses this."""
    matrix = np.full((4, 5), 2.0)
    gini = _gini_per_peak(matrix)
    assert gini.shape == (4,)
    assert np.allclose(gini, 0.0)


def test_gini_per_peak_max_for_single_nonzero_group():
    """A row where one group carries all signal has Gini approaching
    (n-1)/n; for 5 groups that's 0.8."""
    matrix = np.zeros((1, 5))
    matrix[0, 2] = 10.0
    gini = _gini_per_peak(matrix)
    assert gini.shape == (1,)
    assert gini[0] == pytest_approx(0.8)


def test_gini_per_peak_handles_all_zero_rows():
    """Rows with no signal should not divide-by-zero; Gini is 0 there."""
    matrix = np.zeros((2, 4))
    matrix[1, 0] = 1.0
    gini = _gini_per_peak(matrix)
    assert gini[0] == pytest_approx(0.0)
    assert gini[1] > 0


def test_gini_per_peak_negative_inputs_are_clipped_to_zero():
    """Negative bin signals (numerical artefacts) are clipped before Gini
    so they don't blow up the sum; row stays effectively zero."""
    matrix = np.array([[-1.0, -2.0, -0.5]])
    gini = _gini_per_peak(matrix)
    assert gini[0] == pytest_approx(0.0)


def test_gini_per_peak_rejects_non_2d():
    import pytest
    with pytest.raises(ValueError, match="2D matrix"):
        _gini_per_peak(np.array([1.0, 2.0]))


# ---------------------------------------------------------------------------
# Constitutive-anchor fitting (CREsted-style baseline rescaling)
# ---------------------------------------------------------------------------


def test_fit_constitutive_weights_returns_reference_unity_when_max_strategy():
    """With reference_strategy='max', the group with the highest anchor mean
    gets weight==1.0; other groups get weight = max/group_mean (>=1)."""
    # Three groups, four peaks.  Group 0 dominates: anchor means are 10, 5, 5
    # -- so group 0 is the reference at weight 1.0; groups 1 and 2 rescale 2x.
    cpm_matrix = np.array(
        [
            [10.0, 5.0, 5.0],
            [10.0, 5.0, 5.0],
            [10.0, 5.0, 5.0],
            [10.0, 5.0, 5.0],
        ]
    )
    (weights, means, peak_gini, anchors, fallback, gini_threshold) = (
        _fit_constitutive_weights(
            cpm_matrix,
            groups=["a", "b", "c"],
            top_k_percent=1.0,             # use all peaks as anchor candidates
            peak_threshold=0.0,
            gini_std_threshold=10.0,       # don't filter by Gini
            min_anchor_peaks=1,
            allow_anchor_fallback=True,
            reference_strategy="max",
            max_baseline_weight=None,
        )
    )
    assert all(a.size > 0 for a in anchors)
    assert weights[0] == pytest_approx(1.0)
    assert weights[1] == pytest_approx(2.0)
    assert weights[2] == pytest_approx(2.0)
    # Means are recoverable and the Gini per-peak vector has the right shape.
    assert means[0] == pytest_approx(10.0)
    assert peak_gini.shape == (4,)


def test_fit_constitutive_weights_caps_baseline_weight_when_requested():
    """``max_baseline_weight`` caps per-group rescaling; otherwise a very
    sparse cell-type could be rescaled by a huge factor."""
    cpm_matrix = np.array([[10.0, 0.1], [10.0, 0.1], [10.0, 0.1]])
    (weights, _means, _gini, _anchors, _fallback, _thr) = _fit_constitutive_weights(
        cpm_matrix,
        groups=["dominant", "sparse"],
        top_k_percent=1.0,
        peak_threshold=0.0,
        gini_std_threshold=10.0,
        min_anchor_peaks=1,
        allow_anchor_fallback=True,
        reference_strategy="max",
        max_baseline_weight=10.0,
    )
    # Uncapped would be 100x; cap should pull it to 10.
    assert weights[1] == pytest_approx(10.0)


# Four peaks, three groups.  With top_k_percent=0.5 each group keeps its two
# strongest peaks: a -> {0, 1}, b -> {0, 2}, c -> {0, 2}.  Only peak 0 is a top
# peak in every group.
_ANCHOR_SET_MATRIX = np.array(
    [
        [10.0, 5.0, 20.0],
        [8.0, 1.0, 12.0],
        [2.0, 4.0, 15.0],
        [6.0, 3.0, 1.0],
    ]
)


def _fit_anchor_set_matrix(min_anchor_peaks: int, anchor_set: AnchorSet = "per-group"):
    return _fit_constitutive_weights(
        _ANCHOR_SET_MATRIX,
        groups=["a", "b", "c"],
        top_k_percent=0.5,
        peak_threshold=0.0,
        gini_std_threshold=-10.0,  # cutoff above every Gini: keep all peaks
        min_anchor_peaks=min_anchor_peaks,
        allow_anchor_fallback=True,
        reference_strategy="max",
        max_baseline_weight=None,
        anchor_set=anchor_set,
    )


def test_fit_constitutive_weights_per_group_averages_own_anchors():
    """Default per-group rule (CREsted): each group averages its own top peaks."""
    weights, means, _gini, anchors, _fallback, _thr = _fit_anchor_set_matrix(1)
    assert [a.tolist() for a in anchors] == [[0, 1], [0, 2], [0, 2]]
    assert means.tolist() == pytest_approx([9.0, 4.5, 17.5])
    assert weights.tolist() == pytest_approx([17.5 / 9.0, 17.5 / 4.5, 1.0])


def test_fit_constitutive_weights_shared_uses_common_anchors():
    """anchor_set='shared' averages every group over the peaks that are
    anchors in all groups, so weights are ratios on the same regions."""
    weights, means, _gini, anchors, _fallback, _thr = _fit_anchor_set_matrix(1, "shared")
    assert [a.tolist() for a in anchors] == [[0], [0], [0]]
    assert means.tolist() == pytest_approx([10.0, 5.0, 20.0])
    assert weights.tolist() == pytest_approx([2.0, 4.0, 1.0])


def test_fit_constitutive_weights_shared_requires_min_anchor_peaks():
    """Too few shared anchors is an error (no fallback for the shared set),
    even when every group alone has enough anchors."""
    import pytest
    with pytest.raises(ValueError, match="anchors in every group"):
        _fit_anchor_set_matrix(2, "shared")


def test_fit_constitutive_weights_rejects_unknown_anchor_set():
    import pytest
    with pytest.raises(ValueError, match="Unsupported anchor set"):
        _fit_anchor_set_matrix(1, "union")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Training-fold peaks and target_scale (end to end on small BigWigs)
# ---------------------------------------------------------------------------

# chrom_partition with k=3 puts chr1 in fold 0 (test), chr2 in fold 1 (val)
# and chr3 in fold 2 (training).
_CHROMS = {"chr1": 3000, "chr2": 2000, "chr3": 1000}
_PEAKS = [("chr1", 100, 200), ("chr2", 100, 200), ("chr3", 100, 200), ("chr3", 300, 400)]


def _write_inputs(tmp_path: Path, *, redistribute: bool = False) -> tuple[Path, Path]:
    """Two groups whose held-out peaks would reverse the weights if used.

    Training peaks (chr3): a = 2 per base, b = 1 per base.  Held-out peaks
    (chr1, chr2): a = 1 per base, b = 10 per base.
    """
    pseudobulk = tmp_path / "pseudobulk"
    pseudobulk.mkdir()
    per_base = {"a": {"chr1": 1.0, "chr2": 1.0, "chr3": 2.0}, "b": {"chr1": 10.0, "chr2": 10.0, "chr3": 1.0}}
    for group, values in per_base.items():
        records = [(chrom, start, end, values[chrom]) for chrom, start, end in _PEAKS]
        if redistribute and group == "b":
            # Move part of a held-out peak outside the peak set on the same
            # chromosome. Both the global library size and training track stay fixed.
            records[:1] = [("chr1", 100, 200, 2.0), ("chr1", 600, 700, 8.0)]
        bw = pybigtools.open(str(pseudobulk / f"{group}.bw"), "w")  # type: ignore[attr-defined]
        bw.write(_CHROMS, iter(records))
    peaks = tmp_path / "peaks.bed"
    peaks.write_text("".join(f"{c}\t{s}\t{e}\n" for c, s, e in _PEAKS))
    return pseudobulk, peaks


def _normalize(
    tmp_path: Path, *extra: str, redistribute: bool = False
) -> tuple[dict[str, dict[str, str]], dict]:
    _write_inputs(tmp_path, redistribute=redistribute)
    out = tmp_path / "out"
    main(_normalization_args(tmp_path, *extra))
    with (out / "normalization_summary.tsv").open() as handle:
        summary = {row["group"]: row for row in csv.DictReader(handle, delimiter="\t")}
    metadata = json.loads((out / "normalization_metadata.json").read_text())
    return summary, metadata


def _normalization_args(tmp_path: Path, *extra: str) -> list[str]:
    pseudobulk, peaks, out = (
        tmp_path / "pseudobulk",
        tmp_path / "peaks.bed",
        tmp_path / "out",
    )
    return [
        str(pseudobulk),
        str(out),
        "--peaks",
        str(peaks),
        "--library-size-source",
        "bigwig-sum",
        "--target-region-width",
        "0",
        "--top-k-percent",
        "1.0",
        "--gini-std-threshold",
        "-10",
        "--min-anchor-peaks",
        "1",
        "--no-copy-peaks",
        *extra,
    ]


def test_training_peak_mask_chrom_partition():
    regions = [
        PeakRegion(index=i, chrom=c, start=s, end=e, score_start=s, score_end=e)
        for i, (c, s, e) in enumerate(_PEAKS)
    ]
    mask = _training_peak_mask(
        regions, dict(_CHROMS), "chrom_partition", {"k": 3, "test_fold": 0, "val_fold": 1}
    )
    assert mask.tolist() == [False, False, True, True]


def test_training_peak_mask_bed_partition_drops_unowned_peaks(tmp_path: Path):
    """Region-level folds: a peak outside every fold region is not training."""
    fold_bed = tmp_path / "folds.bed"
    fold_bed.write_text("chr1\t0\t3000\tfold0\nchr2\t0\t2000\tfold1\nchr3\t0\t250\tfold2\n")
    regions = [
        PeakRegion(index=i, chrom=c, start=s, end=e, score_start=s, score_end=e)
        for i, (c, s, e) in enumerate(_PEAKS)
    ]
    mask = _training_peak_mask(
        regions, dict(_CHROMS), "bed_partition",
        {"k": 3, "path": str(fold_bed), "test_fold": 0, "val_fold": 1},
    )
    # chr3:300-400 lies outside the fold2 region (chr3:0-250).
    assert mask.tolist() == [False, False, True, False]


@pytest.mark.integration
def test_main_fits_weights_on_training_folds_only(tmp_path: Path):
    """Default --fit-peaks train: only chr3 peaks set the weights, so the two
    groups' training peaks end at the same height."""
    summary, metadata = _normalize(tmp_path, "--num-folds", "3")
    assert metadata["fit_peaks"] == "train"
    assert metadata["n_peaks"] == 4
    assert metadata["n_fit_peaks"] == 2
    assert (metadata["fold_type"], metadata["val_fold"], metadata["test_fold"]) == (
        "chrom_partition", 1, 0,
    )
    # Library sizes: a = 600, b = 2200.  CPM anchor means on chr3: a = 200e6/600,
    # b = 100e6/2200, so b is scaled up to a.
    assert float(summary["a"]["baseline_weight"]) == pytest_approx(1.0)
    assert float(summary["b"]["baseline_weight"]) == pytest_approx(22.0 / 3.0)
    assert float(summary["b"]["final_scale"]) / float(summary["a"]["final_scale"]) == pytest_approx(2.0)
    assert int(summary["a"]["anchor_peaks"]) == 2
    # Tracks stay on the CPM scale; the count-scale multiplier is recorded.
    assert metadata["target_scale"] == pytest_approx((600 + 2200) / 2 / 1e6)
    out_a = pybigtools.open(str(tmp_path / "out" / "a.bw"))  # type: ignore[attr-defined]
    out_b = pybigtools.open(str(tmp_path / "out" / "b.bw"))  # type: ignore[attr-defined]
    assert float(out_a.values("chr3", 100, 101)[0]) == pytest_approx(2.0 * 1e6 / 600, rel=1e-5)
    assert float(out_b.values("chr3", 100, 101)[0]) == pytest_approx(2.0 * 1e6 / 600, rel=1e-5)


@pytest.mark.integration
@pytest.mark.parametrize("fit", ["train", "all"])
def test_held_out_signal_cannot_change_training_fit(tmp_path: Path, fit: str):
    args = ("--num-folds", "3", "--fit-peaks", fit)
    before, after = tmp_path / "baseline", tmp_path / "perturbed"
    before.mkdir()
    after.mkdir()
    original, base = _normalize(before, *args)
    changed, perturbed = _normalize(after, *args, redistribute=True)
    assert base["target_scale"] == pytest.approx(perturbed["target_scale"])
    for group in ("a", "b"):
        assert original[group]["library_size"] == changed[group]["library_size"]
    weight = float(changed["b"]["baseline_weight"])
    baseline = float(original["b"]["baseline_weight"])
    if fit == "train":
        assert weight == pytest.approx(baseline)
        assert weight == pytest.approx(22.0 / 3.0)
    else:
        # Positive control. Fitting on every peak must see the perturbation.
        assert weight != pytest.approx(baseline)


@pytest.mark.integration
def test_main_fit_peaks_all_uses_held_out_peaks(tmp_path: Path):
    """--fit-peaks all restores the fit on every peak.  Here all signal lies in
    the four peaks, so both groups have the same CPM anchor mean and b is no
    longer scaled up by 22/3 as in the training-only fit."""
    summary, metadata = _normalize(tmp_path, "--num-folds", "3", "--fit-peaks", "all")
    assert metadata["fit_peaks"] == "all"
    assert metadata["n_fit_peaks"] == 4
    assert metadata["fold_type"] is None
    assert float(summary["a"]["baseline_weight"]) == pytest_approx(1.0)
    assert float(summary["b"]["baseline_weight"]) == pytest_approx(1.0)
    assert float(summary["b"]["final_scale"]) / float(summary["a"]["final_scale"]) == pytest_approx(600 / 2200)


@pytest.mark.integration
def test_main_writes_specific_peaks(tmp_path: Path):
    """--specific-gini-std: Gini of the normalized heights, cutoff fitted on
    the training peaks.  After normalization the two chr3 training peaks are
    equal in both groups (Gini 0), so the cutoff is 0 and only the held-out
    peaks, where b is 20 times a, are specific."""
    _summary, metadata = _normalize(tmp_path, "--num-folds", "3", "--specific-gini-std", "1.0")
    rows = [line.split("\t") for line in (tmp_path / "out" / "specific_peaks.bed").read_text().splitlines()]
    assert [(r[0], int(r[1]), int(r[2])) for r in rows] == [("chr1", 100, 200), ("chr2", 100, 200)]
    # Two groups with values 1 and 20: Gini = (20 - 1) / (2 * 21).
    assert float(rows[0][3]) == pytest_approx(19 / 42, rel=1e-4)
    assert metadata["n_specific_peaks"] == 2
    assert metadata["specific_gini_threshold"] == pytest_approx(0.0, rel=1e-9) or metadata["specific_gini_threshold"] < 1e-9
    assert metadata["specific_gini_std"] == 1.0


@pytest.mark.integration
def test_main_writes_no_specific_peaks_by_default(tmp_path: Path):
    _summary, metadata = _normalize(tmp_path, "--num-folds", "3")
    assert not (tmp_path / "out" / "specific_peaks.bed").exists()
    assert metadata["n_specific_peaks"] is None


@pytest.mark.integration
def test_main_reports_no_target_scale_for_cpm_inputs(tmp_path: Path):
    _summary, metadata = _normalize(tmp_path, "--num-folds", "3", "--input-scale", "cpm")
    assert metadata["target_scale"] is None
    # The hand-off leaves the configured target_scale unchanged.
    fragment = load_experiment([tmp_path / "out" / "data_config.yaml"])
    assert set(fragment["data_config"]) == {"targets", "target_fit", "target_fit_id"}


# ---------------------------------------------------------------------------
# data_config.yaml: the hand-off to training
# ---------------------------------------------------------------------------

# The data_config of a protocol file that leaves the tracks to the normalization.
_PROTOCOL_DATA_CONFIG = {
    "inputs": {},
    "input_len": 256,
    "output_len": 128,
    "max_jitter": 0,
    "output_bin_size": 1,
    "encoding": "ACGT",
    "log_transform": False,
    "reverse_complement": False,
    "use_sequence": True,
    "target_scale": 1.0,
}


@pytest.mark.integration
def test_main_writes_the_data_config_fragment(tmp_path: Path):
    """The tracks and the count scale reach training as a configuration file: laid over a
    protocol file, the fragment fills ``data_config.targets`` and replaces ``target_scale``."""
    _summary, metadata = _normalize(tmp_path, "--num-folds", "3")
    out = tmp_path / "out"
    fragment = out / "data_config.yaml"
    assert load_experiment([fragment])["data_config"] == {
        "targets": {
            "a": str((out / "a.bw").resolve()),
            "b": str((out / "b.bw").resolve()),
        },
        "target_scale": metadata["target_scale"],
        "target_fit": str((out / "normalization_metadata.json").resolve()),
        "target_fit_id": metadata["fit_id"],
    }
    assert fragment.read_text().startswith("# Written by tools/scatac_normalize_pseudobulk.py")

    protocol = tmp_path / "protocol.yaml"
    protocol.write_text(yaml.safe_dump({"data_config": _PROTOCOL_DATA_CONFIG}))
    data_config = DataConfig.model_validate(
        load_experiment([protocol, fragment])["data_config"]
    )
    assert sorted(data_config.targets) == ["a", "b"]
    assert data_config.targets["a"] == (out / "a.bw").resolve()
    assert data_config.target_scale == pytest_approx((600 + 2200) / 2 / 1e6)
    assert data_config.input_len == 256  # the rest of the protocol is kept


@pytest.mark.integration
def test_main_adds_the_fragment_to_existing_outputs(tmp_path: Path):
    """Outputs of an earlier version have no fragment. Running the same command again
    writes it from the record, without touching the tracks."""
    _normalize(tmp_path, "--num-folds", "3")
    out = tmp_path / "out"
    fragment, track = out / "data_config.yaml", out / "a.bw"
    written, track_time = fragment.read_text(), track.stat().st_mtime_ns
    fragment.unlink()
    main(_normalization_args(tmp_path, "--num-folds", "3"))
    assert fragment.read_text() == written
    assert track.stat().st_mtime_ns == track_time


def test_data_config_fragment_keeps_group_names_as_strings(tmp_path: Path):
    """Cluster ids and names that YAML would read as numbers or booleans stay task names."""
    groups = ["0", "10", "1e5", "no", "B cell"]
    path = _write_data_config(tmp_path, groups, 2.5, "example-fit")
    data_config = load_experiment([path])["data_config"]
    assert sorted(data_config["targets"]) == sorted(groups)
    assert data_config["targets"]["1e5"] == str((tmp_path / "1e5.bw").resolve())
    assert data_config["target_scale"] == 2.5


# ---------------------------------------------------------------------------
# Argument parser smoke
# ---------------------------------------------------------------------------


def test_parse_args_requires_positional_dirs():
    import pytest
    with pytest.raises(SystemExit):
        _parse_args([])  # missing positional pseudobulk_dir + output_dir


def test_parse_args_defaults_round_trip(tmp_path: Path):
    """Round-trip with the minimum positional args; defaults match docs."""
    args = _parse_args([str(tmp_path / "pseudobulk"), str(tmp_path / "out")])
    assert args.input_scale == "raw"
    assert args.reference_strategy == "max"
    assert args.signal_stat == "sum"
    assert args.top_k_percent == 0.01
    assert args.gini_std_threshold == 1.0
    assert args.anchor_set == "per-group"
    # Fold defaults match the train_* tools.
    assert args.fit_peaks == "train"
    assert (args.fold_type, args.num_folds, args.val_fold, args.test_fold) == (
        "chrom_partition", 5, 1, 0,
    )
    assert args.species == "human"


def test_parse_args_accepts_shared_anchor_set(tmp_path: Path):
    args = _parse_args(
        [str(tmp_path / "pseudobulk"), str(tmp_path / "out"), "--anchor-set", "shared"]
    )
    assert args.anchor_set == "shared"


# Tiny helper to avoid importing pytest at module top (some envs make pytest
# importorskip-style; we already import it in the test bodies that need it).
def pytest_approx(value, rel=1e-6):
    import pytest as _pytest
    return _pytest.approx(value, rel=rel)


def pytest_raises(exc: type[BaseException], match: str):
    import pytest as _pytest
    return _pytest.raises(exc, match=match)


@pytest.mark.integration
def test_cache_rejects_changed_split_and_input(tmp_path: Path):
    _normalize(tmp_path, "--num-folds", "3")
    args = _normalization_args(tmp_path, "--num-folds", "3")
    with pytest_raises(ValueError, match="--overwrite"):
        main([*args, "--test-fold", "2"])
    with (tmp_path / "peaks.bed").open("a") as handle:
        handle.write("chr3\t500\t650\n")
    with pytest_raises(ValueError, match="--overwrite"):
        main(args)
    meta = json.loads((tmp_path / "out/normalization_metadata.json").read_text())
    assert meta["test_fold"] == 0


@pytest.mark.integration
def test_all_peak_fit_is_independent_of_folds(tmp_path: Path):
    _normalize(tmp_path, "--fit-peaks", "all")
    out = tmp_path / "out"
    before = (out / "a.bw").stat().st_mtime_ns
    main(_normalization_args(tmp_path, "--fit-peaks", "all", "--test-fold", "2"))
    assert (out / "a.bw").stat().st_mtime_ns == before
    data = load_experiment([out / "data_config.yaml"])["data_config"]
    assert Path(data["target_fit"]) == out / "normalization_metadata.json"


@pytest.mark.integration
def test_cpm_reuses_fit_and_refreshes_requested_files(
    tmp_path: Path, monkeypatch: MonkeyPatch
):
    from tools import scatac_normalize_pseudobulk as normalize

    args = _normalization_args(
        tmp_path, "--input-scale", "cpm", "--num-folds", "3", "--copy-peaks"
    )
    _normalize(
        tmp_path,
        "--input-scale",
        "cpm",
        "--num-folds",
        "3",
        "--no-write-targets-json",
        "--no-copy-peaks",
    )
    out = tmp_path / "out"
    original = (out / "a.bw").stat().st_mtime_ns

    def unexpected(*args: object, **kwargs: object):
        raise AssertionError("A cache hit must not extract, fit or rewrite tracks")

    for operation in (
        "_extract_peak_matrix",
        "_fit_constitutive_weights",
        "_write_scaled_bigwig",
    ):
        monkeypatch.setattr(normalize, operation, unexpected)
    source = tmp_path / "pseudobulk"
    (source / "group_summary.tsv").write_text("unused\n")
    bed = source / "a.bed"
    bed.write_text("chr1\t101\t200\n")
    main(
        [
            *args,
            "--library-size-source",
            "auto",
            "--groups",
            "a",
            "b",
            "--group-column",
            "unused",
            "--fold-bed",
            "ignored.bed",
        ]
    )
    assert (out / "a.bed").read_text() == bed.read_text()
    assert json.loads((out / "targets.json").read_text())["a"]["peaks"] == str(
        out / "a.bed"
    )
    bed.write_text("chr1\t1000\t2000\n")
    main([*args, "--library-size-source", "summary", "--group-summary", "missing.tsv"])
    assert (out / "a.bed").read_text() == bed.read_text()
    main([*args, "--no-copy-peaks"])
    assert json.loads((out / "targets.json").read_text())["a"]["peaks"] == str(bed)
    assert (out / "a.bw").stat().st_mtime_ns == original


@pytest.mark.integration
def test_raw_cache_tracks_only_active_summary_and_fit_arguments(tmp_path: Path):
    source, _ = _write_inputs(tmp_path)
    args = _normalization_args(
        tmp_path, "--library-size-source", "auto", "--num-folds", "3"
    )
    summary = source / "group_summary.tsv"
    summary.write_text("group\tatac_fragments\na\t600\nb\t2200\n")
    main(args)
    main([*args, "--group-summary", str(summary)])
    for flag, value in (
        ("--group-column", "cell"),
        ("--top-k-percent", "0.5"),
        ("--library-size-source", "bigwig-sum"),
    ):
        with pytest_raises(ValueError, match="--overwrite"):
            main([*args, flag, value])
    summary.write_text("group\tatac_fragments\na\t1000\nb\t2200\n")
    with pytest_raises(ValueError, match="--overwrite"):
        main(args)


@pytest.mark.integration
def test_cache_rejects_changed_fold_bed_at_same_path(tmp_path: Path):
    bed = tmp_path / "folds.bed"
    bed.write_text("chr1\t0\t3000\t0\nchr2\t0\t2000\t1\nchr3\t0\t1000\t2\n")
    flags = ("--num-folds", "3", "--fold-type", "bed_partition", "--fold-bed", str(bed))
    _, meta = _normalize(tmp_path, *flags)
    genome = GenomeConfig.model_construct(
        chrom_sizes=_CHROMS,
        fold_type="bed_partition",
        fold_args={"k": 3, "path": str(bed)},
    )
    data = DataConfig.model_validate(
        {
            **_PROTOCOL_DATA_CONFIG,
            **load_experiment([tmp_path / "out/data_config.yaml"])["data_config"],
        }
    )
    split = (meta["test_fold"], meta["val_fold"])
    data.validate_target_fit(genome, split)
    bed.write_text("chr1\t0\t3000\t2\nchr2\t0\t2000\t1\nchr3\t0\t900\t0\n")
    with pytest_raises(ValueError, match="partition_fingerprint"):
        data.validate_target_fit(genome, split)
    with pytest_raises(ValueError, match="--overwrite"):
        main(_normalization_args(tmp_path, *flags))


@pytest.mark.integration
def test_chrom_partition_fit_binds_chromosome_members_and_lengths(tmp_path: Path):
    _, meta = _normalize(tmp_path, "--num-folds", "3")
    genome = GenomeConfig.model_construct(
        chrom_sizes=_CHROMS, fold_type="chrom_partition", fold_args={"k": 3}
    )
    data = DataConfig.model_validate(
        {
            **_PROTOCOL_DATA_CONFIG,
            **load_experiment([tmp_path / "out/data_config.yaml"])["data_config"],
        }
    )
    split = (meta["test_fold"], meta["val_fold"])
    data.validate_target_fit(genome, split)
    for sizes in ({**_CHROMS, "chr2": 4000}, {**_CHROMS, "chr4": 2500}):
        with pytest_raises(ValueError, match="partition_fingerprint"):
            data.validate_target_fit(
                genome.model_copy(update={"chrom_sizes": sizes}), split
            )


@pytest.mark.integration
@pytest.mark.parametrize("fit", ["train", "all"])
def test_normalized_json_preserves_scale_and_split(tmp_path: Path, fit: str):
    from tools._multitask_inputs import prepare_targets
    from tools.prepare_multitask import main as prepare

    _normalize(tmp_path, "--num-folds", "3", "--fit-peaks", fit)
    out = tmp_path / "out"
    spec = out / "targets.json"
    peaks = str(tmp_path / "peaks.bed")
    fragment = tmp_path / "inputs.yaml"
    expected = load_experiment([out / "data_config.yaml"])["data_config"]
    assert expected["target_scale"] == pytest.approx(0.0014)
    # Both the original JSON alongside its metadata and a copied linked JSON work.
    copied = tmp_path / "copy.json"
    copied.write_bytes(spec.read_bytes())
    entries = json.loads(spec.read_text())
    for entry in entries.values():
        del entry["data_config"]
    spec.write_text(json.dumps(entries))
    for source in (spec, copied):
        prepare(
            ["--targets-json", str(source), "--peaks", peaks, "--output", str(fragment)]
        )
        data = load_experiment([fragment])["data_config"]
        assert data == expected == prepare_targets(source, peaks, tmp_path)[0]
    config = DataConfig.model_validate({**_PROTOCOL_DATA_CONFIG, **expected})
    genome = GenomeConfig.model_construct(
        chrom_sizes=_CHROMS, fold_type="chrom_partition", fold_args={"k": 3}
    )
    config.validate_target_fit(genome, (0, 1))
    subset = config.model_copy(update={"targets": {"a": config.targets["a"]}})
    subset.validate_target_fit(genome, (0, 1))
    for targets in ({"a": config.targets["b"]}, {"a": tmp_path / "a.bw"}):
        with pytest.raises(ValueError, match="Target tracks do not match"):
            config.model_copy(update={"targets": targets}).validate_target_fit(
                genome, (0, 1)
            )
    if fit == "train":
        with pytest.raises(ValueError, match="test_fold"):
            config.validate_target_fit(genome, (2, 1))
        with pytest.raises(ValueError, match="run.multi"):
            config.validate_target_fit(genome, None)
    else:
        config.validate_target_fit(genome, None)
    entries["a"]["bigwig"] = entries["b"]["bigwig"]
    spec.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="do not match"):
        prepare_targets(spec, peaks, tmp_path)


@pytest.mark.integration
def test_normalized_json_accepts_sanitized_group_names_once(tmp_path: Path):
    from tools._multitask_inputs import load_targets_json

    source, _ = _write_inputs(tmp_path)
    (source / "a.bw").rename(source / "cell A.bw")
    main(_normalization_args(tmp_path, "--fit-peaks", "all"))
    tracks, _ = load_targets_json(tmp_path / "out/targets.json")
    data = DataConfig.model_validate({**_PROTOCOL_DATA_CONFIG, **tracks})
    assert set(data.targets) == {"cell_A", "b"}
    genome = GenomeConfig.model_construct()
    data.validate_target_fit(genome, None)
    duplicated = {**data.targets, "cell A": data.targets["cell_A"]}
    with pytest.raises(ValueError, match="Target tracks do not match"):
        data.model_copy(update={"targets": duplicated}).validate_target_fit(
            genome, None
        )


@pytest.mark.integration
@pytest.mark.parametrize("fit", ["all", "train"])
def test_interrupted_overwrite_cannot_reuse_old_fit(
    tmp_path: Path, monkeypatch: MonkeyPatch, fit: str
):
    from tools import scatac_normalize_pseudobulk as normal
    from tools._multitask_inputs import prepare_targets

    _write_inputs(tmp_path)
    args = _normalization_args(tmp_path, "--num-folds", "3", "--fit-peaks", fit)
    main(args)
    out = tmp_path / "out"
    fragment = out / "data_config.yaml"
    metadata = out / "normalization_metadata.json"
    cached = DataConfig.model_validate(
        {**_PROTOCOL_DATA_CONFIG, **load_experiment([fragment])["data_config"]}
    )
    original = normal._write_scaled_bigwig

    def stop_after_write(*a: Any, **kw: Any) -> None:
        assert not metadata.exists() and not fragment.exists()
        original(*a, **kw)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(normal, "_write_scaled_bigwig", stop_after_write)
        with pytest.raises(InterruptedError):
            main([*args, "--overwrite", "--input-scale", "cpm"])
    with pytest.raises(ValueError, match="Incomplete normalization"):
        cached.validate_target_fit(GenomeConfig.model_construct(), None)
    with pytest.raises(ValueError, match="Incomplete normalization"):
        main(args)
    with pytest.raises(ValueError, match="Incomplete normalization"):
        prepare_targets(out / "targets.json", str(tmp_path / "peaks.bed"), tmp_path)
    main([*args, "--overwrite"])
    stamp = (out / "a.bw").stat().st_mtime_ns
    main(args)
    assert (out / "a.bw").stat().st_mtime_ns == stamp
    assert json.loads(metadata.read_text())["input_scale"] == "raw"


@pytest.mark.integration
def test_specific_peak_summits_and_missing_or_empty_cache(tmp_path: Path):
    from cerberus.samplers import IntervalSampler

    _, peaks = _write_inputs(tmp_path)
    calls = tmp_path / "all.narrowPeak"
    calls.write_text(
        "".join(
            f"{row}\t.\t20\t.\t1\t2\t3\t{offset}\n"
            for row, offset in zip(
                peaks.read_text().splitlines(), [10, -1, 10, 10], strict=True
            )
        )
    )
    args = _normalization_args(
        tmp_path, "--num-folds", "3", "--peaks", str(calls), "--specific-gini-std", "1"
    )
    main(args)
    selected = tmp_path / "out/specific_peaks.bed"
    rows = [line.split() for line in selected.read_text().splitlines()]
    assert [r[9] for r in rows] == ["10", "-1"]
    assert float(rows[0][3]) == pytest.approx(19 / 42, rel=1e-4)
    for source in (calls, selected):
        sampler = IntervalSampler(source, _CHROMS, 20)
        assert [sampler[i].start for i in (0, 1)] == [100, 140]
    selected.unlink()
    with pytest.raises(ValueError, match="specific_peaks"):
        main(args)
    empty = [*args, "--fit-peaks", "all", "--specific-gini-std", "100"]
    main([*empty, "--overwrite"])
    assert selected.read_bytes() == b""
    main(empty)


@pytest.mark.integration
@pytest.mark.parametrize("initial_fit", ["train", "all"])
def test_overwrite_invalidates_copied_and_prepared_fragments(
    tmp_path: Path, initial_fit: str
):
    from tools.prepare_multitask import main as prepare

    source, peaks = _write_inputs(tmp_path)
    if initial_fit == "train":
        (source / "c.bw").write_bytes((source / "a.bw").read_bytes())
    sizes = source / "group_summary.tsv"
    sizes.write_text("group\tatac_fragments\na\t600\nb\t2200\nc\t1400\n")
    args = _normalization_args(
        tmp_path, "--library-size-source", "summary", "--num-folds", "3"
    )
    main([*args, "--fit-peaks", initial_fit])
    out = tmp_path / "out"
    current = out / "data_config.yaml"
    copy = tmp_path / "copy.yaml"
    copy.write_bytes(current.read_bytes())
    prepared = tmp_path / "prepared.yaml"
    argv = [
        "--targets-json",
        str(out / "targets.json"),
        "--peaks",
        str(peaks),
        "--output",
        str(prepared),
    ]
    prepare(argv)
    genome = GenomeConfig.model_construct(
        chrom_sizes=_CHROMS, fold_type="chrom_partition", fold_args={"k": 3}
    )

    def read(path: Path, *overrides: str) -> DataConfig:
        data = load_experiment([path], overrides)["data_config"]
        return DataConfig.model_validate({**_PROTOCOL_DATA_CONFIG, **data})

    old = read(copy)
    old.validate_target_fit(genome, (0, 1))
    assert old == read(prepared)
    assert old.target_scale == pytest.approx(0.0014)
    sizes.write_text("group\tatac_fragments\na\t2100\nb\t3300\n")
    new = [*args, "--groups", "a", "b", "--fit-peaks", "all"]
    main([*new, "--overwrite"])
    for previous in (
        read(copy),
        read(prepared),
        old.model_copy(update={"target_fit_id": None}),
    ):
        for split in ((0, 1), None):
            with pytest.raises(ValueError, match="Stale normalization"):
                previous.validate_target_fit(genome, split)

    merged = load_experiment([copy, current])["data_config"]
    combined = DataConfig.model_validate({**_PROTOCOL_DATA_CONFIG, **merged})
    if "c" in old.targets:
        with pytest.raises(ValueError, match="Target tracks do not match"):
            combined.validate_target_fit(genome, None)
    else:
        combined.validate_target_fit(genome, None)

    fresh = read(current)
    assert fresh.target_fit_id != old.target_fit_id
    assert fresh.target_scale == pytest.approx(0.0027)
    main(new)
    prepare(argv)
    assert read(current) == read(prepared) == fresh
    fresh.validate_target_fit(genome, None)
    explicit = read(current, "data_config.target_scale=0.5")
    assert explicit.target_scale == 0.5
    explicit.validate_target_fit(genome, None)


@pytest.mark.integration
def test_legacy_normalization_fragment_cannot_silently_drop_fit(tmp_path: Path):
    from tools._multitask_inputs import load_targets_json

    _normalize(tmp_path, "--num-folds", "3")
    out = tmp_path / "out"
    yaml_path = out / "data_config.yaml"
    spec = out / "targets.json"
    data = load_experiment([yaml_path])["data_config"]
    yaml_path.write_text(
        "\n".join(
            row
            for row in yaml_path.read_text().splitlines()
            if "target_fit" not in row
        )
    )
    spec.write_text(
        json.dumps({name: {"bigwig": path} for name, path in data["targets"].items()})
    )
    meta = out / "normalization_metadata.json"
    meta.write_text(
        json.dumps(
            {"fit_peaks": "train", "test_fold": 0, "val_fold": 1, "num_folds": 3}
        )
    )
    with pytest.raises(ValueError, match="Regenerate"):
        load_experiment([yaml_path])
    with pytest.raises(ValueError, match="Regenerate"):
        load_targets_json(spec)
    meta.write_text(json.dumps({"fit_peaks": "all"}))
    assert Path(load_targets_json(spec)[0]["target_fit"]) == meta
    yaml_path.write_text("data_config:\n  targets: {a: a.bw, b: b.bw}\n")
    assert "target_fit" not in load_experiment([yaml_path])["data_config"]


@pytest.mark.integration
@pytest.mark.parametrize("width", [0, 10, 1000])
def test_fit_uses_original_summit_even_when_scoring_window_moves(
    tmp_path: Path, width: int
):
    _, bed = _write_inputs(tmp_path)
    peaks = tmp_path / "calls.narrowPeak"
    peaks.write_text(
        "".join(
            f"{row}\t.\t20\t.\t1\t2\t3\t{10 if i == 0 else -1}\n"
            for i, row in enumerate(bed.read_text().splitlines())
        )
    )
    partition = tmp_path / "partition.bed"
    partition.write_text(
        "chr1\t0\t130\t0\nchr1\t130\t3000\t2\nchr2\t0\t2000\t1\nchr3\t0\t1000\t2\n"
    )
    args = _normalization_args(
        tmp_path,
        "--peaks",
        str(peaks),
        "--fold-type",
        "bed_partition",
        "--fold-bed",
        str(partition),
        "--num-folds",
        "3",
        "--target-region-width",
        str(width),
        "--specific-gini-std",
        "1",
    )
    main(args)
    out = tmp_path / "out"
    metadata = out / "normalization_metadata.json"
    meta = json.loads(metadata.read_text())
    assert meta["n_fit_peaks"] == 2
    assert "chr1" not in (out / "constitutive_anchor_peaks.tsv").read_text()
    assert "chr1" in (out / "specific_peaks.bed").read_text()
    del meta["fold_assignment"]
    metadata.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="overwrite"):
        main(args)


@pytest.mark.integration
def test_normalization_folds_follow_training(tmp_path: Path):
    _, meta = _normalize(tmp_path, "--test-fold", "1", "--num-folds", "3")
    assert (meta["test_fold"], meta["val_fold"]) == (1, 2)
    with pytest.raises(ValueError, match="test_fold=3"):
        _parse_args(
            _normalization_args(tmp_path, "--num-folds", "3", "--test-fold", "3")
        )
    with pytest.raises(ValueError, match="--fold-bed is required"):
        _parse_args(_normalization_args(tmp_path, "--fold-type", "bed_partition"))
    with pytest.raises(ValueError, match="must differ"):
        _parse_args(
            _normalization_args(tmp_path, "--test-fold", "1", "--val-fold", "1")
        )
