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

import numpy as np
import pybigtools
import pytest
import yaml

from cerberus.config import DataConfig
from cerberus.experiment import load_experiment

_TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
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


def _write_inputs(tmp_path: Path) -> tuple[Path, Path]:
    """Two groups whose held-out peaks would reverse the weights if used.

    Training peaks (chr3): a = 2 per base, b = 1 per base.  Held-out peaks
    (chr1, chr2): a = 1 per base, b = 10 per base.
    """
    pseudobulk = tmp_path / "pseudobulk"
    pseudobulk.mkdir()
    per_base = {"a": {"chr1": 1.0, "chr2": 1.0, "chr3": 2.0}, "b": {"chr1": 10.0, "chr2": 10.0, "chr3": 1.0}}
    for group, values in per_base.items():
        records = [(chrom, start, end, values[chrom]) for chrom, start, end in _PEAKS]
        bw = pybigtools.open(str(pseudobulk / f"{group}.bw"), "w")  # type: ignore[attr-defined]
        bw.write(_CHROMS, iter(records))
    peaks = tmp_path / "peaks.bed"
    peaks.write_text("".join(f"{c}\t{s}\t{e}\n" for c, s, e in _PEAKS))
    return pseudobulk, peaks


def _normalize(tmp_path: Path, *extra: str) -> tuple[dict[str, dict[str, str]], dict]:
    pseudobulk, peaks = _write_inputs(tmp_path)
    out = tmp_path / "out"
    main(
        [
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
    )
    with (out / "normalization_summary.tsv").open() as handle:
        summary = {row["group"]: row for row in csv.DictReader(handle, delimiter="\t")}
    metadata = json.loads((out / "normalization_metadata.json").read_text())
    return summary, metadata


def test_training_peak_mask_chrom_partition():
    regions = [
        PeakRegion(index=i, chrom=c, start=s, end=e, score_start=s, score_end=e)
        for i, (c, s, e) in enumerate(_PEAKS)
    ]
    # chrY is not a peak chromosome; chrM never enters the folds.
    sizes = {**_CHROMS, "chrM": 16000}
    mask = _training_peak_mask(
        regions, sizes, species="human", fold_type="chrom_partition",
        num_folds=3, fold_bed=None, val_fold=1, test_fold=0,
    )
    assert mask.tolist() == [False, False, True, True]
    with pytest_raises(ValueError, "--test-fold"):
        _training_peak_mask(
            regions, sizes, species="human", fold_type="chrom_partition",
            num_folds=3, fold_bed=None, val_fold=1, test_fold=3,
        )


def test_training_peak_mask_bed_partition_drops_unowned_peaks(tmp_path: Path):
    """Region-level folds: a peak outside every fold region is not training."""
    fold_bed = tmp_path / "folds.bed"
    fold_bed.write_text("chr1\t0\t3000\tfold0\nchr2\t0\t2000\tfold1\nchr3\t0\t250\tfold2\n")
    regions = [
        PeakRegion(index=i, chrom=c, start=s, end=e, score_start=s, score_end=e)
        for i, (c, s, e) in enumerate(_PEAKS)
    ]
    mask = _training_peak_mask(
        regions, dict(_CHROMS), species="human", fold_type="bed_partition",
        num_folds=3, fold_bed=fold_bed, val_fold=1, test_fold=0,
    )
    # chr3:300-400 lies outside the fold2 region (chr3:0-250).
    assert mask.tolist() == [False, False, True, False]
    with pytest_raises(ValueError, "--fold-bed is required"):
        _training_peak_mask(
            regions, dict(_CHROMS), species="human", fold_type="bed_partition",
            num_folds=3, fold_bed=None, val_fold=1, test_fold=0,
        )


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


def test_main_writes_no_specific_peaks_by_default(tmp_path: Path):
    _summary, metadata = _normalize(tmp_path, "--num-folds", "3")
    assert not (tmp_path / "out" / "specific_peaks.bed").exists()
    assert metadata["n_specific_peaks"] is None


def test_main_reports_no_target_scale_for_cpm_inputs(tmp_path: Path):
    _summary, metadata = _normalize(tmp_path, "--num-folds", "3", "--input-scale", "cpm")
    assert metadata["target_scale"] is None
    # The hand-off then names the tracks only, so the configured target_scale stays.
    fragment = load_experiment([tmp_path / "out" / "data_config.yaml"])
    assert set(fragment["data_config"]) == {"targets"}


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


def test_main_writes_the_data_config_fragment(tmp_path: Path):
    """The tracks and the count scale reach training as a configuration file: laid over a
    protocol file, the fragment fills ``data_config.targets`` and replaces ``target_scale``."""
    _summary, metadata = _normalize(tmp_path, "--num-folds", "3")
    out = tmp_path / "out"
    fragment = out / "data_config.yaml"
    assert load_experiment([fragment])["data_config"] == {
        "targets": {"a": str((out / "a.bw").resolve()), "b": str((out / "b.bw").resolve())},
        "target_scale": metadata["target_scale"],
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


def test_main_adds_the_fragment_to_existing_outputs(tmp_path: Path):
    """Outputs of an earlier version have no fragment. Running the same command again
    writes it from the record, without touching the tracks."""
    _normalize(tmp_path, "--num-folds", "3")
    out = tmp_path / "out"
    fragment, track = out / "data_config.yaml", out / "a.bw"
    written, track_time = fragment.read_text(), track.stat().st_mtime_ns
    fragment.unlink()
    main(
        [str(tmp_path / "pseudobulk"), str(out), "--peaks", str(tmp_path / "peaks.bed"),
         "--num-folds", "3"]
    )  # fmt: skip
    assert fragment.read_text() == written
    assert track.stat().st_mtime_ns == track_time


def test_data_config_fragment_keeps_group_names_as_strings(tmp_path: Path):
    """Cluster ids and names that YAML would read as numbers or booleans stay task names."""
    groups = ["0", "10", "1e5", "no", "B cell"]
    path = _write_data_config(tmp_path, groups, 2.5)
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


def test_normalization_folds_follow_training(tmp_path: Path):
    _, meta = _normalize(tmp_path, "--test-fold", "1", "--num-folds", "3")
    assert (meta["test_fold"], meta["val_fold"]) == (1, 2)
    with pytest.raises(ValueError, match="test_fold=3"):
        _parse_args(
            [str(tmp_path), str(tmp_path / "out"), "--num-folds", "3", "--test-fold", "3"]
        )
    with pytest.raises(ValueError, match="--fold-bed is required"):
        _parse_args([str(tmp_path), str(tmp_path / "out"), "--fold-type", "bed_partition"])
    with pytest.raises(ValueError, match="must differ"):
        _parse_args(
            [str(tmp_path), str(tmp_path / "out"), "--test-fold", "1", "--val-fold", "1"]
        )
