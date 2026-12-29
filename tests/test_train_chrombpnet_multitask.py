"""Tests for the multi-task ChromBPNet stage-2 trainer.

Covers the targets.json loader, peak-merging helper, and the
accessibility-only checkpoint export.  The full ``train_single`` call
is not exercised here -- that requires a real DataModule.  Argv-style
guards (constructed subprocess args) are pinned in
``tests/test_chrombpnet_reporting.py``'s style for the single-task
trainer; the multi-task trainer does not run subprocesses post-train,
so it has no argv-construction surface to guard.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import pytest
import torch

# Sibling-import shim: same pattern as test_chrombpnet_reporting.py so the
# tool's `from _pseudocount_cli import ...` resolves under pytest's
# importlib-style loading.
_TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from tools._chrombpnet_cli import export_accessibility_checkpoints  # noqa: E402
from tools._multitask_inputs import (
    load_targets_json as _load_targets_json,
)
from tools._multitask_inputs import (
    prepare_peaks,
    prepare_targets,
)
from tools.train_chrombpnet_multitask import (  # noqa: E402
    _resolve_multinomial_objective,
    _validate_multinomial_objective_args,
    get_args,
)


def _objective_args(**updates: object) -> argparse.Namespace:
    values: dict[str, object] = dict(
        loss="multinomial-mse",
        cosine_weight=0.0,
        dynamic_cosine_scale=0.0,
        count_anchor_weight=1.0,
        one_vs_rest_differential=False,
        differential_weight=0.0,
        differential_huber_delta=1.0,
        softmax_kl_weight=0.0,
        softmax_temperature=1.0,
    )
    values.update(updates)
    return argparse.Namespace(**values)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"cosine_weight": -1.0}, "non-negative"),
        (
            {"cosine_weight": 1.0, "loss": "poisson-multinomial"},
            "only with --loss multinomial-mse",
        ),
    ],
)
def test_fixed_cosine_validation_is_centralized(updates, message):
    with pytest.raises(ValueError, match=message):
        _validate_multinomial_objective_args(_objective_args(**updates))


# ---------------------------------------------------------------------------
# _load_targets_json -- the JSON spec loader
# ---------------------------------------------------------------------------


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

    data, peaks = _load_targets_json(spec_path)
    targets = data["targets"]

    assert list(targets.items()) == [("task-two", "two.bw"), ("task_one", "one.bw")]
    assert peaks == ["two.bed", "one.bed"]


def test_load_targets_json_accepts_shorthand_bigwig_string(tmp_path: Path):
    """Shorthand ``{name: "path.bw"}`` is accepted; no per-task peaks are
    emitted (caller must supply --peaks)."""
    spec_path = tmp_path / "targets.json"
    spec_path.write_text(json.dumps({"a": "a.bw", "b": "b.bw"}))
    data, peaks = _load_targets_json(spec_path)
    targets = data["targets"]
    assert targets == {"a": "a.bw", "b": "b.bw"}
    assert peaks == []
    with pytest.raises(ValueError, match="No peaks provided"):
        prepare_targets(spec_path, None, tmp_path)
    assert prepare_targets(spec_path, "shared.bed", tmp_path) == (data, "shared.bed")


def test_load_targets_json_requires_two_targets(tmp_path: Path):
    spec_path = tmp_path / "targets.json"
    spec_path.write_text(json.dumps({"only": "only.bw"}))
    with pytest.raises(ValueError, match="at least two targets"):
        _load_targets_json(spec_path)


def test_load_targets_json_rejects_empty(tmp_path: Path):
    spec_path = tmp_path / "targets.json"
    spec_path.write_text(json.dumps({}))
    with pytest.raises(ValueError, match="non-empty object"):
        _load_targets_json(spec_path)


def test_load_targets_json_rejects_duplicate_sanitised_names(tmp_path: Path):
    """Two raw names that sanitise to the same channel name (e.g.
    ``"task one"`` and ``"task_one"``) raise rather than silently
    overwriting each other."""
    spec_path = tmp_path / "targets.json"
    spec_path.write_text(
        json.dumps(
            {
                "task one": {"bigwig": "a.bw"},
                "task_one": {"bigwig": "b.bw"},
            }
        )
    )
    with pytest.raises(ValueError, match="Duplicate sanitised channel name"):
        _load_targets_json(spec_path)


def test_load_targets_json_rejects_entry_without_bigwig(tmp_path: Path):
    spec_path = tmp_path / "targets.json"
    spec_path.write_text(
        json.dumps(
            {
                "a": {"bigwig": "a.bw"},
                "b": {"peaks": "b.bed"},  # missing 'bigwig' key
            }
        )
    )
    with pytest.raises(ValueError, match="'bigwig' key"):
        _load_targets_json(spec_path)


def test_cosine_weight_cli_default_and_override(monkeypatch):
    required = [
        "train_chrombpnet_multitask.py",
        "--targets-json",
        "targets.json",
        "--pretrained-bias",
        "bias.pt",
        "--output-dir",
        "output",
    ]
    monkeypatch.setattr(sys, "argv", required)
    assert get_args().cosine_weight == 0.0

    monkeypatch.setattr(sys, "argv", [*required, "--cosine-weight", "300"])
    assert get_args().cosine_weight == 300.0


def test_dynamic_cosine_cli_defaults_and_overrides(monkeypatch):
    required = [
        "train_chrombpnet_multitask.py",
        "--targets-json",
        "targets.json",
        "--pretrained-bias",
        "bias.pt",
        "--output-dir",
        "output",
    ]
    monkeypatch.setattr(sys, "argv", required)
    args = get_args()
    assert args.dynamic_cosine_scale == 0.0
    assert args.count_anchor_weight == 1.0

    monkeypatch.setattr(
        sys,
        "argv",
        [
            *required,
            "--dynamic-cosine-scale",
            "4.5",
            "--count-anchor-weight",
            "0",
        ],
    )
    args = get_args()
    assert args.dynamic_cosine_scale == pytest.approx(4.5)
    assert args.count_anchor_weight == 0.0
    _validate_multinomial_objective_args(args)


def test_dynamic_cosine_selects_loss_and_serializable_args():
    observed = _resolve_multinomial_objective(
        alpha="adaptive",
        beta=1.0,
        cosine_weight=0.0,
        one_vs_rest_differential=False,
        differential_weight=0.0,
        differential_huber_delta=1.0,
        num_tasks=7,
        dynamic_cosine_scale=4.5,
        count_anchor_weight=0.0,
    )

    assert observed == (
        "cerberus.models.bpnet.MultitaskBPNetDynamicCosineLoss",
        {
            "alpha": "adaptive",
            "beta": 1.0,
            "dynamic_cosine_scale": 4.5,
            "count_anchor_weight": 0.0,
        },
        "cerberus.models.bpnet.BPNetMetricCollection",
        {},
        "MultitaskChromBPNet_DynamicCosine",
    )


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"dynamic_cosine_scale": -0.1}, "non-negative"),
        ({"count_anchor_weight": -0.1}, "non-negative"),
        (
            {"dynamic_cosine_scale": 0.0, "count_anchor_weight": 0.0},
            "requires --dynamic-cosine-scale",
        ),
        (
            {"dynamic_cosine_scale": 1.0, "loss": "bpaitac-pnll"},
            "only with --loss multinomial-mse",
        ),
        (
            {"dynamic_cosine_scale": 1.0, "cosine_weight": 300.0},
            "mutually exclusive",
        ),
        (
            {"dynamic_cosine_scale": 1.0, "one_vs_rest_differential": True},
            "mutually exclusive",
        ),
        (
            {"dynamic_cosine_scale": 1.0, "softmax_kl_weight": 0.1},
            "mutually exclusive",
        ),
    ],
)
def test_dynamic_cosine_cli_validation(
    updates: dict[str, object], message: str
) -> None:
    values: dict[str, object] = {
        "dynamic_cosine_scale": 0.0,
        "count_anchor_weight": 1.0,
        "one_vs_rest_differential": False,
        "softmax_kl_weight": 0.0,
        "loss": "multinomial-mse",
        "cosine_weight": 0.0,
    }
    values.update(updates)

    with pytest.raises(ValueError, match=message):
        _validate_multinomial_objective_args(_objective_args(**values))


def test_one_vs_rest_cli_defaults_and_overrides(monkeypatch):
    required = [
        "train_chrombpnet_multitask.py",
        "--targets-json",
        "targets.json",
        "--pretrained-bias",
        "bias.pt",
        "--output-dir",
        "output",
    ]
    monkeypatch.setattr(sys, "argv", required)
    args = get_args()
    assert args.one_vs_rest_differential is False
    assert args.differential_weight == 0.0
    assert args.differential_huber_delta == 1.0

    monkeypatch.setattr(
        sys,
        "argv",
        [
            *required,
            "--one-vs-rest-differential",
            "--differential-weight",
            "0.3",
            "--differential-huber-delta",
            "0.75",
        ],
    )
    args = get_args()
    assert args.one_vs_rest_differential is True
    assert args.differential_weight == pytest.approx(0.3)
    assert args.differential_huber_delta == pytest.approx(0.75)
    _validate_multinomial_objective_args(args)


def test_one_vs_rest_selects_loss_metrics_and_serializable_args():
    observed = _resolve_multinomial_objective(
        alpha="adaptive",
        beta=1.0,
        cosine_weight=0.0,
        one_vs_rest_differential=True,
        differential_weight=0.1,
        differential_huber_delta=1.0,
        num_tasks=7,
    )

    assert observed == (
        "cerberus.models.bpnet.MultitaskBPNetOneVsRestLoss",
        {
            "alpha": "adaptive",
            "beta": 1.0,
            "num_tasks": 7,
            "differential_weight": 0.1,
            "huber_delta": 1.0,
        },
        "cerberus.models.bpnet.OneVsRestBPNetMetricCollection",
        {"num_tasks": 7},
        "MultitaskChromBPNet_OneVsRest",
    )


def test_disabled_one_vs_rest_preserves_standard_objective_config():
    observed = _resolve_multinomial_objective(
        alpha="adaptive",
        beta=1.0,
        cosine_weight=0.0,
        one_vs_rest_differential=False,
        differential_weight=0.0,
        differential_huber_delta=1.0,
        num_tasks=7,
    )

    assert observed == (
        "cerberus.models.bpnet.MultitaskBPNetLoss",
        {"alpha": "adaptive", "beta": 1.0},
        "cerberus.models.bpnet.BPNetMetricCollection",
        {},
        "MultitaskChromBPNet",
    )


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"differential_weight": -0.1}, "non-negative"),
        ({"differential_huber_delta": 0.0}, "must be positive"),
        (
            {"one_vs_rest_differential": False, "differential_weight": 0.1},
            "requires --one-vs-rest-differential",
        ),
        (
            {"one_vs_rest_differential": True, "loss": "bpaitac-pnll"},
            "only with --loss multinomial-mse",
        ),
        (
            {"one_vs_rest_differential": True, "cosine_weight": 1.0},
            "mutually exclusive",
        ),
        (
            {"one_vs_rest_differential": True, "softmax_kl_weight": 0.1},
            "mutually exclusive",
        ),
    ],
)
def test_one_vs_rest_cli_validation(updates: dict[str, object], message: str) -> None:
    values: dict[str, object] = {
        "differential_weight": 0.0,
        "differential_huber_delta": 1.0,
        "one_vs_rest_differential": False,
        "softmax_kl_weight": 0.0,
        "loss": "multinomial-mse",
        "cosine_weight": 0.0,
    }
    values.update(updates)

    with pytest.raises(ValueError, match=message):
        _validate_multinomial_objective_args(_objective_args(**values))


def test_softmax_kl_cli_defaults_and_overrides(monkeypatch):
    required = [
        "train_chrombpnet_multitask.py",
        "--targets-json",
        "targets.json",
        "--pretrained-bias",
        "bias.pt",
        "--output-dir",
        "output",
    ]
    monkeypatch.setattr(sys, "argv", required)
    args = get_args()
    assert args.softmax_kl_weight == 0.0
    assert args.softmax_temperature == 1.0

    monkeypatch.setattr(
        sys,
        "argv",
        [
            *required,
            "--softmax-kl-weight",
            "0.3",
            "--softmax-temperature",
            "0.5",
        ],
    )
    args = get_args()
    assert args.softmax_kl_weight == pytest.approx(0.3)
    assert args.softmax_temperature == pytest.approx(0.5)
    _validate_multinomial_objective_args(args)


def test_softmax_kl_selects_loss_and_serializable_args():
    observed = _resolve_multinomial_objective(
        alpha="adaptive",
        beta=1.0,
        cosine_weight=0.0,
        one_vs_rest_differential=False,
        differential_weight=0.0,
        differential_huber_delta=1.0,
        num_tasks=7,
        softmax_kl_weight=0.3,
        softmax_temperature=0.5,
    )

    assert observed == (
        "cerberus.models.bpnet.MultitaskBPNetSoftmaxKLLoss",
        {
            "alpha": "adaptive",
            "beta": 1.0,
            "classification_weight": 0.3,
            "temperature": 0.5,
        },
        "cerberus.models.bpnet.BPNetMetricCollection",
        {},
        "MultitaskChromBPNet_SoftmaxKL",
    )


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"softmax_kl_weight": -0.1}, "non-negative"),
        ({"softmax_temperature": 0.0}, "must be positive"),
        (
            {"softmax_kl_weight": 0.0, "softmax_temperature": 2.0},
            "requires --softmax-kl-weight",
        ),
        (
            {"softmax_kl_weight": 0.1, "loss": "bpaitac-pnll"},
            "only with --loss multinomial-mse",
        ),
        (
            {"softmax_kl_weight": 0.1, "cosine_weight": 1.0},
            "mutually exclusive",
        ),
        (
            {"softmax_kl_weight": 0.1, "dynamic_cosine_scale": 1.0},
            "mutually exclusive",
        ),
        (
            {"softmax_kl_weight": 0.1, "one_vs_rest_differential": True},
            "mutually exclusive",
        ),
    ],
)
def test_softmax_kl_cli_validation(updates: dict[str, object], message: str) -> None:
    values: dict[str, object] = {
        "softmax_kl_weight": 0.0,
        "softmax_temperature": 1.0,
        "dynamic_cosine_scale": 0.0,
        "one_vs_rest_differential": False,
        "loss": "multinomial-mse",
        "cosine_weight": 0.0,
    }
    values.update(updates)

    with pytest.raises(ValueError, match=message):
        _validate_multinomial_objective_args(_objective_args(**values))


def test_accessibility_count_mode_cli_default_and_override(monkeypatch):
    required = [
        "train_chrombpnet_multitask.py",
        "--targets-json",
        "targets.json",
        "--pretrained-bias",
        "bias.pt",
        "--output-dir",
        "output",
    ]
    monkeypatch.setattr(sys, "argv", required)
    assert get_args().accessibility_count_mode == "log_counts"

    monkeypatch.setattr(
        sys,
        "argv",
        [*required, "--accessibility-count-mode", "softplus_mean"],
    )
    assert get_args().accessibility_count_mode == "softplus_mean"


def test_accessibility_architecture_ablation_cli(monkeypatch):
    required = [
        "train_chrombpnet_multitask.py",
        "--targets-json",
        "targets.json",
        "--pretrained-bias",
        "bias.pt",
        "--output-dir",
        "output",
    ]
    monkeypatch.setattr(sys, "argv", required)
    args = get_args()
    assert args.accessibility_stem_activation == "relu"
    assert args.accessibility_tower_activation == "relu"
    assert args.accessibility_batch_norm is False
    assert args.accessibility_stem_dropout == 0.0
    assert args.accessibility_dropout == 0.0
    assert args.accessibility_l2 == 0.0

    monkeypatch.setattr(
        sys,
        "argv",
        [
            *required,
            "--accessibility-stem-activation",
            "gelu",
            "--accessibility-batch-norm",
            "--accessibility-stem-dropout",
            "0.1",
            "--accessibility-dropout",
            "0.1",
            "--accessibility-l2",
            "1e-5",
        ],
    )
    args = get_args()
    assert args.accessibility_stem_activation == "gelu"
    assert args.accessibility_tower_activation == "relu"
    assert args.accessibility_batch_norm is True
    assert args.accessibility_stem_dropout == pytest.approx(0.1)
    assert args.accessibility_dropout == pytest.approx(0.1)
    assert args.accessibility_l2 == pytest.approx(1e-5)


def test_reverse_complement_mode_cli_default_and_override(monkeypatch):
    required = [
        "train_chrombpnet_multitask.py",
        "--targets-json",
        "targets.json",
        "--pretrained-bias",
        "bias.pt",
        "--output-dir",
        "output",
    ]
    monkeypatch.setattr(sys, "argv", required)
    assert get_args().reverse_complement_mode == "random"

    monkeypatch.setattr(
        sys,
        "argv",
        [*required, "--reverse-complement-mode", "paired"],
    )
    assert get_args().reverse_complement_mode == "paired"


def test_accumulate_grad_batches_cli_default_and_override(monkeypatch):
    required = [
        "train_chrombpnet_multitask.py",
        "--targets-json",
        "targets.json",
        "--pretrained-bias",
        "bias.pt",
        "--output-dir",
        "output",
    ]
    monkeypatch.setattr(sys, "argv", required)
    assert get_args().accumulate_grad_batches == 1

    monkeypatch.setattr(
        sys,
        "argv",
        [*required, "--accumulate-grad-batches", "2"],
    )
    assert get_args().accumulate_grad_batches == 2


def test_gradient_clip_val_cli_default_and_override(monkeypatch):
    required = [
        "train_chrombpnet_multitask.py",
        "--targets-json",
        "targets.json",
        "--pretrained-bias",
        "bias.pt",
        "--output-dir",
        "output",
    ]
    monkeypatch.setattr(sys, "argv", required)
    assert get_args().gradient_clip_val is None

    monkeypatch.setattr(sys, "argv", [*required, "--gradient-clip-val", "1.0"])
    assert get_args().gradient_clip_val == 1.0


def test_val_batch_size_cli_default_and_override(monkeypatch):
    required = [
        "train_chrombpnet_multitask.py",
        "--targets-json",
        "targets.json",
        "--pretrained-bias",
        "bias.pt",
        "--output-dir",
        "output",
    ]
    monkeypatch.setattr(sys, "argv", required)
    assert get_args().val_batch_size is None

    monkeypatch.setattr(sys, "argv", [*required, "--val-batch-size", "512"])
    assert get_args().val_batch_size == 512


def test_crested_loss_cli_defaults_and_overrides(monkeypatch):
    required = [
        "train_chrombpnet_multitask.py",
        "--targets-json",
        "targets.json",
        "--pretrained-bias",
        "bias.pt",
        "--output-dir",
        "output",
        "--loss",
        "crested-cosine-mse",
    ]
    monkeypatch.setattr(sys, "argv", required)
    args = get_args()
    assert args.crested_max_weight == 100.0
    assert args.crested_multiplier == 1000.0

    monkeypatch.setattr(
        sys,
        "argv",
        [*required, "--crested-max-weight", "1", "--crested-multiplier", "500"],
    )
    args = get_args()
    assert args.crested_max_weight == 1.0
    assert args.crested_multiplier == 500.0


# ---------------------------------------------------------------------------
# Shared consensus used by the multi-task trainers and the preprocess step
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# _export_accessibility_checkpoints
# ---------------------------------------------------------------------------


def test_export_accessibility_checkpoints_strips_to_acc_only(tmp_path: Path):
    """``chrombpnet_wo_bias.pt`` contains only ``accessibility_model.*`` keys
    (with the prefix stripped); ``bias_model.*`` and
    ``bias_logcount_offset`` are dropped from the exported file."""
    fold_dir = tmp_path / "fold_0"
    fold_dir.mkdir()
    full_state_dict = {
        "accessibility_model.iconv.weight": torch.zeros(2, 4, 3),
        "accessibility_model.profile_conv.weight": torch.ones(1, 2, 3),
        "bias_model.iconv.weight": torch.zeros(2, 4, 3),
        "bias_logcount_offset": torch.tensor(0.42),
    }
    torch.save(full_state_dict, fold_dir / "model.pt")

    export_accessibility_checkpoints([fold_dir])

    out_path = fold_dir / "chrombpnet_wo_bias.pt"
    assert out_path.exists()
    acc_state_dict = torch.load(out_path, map_location="cpu", weights_only=True)
    assert set(acc_state_dict.keys()) == {"iconv.weight", "profile_conv.weight"}
    assert torch.equal(acc_state_dict["iconv.weight"], torch.zeros(2, 4, 3))
    assert torch.equal(acc_state_dict["profile_conv.weight"], torch.ones(1, 2, 3))


def test_val_and_test_folds_reach_train_single(monkeypatch, tmp_path):
    """Regression: the tool defined --val-fold / --test-fold but never passed
    them to train_single, so its defaults (test 0, val 1) silently won and
    every single-fold run trained on a split the user did not ask for."""
    from unittest.mock import Mock

    import tools.train_chrombpnet_multitask as tool

    spec = tmp_path / "targets.json"
    bigwigs = {}
    for task in ("a", "b"):
        path = tmp_path / f"{task}.bw"
        path.touch()
        bigwigs[task] = str(path)
    spec.write_text(json.dumps(bigwigs))
    peaks = tmp_path / "peaks.bed"
    peaks.write_text("chr1\t0\t2114\n")
    bias = tmp_path / "bias.pt"
    bias.touch()

    captured: dict[str, object] = {}
    monkeypatch.setattr(tool, "train_single", lambda **kw: captured.update(kw))
    monkeypatch.setattr("_multitask_inputs.create_genome_config", lambda **kw: kw)
    monkeypatch.setattr(tool, "ModelConfig", lambda **kw: kw)
    export, plot = Mock(), Mock()
    monkeypatch.setattr(tool, "export_accessibility_checkpoints", export)
    monkeypatch.setattr(tool, "plot_training_curves", plot)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_chrombpnet_multitask.py",
            "--targets-json",
            str(spec),
            "--peaks",
            str(peaks),
            "--pretrained-bias",
            str(bias),
            "--fasta",
            str(tmp_path / "genome.fa"),
            "--output-dir",
            str(tmp_path / "out"),
            "--val-fold",
            "3",
            "--test-fold",
            "4",
        ],
    )
    # A second node can have its own local rank zero.
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(tool.rank_zero_only, "rank", 4)
    tool.main()
    export.assert_not_called()
    plot.assert_not_called()
    monkeypatch.setattr(tool.rank_zero_only, "rank", 0)
    tool.main()
    assert captured["test_fold"] == 4
    assert captured["val_fold"] == 3
    fold = tmp_path / "out/single-fold/fold_4"
    export.assert_called_once_with([fold])
    plot.assert_called_once_with([fold])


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
