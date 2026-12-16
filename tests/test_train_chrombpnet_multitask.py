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

from tools.train_chrombpnet_multitask import (  # noqa: E402
    _export_accessibility_checkpoints,
    _load_targets_json,
    _merge_peaks,
    _resolve_multinomial_objective,
    _sanitize_channel_name,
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
    """Spec keys sort + whitespace is replaced by underscores; peak paths
    follow the same order as the (sorted) target keys."""
    spec_path = tmp_path / "targets.json"
    spec_path.write_text(
        json.dumps(
            {
                "task two": {"bigwig": "two.bw", "peaks": "two.bed"},
                "task one": {"bigwig": "one.bw", "peaks": "one.bed"},
            }
        )
    )

    targets, peaks = _load_targets_json(spec_path)

    assert list(targets) == ["task_one", "task_two"]
    assert targets == {"task_one": "one.bw", "task_two": "two.bw"}
    assert peaks == ["one.bed", "two.bed"]


def test_load_targets_json_accepts_shorthand_bigwig_string(tmp_path: Path):
    """Shorthand ``{name: "path.bw"}`` is accepted; no per-task peaks are
    emitted (caller must supply --peaks)."""
    spec_path = tmp_path / "targets.json"
    spec_path.write_text(json.dumps({"a": "a.bw", "b": "b.bw"}))
    targets, peaks = _load_targets_json(spec_path)
    assert targets == {"a": "a.bw", "b": "b.bw"}
    assert peaks == []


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


def test_sanitize_channel_name_replaces_spaces():
    assert _sanitize_channel_name("two words") == "two_words"
    assert _sanitize_channel_name("ok") == "ok"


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
# _merge_peaks -- concatenates BED / BED.gz files
# ---------------------------------------------------------------------------


def test_merge_peaks_concatenates_plain_and_gzip_inputs(tmp_path: Path):
    """Plain ``.bed`` and gzipped ``.bed.gz`` both read cleanly into
    the merged BED, preserving line order across input files."""
    peak_a = tmp_path / "a.bed.gz"
    peak_b = tmp_path / "b.bed"
    with gzip.open(peak_a, "wt") as handle:
        handle.write("chr1\t0\t10\n")
    peak_b.write_text("chr2\t20\t30\n")

    merged = Path(_merge_peaks([str(peak_a), str(peak_b)], str(tmp_path)))

    assert merged.read_text() == "chr1\t0\t10\nchr2\t20\t30\n"


def test_merge_peaks_raises_on_empty_input_list(tmp_path: Path):
    with pytest.raises(ValueError, match="No peak paths"):
        _merge_peaks([], str(tmp_path))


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

    _export_accessibility_checkpoints(tmp_path)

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
    monkeypatch.setattr(tool, "create_genome_config", lambda **kw: kw)
    monkeypatch.setattr(tool, "DataConfig", lambda **kw: kw)
    monkeypatch.setattr(tool, "SamplerConfig", lambda **kw: kw)
    monkeypatch.setattr(tool, "ModelConfig", lambda **kw: kw)
    monkeypatch.setattr(tool, "_export_accessibility_checkpoints", lambda root: None)
    monkeypatch.setattr(tool, "_plot_training_curves", lambda root: None)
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
    tool.main()
    assert captured["test_fold"] == 4
    assert captured["val_fold"] == 3
