"""Tests for the TF-MoDISco export tool's CLI + delta-target dispatch.

The full ``_export_arrays`` call needs a real ModelEnsemble, so we only
pin the CLI parser surface and the small _resolve_target_channels helper
here.
"""

from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import pytest  # noqa: E402
import torch  # noqa: E402

from cerberus import ContrastBasis, components  # noqa: E402
from cerberus.components import TARGET_REDUCTION_READOUT  # noqa: E402
from cerberus.interpret import TARGET_REDUCTIONS, AttributionTarget  # noqa: E402
from cerberus.models.bpnet import BPNet, MultitaskBPNet  # noqa: E402
from cerberus.models.chrombpnet import MultitaskChromBPNet  # noqa: E402
from tools.export_tfmodisco_inputs import (  # noqa: E402
    _DELTA_TARGET_MODES,
    _parse_args,
    _resolve_chrombpnet_accessibility_model,
    _resolve_target_channels,
    build_parser,
    named_readout,
)


def test_delta_target_modes_constant():
    assert _DELTA_TARGET_MODES == frozenset(
        {"delta_log_counts", "delta_profile_window_sum"}
    )


def test_resolve_target_channels_returns_int_for_absolute_modes():
    args = Namespace(
        target_mode="log_counts",
        target_channel=2,
        target_cond_a=0,
        target_cond_b=1,
    )
    assert _resolve_target_channels(args) == 2


def test_resolve_target_channels_returns_pair_for_delta_modes():
    args = Namespace(
        target_mode="delta_log_counts",
        target_channel=0,
        target_cond_a=3,
        target_cond_b=5,
    )
    assert _resolve_target_channels(args) == (3, 5)


def test_resolve_target_channels_for_delta_profile_window_sum():
    args = Namespace(
        target_mode="delta_profile_window_sum",
        target_channel=0,
        target_cond_a=1,
        target_cond_b=2,
    )
    assert _resolve_target_channels(args) == (1, 2)


def test_resolve_chrombpnet_accessibility_model_returns_accessibility_branch():
    class Model:
        accessibility_model = object()

    assert _resolve_chrombpnet_accessibility_model(Model()) is Model.accessibility_model


def test_resolve_chrombpnet_accessibility_model_none_without_branch():
    class Model:
        pass

    assert _resolve_chrombpnet_accessibility_model(Model()) is None


# ---------------------------------------------------------------------------
# CLI parser surface -- regression guards for the new flags
# ---------------------------------------------------------------------------


_REQUIRED = ["--checkpoint-dir", "x", "--output-dir", "y"]


def test_parser_exposes_intervals_as_simple_sampler():
    parser = build_parser()
    args = parser.parse_args(_REQUIRED + ["--intervals-as-simple-sampler"])
    assert args.intervals_as_simple_sampler is True


def test_parser_exposes_chrombpnet_accessibility_only_default_none():
    """Default is ``None`` so the export auto-detects whether the loaded
    checkpoint has a bias-stripped accessibility branch."""
    parser = build_parser()
    args = parser.parse_args(_REQUIRED)
    assert args.chrombpnet_accessibility_only is None


def test_parser_exposes_chrombpnet_accessibility_only_explicit():
    parser = build_parser()
    args = parser.parse_args(_REQUIRED + ["--chrombpnet-accessibility-only"])
    assert args.chrombpnet_accessibility_only is True
    args = parser.parse_args(_REQUIRED + ["--no-chrombpnet-accessibility-only"])
    assert args.chrombpnet_accessibility_only is False


def test_parser_exposes_target_cond_a_and_b():
    parser = build_parser()
    args = parser.parse_args(_REQUIRED)
    assert args.target_cond_a == 0
    assert args.target_cond_b == 1
    args = parser.parse_args(
        _REQUIRED
        + [
            "--target-cond-a",
            "7",
            "--target-cond-b",
            "9",
        ]
    )
    assert args.target_cond_a == 7
    assert args.target_cond_b == 9


def test_parser_target_mode_choices_include_delta_modes():
    parser = build_parser()
    args = parser.parse_args(_REQUIRED + ["--target-mode", "delta_log_counts"])
    assert args.target_mode == "delta_log_counts"
    args = parser.parse_args(_REQUIRED + ["--target-mode", "delta_profile_window_sum"])
    assert args.target_mode == "delta_profile_window_sum"


# ---------------------------------------------------------------------------
# The readout by name: --quantity, --branch, --basis, --basis-row
# ---------------------------------------------------------------------------

_TASKS = ["B_cell", "Monocyte", "T_cell"]
_INPUT_LEN, _N_BINS = 256, 128
_SMALL: dict[str, Any] = {
    "filters": 8,
    "n_dilated_layers": 2,
    "conv_kernel_size": 7,
    "dil_kernel_size": 3,
    "profile_kernel_size": 7,
}


def _multitask_model() -> torch.nn.Module:
    torch.manual_seed(0)
    return MultitaskBPNet(
        output_channels=_TASKS, input_len=_INPUT_LEN, output_len=_N_BINS, **_SMALL
    ).eval()


def _bias_factorized_model() -> MultitaskChromBPNet:
    torch.manual_seed(0)
    return MultitaskChromBPNet(
        input_len=_INPUT_LEN,
        output_len=_N_BINS,
        output_channels=_TASKS,
        accessibility_cls="cerberus.models.bpnet.BPNet",
        accessibility_args=_SMALL,
        bias_args=_SMALL,
    ).eval()


def _named(model: torch.nn.Module, *flags: str):
    """``named_readout`` of a command line, as ``_export_arrays`` calls it."""
    return named_readout(_parse_args(_REQUIRED + list(flags)), model, _TASKS, _N_BINS)


def test_parse_args_keeps_the_target_mode_defaults():
    args = _parse_args(_REQUIRED)
    assert (args.target_mode, args.target_channel) == ("log_counts", 0)
    assert (args.target_cond_a, args.target_cond_b, args.bin_index) == (0, 1, None)
    assert args.chrombpnet_accessibility_only is None
    assert (args.quantity, args.branch, args.basis, args.basis_row) == (None,) * 4
    args = _parse_args(_REQUIRED + ["--target-mode", "delta_log_counts", "--target-cond-b", "2"])  # fmt: skip
    assert (args.target_mode, args.target_cond_a, args.target_cond_b) == (
        "delta_log_counts",
        0,
        2,
    )


@pytest.mark.parametrize(
    "flags, message",
    [
        # Named both ways. A flag given with its default value counts as given.
        (["--quantity", "log_counts", "--target-mode", "log_counts"], "so does --target-mode"),
        (["--quantity", "log_counts", "--target-channel", "0"], "so does --target-channel"),
        (["--quantity", "log_counts", "--target-cond-a", "0"], "so does --target-cond-a"),
        (["--quantity", "profile_window_sum", "--bin-index", "3"], "so does --bin-index"),
        (
            ["--quantity", "log_counts", "--no-chrombpnet-accessibility-only"],
            "so does --chrombpnet-accessibility-only",
        ),
        # The parts of a named readout need --quantity.
        (["--basis", "one_vs_rest"], "--basis belong"),
        (["--basis-row", "B_cell", "--branch", "total"], "--branch, --basis-row belong"),
        (["--quantity", "counts"], "invalid choice"),
    ],
)  # fmt: skip
def test_parse_args_refuses_a_readout_named_both_ways(
    flags: list[str], message: str, capsys: pytest.CaptureFixture[str]
):
    with pytest.raises(SystemExit):
        _parse_args(_REQUIRED + flags)
    assert message in capsys.readouterr().err


# Every --target-mode reduction, and the same readout by name. Channel 1 is Monocyte;
# a delta is condition B minus condition A.
_SAME_READOUT = [
    (
        {"reduction": "log_counts", "channels": 1},
        ["--quantity", "log_counts", "--basis-row", "Monocyte"],
    ),
    (
        {"reduction": "one_vs_rest_log_counts", "channels": 1},
        ["--quantity", "log_counts", "--basis", "one_vs_rest",
         "--basis-row", "Monocyte_vs_rest"],
    ),
    (
        {"reduction": "delta_log_counts", "channels": (0, 2)},
        ["--quantity", "log_counts", "--basis", "pairwise",
         "--basis-row", "T_cell_minus_B_cell"],
    ),
    (
        {"reduction": "profile_window_sum", "channels": 1, "window_start": 40, "window_end": 90},
        ["--quantity", "profile_window_sum", "--basis-row", "Monocyte",
         "--window-start", "40", "--window-end", "90"],
    ),
    (
        {"reduction": "profile_window_sum", "channels": 1, "window_start": 40},
        ["--quantity", "profile_window_sum", "--basis-row", "Monocyte", "--window-start", "40"],
    ),
    (
        {"reduction": "profile_window_sum", "channels": 1},
        ["--quantity", "profile_window_sum", "--basis-row", "Monocyte"],
    ),
    (
        {"reduction": "profile_bin", "channels": 2, "bin_index": 17},
        ["--quantity", "profile_window_sum", "--basis-row", "T_cell",
         "--window-start", "17", "--window-end", "18"],
    ),
    (
        {"reduction": "pred_count_window_sum", "channels": 0, "window_end": 64},
        ["--quantity", "pred_count_window_sum", "--basis-row", "B_cell", "--window-end", "64"],
    ),
    (
        {"reduction": "pred_count_bin", "channels": 0, "bin_index": 5},
        ["--quantity", "pred_count_window_sum", "--basis-row", "B_cell",
         "--window-start", "5", "--window-end", "6"],
    ),
    (
        {"reduction": "profile_shape", "channels": 2},
        ["--quantity", "profile_shape", "--basis-row", "T_cell"],
    ),
    (
        {"reduction": "delta_profile_window_sum", "channels": (1, 0), "window_start": 10,
         "window_end": 30},
        ["--quantity", "profile_window_sum", "--basis", "pairwise",
         "--basis-row", "B_cell_minus_Monocyte", "--window-start", "10", "--window-end", "30"],
    ),
]  # fmt: skip


def test_same_readout_table_covers_every_target_mode():
    assert {legacy["reduction"] for legacy, _ in _SAME_READOUT} == TARGET_REDUCTIONS


@pytest.mark.parametrize("legacy, flags", _SAME_READOUT)
def test_named_readout_equals_its_target_mode(legacy: dict, flags: list[str]):
    """A readout named by its parts is the scalar of the --target-mode that fixes the same
    two parts, and has the same gradient."""
    model = _multitask_model()
    x = torch.randn(3, 4, _INPUT_LEN, requires_grad=True)
    by_mode = AttributionTarget(model=model, **legacy)(x)
    target, _, _, attributed, record = _named(model, *flags)
    by_name = target(x)

    assert by_name.shape == (3,)
    torch.testing.assert_close(by_name, by_mode, rtol=1e-5, atol=1e-5)
    (gradient_by_name,) = torch.autograd.grad(by_name.sum(), x)
    (gradient_by_mode,) = torch.autograd.grad(by_mode.sum(), x)
    torch.testing.assert_close(gradient_by_name, gradient_by_mode, rtol=1e-4, atol=1e-6)

    # A model without a bias branch is read on its total; the record is the readout of
    # cerberus.components, and names the same parts as TARGET_REDUCTION_READOUT.
    assert attributed is model
    output, kind = TARGET_REDUCTION_READOUT[legacy["reduction"]]
    assert record["quantity"]["output"] == output
    assert record["quantity"]["branch"] == "total"
    assert record["basis"] == {"kind": kind, "row": flags[flags.index("--basis-row") + 1]}
    assert components.unmapped({"score_config": {"readout": record}}) == []


def test_named_readout_reads_the_accessibility_branch_by_default():
    """With a Tn5 bias branch, the readout is the accessibility branch unless --branch says
    total: the step of a configuration is then valid with and without a bias model."""
    model = _bias_factorized_model()
    x = torch.randn(2, 4, _INPUT_LEN)
    flags = ["--quantity", "log_counts", "--basis", "one_vs_rest", "--basis-row", "T_cell_vs_rest"]  # fmt: skip
    with torch.no_grad():
        target, _, _, attributed, record = _named(model, *flags)
        assert attributed is model.accessibility_model
        assert record["quantity"] == {"output": "log_counts", "branch": "accessibility"}
        # The --target-mode route to the same branch: the accessibility sub-model alone.
        by_mode = AttributionTarget(
            model=model.accessibility_model, reduction="one_vs_rest_log_counts", channels=2
        )(x)
        torch.testing.assert_close(target(x), by_mode, rtol=1e-5, atol=1e-5)

        total, _, _, attributed, record = _named(model, *flags, "--branch", "total")
        assert attributed is model and record["quantity"]["branch"] == "total"
        by_mode = AttributionTarget(
            model=model, reduction="one_vs_rest_log_counts", channels=2
        )(x)
        torch.testing.assert_close(total(x), by_mode, rtol=1e-5, atol=1e-5)
        assert not torch.allclose(total(x), target(x))

    with pytest.raises(ValueError, match="has no accessibility branch"):
        _named(_multitask_model(), *flags, "--branch", "accessibility")


def test_named_readout_takes_a_saved_basis(tmp_path: Path):
    """A lineage basis is built once in Python, saved, and named by its file."""
    lineage = ContrastBasis.lineage(
        _TASKS, [("lymphoid_vs_myeloid", ["B_cell", "T_cell"], ["Monocyte"]),
                 ("B_vs_T", ["B_cell"], ["T_cell"])]
    )  # fmt: skip
    path = tmp_path / "lineage.json"
    lineage.save(path)
    model = _multitask_model()
    x = torch.randn(2, 4, _INPUT_LEN)
    target, _, _, _, record = _named(
        model, "--quantity", "log_counts", "--basis", str(path), "--basis-row", "B_vs_T"
    )
    assert record["basis"] == {"kind": "lineage", "row": "B_vs_T"}
    with torch.no_grad():
        expected = (model(x).log_counts * torch.tensor(lineage.row("B_vs_T")).float()).sum(-1)
        torch.testing.assert_close(target(x), expected, rtol=1e-5, atol=1e-5)

    # Saved over other tasks than the model's: refused, the rows are weights by position.
    other = tmp_path / "other.json"
    ContrastBasis.absolute(["x", "y", "z"]).save(other)
    with pytest.raises(ValueError, match="must be equal"):
        _named(model, "--quantity", "log_counts", "--basis", str(other), "--basis-row", "x")


def test_named_readout_names_its_rows_in_errors():
    model = _multitask_model()
    with pytest.raises(ValueError, match="--basis-row is needed.*B_cell_vs_rest"):
        _named(model, "--quantity", "log_counts", "--basis", "one_vs_rest")
    with pytest.raises(ValueError, match="'0' is not a row of the absolute basis.*B_cell"):
        _named(model, "--quantity", "log_counts", "--basis-row", "0")
    with pytest.raises(ValueError, match="window applies to the"):
        _named(model, "--quantity", "log_counts", "--basis-row", "B_cell", "--window-start", "3")  # fmt: skip


def test_named_readout_of_one_task_needs_no_row():
    torch.manual_seed(0)
    model = BPNet(
        output_channels=["only"], input_len=_INPUT_LEN, output_len=_N_BINS, **_SMALL
    ).eval()
    args = _parse_args(_REQUIRED + ["--quantity", "profile_shape"])
    record = named_readout(args, model, ["only"], _N_BINS).record
    assert record["basis"] == {"kind": "absolute", "row": "only"}


# ---------------------------------------------------------------- the estimators of the library


def test_an_estimator_of_the_library_needs_the_readout_by_name():
    """saliency, input_x_gradient and expected_ig take the readout and its weights apart,
    which --target-mode does not give."""
    for method in ("expected_ig", "saliency", "input_x_gradient"):
        with pytest.raises(SystemExit, match="2"):
            _parse_args(_REQUIRED + ["--attribution-method", method])
        args = _parse_args(
            _REQUIRED
            + ["--attribution-method", method, "--quantity", "log_counts", "--basis-row", "B_cell"]
        )  # fmt: skip
        assert args.attribution_method == method


def test_the_references_belong_to_expected_ig():
    args = _parse_args(
        _REQUIRED
        + ["--attribution-method", "expected_ig", "--quantity", "log_counts",
           "--basis-row", "B_cell", "--n-references", "8", "--ig-engine", "backend"]
    )  # fmt: skip
    assert (args.n_references, args.ig_engine, args.ig_steps) == (8, "backend", 64)
    with pytest.raises(SystemExit, match="2"):
        _parse_args(_REQUIRED + ["--n-references", "8"])  # integrated_gradients
    with pytest.raises(SystemExit, match="2"):
        _parse_args(
            _REQUIRED
            + ["--attribution-method", "expected_ig", "--quantity", "log_counts",
               "--basis-row", "B_cell", "--n-references", "0"]
        )  # fmt: skip
