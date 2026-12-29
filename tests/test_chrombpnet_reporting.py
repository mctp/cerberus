"""Tests for the ChromBPNet stage-2 trainer's reporting helpers.

Covers the CLI-construction logic in
``tools.train_chrombpnet._run_prediction_evaluation`` without actually
invoking ``export_predictions.py`` -- subprocess.run is patched so the
test asserts the constructed argv rather than running the subprocess.
"""

import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

# The trainer uses a sibling ``from _pseudocount_cli import ...`` that
# resolves naturally when the file is run as a script (sys.path[0] is
# ``tools/``).  When pytest imports it as ``tools.train_chrombpnet`` the
# sibling lookup fails, so explicitly add ``tools/`` to sys.path before
# the import.
_TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from tools._chrombpnet_cli import (  # noqa: E402
    export_accessibility_checkpoints,
    plot_training_curves,
)
from tools.train_chrombpnet import (  # noqa: E402
    _run_prediction_evaluation,
)


def _predict_eval_args(**overrides):
    args = Namespace(
        peaks="peaks.bed.gz",
        bigwig="signal.bw",
        batch_size=32,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_run_prediction_evaluation_defaults_include_background(tmp_path: Path):
    args = _predict_eval_args()

    with patch("tools.train_chrombpnet.subprocess.run") as run:
        _run_prediction_evaluation(args, tmp_path / "single-fold")

    cmd = run.call_args.args[0]
    assert run.call_args.kwargs == {"check": True}
    assert cmd[1].endswith("export_predictions.py")
    assert cmd[2] == str(tmp_path / "single-fold")
    assert "--include-background" in cmd
    assert "--background-ratio" not in cmd
    assert cmd[cmd.index("--batch_size") + 1] == "128"
    assert cmd[cmd.index("--eval-split") + 1] == "test"
    assert cmd[cmd.index("--use_folds") + 1] == "test"
    assert cmd[cmd.index("--seed") + 1] == "1234"
    assert Path(cmd[cmd.index("--output") + 1]).name == "predictions.tsv.gz"


def test_export_accessibility_checkpoints_strips_to_acc_only(tmp_path: Path):
    """``chrombpnet_wo_bias.pt`` contains only ``accessibility_model.*`` keys
    (with the prefix stripped) -- ``bias_model.*`` and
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


def test_only_requested_fold_and_completed_version_are_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from importlib import import_module
    from unittest.mock import Mock

    older, new = tmp_path / "fold_0", tmp_path / "fold_2"
    for fold in (older, new):
        fold.mkdir()
        torch.save({"accessibility_model.x": torch.ones(2)}, fold / "model.pt")
        (fold / "model.json").write_text('{"version": "version_1"}')
        for version in range(3):
            directory = fold / "lightning_logs" / f"version_{version}"
            directory.mkdir(parents=True)
            (directory / "metrics.csv").touch()
    plot = Mock()
    monkeypatch.setattr(import_module("plot_training_results"), "plot_metrics", plot)
    export_accessibility_checkpoints([new])
    plot_training_curves([new])
    assert (new / "chrombpnet_wo_bias.pt").is_file()
    assert not (older / "chrombpnet_wo_bias.pt").exists()
    latest = new / "lightning_logs/version_1"
    plot.assert_called_once_with(latest / "metrics.csv", latest)

    # Phase 2 uses the same receipt. Only its published version has a readable CSV.
    from tools.train_multitask_differential_bpnet import _plot_phase2_losses

    (latest / "metrics.csv").write_text("step,train_delta_loss,val_delta_loss\n1,0.2,0.4\n")
    _plot_phase2_losses(new, tmp_path / "plots")
    assert (tmp_path / "plots/phase2_losses.png").stat().st_size > 0
