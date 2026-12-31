"""Checkpoint selection and contrast direction in differential BPNet."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pytest

# Tool entry points import their siblings from the tools directory.
_TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))


def _load_tool_module():
    tool_path = _TOOLS_DIR / "train_multitask_differential_bpnet.py"
    spec = importlib.util.spec_from_file_location(
        "train_multitask_differential_bpnet", tool_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# _find_phase1_checkpoint
# ---------------------------------------------------------------------------


def test_find_phase1_checkpoint_finds_nested_model_pt(tmp_path: Path):
    """``_find_phase1_checkpoint`` must locate ``model.pt`` inside a fold
    subdir (standard ``train_single`` / ``train_multi`` layout)."""
    tool = _load_tool_module()
    fold_dir = tmp_path / "fold_0" / "version_0"
    fold_dir.mkdir(parents=True)
    ckpt = fold_dir / "model.pt"
    ckpt.write_bytes(b"")
    result = tool._find_phase1_checkpoint(tmp_path, 0)
    assert result == ckpt


def test_find_phase1_checkpoint_reads_the_requested_fold(tmp_path: Path):
    """A ``single-fold`` directory reused for another ``--test-fold`` holds
    several folds; the checkpoint of the fold being trained is the one read."""
    tool = _load_tool_module()
    for fold in (0, 2, 10):
        (tmp_path / f"fold_{fold}").mkdir()
        (tmp_path / f"fold_{fold}" / "model.pt").write_bytes(b"")
    for fold in (0, 2, 10):
        expected = tmp_path / f"fold_{fold}" / "model.pt"
        assert tool._find_phase1_checkpoint(tmp_path, fold) == expected
        # ``--phase1-dir`` may also be the fold directory itself.
        assert tool._find_phase1_checkpoint(tmp_path / f"fold_{fold}", fold) == expected
    with pytest.raises(FileNotFoundError, match="test fold 1"):
        tool._find_phase1_checkpoint(tmp_path, 1)
    with pytest.raises(FileNotFoundError, match="test fold 2"):
        tool._find_phase1_checkpoint(tmp_path / "fold_0", 2)


def test_find_phase1_checkpoint_takes_a_copied_checkpoint_directory(tmp_path: Path):
    """``--phase1-dir`` may be a directory that holds ``model.pt`` under a name
    that says nothing about folds; a symlink named ``fold_<n>`` keeps its name."""
    tool = _load_tool_module()
    copied = tmp_path / "best_phase1"
    copied.mkdir()
    (copied / "model.pt").write_bytes(b"")
    assert tool._find_phase1_checkpoint(copied, 3) == copied / "model.pt"
    link = tmp_path / "fold_3"
    link.symlink_to(copied, target_is_directory=True)
    assert tool._find_phase1_checkpoint(link, 3) == link / "model.pt"
    with pytest.raises(FileNotFoundError, match="test fold 1"):
        tool._find_phase1_checkpoint(link, 1)


def test_contrast_follows_names_after_signal_sorting():
    tool = _load_tool_module()
    args = argparse.Namespace(name_a="LNCAP", name_b="22Rv1")
    assert tool._condition_indices(args) == (1, 0)
    args.name_b = "LNCAP"
    with pytest.raises(ValueError, match="distinct"):
        tool._condition_indices(args)


def test_phase1_reuse_resolves_names_by_track_and_checks_explicit_labels(
    tmp_path: Path,
):
    from types import SimpleNamespace

    tool = _load_tool_module()
    a, b = tmp_path / "a.bw", tmp_path / "b.bw"
    args = argparse.Namespace(
        name_a=None, name_b=None, skip_phase2=False, bigwig_a=a, bigwig_b=b
    )
    saved = SimpleNamespace(
        model_config_=SimpleNamespace(model_args={"output_channels": ["A", "Z"]}),
        data_config=SimpleNamespace(targets={"Z": a, "A": b}),
    )
    with pytest.raises(ValueError, match="without hparams"):
        tool._reuse_conditions(args, None)
    tool._reuse_conditions(args, saved)
    assert (args.name_a, args.name_b) == ("Z", "A")
    args.name_a, args.name_b = "A", "Z"
    with pytest.raises(ValueError, match="belongs to"):
        tool._reuse_conditions(args, saved)
    args.bigwig_a, args.bigwig_b = b, a
    tool._reuse_conditions(args, saved)
    args.bigwig_a, args.bigwig_b = tmp_path / "moved-a.bw", tmp_path / "moved-b.bw"
    tool._reuse_conditions(args, saved)
    args.name_b = "X"
    with pytest.raises(ValueError, match="saved channels"):
        tool._reuse_conditions(args, saved)
    args.name_a = args.name_b = None
    args.bigwig_a = tmp_path / "moved.bw"
    with pytest.raises(ValueError, match="track paths"):
        tool._reuse_conditions(args, saved)


def test_find_phase1_checkpoint_raises_if_missing(tmp_path: Path):
    """Clean error when no checkpoint exists under the given directory."""
    tool = _load_tool_module()
    with pytest.raises(FileNotFoundError, match="No model.pt"):
        tool._find_phase1_checkpoint(tmp_path, 0)


def test_interpretation_reads_the_test_fold_and_reverses_with_condition_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from unittest.mock import Mock

    import numpy as np
    import torch

    captum = pytest.importorskip("captum.attr")
    tool = _load_tool_module()
    argv = [
        "bpnet", "--bigwig-a", "a.bw", "--bigwig-b", "b.bw",
        "--peaks-a", "a.bed", "--peaks-b", "b.bed", "--output-dir", str(tmp_path),
        "--multi", "--num-folds", "3", "--test-fold", "2", "--val-fold", "0",
        "--filters", "8", "--n-layers", "2", "--input-len", "256", "--output-len", "128",
        "--dls-n-baselines", "3",
    ]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    args = tool.get_args()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        net = tool.MultitaskBPNet(
            input_len=256,
            output_len=128,
            output_channels=["A", "Z"],
            filters=8,
            n_dilated_layers=2,
            profile_kernel_size=75,
            residual_architecture=args.residual_architecture,
        )
    checkpoint = tmp_path / "model.pt"
    torch.save(net.state_dict(), checkpoint)
    dm = Mock()
    tokens = torch.randint(4, (1, 256), generator=torch.Generator().manual_seed(7))
    inputs = torch.nn.functional.one_hot(tokens, 4).transpose(1, 2).float()
    dm.return_value.test_dataloader.return_value = [{"inputs": inputs}]
    monkeypatch.setattr(tool, "CerberusDataModule", dm)
    monkeypatch.setattr(tool, "subprocess", Mock())
    tool.subprocess.run.return_value.returncode = 0
    original = captum.DeepLiftShap.attribute

    def score(dls, x, baselines):
        assert x.shape == (1, 4, 256)
        assert baselines.shape == (3, 4, 256)
        return original(dls, x, baselines=baselines)

    monkeypatch.setattr(captum.DeepLiftShap, "attribute", score)
    scores = []
    for args.name_a, args.name_b in [("Z", "A"), ("A", "Z")]:
        tool.run_interpretation(
            args, checkpoint, tmp_path / "peaks.bed", tmp_path, Mock()
        )
        assert dm.call_args.kwargs["test_fold"] == 2
        assert dm.call_args.kwargs["val_fold"] == 0
        with np.load(tmp_path / "interpretation/fold_2/attr.npz") as result:
            scores.append(result["arr_0"])
    assert np.any(scores[0])
    np.testing.assert_allclose(scores[0], -scores[1], atol=1e-6)


def test_plot_phase2_uses_the_published_version(tmp_path: Path):
    fold = tmp_path / "fold_2"
    for version in range(3):
        (fold / "lightning_logs" / f"version_{version}").mkdir(parents=True)
    (fold / "model.json").write_text('{"version": "version_1"}')
    metrics = fold / "lightning_logs/version_1/metrics.csv"
    metrics.write_text("step,train_delta_loss,val_delta_loss\n1,0.2,0.4\n")

    _load_tool_module()._plot_phase2_losses(fold, tmp_path / "plots")

    assert (tmp_path / "plots/phase2_losses.png").stat().st_size > 0
