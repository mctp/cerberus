"""Tests for the ChromBPNet multi-task differential phase-2 trainer.

Pins the small helpers (fold-dir resolution, model.pt discovery, bias
freezing, accessibility-only export).  The end-to-end
``train_single`` call is not exercised here -- it needs a real
DataModule.
"""

from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path

import pytest
import torch

from cerberus.experiment import dump_experiment, experiment_config, load_experiment

_TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from tools.train_chrombpnet_multitask_differential import (  # noqa: E402
    _find_model_pt,
    _find_phase1_fold_dir,
    _freeze_accessibility_except_count_dense,
    _phase1,
    export_accessibility_checkpoints,
)

# ---------------------------------------------------------------------------
# _find_phase1_fold_dir + _find_model_pt
# ---------------------------------------------------------------------------


def test_find_phase1_fold_dir_picks_fold_subdirectory(tmp_path: Path):
    (tmp_path / "fold_0").mkdir()
    assert _find_phase1_fold_dir(tmp_path, 0) == tmp_path / "fold_0"


def test_find_phase1_fold_dir_accepts_flat_checkpoint(tmp_path: Path):
    """When the checkpoint dir already contains model.pt directly, treat
    it as the fold dir (single-fold flat layout)."""
    (tmp_path / "model.pt").write_bytes(b"")
    assert _find_phase1_fold_dir(tmp_path, 0) == tmp_path


def test_find_phase1_fold_dir_raises_when_neither_layout(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="fold_0"):
        _find_phase1_fold_dir(tmp_path, 0)


def test_find_model_pt_prefers_top_level(tmp_path: Path):
    (tmp_path / "model.pt").write_bytes(b"top")
    (tmp_path / "lightning_logs" / "version_0").mkdir(parents=True)
    (tmp_path / "lightning_logs" / "version_0" / "model.pt").write_bytes(b"nested")
    assert _find_model_pt(tmp_path) == tmp_path / "model.pt"


def test_find_model_pt_falls_back_to_nested(tmp_path: Path):
    nested = tmp_path / "lightning_logs" / "version_0" / "model.pt"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"nested")
    assert _find_model_pt(tmp_path) == nested


def test_find_model_pt_raises_when_absent(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        _find_model_pt(tmp_path)


@pytest.mark.parametrize("bias", ["trainable", "none"])
def test_phase1_checks_the_model_class_resolved_from_a_selector(
    tmp_path: Path, bias: str
):
    examples = _TOOLS_DIR.parent / "examples/configs"
    raw = load_experiment(
        [examples / f"{block}.yaml" for block in ("data", "sampler", "model", "train")],
        [
            "genome_config={name: hg38, fasta_path: hg38.fa, exclude_intervals: {}, "
            "allowed_chroms: [chr1], chrom_sizes: {chr1: 10000}, "
            "fold_type: chrom_partition, fold_args: {k: 3, test_fold: 0, val_fold: 1}}",
            "data_config.targets={a: a.bw, b: b.bw}",
            f"model_config.bias={bias}",
        ],
    )
    config = experiment_config(raw)
    record = config.model_dump(mode="json", by_alias=True)
    if bias == "none":
        record["model_config"]["name"] = "MultitaskChromBPNet"
    else:
        assert "ChromBPNet" not in record["model_config"]["name"]
    folder = tmp_path / "fold_0"
    folder.mkdir()
    (folder / "hparams.yaml").write_text(dump_experiment(record))
    checkpoint = folder / "model.pt"
    checkpoint.touch()
    args = Namespace(phase1_checkpoint_dir=tmp_path, phase1_model=None, multi=False)

    if bias == "none":
        with pytest.raises(ValueError, match=r"requires a MultitaskChromBPNet.*Pomeranian"):
            _phase1(args, 0)
    else:
        assert _phase1(args, 0) == (config, checkpoint.resolve())


# ---------------------------------------------------------------------------
# count-head-only freezing
# ---------------------------------------------------------------------------


class _AccessibilityBranch(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.trunk = torch.nn.Linear(4, 4)
        self.count_dense = torch.nn.Linear(4, 2)


class _ChromBPNetLike(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.accessibility_model = _AccessibilityBranch()
        self.bias_model = torch.nn.Linear(4, 1)


class _CompiledLike(torch.nn.Module):
    def __init__(self, original: torch.nn.Module) -> None:
        super().__init__()
        self._orig_mod = original


def test_freeze_accessibility_except_count_dense_leaves_only_count_head_trainable():
    model = _ChromBPNetLike()

    _freeze_accessibility_except_count_dense(model)

    assert not model.accessibility_model.trunk.weight.requires_grad
    assert not model.accessibility_model.trunk.bias.requires_grad
    assert not model.accessibility_model.trunk.training
    assert model.accessibility_model.count_dense.training
    assert model.accessibility_model.count_dense.weight.requires_grad
    assert model.accessibility_model.count_dense.bias.requires_grad
    assert model.bias_model.weight.requires_grad


def test_freeze_accessibility_except_count_dense_handles_compiled_wrapper():
    model = _ChromBPNetLike()
    wrapped = _CompiledLike(model)

    _freeze_accessibility_except_count_dense(wrapped)

    assert not model.accessibility_model.trunk.weight.requires_grad
    assert model.accessibility_model.count_dense.weight.requires_grad


def test_freeze_accessibility_except_count_dense_requires_accessibility_branch():
    with pytest.raises(AttributeError, match="accessibility_model"):
        _freeze_accessibility_except_count_dense(torch.nn.Linear(4, 1))


# ---------------------------------------------------------------------------
# _export_accessibility_checkpoints
# ---------------------------------------------------------------------------


def test_export_accessibility_checkpoints_writes_chrombpnet_wo_bias(tmp_path: Path):
    fold_dir = tmp_path / "fold_0"
    fold_dir.mkdir()
    full_state_dict = {
        "accessibility_model.x": torch.zeros(2),
        "bias_model.y": torch.ones(2),
        "bias_logcount_offset": torch.tensor(0.0),
    }
    torch.save(full_state_dict, fold_dir / "model.pt")
    other_fold = tmp_path / "fold_1"
    other_fold.mkdir()
    torch.save(full_state_dict, other_fold / "model.pt")

    export_accessibility_checkpoints([fold_dir])

    out = fold_dir / "chrombpnet_wo_bias.pt"
    assert out.exists()
    acc_sd = torch.load(out, map_location="cpu", weights_only=True)
    assert set(acc_sd.keys()) == {"x"}
    assert not (other_fold / "chrombpnet_wo_bias.pt").exists()


@pytest.mark.integration
def test_phase2_uses_matching_models_and_preserves_zero(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from cerberus.config import DataConfig
    from tools import train_chrombpnet_multitask_differential as tool

    peaks = tmp_path / "peaks.bed"
    peaks.touch()
    for i in range(3):
        folder = tmp_path / f"fold_{i}"
        folder.mkdir()
        (folder / "hparams.yaml").touch()
        (folder / "model.pt").touch()

    names = ["B", "B", "B"]

    def configuration(path, *, expected_genome: object = None):
        i = int(path.name[-1])
        return SimpleNamespace(
            genome_config=SimpleNamespace(
                fold_args={"k": 3, "test_fold": i, "val_fold": (i + 1) % 3}
            ),
            model_config_=SimpleNamespace(
                name="MultitaskChromBPNet",
                model_cls="cerberus.models.MultitaskChromBPNet",
                model_args={},
            ),
            data_config=DataConfig.model_construct(
                input_len=256, targets={"A": Path("a.bw"), names[i]: Path("b.bw")}
            ),
        )

    calls = []
    monkeypatch.setattr(tool, "load_fold_config", configuration)
    monkeypatch.setattr(tool, "export_accessibility_checkpoints", lambda out: None)
    monkeypatch.setattr(tool, "train_single", lambda **kwargs: calls.append(kwargs))
    argv = [
        "phase2",
        "--phase1-checkpoint-dir",
        str(tmp_path),
        "--output-dir",
        str(tmp_path / "out"),
        "--peaks",
        str(peaks),
        "--phase2-pseudocount-quantile",
        "0.25",
        "--phase2-pseudocount-samples",
        "37",
        "--cond-a-idx",
        "1",
        "--cond-b-idx",
        "0",
    ]
    monkeypatch.setattr(sys, "argv", [*argv, "--multi"])
    tool.main()
    assert [(c["test_fold"], c["val_fold"]) for c in calls] == [(0, 1), (1, 2), (2, 0)]
    for i, call in enumerate(calls):
        config = call["model_config"]
        assert config.loss_args["noise_floor"] == {"quantile": 0.25, "n_samples": 37}
        for settings in (config.loss_args, config.metrics_args):
            assert (settings["cond_a_idx"], settings["cond_b_idx"]) == (1, 0)
        assert [spec.pattern for spec in config.freeze] == ["bias_model"]
        (weights,) = config.pretrained
        assert weights.weights_path == str(tmp_path / f"fold_{i}/model.pt")
        assert weights.source is weights.target is None
    names[2] = "C"
    with pytest.raises(ValueError, match="target names"):
        tool.main()
    assert len(calls) == 3
    names[2] = "B"
    monkeypatch.setattr(
        sys, "argv", [*argv, "--phase1-fold", "2", "--phase2-pseudocount-override", "0"]
    )
    tool.main()
    assert calls[-1]["val_fold"] == 0
    assert calls[-1]["model_config"].count_pseudocount == 0.0
    assert "noise_floor" not in calls[-1]["model_config"].loss_args
    monkeypatch.setattr(sys, "argv", [*argv, "--multi", "--phase1-model", "single.pt"])
    with pytest.raises(ValueError, match="cannot share"):
        tool.main()
    (tmp_path / "fold_2/model.pt").unlink()
    with pytest.raises(FileNotFoundError):
        monkeypatch.setattr(sys, "argv", [*argv, "--multi"])
        tool.main()
    assert len(calls) == 4
