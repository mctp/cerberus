"""Tests for ``tools/train_pomeranian.py``: --val-fold / --test-fold forwarding."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Sibling-import shim: same pattern as test_train_chrombpnet_multitask.py.
_TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))


@pytest.mark.integration
def test_val_and_test_folds_reach_train_single(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Regression: the tool defined --val-fold / --test-fold but never passed
    them on, so train_single's defaults (test 0, val 1) silently won and every
    single-fold run trained on the wrong split."""
    import tools.train_pomeranian as tool

    captured: dict[str, object] = {}
    monkeypatch.setattr(tool, "train_single", lambda **kw: captured.update(kw))
    monkeypatch.setattr(tool, "train_multi", lambda **kw: captured.update(kw))
    monkeypatch.setattr(
        tool, "create_genome_config", lambda **kw: _FakeGenomeConfig(**kw)
    )
    monkeypatch.setattr(tool, "DataConfig", lambda **kw: object())
    monkeypatch.setattr(tool, "SamplerConfig", lambda **kw: object())
    monkeypatch.setattr(tool, "ModelConfig", lambda **kw: object())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_pomeranian.py",
            "--bigwig",
            "signal.bw",
            "--peaks",
            "peaks.bed",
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


class _FakeGenomeConfig:
    """Stands in for create_genome_config, which would read a real FASTA."""

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
