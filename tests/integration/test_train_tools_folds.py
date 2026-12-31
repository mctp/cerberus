"""Fold selection and hand-off checks for two-phase differential BPNet training."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from cerberus.config import GenomeConfig
from cerberus.experiment import experiment_config, load_experiment
from tools import train_multitask_differential_bpnet as tool


def _condition_peaks(tmp_path: Path) -> tuple[Path, Path]:
    a, b = tmp_path / "a.bed", tmp_path / "b.bed"
    a.write_text("chr1\t100\t200\n")
    b.write_text("chr1\t150\t250\n")
    return a, b


def _differential_argv(tmp_path: Path) -> list[str]:
    a, b = _condition_peaks(tmp_path)
    return [
        "--bigwig-a", "a.bw", "--peaks-a", str(a),
        "--bigwig-b", "b.bw", "--peaks-b", str(b),
        "--fasta", str(tmp_path / "genome.fa"),
        "--data-dir", str(tmp_path / "data"),
        "--output-dir", str(tmp_path / "out"),
    ]  # fmt: skip


def _nothing(*args: Any, **kwargs: Any) -> None:
    return None


def _run_tool(
    fold_argv: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> tuple[dict[str, Any], list[tuple[str, dict[str, Any]]]]:
    genome: dict[str, Any] = {}
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_genome_config(**kwargs: Any) -> GenomeConfig:
        genome.update(kwargs)
        return GenomeConfig.model_construct(**kwargs)

    monkeypatch.setattr(tool, "train_single", lambda **kw: calls.append(("single", kw)))
    monkeypatch.setattr(tool, "train_multi", lambda **kw: calls.append(("multi", kw)))
    monkeypatch.setattr(tool, "create_genome_config", fake_genome_config)
    monkeypatch.setattr(
        tool,
        "_find_phase1_checkpoint",
        lambda directory, fold: Path(directory) / f"fold_{fold}" / "model.pt",
    )
    monkeypatch.setattr(tool, "_plot_phase2_losses", _nothing)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_multitask_differential_bpnet.py",
            *_differential_argv(tmp_path),
            *fold_argv,
        ],
    )
    tool.main()
    return genome, calls


def test_fold_flags_reach_genome_config_and_train_single(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """A region-level split (AlphaGenome FOLD_1, Borzoi) and the chosen validation and test folds
    are the ones the run trains on."""
    fold_argv = [
        "--fold-type", "bed_partition",
        "--fold-bed", "folds.bed.gz",
        "--num-folds", "8",
        "--val-fold", "3",
        "--test-fold", "4",
    ]  # fmt: skip
    genome, calls = _run_tool(fold_argv, monkeypatch, tmp_path)
    assert genome["fold_type"] == "bed_partition"
    assert genome["fold_args"] == {
        "k": 8,
        "val_fold": 3,
        "test_fold": 4,
        "path": "folds.bed.gz",
    }
    assert [kind for kind, _ in calls] == ["single"] * 2
    for _, kwargs in calls:
        assert kwargs["test_fold"] == 4
        assert kwargs["val_fold"] == 3


def test_default_folds_are_the_five_fold_chromosome_split(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Without fold flags the tools keep the split they always used."""
    genome, calls = _run_tool([], monkeypatch, tmp_path)
    assert genome["fold_type"] == "chrom_partition"
    assert genome["fold_args"] == {"k": 5, "val_fold": 1, "test_fold": 0}
    for _, kwargs in calls:
        assert kwargs["test_fold"] == 0
        assert kwargs["val_fold"] == 1


def test_multi_fold_runs_take_no_single_fold(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """``train_multi`` walks every fold; it has no ``test_fold`` / ``val_fold`` argument."""
    genome, calls = _run_tool(["--multi", "--num-folds", "4"], monkeypatch, tmp_path)
    assert genome["fold_args"]["k"] == 4
    assert [kind for kind, _ in calls] == ["multi"] + ["single"] * 4
    for test, (_, kwargs) in enumerate(calls[1:]):
        assert (kwargs["test_fold"], kwargs["val_fold"]) == (test, (test + 1) % 4)
        weights = kwargs["model_config"].pretrained[0].weights_path
        assert weights.endswith(f"phase1/multi-fold/fold_{test}/model.pt")
    _, all_folds = calls[0]
    assert "test_fold" not in all_folds
    assert "val_fold" not in all_folds


def test_phase1_only_does_not_require_a_phase2_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _, calls = _run_tool(["--skip-phase2"], monkeypatch, tmp_path)
    assert len(calls) == 1
    assert not calls[0][1]["model_config"].pretrained


def test_reused_phase1_keeps_the_yaml_backbone_and_targets(
    tiny: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    saved = experiment_config(
        load_experiment(
            [tiny["config"]],
            [
                "data_config.targets={a: a.bw, b: b.bw}",
                "data_config.target_scale=0.25",
                f"data_config.target_fit={tmp_path}/normalization.json",
                "data_config.target_fit_id=fit1",
                "model_config={backbone: bpnet, task_structure: multitask, "
                "backbone_args: {bpnet: {filters: 8, n_dilated_layers: 2, batch_norm: true}}}",
            ],
        )
    )
    monkeypatch.setattr(tool, "check_phase_split", lambda *args, **kw: saved)
    _, [(_, call)] = _run_tool(
        ["--skip-phase1", "--phase1-dir", str(tmp_path)], monkeypatch, tmp_path
    )
    assert call["model_config"].model_cls == "cerberus.models.bpnet.BPNet"
    assert call["model_config"].model_args == saved.model_config_.model_args
    assert call["data_config"] == saved.data_config
    with pytest.raises(ValueError, match="Incomplete normalization"):
        call["data_config"].validate_target_fit(saved.genome_config, (0, 1))
    assert call["sampler_config"].padded_size == saved.data_config.input_len


def test_differential_phases_read_the_checkpoint_of_the_fold_they_trained(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Two single-fold runs into one output directory leave ``fold_0`` and ``fold_2`` side by
    side. Phase 2 of the second run starts from Phase 1 of test fold 2, and interpretation
    reads Phase 2 of test fold 2, not the first ``model.pt`` found."""
    phase2_starts: list[str] = []
    interpreted: list[Path] = []

    def fake_train_single(**kwargs: Any) -> None:
        pretrained = kwargs["model_config"].pretrained
        if pretrained:
            phase2_starts.append(pretrained[0].weights_path)
        fold_dir = Path(kwargs["root_dir"]) / f"fold_{kwargs['test_fold']}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        (fold_dir / "model.pt").write_bytes(b"")

    monkeypatch.setattr(tool, "train_single", fake_train_single)
    monkeypatch.setattr(
        tool, "create_genome_config", lambda **kw: GenomeConfig.model_construct(**kw)
    )
    monkeypatch.setattr(tool, "_plot_phase2_losses", _nothing)
    monkeypatch.setattr(
        tool,
        "run_interpretation",
        lambda args, model_path, *rest: interpreted.append(model_path),
    )

    def run(*extra: str) -> None:
        argv = [*_differential_argv(tmp_path), "--val-fold", "3", "--interpret", *extra]
        monkeypatch.setattr(
            sys, "argv", ["train_multitask_differential_bpnet.py", *argv]
        )
        tool.main()

    run("--test-fold", "0")
    run("--test-fold", "2")
    phase1 = (tmp_path / "out" / "phase1" / "single-fold").resolve()
    phase2 = (tmp_path / "out" / "phase2" / "single-fold").resolve()
    assert phase2_starts == [
        str(phase1 / "fold_0" / "model.pt"),
        str(phase1 / "fold_2" / "model.pt"),
    ]
    assert interpreted == [
        phase2 / "fold_0" / "model.pt",
        phase2 / "fold_2" / "model.pt",
    ]

    # Reusing both phases reads the same fold's models.
    run(
        "--test-fold",
        "2",
        "--skip-phase1",
        "--phase1-dir",
        str(phase1),
        "--skip-phase2",
        "--name-a",
        "cond_a",
        "--name-b",
        "cond_b",
    )
    assert len(phase2_starts) == 2
    assert interpreted[-1] == phase2 / "fold_2" / "model.pt"


@pytest.mark.parametrize(
    ("devices", "accelerator", "precision"),
    [
        ("1", "gpu", "bf16"),
        ("2", "gpu", "bf16"),
        ("2", "auto", "bf16"),
        ("2", "gpu", "full"),
        ("2", "cpu", "full"),
        ("0,1", "gpu", "full"),
    ],
)
def test_bpnet_phase2_count_only_without_freeze(
    devices: str,
    accelerator: str,
    precision: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    _, calls = _run_tool(
        ["--accelerator", accelerator, "--devices", devices, "--precision", precision],
        monkeypatch,
        tmp_path,
    )
    phase1, phase2 = (call for _, call in calls)
    assert phase1["strategy"] == (
        "ddp_find_unused_parameters_false"
        if (devices, accelerator, precision) == ("2", "gpu", "bf16")
        else "auto"
    )
    assert phase2["strategy"] == (
        "auto" if devices == "1" else "ddp_find_unused_parameters_true"
    )
    assert phase2["precision"] == ("bf16-mixed" if precision == "bf16" else "32-true")
    assert phase2["model_config"].loss_args["noise_floor"] == {
        "quantile": 0.1,
        "n_samples": 2000,
    }


def test_bpnet_reverse_alphabetical_conditions_keep_b_minus_a(monkeypatch, tmp_path):
    _, calls = _run_tool(
        [
            "--name-a",
            "LNCAP",
            "--name-b",
            "22Rv1",
            "--phase2-pseudocount-override",
            "1.0",
            "--test-fold",
            "2",
            "--val-fold",
            "0",
        ],
        monkeypatch,
        tmp_path,
    )
    for _, call in calls:
        assert call["val_fold"] == 0
        assert call["model_config"].model_args["output_channels"] == [
            "22Rv1",
            "LNCAP",
        ]
    model = calls[1][1]["model_config"]
    for args in (model.loss_args, model.metrics_args):
        assert (args["cond_a_idx"], args["cond_b_idx"]) == (1, 0)
    assert model.count_pseudocount == 1.0
    assert "noise_floor" not in model.loss_args


def test_both_phases_use_one_consensus_or_the_supplied_bed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    for shared in (False, True):
        bed = tmp_path / "shared.bed"
        bed.write_text("chr1\t100\t200\nchr1\t150\t250\n")
        flags = ["--peaks", str(bed)] if shared else []
        _, calls = _run_tool(flags, monkeypatch, tmp_path)
        paths = {
            Path(kw["sampler_config"].sampler_args["intervals_path"]) for _, kw in calls
        }
        assert len(paths) == 1
        if shared:
            assert paths == {bed}
        else:
            assert paths.pop().read_text() == "chr1\t100\t250\n"


def test_differential_bpnet_requires_a_pair_only_without_shared_peaks(
    monkeypatch: pytest.MonkeyPatch,
):
    args = ["bpnet", "--bigwig-a", "a.bw", "--bigwig-b", "b.bw", "--output-dir", "out"]
    monkeypatch.setattr(sys, "argv", [*args, "--peaks-a", "a.bed"])
    with pytest.raises(SystemExit):
        tool.get_args()
    monkeypatch.setattr(sys, "argv", [*args, "--peaks", "shared.bed"])
    assert tool.get_args().peaks == "shared.bed"


def test_phase2_auto_device_count_and_explicit_strategy(
    monkeypatch: pytest.MonkeyPatch,
):
    from tools import _differential_cli as diff

    monkeypatch.setattr(diff.torch.cuda, "device_count", lambda: 2)
    assert (
        diff.phase2_precision("bf16", "auto", "auto")["strategy"]
        == "ddp_find_unused_parameters_true"
    )
    assert diff.phase2_precision("full", "cpu", "auto")["strategy"] == "auto"
    monkeypatch.setattr(diff, "get_precision_kwargs", lambda *_: {"strategy": "fsdp"})
    assert diff.phase2_precision("full", "gpu", 2)["strategy"] == "fsdp"


def test_validation_follows_test_and_never_overlaps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    for flags, expected in [([], 2), (["--val-fold", "0"], 0)]:
        _, calls = _run_tool(["--test-fold", "1", *flags], monkeypatch, tmp_path)
        assert [(c["test_fold"], c["val_fold"]) for _, c in calls] == [
            (1, expected)
        ] * 2
    with pytest.raises(ValueError, match="must differ"):
        _run_tool(["--test-fold", "1", "--val-fold", "1"], monkeypatch, tmp_path)


@pytest.mark.parametrize(
    "flags, expected",
    [
        ("", 150.0),
        ("--count-pseudocount 42 --target-scale 0.01 --input-scale cpm", 0.42),
        (
            "--pseudocount-reads 1 --read-length 100 --input-scale cpm "
            "--total-reads 50000000 --count-pseudocount 42 --target-scale 0.5",
            1.0,
        ),
    ],
)
def test_phase1_pseudocount_uses_target_units(
    flags: str, expected: float, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _, calls = _run_tool(["--skip-phase2", *flags.split()], monkeypatch, tmp_path)
    assert calls[0][1]["model_config"].count_pseudocount == pytest.approx(expected)


def test_phase1_requires_read_depth_for_read_equivalent_cpm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    with pytest.raises(ValueError, match="total_reads"):
        _run_tool(
            ["--skip-phase2", "--pseudocount-reads", "1", "--input-scale", "cpm"],
            monkeypatch,
            tmp_path,
        )
