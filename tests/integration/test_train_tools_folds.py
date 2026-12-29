"""Fold flags of the ``train_*`` tools that used to hard-code a five-fold split.

``train_bpnet.py``, ``train_asap.py``, ``train_biasnet.py``, ``train_gopher.py``,
``train_dalmatian.py``, ``train_dalmatian_multitask.py``,
``train_multitask_differential_bpnet.py`` and
``train_chrombpnet_multitask_differential_parallel.py`` built their genome config
with ``fold_type="chrom_partition"`` and ``k=5``, and did not pass ``--val-fold`` /
``--test-fold`` to ``train_single``, whose defaults (test 0, val 1) then decided
the split. Each tool is run here through ``main()`` with training and config
construction replaced, so the test checks what reaches ``create_genome_config``
and ``train_single`` / ``train_multi``.
"""

from __future__ import annotations

import importlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from cerberus.config import GenomeConfig

# Sibling-import shim: same pattern as test_train_chrombpnet_multitask.py, so the
# tools' ``from _fold_cli import ...`` resolves under pytest.
_TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))


class _Fake:
    """Stands in for a config object; the tools only pass these on."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


def _single_task_argv(tmp_path: Path) -> list[str]:
    return [
        "--bigwig", "signal.bw",
        "--peaks", "peaks.bed",
        "--fasta", str(tmp_path / "genome.fa"),
        "--data-dir", str(tmp_path / "data"),
        "--output-dir", str(tmp_path / "out"),
    ]  # fmt: skip


def _condition_peaks(tmp_path: Path) -> tuple[Path, Path]:
    a, b = tmp_path / "a.bed", tmp_path / "b.bed"
    a.write_text("chr1\t100\t200\n")
    b.write_text("chr1\t150\t250\n")
    return a, b


def _targets_json_argv(tmp_path: Path) -> list[str]:
    spec = tmp_path / "targets.json"
    a, b = _condition_peaks(tmp_path)
    spec.write_text(
        json.dumps(
            {
                "a": {"bigwig": "a.bw", "peaks": str(a)},
                "b": {"bigwig": "b.bw", "peaks": str(b)},
            }
        )
    )
    return [
        "--targets-json", str(spec),
        "--fasta", str(tmp_path / "genome.fa"),
        "--data-dir", str(tmp_path / "data"),
        "--output-dir", str(tmp_path / "out"),
    ]  # fmt: skip


def _parallel_argv(tmp_path: Path) -> list[str]:
    return [*_targets_json_argv(tmp_path), "--pretrained-bias", "bias.pt"]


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


# tool module -> (argv builder, extra attributes to replace, training calls per run)
_TOOLS: dict[str, tuple[Callable[[Path], list[str]], dict[str, Any], int]] = {
    "train_bpnet": (_single_task_argv, {}, 1),
    "train_asap": (_single_task_argv, {}, 1),
    "train_biasnet": (_single_task_argv, {}, 1),
    "train_gopher": (_single_task_argv, {}, 1),
    "train_dalmatian": (_single_task_argv, {}, 1),
    "train_dalmatian_multitask": (_targets_json_argv, {}, 1),
    "train_chrombpnet_multitask_differential_parallel": (
        _parallel_argv,
        {
            "export_accessibility_checkpoints": _nothing,
            "plot_training_curves": _nothing,
        },
        1,
    ),
    # Phase 1 and Phase 2 each train once, on the same folds.
    "train_multitask_differential_bpnet": (
        _differential_argv,
        {
            "_find_phase1_checkpoint": lambda directory, fold: (
                Path(directory) / f"fold_{fold}" / "model.pt"
            ),
            "_plot_phase2_losses": _nothing,
        },
        2,
    ),
}


def _run_tool(
    name: str,
    fold_argv: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> tuple[dict[str, Any], list[tuple[str, dict[str, Any]]]]:
    """Run ``tools/<name>.py``'s ``main()``; return the genome-config kwargs and the training calls."""
    argv_builder, extra, _ = _TOOLS[name]
    tool = importlib.import_module(f"tools.{name}")
    genome: dict[str, Any] = {}
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_genome_config(**kwargs: Any) -> GenomeConfig:
        genome.update(kwargs)
        return GenomeConfig.model_construct(**kwargs)

    monkeypatch.setattr(tool, "train_single", lambda **kw: calls.append(("single", kw)))
    monkeypatch.setattr(tool, "train_multi", lambda **kw: calls.append(("multi", kw)))
    inputs = (
        importlib.import_module("_multitask_inputs")
        if hasattr(tool, "multitask_inputs")
        else tool
    )
    monkeypatch.setattr(inputs, "create_genome_config", fake_genome_config)
    if inputs is tool:
        monkeypatch.setattr(tool, "DataConfig", _Fake)
    monkeypatch.setattr(inputs, "SamplerConfig", _Fake)
    for config_cls in ("ModelConfig", "TrainConfig"):
        monkeypatch.setattr(tool, config_cls, _Fake)
    for attribute, replacement in extra.items():
        monkeypatch.setattr(tool, attribute, replacement)
    monkeypatch.setattr(
        sys, "argv", [f"{name}.py", *argv_builder(tmp_path), *fold_argv]
    )
    tool.main()
    return genome, calls


@pytest.mark.parametrize("name", sorted(_TOOLS))
def test_fold_flags_reach_genome_config_and_train_single(
    name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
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
    genome, calls = _run_tool(name, fold_argv, monkeypatch, tmp_path)
    assert genome["fold_type"] == "bed_partition"
    assert genome["fold_args"] == {
        "k": 8,
        "val_fold": 3,
        "test_fold": 4,
        "path": "folds.bed.gz",
    }
    assert [kind for kind, _ in calls] == ["single"] * _TOOLS[name][2]
    for _, kwargs in calls:
        assert kwargs["test_fold"] == 4
        assert kwargs["val_fold"] == 3


@pytest.mark.parametrize("name", sorted(_TOOLS))
def test_default_folds_are_the_five_fold_chromosome_split(
    name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Without fold flags the tools keep the split they always used."""
    genome, calls = _run_tool(name, [], monkeypatch, tmp_path)
    assert genome["fold_type"] == "chrom_partition"
    assert genome["fold_args"] == {"k": 5, "val_fold": 1, "test_fold": 0}
    for _, kwargs in calls:
        assert kwargs["test_fold"] == 0
        assert kwargs["val_fold"] == 1


@pytest.mark.parametrize("name", sorted(_TOOLS))
def test_multi_fold_runs_take_no_single_fold(
    name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """``train_multi`` walks every fold; it has no ``test_fold`` / ``val_fold`` argument."""
    genome, calls = _run_tool(
        name, ["--multi", "--num-folds", "4"], monkeypatch, tmp_path
    )
    assert genome["fold_args"]["k"] == 4
    if name == "train_multitask_differential_bpnet":
        assert [kind for kind, _ in calls] == ["multi"] + ["single"] * 4
        for test, (_, kwargs) in enumerate(calls[1:]):
            assert (kwargs["test_fold"], kwargs["val_fold"]) == (test, (test + 1) % 4)
            weights = kwargs["model_config"].kwargs["pretrained"][0].weights_path
            assert weights.endswith(f"phase1/multi-fold/fold_{test}/model.pt")
        calls = calls[:1]
    assert [kind for kind, _ in calls] == ["multi"]
    for _, kwargs in calls:
        assert "test_fold" not in kwargs
        assert "val_fold" not in kwargs


def test_phase1_only_does_not_require_a_phase2_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _, calls = _run_tool(
        "train_multitask_differential_bpnet", ["--skip-phase2"], monkeypatch, tmp_path
    )
    assert len(calls) == 1
    assert not calls[0][1]["model_config"].kwargs["pretrained"]


def test_differential_phases_read_the_checkpoint_of_the_fold_they_trained(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Two single-fold runs into one output directory leave ``fold_0`` and ``fold_2`` side by
    side. Phase 2 of the second run starts from Phase 1 of test fold 2, and interpretation
    reads Phase 2 of test fold 2, not the first ``model.pt`` found."""
    tool = importlib.import_module("tools.train_multitask_differential_bpnet")
    phase2_starts: list[str] = []
    interpreted: list[Path] = []

    def fake_train_single(**kwargs: Any) -> None:
        pretrained = kwargs["model_config"].kwargs["pretrained"]
        if pretrained:
            phase2_starts.append(pretrained[0].weights_path)
        fold_dir = Path(kwargs["root_dir"]) / f"fold_{kwargs['test_fold']}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        (fold_dir / "model.pt").write_bytes(b"")

    monkeypatch.setattr(tool, "train_single", fake_train_single)
    monkeypatch.setattr(
        tool, "create_genome_config", lambda **kw: GenomeConfig.model_construct(**kw)
    )
    for config_cls in ("DataConfig", "SamplerConfig", "ModelConfig", "TrainConfig"):
        monkeypatch.setattr(tool, config_cls, _Fake)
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
        "train_multitask_differential_bpnet",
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
    assert phase2["model_config"].kwargs["loss_args"]["noise_floor"] == {
        "quantile": 0.1,
        "n_samples": 2000,
    }


def test_bpnet_reverse_alphabetical_conditions_keep_b_minus_a(monkeypatch, tmp_path):
    _, calls = _run_tool(
        "train_multitask_differential_bpnet",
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
        assert call["model_config"].kwargs["model_args"]["output_channels"] == [
            "22Rv1",
            "LNCAP",
        ]
    model = calls[1][1]["model_config"].kwargs
    for field in ("loss_args", "metrics_args"):
        assert (model[field]["cond_a_idx"], model[field]["cond_b_idx"]) == (1, 0)
    assert model["count_pseudocount"] == 1.0
    assert "noise_floor" not in model["loss_args"]


def test_chrombpnet_requests_calibration_for_each_fold(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from tools import train_chrombpnet as tool

    calls = []
    monkeypatch.setattr(tool, "create_genome_config", _Fake)
    for name in (
        "export_accessibility_checkpoints",
        "plot_training_curves",
        "_run_prediction_evaluation",
    ):
        monkeypatch.setattr(tool, name, _nothing)
    monkeypatch.setattr(tool, "train_single", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_chrombpnet",
            *_single_task_argv(tmp_path),
            "--multi",
            "--num-folds",
            "3",
            "--pretrained-bias",
            "bias.pt",
            "--adjust-bias-logcounts",
            "--adjust-bias-max-batches",
            "3",
        ],
    )
    tool.main()
    assert [(c["test_fold"], c["val_fold"]) for c in calls] == [(0, 1), (1, 2), (2, 0)]
    for call in calls:
        args = call["model_config"].model_args
        assert args["bias_logcount_offset"] == "adaptive"
        assert args["bias_calibration_max_batches"] == 3


@pytest.mark.parametrize(
    "name",
    [
        "train_multitask_differential_bpnet",
        "train_dalmatian_multitask",
        "train_chrombpnet_multitask_differential_parallel",
    ],
)
def test_multitask_tools_use_one_consensus_or_the_supplied_bed(
    name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    for shared in (False, True):
        bed = tmp_path / "shared.bed"
        bed.write_text("chr1\t100\t200\nchr1\t150\t250\n")
        flags = ["--peaks", str(bed)] if shared else []
        _, calls = _run_tool(name, flags, monkeypatch, tmp_path)
        paths = {
            Path(kw["sampler_config"].kwargs["sampler_args"]["intervals_path"])
            for _, kw in calls
        }
        assert len(paths) == 1
        if shared:
            assert paths == {bed}
        else:
            assert paths.pop().read_text() == "chr1\t100\t250\n"


def test_differential_bpnet_requires_a_pair_only_without_shared_peaks(
    monkeypatch: pytest.MonkeyPatch,
):
    tool = importlib.import_module("tools.train_multitask_differential_bpnet")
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


@pytest.mark.parametrize("name", sorted(_TOOLS))
def test_validation_follows_test_and_never_overlaps(
    name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    for flags, expected in [([], 2), (["--val-fold", "0"], 0)]:
        _, calls = _run_tool(name, ["--test-fold", "1", *flags], monkeypatch, tmp_path)
        assert [(c["test_fold"], c["val_fold"]) for _, c in calls] == [
            (1, expected)
        ] * _TOOLS[name][2]
    with pytest.raises(ValueError, match="must differ"):
        _run_tool(name, ["--test-fold", "1", "--val-fold", "1"], monkeypatch, tmp_path)


@pytest.mark.parametrize(
    "name",
    ["train_dalmatian_multitask", "train_chrombpnet_multitask_differential_parallel"],
)
def test_legacy_trainers_carry_fit_when_overriding_scale(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from tests.preprocessing.test_scatac_normalize_pseudobulk import _normalize

    _normalize(tmp_path, "--num-folds", "3")
    out = tmp_path / "out"
    for flags, expected in [([], 0.0014), (["--target-scale", "0.5"], 0.5)]:
        _, calls = _run_tool(
            name,
            [
                "--targets-json",
                str(out / "targets.json"),
                "--peaks",
                str(tmp_path / "peaks.bed"),
                *flags,
            ],
            monkeypatch,
            tmp_path,
        )
        data = calls[0][1]["data_config"]
        assert data.target_scale == pytest.approx(expected)
        assert data.target_fit == out / "normalization_metadata.json"
        with pytest.raises(ValueError, match="run.multi"):
            data.validate_target_fit(calls[0][1]["genome_config"], None)
