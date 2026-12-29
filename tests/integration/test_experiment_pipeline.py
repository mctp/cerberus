"""Check one CPU training run through evaluation and interpretation."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from cerberus.contrast import ContrastBasis
from cerberus.experiment import (
    load_experiment,
    resolve_references,
    selected_stages,
)
from cerberus.interpret import ReadoutBackend, shuffled_references
from cerberus.quantity import Quantity
from tools import export_metrics
from tools._heldout_cli import fold_model, split_loader
from tools._loci_cli import specific_loci

from .experiment_support import TASKS, _run, _write


@pytest.fixture(scope="module")
def stages(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp_path = tmp_path_factory.mktemp("stages")
    return _write(
        tmp_path / "stages.yaml",
        {
            "evaluate": {
                "tracks": {
                    "tool": "export_bigwig",
                    "args": ["${run.dir}"],
                    "output": "${run.dir}/evaluate/a.bw",
                    "channel-index": 0,
                    "region": "chr1:0-2000",
                    "device": "cpu",
                },
                "contrasts": {
                    "tool": "export_contrast_metrics",
                    "run-dir": "${run.dir}",
                    "seed": "${seed}",
                    "device": "cpu",
                    "basis": ["absolute", "one_vs_rest", "pairwise"],
                    "metrics-output": "${run.dir}/evaluate/test_metrics.json",
                    "output": "${run.dir}/evaluate/test_contrast_metrics.json",
                },
                "panel": {
                    "tool": "score_edit_panel",
                    "run-dir": "${run.dir}",
                    "seed": "${seed}",
                    "device": "cpu",
                    "n-loci": 2,
                    "edit-region": 120,
                    "edit-snvs": 4,
                    "n-references": 2,
                    "ig-steps": 4,
                    "output": "${run.dir}/evaluate/edit_panel.json",
                },
                # The run against itself: every number of every step it wrote, paired. It
                # runs last, so the results of the steps above are there to read.
                "comparison": {
                    "tool": "compare_runs",
                    "run-dir": "${run.dir}",
                    "against": ["${run.dir}"],
                    "output": "${run.dir}/evaluate/against_itself.json",
                },
            },
            "interpret": {
                "attributions": {
                    "tool": "export_tfmodisco_inputs",
                    "checkpoint-dir": "${run.dir}",
                    "fold": "${genome_config.fold_args.test_fold}",
                    "split": "test",
                    "seed": "${seed}",
                    "n-examples": 4,
                    "batch-size": 4,
                    "num-workers": 0,
                    "device": "cpu",
                    "attribution-method": "ism",
                    "target-mode": "log_counts",
                    "target-channel": 0,
                    "output-dir": "${run.dir}/interpret/a",
                },
                # The same readout by name: the quantity, and a row of a basis by task.
                "by_name": {
                    "tool": "export_tfmodisco_inputs",
                    "checkpoint-dir": "${run.dir}",
                    "fold": "${genome_config.fold_args.test_fold}",
                    "split": "test",
                    "seed": "${seed}",
                    "n-examples": 4,
                    "batch-size": 4,
                    "num-workers": 0,
                    "device": "cpu",
                    "attribution-method": "ism",
                    "quantity": "log_counts",
                    "basis": "absolute",
                    "basis-row": "a",
                    "output-dir": "${run.dir}/interpret/a_by_name",
                },
                # An estimator of the library, on the same readout.
                "expected": {
                    "tool": "export_tfmodisco_inputs",
                    "run-dir": "${run.dir}",
                    "fold": "${genome_config.fold_args.test_fold}",
                    "split": "test",
                    "seed": "${seed}",
                    "n-examples": 2,
                    "batch-size": 2,
                    "num-workers": 0,
                    "device": "cpu",
                    "attribution-method": "expected_ig",
                    "n-references": 3,
                    "ig-steps": 8,
                    "quantity": "log_counts",
                    "basis": "absolute",
                    "basis-row": "a",
                    "output-dir": "${run.dir}/interpret/a_expected_ig",
                },
                # The checks of the map that step writes, at the same readout.
                "checks": {
                    "tool": "check_attributions",
                    "run-dir": "${run.dir}",
                    "seed": "${seed}",
                    "device": "cpu",
                    "n-loci": 3,
                    "n-references": 2,
                    "ig-steps": 2,
                    "ig-steps-fine": 6,
                    "quantity": "log_counts",
                    "basis": "absolute",
                    "basis-row": "a",
                    "output": "${run.dir}/interpret/attribution_checks.json",
                },
            },
        },
    )


@pytest.fixture(scope="module")
def completed_run(
    tiny: dict[str, Any], stages: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Train and score once. Tests that write to the run take a private copy."""
    out = tmp_path_factory.mktemp("pipeline") / "run"
    return _run(tiny, out, str(stages), "--set", "run.train.run_test=true")


@pytest.fixture
def writable_run(completed_run: Path, tmp_path: Path) -> Path:
    return shutil.copytree(completed_run, tmp_path / "run")


def test_pipeline_dry_run_can_be_relocated(
    tiny: dict[str, Any],
    stages: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    out = tmp_path / "run"

    _run(tiny, out, str(stages), "--dry-run")
    printed = capsys.readouterr().out
    assert (
        "output-dir: ${run.dir}/interpret/a" in printed
    )  # the configuration, as written
    assert f"--output-dir {out}/interpret/a" in printed  # the command, resolved
    assert not out.exists()  # checked and printed, nothing run
    # What a dry run prints is the configuration: passed back with another run directory,
    # every path follows it.
    printed_file = tmp_path / "printed.yaml"
    printed_file.write_text(printed)
    moved = resolve_references(load_experiment([printed_file], ["run.dir=runs/b"]))
    assert selected_stages(moved) == ["train", "evaluate", "interpret"]
    assert moved["interpret"]["attributions"]["checkpoint-dir"] == "runs/b"


def test_invalid_training_folds_fail_before_writing(
    tiny: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    out = tmp_path / "run"
    # The folds are checked with run.multi too.
    with pytest.raises(SystemExit):
        _run(tiny, out, "--set", "run.multi=true", "--set", "genome_config.fold_args={}")  # fmt: skip
    assert "needs k, the number of folds" in capsys.readouterr().err

    # Equal folds would select the checkpoint on the test fold: refused before training.
    with pytest.raises(SystemExit):
        _run(tiny, out, "--set", "genome_config.fold_args.val_fold=0")
    assert "test_fold and val_fold are both 0" in capsys.readouterr().err
    assert not out.exists()


def test_end_to_end_train_evaluate_interpret(completed_run: Path):
    out = completed_run
    model = out / "fold_0" / "model.pt"
    scores = out / "interpret" / "a" / "shap.npz"
    assert model.exists() and (out / "evaluate" / "a.bw").exists() and scores.exists()
    # Each stage leaves a record that repeats the run from that stage on.
    recorded = {
        stage: yaml.safe_load((out / f"{stage}.yaml").read_text())["run"]["stages"]
        for stage in ("train", "evaluate", "interpret")
    }
    assert recorded == {
        "train": ["train", "evaluate", "interpret"],
        "evaluate": ["evaluate", "interpret"],
        "interpret": ["interpret"],
    }


def test_held_out_metrics_match_training_and_validation(
    completed_run: Path, tmp_path: Path
):
    out = completed_run
    model = out / "fold_0" / "model.pt"
    # Held-out metrics, two routes to the same numbers: the test pass at the end of training
    # (in the run's metrics.csv) and the evaluate step on the finished run, which reads
    # model.pt and draws the test regions with the seed of the run.
    with (
        out / "fold_0" / "lightning_logs" / "version_0" / "metrics.csv"
    ).open() as handle:
        logged = [
            {key: float(value) for key, value in row.items() if value}
            for row in csv.DictReader(handle)
        ]
    at_training = {
        key.removeprefix("test_"): value
        for row in logged
        for key, value in row.items()
        if key.startswith("test_")
    }
    step = json.loads((out / "evaluate" / "test_metrics.json").read_text())
    assert (step["split"], step["seed"], list(step["folds"])) == ("test", 0, ["0"])
    scored = step["folds"]["0"]
    assert (scored["test_fold"], scored["val_fold"]) == (0, 1)
    assert scored["weights"] == str(model) and scored["n_regions"] > 0
    assert {"loss", "pearson_log_counts"} <= set(at_training)
    assert scored["metrics"] == pytest.approx(at_training, rel=1e-5, nan_ok=True)

    # On the validation fold, the same tool repeats the validation of the selected epoch.
    validation = tmp_path / "val_metrics.json"
    export_metrics.main(
        [str(out), "--split", "val", "--fold", "0", "--seed", "0", "--device", "cpu",
         "--output", str(validation)]
    )  # fmt: skip
    at_validation = {
        key.removeprefix("val_"): value
        for row in logged
        for key, value in row.items()
        if key.startswith("val_")
    }
    validated = json.loads(validation.read_text())["folds"]["0"]
    assert validated["metrics"] == pytest.approx(at_validation, rel=1e-5, nan_ok=True)
    assert validated["n_regions"] == scored["n_regions"]
    assert validated["region_fingerprint"] != scored["region_fingerprint"]
    with pytest.raises(ValueError, match="--fold 2 is not a trained fold"):
        export_metrics.main([str(out), "--fold", "2", "--device", "cpu"])
    with pytest.raises(FileNotFoundError, match="is not a run directory"):
        export_metrics.main([str(tmp_path), "--device", "cpu"])


def test_contrasts_match_the_model_on_scored_regions(completed_run: Path):
    out = completed_run
    scored = json.loads((out / "evaluate" / "test_metrics.json").read_text())["folds"][
        "0"
    ]
    # Contrast metrics of the same regions: every row of every named basis in one step.
    contrasts = json.loads(
        (out / "evaluate" / "test_contrast_metrics.json").read_text()
    )["folds"]["0"]
    assert contrasts["n_regions"] == scored["n_regions"]
    assert contrasts["region_fingerprint"] == scored["region_fingerprint"]
    assert contrasts["quantity"] == {"output": "log_counts", "branch": "total"}
    assert contrasts["pseudocount"] == 1.0
    assert {key: list(basis["rows"]) for key, basis in contrasts["bases"].items()} == {
        "absolute": ["a", "b", "c"],
        "one_vs_rest": ["a_vs_rest", "b_vs_rest", "c_vs_rest"],
        "pairwise": ["a_minus_b", "a_minus_c", "b_minus_c"],
    }
    assert set(contrasts["across_tasks"]) == {"pearson", "spearman"}
    # One row against the same value computed here, from the model and the regions.
    trained, trained_config = fold_model(out, 0, "cpu")
    with torch.no_grad():
        pairs = [
            (trained(batch["inputs"]).log_counts, batch["targets"].sum(dim=-1))
            for batch in split_loader(trained_config, "test", seed=0)
        ]
    predicted = torch.cat([pair[0] for pair in pairs]).double()
    observed = torch.log(torch.cat([pair[1] for pair in pairs]).double() + 1.0)
    a_minus_b = np.corrcoef(
        (predicted[:, 0] - predicted[:, 1]).numpy(),
        (observed[:, 0] - observed[:, 1]).numpy(),
    )[0, 1]
    assert contrasts["bases"]["pairwise"]["rows"]["a_minus_b"][
        "pearson"
    ] == pytest.approx(a_minus_b, abs=1e-5)


def test_named_readout_matches_target_mode(completed_run: Path):
    out = completed_run
    scores = out / "interpret" / "a" / "shap.npz"
    # The readout named by its parts gives the scores of the --target-mode that fixes the
    # same parts, and records them as the readout of cerberus.components.
    by_mode, by_name = out / "interpret" / "a", out / "interpret" / "a_by_name"
    torch.testing.assert_close(
        torch.from_numpy(np.load(by_name / "shap.npz")["arr_0"]),
        torch.from_numpy(np.load(scores)["arr_0"]),
        rtol=1e-5,
        atol=1e-6,
    )
    named = json.loads((by_name / "attribution_meta.json").read_text())
    assert named["readout"] == {
        "quantity": {"output": "log_counts", "branch": "total"},
        "basis": {"kind": "absolute", "row": "a"},
    }
    assert "target_mode" not in named
    positional = json.loads((by_mode / "attribution_meta.json").read_text())
    assert (positional["target_mode"], positional["target_channels"]) == (
        "log_counts",
        [0],
    )
    assert "readout" not in positional


def test_edit_panel_uses_observed_task_loci(completed_run: Path):
    out = completed_run
    _, trained_config = fold_model(out, 0, "cpu")
    # The edit panel of the same model: loci specific to one task each, every readout mode
    # and method, with intervals over the genomic blocks of the loci.
    panel = json.loads((out / "evaluate" / "edit_panel.json").read_text())
    assert panel["edits"] == {"width": 20, "region": 120, "repeats": 8, "snvs": 4}
    assert panel["modes"] == ["absolute", "mean_ovr"]
    fold = panel["folds"]["0"]
    assert fold["loci_per_task"] == {task: 2 for task in TASKS}
    assert {row["method"] for row in fold["rows"]} == {
        "occlusion",
        "input_gradient",
        "random",
        "expected_ig",
        "path_gradient",
    }
    assert set(fold["summary"]) == {"absolute", "mean_ovr"}
    for method, metrics in fold["summary"]["mean_ovr"].items():
        assert metrics["readout_drop"]["n_blocks"] >= 1, method
        assert metrics["readout_drop"]["low"] <= metrics["readout_drop"]["mean"]
    # The loci are chosen from the observed tracks, so a model trained another way, or a
    # model that is worse, is scored on the same ones.
    here = specific_loci(
        split_loader(trained_config, "test", seed=0), TASKS, 2, pseudocount=1.0
    )
    assert [locus.name for locus in here] == [
        row["locus"] for row in fold["rows"][::10]
    ]
    assert [locus.task for locus in here] == [row["task"] for row in fold["rows"][::10]]


def test_expected_ig_sums_to_the_readout_difference(completed_run: Path):
    out = completed_run
    trained, _ = fold_model(out, 0, "cpu")
    named = json.loads(
        (out / "interpret" / "a_by_name" / "attribution_meta.json").read_text()
    )
    # Expected integrated gradients as a step: the complete allocation of the same readout,
    # with the completeness of every map recorded.
    eig = out / "interpret" / "a_expected_ig"
    allocation = np.load(eig / "shap.npz")["arr_0"]
    assert allocation.shape == np.load(eig / "ohe.npz")["arr_0"].shape
    eig_meta = json.loads((eig / "attribution_meta.json").read_text())
    assert eig_meta["readout"] == named["readout"]
    assert (eig_meta["n_references"], eig_meta["ig_engine"]) == (3, "auto")
    residual = eig_meta["expected_ig_scaled_residual"]
    assert residual["n"] == 2 and residual["max"] < 0.1
    # The allocation is complete: it sums to the readout at the sequence minus its mean over
    # the references, which is what the residual scales.
    backend = ReadoutBackend(
        Quantity("log_counts").readout(trained), device="cpu", batch_size=2
    )
    weights = ContrastBasis.absolute(TASKS).row("a")
    for index, allocated in enumerate(allocation):
        x = np.load(eig / "ohe.npz")["arr_0"][index]
        references = shuffled_references(x, 3, seed=index)
        endpoints = backend.predict(np.concatenate([x[None], references])) @ weights
        difference = float(endpoints[0] - endpoints[1:].mean())
        assert abs(allocated.sum() - difference) / (1 + abs(difference)) < 0.1


def test_self_comparison_pairs_all_results(completed_run: Path):
    out = completed_run
    # A run against itself: the same design, and every number it wrote paired with itself.
    comparison = json.loads((out / "evaluate" / "against_itself.json").read_text())[
        "comparisons"
    ][0]
    assert comparison["components"]["label"] == "identical"
    assert comparison["configurations"]["run"].endswith("train.yaml")
    assert (
        comparison["results_only_in_run"] == comparison["results_only_in_against"] == []
    )
    panel_cell = comparison["results"]["evaluate/edit_panel.json"]["0"]
    assert {value["difference"] for value in panel_cell["numbers"].values()} == {0.0}
    assert panel_cell["paired"]["mean_ovr.occlusion.readout_drop"] == {
        "mean": 0.0,
        "low": 0.0,
        "high": 0.0,
        "n": 6,
        "n_blocks": 1,
    }
    # The results of the steps that ran before it, metrics and contrasts among them.
    assert {"evaluate/test_metrics.json", "evaluate/test_contrast_metrics.json"} <= set(
        comparison["results"]
    )

    for name in ("test_metrics", "test_contrast_metrics"):
        cell = comparison["results"][f"evaluate/{name}.json"]["0"]
        assert "measured_differently" not in cell
        assert all(row["difference"] == 0 for row in cell["numbers"].values())


def test_attribution_checks_follow_the_exported_loci(completed_run: Path):
    out = completed_run
    by_name = out / "interpret" / "a_by_name"
    named = json.loads((by_name / "attribution_meta.json").read_text())
    # The checks of the attribution: the same readout, named the same way.
    checks = json.loads((out / "interpret" / "attribution_checks.json").read_text())
    assert checks["expected_ig"] == {"n_references": 2, "steps": 2, "steps_fine": 6}
    checked = checks["folds"]["0"]
    assert checked["readout"] == named["readout"]
    assert checked["n_loci"] == len(checked["rows"]) == 3
    assert set(checked["summary"]) == {
        "step_map_r",
        "reference_map_r",
        "scaled_residual",
        "relative_residual",
        "scaled_residual_fine",
        "scaled_residual_other",
        "difference",
        "difference_other",
    }
    assert -1 <= checked["summary"]["step_map_r"]["mean"] <= 1
    assert checked["summary"]["scaled_residual"]["max"] < 1.0
    assert set(checked["contribution_offset"]) == {"mean", "sd", "offset_sd"}
    # These are the regions the attribution step wrote a map for, in its order: the checks
    # read the split with the same seed, so they check the maps that step writes.
    attributed = [
        f"{row['chrom']}:{row['start']}-{row['end']}"
        for row in csv.DictReader(
            (by_name / "intervals.tsv").read_text().splitlines(), delimiter="\t"
        )
    ]
    assert [row["locus"] for row in checked["rows"]] == attributed[:3]


def test_interpret_only_reuses_the_model(
    tiny: dict[str, Any], stages: Path, writable_run: Path
):
    out = writable_run
    model = out / "fold_0" / "model.pt"
    scores = out / "interpret" / "a" / "shap.npz"
    # One stage alone, on the finished run: the model is read, not trained again.
    trained_at, scored_at = model.stat().st_mtime_ns, scores.stat().st_mtime_ns
    _run(tiny, out, str(stages), "--set", "run.stages=interpret")
    assert model.stat().st_mtime_ns == trained_at
    assert scores.stat().st_mtime_ns > scored_at


def test_pipeline_refuses_to_overwrite_a_fold(
    tiny: dict[str, Any],
    stages: Path,
    writable_run: Path,
    capsys: pytest.CaptureFixture[str],
):
    out = writable_run
    model = out / "fold_0" / "model.pt"
    trained_at = model.stat().st_mtime_ns
    # Training a fold that is already trained is refused.
    with pytest.raises(SystemExit):
        _run(tiny, out, str(stages))
    assert "fold_0/model.pt exists" in capsys.readouterr().err
    assert model.stat().st_mtime_ns == trained_at


def test_failed_evaluation_names_the_step_and_leaves_no_track(
    tiny: dict[str, Any], stages: Path, writable_run: Path
):
    out = writable_run
    # A step that fails stops the run and names itself. Here the tool fails while it
    # predicts (no task 7), and leaves no empty track behind.
    with pytest.raises(SystemExit, match="evaluate, step tracks failed"):
        _run(
            tiny, out, str(stages),
            "--set", "run.stages=evaluate",
            "--set", "evaluate.tracks.channel-index=7",
            "--set", "evaluate.tracks.output=${run.dir}/evaluate/none.bw",
        )  # fmt: skip
    assert not (out / "evaluate" / "none.bw").exists()
