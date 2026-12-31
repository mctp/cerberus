"""``tools/compare_runs.py``: two runs side by side.

The runs here are directories of files, without a model: the tool reads what the steps of a
run wrote. ``tests/integration/test_experiment_pipeline.py`` runs it through the entry on a trained run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

_TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from cerberus import components  # noqa: E402
from tools.compare_runs import (  # noqa: E402
    build_parser,
    compare,
    configuration,
    how_measured,
    main,
    numbers,
    paired,
    results,
    shared_components,
    table,
)

_CONFIG: dict[str, Any] = {
    "model_config": {
        "model_cls": "cerberus.models.BPNet",
        "loss_cls": "cerberus.loss.MSEMultinomialLoss",
        "loss_args": {"alpha": 1.0},
        "name": "a run",
    },
    "train_config": {"max_epochs": 1},
    "seed": 42,
}


def _rows(drops: list[float], mode: str = "absolute", method: str = "occlusion"):
    return [
        {
            "locus": f"chr1:{i}00-{i}08",
            "block": f"chr1:{i}",
            "mode": mode,
            "method": method,
            "readout_drop": drop,
        }
        for i, drop in enumerate(drops)
    ]


def _run(root: Path, name: str, *, rows: list[float], config: dict[str, Any]) -> Path:
    run_dir = root / name
    (run_dir / "evaluate").mkdir(parents=True)
    (run_dir / "ensemble_metadata.yaml").write_text(yaml.safe_dump({"folds": [0]}))
    (run_dir / "train.yaml").write_text(yaml.safe_dump(config))
    (run_dir / "evaluate" / "edit_panel.json").write_text(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "folds": {
                    "0": {
                        "n_loci": len(rows),
                        "summary": {
                            "absolute": {
                                "occlusion": {
                                    "readout_drop": {
                                        "mean": sum(rows) / len(rows),
                                        "low": 0.0,
                                        "high": 1.0,
                                        "n": len(rows),
                                        "n_blocks": len(rows),
                                    }
                                }
                            }
                        },
                        "rows": _rows(rows),
                    }
                },
            }
        )
    )
    return run_dir


# ---------------------------------------------------------------- what a run holds


def test_only_the_results_of_a_step_are_read(tmp_path: Path):
    run_dir = _run(tmp_path, "a", rows=[1.0], config=_CONFIG)
    (run_dir / "evaluate" / "notes.json").write_text(json.dumps({"something": 1}))
    (run_dir / "evaluate" / "broken.json").write_text("{not json")
    assert list(results(run_dir)) == ["evaluate/edit_panel.json"]


def test_the_configuration_of_a_run_is_what_it_recorded(tmp_path: Path):
    run_dir = _run(tmp_path, "a", rows=[1.0], config=_CONFIG)
    config, where = configuration(run_dir)
    assert config == _CONFIG and where.endswith("train.yaml")


def test_a_run_trained_by_a_script_is_read_from_its_hparams(tmp_path: Path):
    """A run without train.yaml: the hparams.yaml Lightning wrote for its first fold, read
    as it is, with the keys the component table uses. The model is not built."""
    run_dir = _run(tmp_path, "a", rows=[1.0], config=_CONFIG)
    (run_dir / "train.yaml").unlink()
    hparams = run_dir / "fold_0/lightning_logs/version_0/hparams.yaml"
    hparams.parent.mkdir(parents=True)
    hparams.write_text(yaml.safe_dump(_CONFIG))
    config, where = configuration(run_dir)
    assert config == _CONFIG and where.endswith("version_0/hparams.yaml")
    assert components.unmapped(config) == []

    # A run that recorded neither says so.
    hparams.unlink()
    with pytest.raises(FileNotFoundError, match="records nothing"):
        configuration(run_dir)


# ---------------------------------------------------------------- the numbers of a result


def test_an_estimate_with_an_interval_is_one_number():
    """A bootstrap cell is read as its mean, not as five rows; rows are left out."""
    fold = {
        "n_loci": 6,
        "summary": {"absolute": {"occlusion": {"drop": {"mean": 0.5, "low": 0.1, "high": 0.9, "n": 6}}}},
        "ratio": {"ratio": 2.0, "low": 1.0, "high": 3.0, "n": 6},
        "rows": [{"locus": "chr1:1-2", "drop": 1.0}],
        "quantity": {"output": "log_counts", "branch": "total"},
        "weights": True,
    }  # fmt: skip
    assert numbers(fold) == {
        "n_loci": 6.0,
        "summary.absolute.occlusion.drop": 0.5,
        "ratio": 2.0,
    }


# ---------------------------------------------------------------- the paired difference


def test_a_metric_is_paired_on_the_loci_both_runs_scored():
    a = _rows([0.3, 0.4, 0.5])
    b = _rows([0.1, 0.2, 0.3])
    difference = paired(a, b)
    assert list(difference) == ["absolute.occlusion.readout_drop"]
    cell = difference["absolute.occlusion.readout_drop"]
    assert cell["mean"] == pytest.approx(0.2) and cell["n"] == 3
    # Only the shared loci: the second run scored one locus fewer.
    assert paired(a, b[:2])["absolute.occlusion.readout_drop"]["n"] == 2


def test_rows_that_name_no_mode_are_one_group():
    """The attribution checks write a row per locus with no mode or method."""
    a = [{"locus": "chr1:1-2", "block": "chr1:0", "step_map_r": 0.9}]
    b = [{"locus": "chr1:1-2", "block": "chr1:0", "step_map_r": 0.4}]
    assert paired(a, b)["step_map_r"]["mean"] == pytest.approx(0.5)


def test_a_method_only_one_run_scored_is_left_out():
    a = _rows([0.3], method="occlusion") + _rows([0.2], method="expected_ig")
    b = _rows([0.1], method="occlusion")
    assert list(paired(a, b)) == ["absolute.occlusion.readout_drop"]


# ---------------------------------------------------------------- the components


def test_the_verdict_names_the_component_that_differs():
    other = {
        **_CONFIG,
        "model_config": {**_CONFIG["model_config"], "loss_args": {"alpha": 2.0}},
    }
    changed = shared_components(_CONFIG, other)
    assert changed["label"] == "single component: objective"
    assert changed["changed"]["objective"] == [
        ["model_config.loss_args.alpha", 1.0, 2.0]
    ]
    assert shared_components(_CONFIG, _CONFIG)["label"] == "identical"


def test_short_and_full_models_compare_the_selected_components():
    from cerberus import ModelSelection

    targets = {"b": "b.bw", "a": "a.bw"}
    short = {
        "data_config": {"targets": targets},
        "model_config": {"backbone": "pomeranian", "loss_args": {"alpha": 1.0}},
        "interpret": {
            "attributions": {"quantity": "log_counts"},
            "checks": {"quantity": "${interpret.attributions.quantity}"},
        },
    }
    other = ModelSelection(
        backbone="cherimoya",
        task_structure="film",
        bias="trainable",
        objective="cosine",
    ).expand(targets)
    full = {**short, "model_config": other.model_dump(mode="json")}
    for first, second in ((short, full), (full, short)):
        result = shared_components(first, second, shared_keys=True)
        assert set(result["changed"]) == {
            "architecture",
            "task_structure",
            "tn5_bias",
            "objective",
        }
        assert "model_config.model_cls" not in result["uncompared_keys"]
    same = ModelSelection.model_validate(short["model_config"]).expand(targets)
    full["model_config"] = same.model_dump(mode="json")
    assert (
        shared_components(short, full, shared_keys=True)["label"]
        == "identical on shared keys"
    )
    assert shared_components(full, short)["label"] == "identical"
    # Older class-path train.yaml files commonly omit derived channels and
    # the empty lists. Comparing their design must leave the inputs intact.
    legacy = full["model_config"]
    del legacy["model_args"]["output_channels"], legacy["freeze"], legacy["pretrained"]
    assert shared_components(short, full)["label"] == "identical"
    assert "output_channels" not in legacy["model_args"]
    assert short["model_config"]["backbone"] == "pomeranian"


def test_a_key_only_one_run_wrote_is_a_difference():
    """Two runs recorded the same way: a value one of them wrote and the other left to its
    default is a difference of design, and is reported."""
    other = {**_CONFIG, "run": {"dir": "elsewhere", "multi": True}}
    changed = shared_components(_CONFIG, other)
    assert changed["label"] == "protocol differs; no component differs"  # run.multi
    assert changed["shared_keys_only"] is False
    assert changed["changed"]["protocol"] == [["run.multi", None, True]]


def test_two_runs_recorded_different_ways_are_compared_on_what_they_share():
    """An experiment configuration against a hparams.yaml: a key the other format does not
    write is not a difference of design."""
    other = {**_CONFIG, "run": {"dir": "elsewhere", "multi": True}}
    changed = shared_components(_CONFIG, other, shared_keys=True)
    assert changed["label"] == "identical on shared keys"
    assert "run.multi" in changed["uncompared_keys"]
    assert changed["shared_keys_only"] is True
    # model_config (four leaves, loss_args.alpha among them), train_config and seed.
    assert changed["n_keys_compared"] == 6


# ---------------------------------------------------------------- the comparison


def test_two_runs_are_compared_on_what_both_wrote(tmp_path: Path):
    here = _run(tmp_path, "here", rows=[0.3, 0.4, 0.5], config=_CONFIG)
    there = _run(
        tmp_path,
        "there",
        rows=[0.1, 0.2, 0.3],
        config={**_CONFIG, "seed": 7},
    )
    (there / "evaluate" / "extra.json").write_text(
        json.dumps({"run_dir": str(there), "folds": {"0": {"x": 1}}})
    )
    args = build_parser().parse_args(["--run-dir", str(here), "--against", str(there)])
    comparison = compare(here, there, args)

    assert comparison["components"]["label"] == "single component: seed"
    assert comparison["folds"] == [0]
    assert comparison["results_only_in_against"] == ["evaluate/extra.json"]
    cell = comparison["results"]["evaluate/edit_panel.json"]["0"]
    drop = cell["numbers"]["summary.absolute.occlusion.readout_drop"]
    assert drop["difference"] == pytest.approx(0.2)
    assert cell["paired"]["absolute.occlusion.readout_drop"]["mean"] == pytest.approx(
        0.2
    )

    # The table carries the paired difference on the row of the number it belongs to.
    printed = "\n".join(table(comparison))
    assert "single component: seed" in printed
    row = next(
        line
        for line in printed.splitlines()
        if "summary.absolute.occlusion.readout_drop" in line
    )
    assert "+0.2" in row and "n=3" in row


def test_runs_that_share_no_fold_are_refused(tmp_path: Path):
    here = _run(tmp_path, "here", rows=[0.3], config=_CONFIG)
    there = _run(tmp_path, "there", rows=[0.3], config=_CONFIG)
    (there / "ensemble_metadata.yaml").write_text(yaml.safe_dump({"folds": [1]}))
    args = build_parser().parse_args(["--run-dir", str(here), "--against", str(there)])
    with pytest.raises(ValueError, match="share no trained fold"):
        compare(here, there, args)


# ---------------------------------------------------------------- values a tool could not compute


def test_a_metric_that_is_null_in_either_run_is_left_out():
    """``write_record`` writes a value that is not finite as ``null``; a locus whose value
    is missing on either side is left out of that metric instead of raising."""
    a = _rows([0.3, 0.4, 0.5])
    b = _rows([0.1, 0.2, 0.3])
    a[0]["readout_drop"] = None  # the tool could not compute it at that locus
    cell = paired(a, b)["absolute.occlusion.readout_drop"]
    assert cell["n"] == 2 and cell["mean"] == pytest.approx(0.2)
    # Every locus null on one side: the metric is left out, not reported as zero.
    for row in b:
        row["readout_drop"] = None
    assert paired(a, b) == {}


def test_the_rows_of_a_contrast_basis_are_numbers_not_loci():
    """``rows`` of a fold holds loci and is paired; ``bases.<basis>.rows`` holds the
    correlation of every row of the basis, and belongs in the table."""
    fold = {
        "n_regions": 10,
        "bases": {
            "pairwise": {
                "kind": "pairwise",
                "rows": {"a_minus_b": {"pearson": 0.5, "spearman": 0.4}},
                "mean": {"pearson": 0.5, "spearman": 0.4},
            }
        },
        "rows": [{"locus": "chr1:1-2", "drop": 1.0}],
    }
    assert numbers(fold) == {
        "n_regions": 10.0,
        "bases.pairwise.rows.a_minus_b.pearson": 0.5,
        "bases.pairwise.rows.a_minus_b.spearman": 0.4,
        "bases.pairwise.mean.pearson": 0.5,
        "bases.pairwise.mean.spearman": 0.4,
    }


@pytest.mark.parametrize("support", ["same", "different", "unknown", "all"])
def test_contrast_aggregates_need_the_same_defined_rows_and_windows(
    tmp_path: Path, support: str
):
    runs = [_run(tmp_path, k, rows=[0.1], config=_CONFIG) for k in ("a", "b")]
    for i, run in enumerate(runs):
        different = i and support == "different"
        across: dict[str, Any] = {
            "mean": 0.5 + i * 0.2,
            "median": 0.4,
            "n_regions": 4 if support == "all" else 3,
        }
        if support in ("same", "different"):
            across["excluded_region_fingerprint"] = "y" if different else "x"
        basis = {
            "mean": {"pearson": 0.6 if different else 0.5, "spearman": 0.5},
            "rows": {
                "a": {"pearson": 0.6, "spearman": 0.5},
                "b": {"pearson": None if different else 0.4, "spearman": 0.5},
            },
        }
        fold = {
            "n_regions": 4,
            "region_fingerprint": "same",
            "basis_definitions": {"absolute": {"names": ["a", "b"]}},
            "bases": {"absolute": basis},
            "across_tasks": {"pearson": across},
        }
        (run / "evaluate/scores.json").write_text(
            json.dumps({"run_dir": str(run), "folds": {"0": fold}})
        )
    args = build_parser().parse_args(
        ["--run-dir", str(runs[0]), "--against", str(runs[1])]
    )
    report = compare(runs[0], runs[1], args)
    cell = report["results"]["evaluate/scores.json"]["0"]
    scores = cell["numbers"]
    assert scores["bases.absolute.rows.a.pearson"]["difference"] == 0
    assert scores["bases.absolute.mean.spearman"]["difference"] == 0
    assert scores["bases.absolute.mean.pearson"]["difference"] == (
        None if support == "different" else 0
    )
    for stat in ("mean", "median"):
        score = scores[f"across_tasks.pearson.{stat}"]
        assert (score["difference"] is None) == (support in ("different", "unknown"))
    if support in ("different", "unknown"):
        assert "across_tasks.pearson.mean" in cell["withheld"]
        assert "Difference withheld" in "\n".join(table(report))


def test_an_estimate_whose_interval_is_null_is_still_one_number():
    """A bootstrap over loci that are all non-finite writes null bounds; the cell still
    collapses, so the metric lines up with the same metric of the other run."""
    cell = {"mean": 0.5, "low": None, "high": None, "n": 0, "n_blocks": 0}
    assert numbers({"summary": {"drop": cell}}) == {"summary.drop": 0.5}
    assert numbers({"summary": {"drop": {**cell, "mean": None}}}) == {}


def test_two_results_measured_differently_are_reported_as_such():
    """A step records the split, the seed and the settings it read with; two files that
    differ there are not comparable, however well their numbers line up."""
    a = {"run_dir": "a", "split": "test", "seed": 42, "folds": {}}
    b = {"run_dir": "b", "split": "val", "seed": 42, "folds": {}}
    assert how_measured(a, b) == {"split": ("test", "val")}
    assert how_measured(a, a) == {}
    assert how_measured(a, {**a, "expected_ig": {"steps": 25}}) == {
        "expected_ig": (None, {"steps": 25})
    }


@pytest.mark.integration
@pytest.mark.parametrize("where", ["file", "fold", "basis"])
def test_report_retains_raw_scores_but_withholds_incompatible_differences(
    tmp_path, capsys, where
):
    runs = [
        _run(tmp_path, name, rows=[0.1, 0.2], config=_CONFIG) for name in ("a", "b")
    ]
    for i, run in enumerate(runs):
        (run / "ensemble_metadata.yaml").write_text("folds: [0, 1]")
        path = run / "evaluate/edit_panel.json"
        result = json.loads(path.read_text())
        result["folds"]["1"] = dict(result["folds"]["0"])
        if where == "file":
            result["split"] = ["test", "val"][i]
        elif where == "fold":
            result["folds"]["1"].update(
                quantity={"branch": ["total", "accessibility"][i]}, pseudocount=i + 1
            )
        else:
            result["folds"]["1"]["basis_definitions"] = {
                "same": {"weights_sha256": str(i)}
            }
        path.write_text(json.dumps(result))

    output = tmp_path / "result.json"
    main(
        ["--run-dir", str(runs[0]), "--against", str(runs[1]), "--output", str(output)]
    )
    rendered = capsys.readouterr().out
    assert "### evaluate/edit_panel.json, fold 1" in rendered
    assert "Difference withheld" in rendered
    cells = json.loads(output.read_text())["comparisons"][0]["results"][
        "evaluate/edit_panel.json"
    ]
    assert ("paired" in cells["0"]) == (where != "file")
    assert "paired" not in cells["1"]
    assert "pseudocount" not in cells["1"]["numbers"]
    drop = cells["1"]["numbers"]["summary.absolute.occlusion.readout_drop"]
    assert drop["run"] == pytest.approx(0.15) and drop["difference"] is None


def test_legacy_comparison_uses_requested_fold_and_numeric_versions(tmp_path):
    runs = [
        _run(tmp_path, name, rows=[0.1, 0.2], config=_CONFIG) for name in ("a", "b")
    ]
    for run in runs:
        (run / "train.yaml").unlink()
        (run / "ensemble_metadata.yaml").write_text("folds: [0, 1]")
        for fold in (0, 1):
            for version in (9, 10):
                directory = run / f"fold_{fold}/lightning_logs/version_{version}"
                directory.mkdir(parents=True)
                (directory / "hparams.yaml").write_text(f"seed: {version}")
    args = build_parser().parse_args(
        ["--run-dir", str(runs[0]), "--against", str(runs[1]), "--fold", "1"]
    )
    report = compare(runs[0], runs[1], args)
    assert report["configurations"]["run"].endswith(
        "fold_1/lightning_logs/version_10/hparams.yaml"
    )


@pytest.mark.integration
@pytest.mark.parametrize("report", ["metrics", "bases"])
@pytest.mark.parametrize(
    "change", ["count", "coordinates", "one_legacy", "both_legacy"]
)
def test_region_mismatch_withholds_only_the_affected_result_and_fold(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], report: str, change: str
):
    runs = [
        _run(tmp_path, name, rows=[0.2, 0.4], config=_CONFIG) for name in ("a", "b")
    ]
    for i, run in enumerate(runs):
        (run / "ensemble_metadata.yaml").write_text("folds: [0, 1]")
        same = {
            "n_regions": 3,
            "region_fingerprint": "same",
            report: {"score": 0.6 - 0.2 * i},
        }
        if report == "bases":
            same["basis_definitions"] = {"absolute": {"weights_sha256": "same"}}
        other = dict(same)
        if change == "both_legacy" or (i and change == "one_legacy"):
            del other["region_fingerprint"]
        elif i and change == "count":
            other["n_regions"] = 2
        elif i and change == "coordinates":
            other["region_fingerprint"] = "shifted"
        record = {
            "run_dir": str(run),
            "split": "test",
            "folds": {"0": same, "1": other},
        }
        (run / "evaluate/custom.json").write_text(json.dumps(record))

    output = tmp_path / "result.json"
    main(
        ["--run-dir", str(runs[0]), "--against", str(runs[1]), "--output", str(output)]
    )
    table_text = capsys.readouterr().out
    reason = "n_regions" if change == "count" else "region_fingerprint"
    assert table_text.count("Difference withheld") == 1 and reason in table_text
    comparison = json.loads(output.read_text())["comparisons"][0]["results"]
    assert "paired" in comparison["evaluate/edit_panel.json"]["0"]
    cells = comparison["evaluate/custom.json"]
    key = f"{report}.score"
    assert cells["0"]["numbers"][key]["difference"] == pytest.approx(0.2)
    assert "paired" not in cells["1"]
    assert set(cells["1"]["measured_differently"]) == {reason}
    if "legacy" in change:
        assert "unknown" in cells["1"]["measured_differently"][reason]
        assert "Region identity is missing" in table_text
    elif change == "coordinates":
        assert "target windows or their repeat counts differ" in table_text
    scores = cells["1"]["numbers"][key]
    assert scores["run"] == 0.6 and scores["against"] == pytest.approx(0.4)
    assert scores["difference"] is None


def test_only_held_out_score_reports_require_region_identity():
    a = {"n_regions": 3, "summary": {"edit": 0.8}}
    assert how_measured(a, {**a, "n_regions": 2}) == {}
    assert how_measured({"metrics": {"x": 1}}, {"metrics": {"x": 2}}) == {}
    assert (
        how_measured(
            {
                "n_regions": 3,
                "region_fingerprint": "same",
                "across_tasks": {"n_regions": 2},
            },
            {
                "n_regions": 3,
                "region_fingerprint": "same",
                "across_tasks": {"n_regions": 3},
            },
        )
        == {}
    )


@pytest.mark.parametrize(
    "field", ["tasks", "target_scale", "pseudocount", "metrics_config"]
)
def test_standard_scores_compare_measurement_definitions_not_the_backbone(field: str):
    fold = {
        "test_fold": 0,
        "n_regions": 7,
        "region_fingerprint": "same",
        "metrics": {"loss": 0.5},
        "tasks": ["A", "B"],
        "target_scale": 1.0,
        "pseudocount": 0.1,
        "metrics_config": {"loss_cls": "mse", "metrics_args": {}},
    }
    assert how_measured(fold, {**fold, "model_cls": "new architecture"}) == {}
    assert field in how_measured(fold, {**fold, field: "changed"})
    legacy = {key: value for key, value in fold.items() if key != field}
    assert how_measured(legacy, legacy)[field] == ("unknown", "unknown")


@pytest.mark.parametrize(
    "change",
    ["loss", "metrics", "seed", "tracks", "partition", "log_transform", "legacy"],
)
def test_standard_loss_and_metrics_are_compared_independently(
    tmp_path: Path, change: str
):
    runs = [
        _run(tmp_path, name, rows=[0.2, 0.3], config=_CONFIG) for name in ("a", "b")
    ]
    for i, run in enumerate(runs):
        fold: dict[str, Any] = {
            "test_fold": 0,
            "val_fold": 1,
            "n_regions": 2,
            "region_fingerprint": "windows",
            "target_revisions": [["a.bw", 100, int(change == "tracks") * i]],
            "partition_fingerprint": "different"
            if change == "partition" and i
            else "same",
            "log_transform": bool(i and change == "log_transform"),
            "tasks": ["a", "b"],
            "target_scale": 1.0,
            "pseudocount": 1.0,
            "metric_names": ["pearson"],
            "metrics_config": {
                "metrics_cls": "Pearson",
                "metrics_args": {
                    "delta_count_pseudocount": 3 if i and change == "metrics" else 1
                },
            },
            "loss_config": {
                "loss_cls": "KL",
                "loss_args": {
                    "classification_weight": 0
                    if i and change in ("loss", "legacy")
                    else 10
                },
            },
            "metrics": {
                "loss": 3 + i,
                "classification": 1 + i,
                "pearson": 0.5 + 0.2 * i,
            },
        }
        if change == "legacy":
            fold["metrics_config"].update(fold.pop("loss_config"))
            del fold["metric_names"]
        record = {
            "run_dir": str(run),
            "seed": 10 + i,
            "split": "test",
            "folds": {"0": fold},
        }
        (run / "evaluate/scores.json").write_text(json.dumps(record))
        panel = run / "evaluate/edit_panel.json"
        panel.write_text(json.dumps({**json.loads(panel.read_text()), "seed": 10 + i}))

    args = build_parser().parse_args(
        ["--run-dir", str(runs[0]), "--against", str(runs[1])]
    )
    report = compare(runs[0], runs[1], args)
    assert (
        "seed"
        in report["results"]["evaluate/edit_panel.json"]["0"]["measured_differently"]
    )
    scores = report["results"]["evaluate/scores.json"]["0"]
    values = scores["numbers"]
    assert values["metrics.loss"]["run"] == 3
    assert values["metrics.loss"]["against"] == 4
    for key in ("metrics.loss", "metrics.classification"):
        assert values[key]["difference"] == (
            -1 if change in ("metrics", "seed") else None
        )
    if change in ("loss", "seed"):
        assert values["metrics.pearson"]["difference"] == pytest.approx(-0.2)
    else:
        assert values["metrics.pearson"]["difference"] is None
    if change == "loss":
        assert scores["withheld"] == ["metrics.classification", "metrics.loss"]
        assert (
            "Difference withheld for metrics.classification, metrics.loss"
            in "\n".join(table(report))
        )
