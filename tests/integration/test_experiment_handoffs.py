"""Stage hand-offs, input provenance and preprocessing outputs."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from cerberus.config import DataConfig, GenomeConfig
from cerberus.experiment import (
    STAGES,
    RunConfig,
    experiment_config,
    load_experiment,
    resolve_references,
)
from tools import export_contrast_metrics, export_metrics
from tools import run_experiment as tool
from tools._heldout_cli import scored_regions, split_loader

from .experiment_support import _CHROMS, EXAMPLES, TASKS, _run, _write


def _normalize_step(tiny: dict[str, Any], output: Path) -> dict[str, Any]:
    """The normalization step of the preprocess stage, on the tracks of the tiny genome.

    It fits the anchor weights on the training folds of the same split the model trains on,
    and writes the normalized tracks and their count scale as ``data_config.yaml``.
    """
    return {
        "tool": "scatac_normalize_pseudobulk",
        "args": [str(tiny["root"]), str(output)],
        "peaks": "${sampler_config.sampler_args.intervals_path}",
        "library-size-source": "bigwig-sum",
        "target-region-width": 0,
        "top-k-percent": 1.0,
        "gini-std-threshold": -10,
        "min-anchor-peaks": 1,
        "no-copy-peaks": True,
        "species": "${genome_config.species}",
        "fold-type": "${genome_config.fold_type}",
        "num-folds": "${genome_config.fold_args.k}",
        "test-fold": "${genome_config.fold_args.test_fold}",
        "val-fold": "${genome_config.fold_args.val_fold}",
    }


@pytest.mark.filterwarnings("ignore")
def test_end_to_end_preprocess_hands_its_tracks_to_training(
    tiny: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Two invocations and nothing copied by hand. The preprocess stage normalizes the
    tracks on the training folds of the experiment and writes data_config.yaml; the next
    invocation takes that file and trains on those tracks at their count scale."""
    normalized = tmp_path / "normalized"
    preprocess = _write(
        tmp_path / "preprocess.yaml",
        {"preprocess": {"normalize": _normalize_step(tiny, normalized)}},
    )
    out = tmp_path / "run"
    _run(tiny, out, str(preprocess), "--set", "run.stages=preprocess")
    assert not (out / "fold_0").exists()  # nothing is trained by this invocation

    fragment = normalized / "data_config.yaml"
    reported = json.loads((normalized / "normalization_metadata.json").read_text())
    assert reported["target_scale"] > 0 and reported["target_scale"] != 1.0
    assert load_experiment([fragment])["data_config"] == {
        "targets": {task: str((normalized / f"{task}.bw").resolve()) for task in TASKS},
        "target_scale": reported["target_scale"],
        "target_fit": str((normalized / "normalization_metadata.json").resolve()),
        "target_fit_id": reported["fit_id"],
    }

    # A real fit checks the split once at the training API. A dry run and
    # a completed resume must check even though neither enters train_single.
    checks = []
    validate = DataConfig.validate_target_fit

    def check(data: DataConfig, genome: GenomeConfig, split: tuple[int, int] | None):
        checks.append(split)
        validate(data, genome, split)

    monkeypatch.setattr(DataConfig, "validate_target_fit", check)
    _run(tiny, out, str(fragment), "--dry-run")
    _run(tiny, out, str(fragment))
    _run(tiny, out, str(fragment), "--set", "run.train.resume=true")
    assert checks == [(0, 1)] * 3
    recorded = load_experiment([out / "train.yaml"])
    assert recorded["data_config"]["target_fit_id"] == reported["fit_id"]
    metadata = normalized / "normalization_metadata.json"
    metadata.write_text(json.dumps({**reported, "test_fold": 2}))
    with pytest.raises(SystemExit):
        _run(tiny, out, str(fragment), "--set", "run.train.resume=true")
    hparams = yaml.safe_load(
        (out / "fold_0" / "lightning_logs" / "version_0" / "hparams.yaml").read_text()
    )
    assert isinstance(hparams, dict)
    assert hparams["data_config"]["targets"] == {
        task: str((normalized / f"{task}.bw").resolve()) for task in TASKS
    }
    assert hparams["data_config"]["target_scale"] == pytest.approx(
        reported["target_scale"]
    )
    assert hparams["data_config"]["target_fit_id"] == reported["fit_id"]
    metadata.write_text(json.dumps({**reported, "fit_id": "replacement"}))
    saved = experiment_config(recorded)
    for exporter, extra in (
        (export_metrics, []),
        (export_contrast_metrics, []),
        (export_contrast_metrics, ["--metrics-output", str(out / "standard.json")]),
    ):
        with pytest.raises(ValueError, match="Stale normalization"):
            exporter.main(
                [
                    "--run-dir",
                    str(out),
                    "--device",
                    "cpu",
                    "--output",
                    str(out / "scores.json"),
                    "--regions",
                    str(tiny["root"] / "peaks.bed"),
                    *extra,
                ]
            )
    assert not (out / "scores.json").exists()
    assert not (out / "standard.json").exists()
    metadata.unlink()
    with pytest.raises(ValueError, match="Incomplete normalization"):
        split_loader(saved, "val", seed=0)
    metadata.write_text(json.dumps({**reported, "fit_id": "replacement"}))
    with pytest.raises(ValueError, match="Stale normalization"):
        saved.data_config.validate_target_fit(saved.genome_config, (0, 1))
    assert (out / "fold_0" / "model.pt").exists()


def test_a_hand_off_file_may_only_carry_what_its_stage_made(tmp_path: Path):
    """``run.handoff`` names, per stage, the configuration files that stage writes. They are
    laid over when the stage has finished, and what they may change is limited: the stages
    before them have already run."""
    one = RunConfig.model_validate({"handoff": {"preprocess": "a.yaml"}})
    assert one.handoff == {"preprocess": ["a.yaml"]}  # one file need not be a list
    with pytest.raises(ValueError, match="do not name a stage"):
        RunConfig.model_validate({"handoff": {"normalize": ["a.yaml"]}})

    protocol = _write(
        tmp_path / "protocol.yaml",
        {"data_config": {"targets": {"B_cell": "raw_b.bw"}, "target_scale": 1.0}},
    )
    before = load_experiment([protocol])
    # A file its stage did not write: the step that writes it failed, or the path is wrong.
    with pytest.raises(ValueError, match="were not written"):
        tool.lay_over([], [str(tmp_path / "none.yaml")], before)

    handed = _write(
        tmp_path / "handed.yaml",
        {"data_config": {"targets": {"B_cell": "cpm_b.bw"}, "target_scale": 7.5}},
    )
    # What it is for: the tracks and the scale the stage made reach training.
    record, experiment = tool.lay_over([], [str(handed)], before)
    assert experiment["data_config"] == {
        "targets": {"B_cell": "cpm_b.bw"},
        "target_scale": 7.5,
    }
    assert record.get("run") == before.get("run") is None

    # Files merge key by key, so the tasks of the two must agree: a target only the
    # configuration names would be trained on a track the stage never wrote, and a target
    # only the hand-off names would be one more task than the configuration asks for.
    two = _write(
        tmp_path / "two.yaml", {"data_config": {"targets": {"T_cell": "raw_t.bw"}}}
    )
    for files in ([protocol, two], [protocol]):
        extra = _write(
            tmp_path / "extra.yaml",
            {"data_config": {"targets": {"B_cell": "cpm_b.bw", "NK": "cpm_nk.bw"}}},
        )
        hand = str(handed if files == [protocol, two] else extra)
        with pytest.raises(ValueError, match="Files merge key by key"):
            tool.lay_over([], [hand], load_experiment(files))
    # A file an earlier invocation left behind is not read as this stage's result.
    started = time.time()
    os.utime(handed, (started - 3600, started - 3600))
    with pytest.raises(ValueError, match="older than the stage"):
        tool.lay_over([], [str(handed)], before, written_after=started)
    os.utime(handed, (started, started))
    tool.lay_over([], [str(handed)], before, written_after=started)
    # And it cannot move the run the later stages read.
    moved = _write(tmp_path / "moved.yaml", {"run": {"dir": "elsewhere"}})
    with pytest.raises(ValueError, match="cannot change run"):
        tool.lay_over([], [str(moved)], before)


def test_a_hand_off_of_a_stage_that_does_not_run_cannot_add_one(
    tiny: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """Such a file is laid over before the first stage, so it is held to the same rule as one
    laid over later: it carries what its stage made, not a stage of its own."""
    fragment = _write(
        tmp_path / "fragment.yaml",
        {"evaluate": {"tracks": {"tool": "export_bigwig", "args": ["${run.dir}"]}}},
    )
    overlay = _write(
        tmp_path / "overlay.yaml",
        {"run": {"handoff": {"interpret": [str(fragment)]}}},
    )
    with pytest.raises(SystemExit):
        _run(tiny, tmp_path / "run", str(overlay), "--dry-run")
    assert "cannot change the stages" in capsys.readouterr().err


@pytest.mark.filterwarnings("ignore")
def test_end_to_end_all_four_stages_in_one_invocation(
    tiny: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """One command from tracks to attribution scores. The preprocess stage normalizes the
    tracks and hands ``data_config.yaml`` to the stages after it, so training reads what the
    stage made, nothing is named twice, and the evaluate and interpret steps run on that
    model in the same invocation."""
    normalized = tmp_path / "normalized"
    both = _write(
        tmp_path / "both.yaml",
        {
            "preprocess": {"normalize": _normalize_step(tiny, normalized)},
            "evaluate": {
                "metrics": {
                    "tool": "export_metrics",
                    "args": ["${run.dir}"],
                    "seed": "${seed}",
                    "device": "cpu",
                    "output": "${run.dir}/evaluate/test_metrics.json",
                }
            },
            "interpret": {
                "attributions": {
                    "tool": "export_tfmodisco_inputs",
                    "run-dir": "${run.dir}",
                    "split": "test",
                    "seed": "${seed}",
                    "n-examples": 2,
                    "batch-size": 2,
                    "num-workers": 0,
                    "device": "cpu",
                    "attribution-method": "ism",
                    "quantity": "log_counts",
                    "basis": "absolute",
                    "basis-row": TASKS[0],
                    "output-dir": "${run.dir}/interpret/a",
                }
            },
            "run": {"handoff": {"preprocess": [str(normalized / "data_config.yaml")]}},
        },
    )
    out = tmp_path / "run"
    # The dry run says when the file is laid over, and that training is checked then.
    _run(tiny, out, str(both), "--dry-run")
    printed = capsys.readouterr().out
    assert f"# preprocess hands over {normalized / 'data_config.yaml'}:" in printed
    assert "# train: its blocks are checked when that file" in printed
    assert not out.exists()

    _run(tiny, out, str(both))
    reported = json.loads((normalized / "normalization_metadata.json").read_text())
    made = {task: str((normalized / f"{task}.bw").resolve()) for task in TASKS}
    hparams = yaml.safe_load(
        (out / "fold_0" / "lightning_logs" / "version_0" / "hparams.yaml").read_text()
    )
    assert isinstance(hparams, dict)
    assert hparams["data_config"]["targets"] == made
    assert hparams["data_config"]["target_scale"] == pytest.approx(
        reported["target_scale"]
    )
    assert hparams["data_config"]["target_fit_id"] == reported["fit_id"]

    # Every stage ran, on the model this invocation trained.
    assert json.loads((out / "evaluate" / "test_metrics.json").read_text())["folds"]
    assert (out / "interpret" / "a" / "shap.npz").exists()
    # The record of a stage holds what was handed over by the time it finished, so it
    # repeats the run from that stage on and does not read the hand-off file again.
    for stage in STAGES:
        record = yaml.safe_load((out / f"{stage}.yaml").read_text())
        assert isinstance(record, dict)
        assert record["data_config"]["targets"] == made
        assert record["run"]["stages"] == list(STAGES[list(STAGES).index(stage) :])
        assert "handoff" not in record["run"]

    # Trained again without preprocessing: the stage does not run, so its file, which exists
    # by now, is laid over before the first stage.
    again = tmp_path / "again"
    _run(tiny, again, str(both), "--set", "run.stages=train")
    assert not (again / "preprocess.yaml").exists()
    repeated = yaml.safe_load(
        (again / "fold_0" / "lightning_logs" / "version_0" / "hparams.yaml").read_text()
    )
    assert isinstance(repeated, dict)
    assert repeated["data_config"]["targets"] == made

    for override in ("run.multi=true", "genome_config.fold_args.test_fold=2"):
        with pytest.raises(SystemExit):
            _run(
                tiny,
                tmp_path / "wrong",
                str(both),
                "--set",
                "run.stages=train",
                "--set",
                override,
                "--dry-run",
            )
        assert not (tmp_path / "wrong").exists()


def test_consumed_hand_off_is_independent_of_file_spelling(tmp_path):
    for files in ("tracks.yaml", ["tracks.yaml"], ["${run.dir}/tracks.yaml"]):
        record = {"run": {"dir": str(tmp_path), "handoff": {"preprocess": files}}}
        tool.write_record(tmp_path, "train", record, ["train"], 0, True)
        assert "handoff" not in load_experiment([tmp_path / "train.yaml"])["run"]


def test_hand_off_checks_only_new_files_and_protects_resolved_run(tmp_path):
    old = _write(tmp_path / "earlier.yaml", {"data_config": {"target_scale": 1}})
    new = _write(tmp_path / "now.yaml", {"data_config": {"input_len": 32}})
    record, _ = tool.lay_over([], [str(old)], load_experiment([]))
    old.unlink()
    _, merged = tool.lay_over(
        ["data_config.input_len=64"],
        [str(new)],
        record,
        written_after=new.stat().st_mtime,
    )
    assert merged["data_config"] == {"target_scale": 1, "input_len": 64}
    protocol = _write(
        tmp_path / "run.yaml",
        {
            "run": {"train": {"devices": "${data_config.target_scale}"}},
            "data_config": {"target_scale": 1},
        },
    )
    _write(new, {"data_config": {"target_scale": 2}})
    with pytest.raises(ValueError, match="cannot change run"):
        tool.lay_over([], [str(new)], load_experiment([protocol]))


def test_multitask_input_step_replays_without_the_source_json(tiny, tmp_path):
    spec = tmp_path / "targets.json"
    spec.write_text(
        json.dumps(
            {
                task: {
                    "bigwig": str(tiny["root"] / f"{task}.bw"),
                    "peaks": str(tiny["root"] / "peaks.bed"),
                }
                for task in TASKS
            }
        )
    )
    out = tmp_path / "multi"
    _run(
        tiny,
        out,
        str(EXAMPLES / "preprocess_tracks.yaml"),
        "--set",
        f"preprocess.tracks.targets-json={spec}",
    )
    config = load_experiment([out / "train.yaml"])
    spec.unlink()
    (out / "inputs/tracks.yaml").unlink()
    assert "handoff" not in config["run"]
    recorded = resolve_references(config)
    bed = Path(recorded["sampler_config"]["sampler_args"]["intervals_path"])
    assert bed.is_file() and bed.read_text() == (tiny["root"] / "peaks.bed").read_text()
    assert (
        experiment_config(recorded).model_config_.model_args["output_channels"] == TASKS
    )
    assert (out / "fold_0/model.pt").is_file()


def test_train_fitted_tracks_rejected_before_an_incompatible_fit(
    tiny: dict[str, Any], tmp_path: Path
):
    metadata = tmp_path / "normalization_metadata.json"
    metadata.write_text(
        json.dumps(
            {
                "fit_peaks": "train",
                "fold_type": "chrom_partition",
                "num_folds": 3,
                "test_fold": 1,
                "val_fold": 2,
            }
        )
    )
    config = experiment_config(load_experiment([tiny["config"]]))
    data = config.data_config.model_copy(update={"target_fit": metadata})
    args = (
        config.genome_config,
        data,
        config.sampler_config,
        config.model_config_,
        config.train_config,
    )
    out = tmp_path / "wrong"
    with pytest.raises(ValueError, match="test_fold"):
        tool.train_single(*args, root_dir=out)
    with pytest.raises(ValueError, match="run.multi"):
        tool.train_multi(*args, root_dir=out)
    with pytest.raises(SystemExit):
        _run(
            tiny,
            out,
            "--set",
            f"data_config.target_fit={metadata}",
            "--set",
            "run.multi=true",
            "--set",
            "run.train.resume=true",
        )
    assert not out.exists()


@pytest.mark.parametrize("compressed", [False, True])
def test_macs_bed_keeps_its_summit_across_merge_normalization_and_evaluation(
    tiny: dict[str, Any], tmp_path: Path, compressed: bool
):
    import gzip

    from cerberus.samplers import IntervalSampler
    from tools._tracks_cli import merge_peaks
    from tools.scatac_normalize_pseudobulk import _load_peak_regions

    bed = tmp_path / ("calls.bed.gz" if compressed else "calls.bed")
    row = "chr1\t850\t1150\tname\t0\t.\t0\t0\t0\t5\n"
    bed.write_bytes(gzip.compress(row.encode()) if compressed else row.encode())
    partition = tmp_path / "folds.bed"
    partition.write_text("chr1\t0\t1000\t0\nchr1\t1000\t6000\t1\nchr3\t0\t6000\t2\n")
    raw = load_experiment(
        [tiny["config"]],
        [
            "genome_config.fold_type=bed_partition",
            f"genome_config.fold_args.path={partition}",
        ],
    )
    config = experiment_config(raw)
    for path in (bed, merge_peaks([bed], tmp_path, None)):
        assert IntervalSampler(path, _CHROMS, 20)[0].start == 845
        assert _load_peak_regions(path, _CHROMS, 20)[0].score_start == 845
        loader = split_loader(config, "test", seed=1, regions=path)
        assert scored_regions(loader)["n_regions"] == 1
        with pytest.raises(ValueError, match="holds no region"):
            split_loader(config, "val", seed=1, regions=path)
