"""Held-out regions, scoring, ensembles and locus selection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from cerberus.config import DataConfig, ModelConfig
from cerberus.experiment import experiment_config, load_experiment
from cerberus.module import instantiate_model
from tools import export_contrast_metrics, export_metrics
from tools._heldout_cli import scored_regions, split_loader

from .experiment_support import _CHROMS, TASKS, _run, _write, model_block


def test_scored_regions_identify_target_windows_without_loading_signals():
    from unittest.mock import MagicMock

    from cerberus.interval import Interval

    loader = MagicMock()
    loader.dataset.data_config.input_len = 10
    loader.dataset.data_config.output_len = 7

    def identify(*windows: Interval):
        loader.dataset.sampler = windows
        return scored_regions(loader)

    # [100, 113) -> [101, 111) -> [102, 109). Cropping once would shift by 1.
    a = Interval("chr1", 100, 113)
    b = Interval("chr2", 100, 113)
    original = identify(a, b, a)
    assert original["n_regions"] == 3
    assert original == identify(b, a, a)
    assert original == identify(a, b, Interval("chr1", 101, 111))
    assert original != identify(a, b, Interval("chr1", 101, 114))
    assert original != identify(a, b, Interval("chr1", 100, 113, "-"))
    assert original != identify(a, b, b)
    assert identify(a, b)["region_fingerprint"] != original["region_fingerprint"]
    loader.__iter__.assert_not_called()
    loader.dataset.__getitem__.assert_not_called()


@pytest.mark.parametrize("branch", ["total", "accessibility"])
def test_joint_scoring_reads_each_batch_once(
    tiny: dict[str, Any], tmp_path: Path, branch: str, monkeypatch: pytest.MonkeyPatch
):
    from importlib import import_module

    from torch.utils.data import DataLoader

    run = tmp_path / "run"
    fold = run / "fold_0"
    fold.mkdir(parents=True)
    (run / "ensemble_metadata.yaml").write_text("folds: [0]")
    raw = load_experiment([tiny["config"]])
    raw["model_config"] = model_block("bpnet", "profile_and_counts")
    # The model was trained on a smaller set than the evaluation candidates.
    specific = tmp_path / "specific.bed"
    specific.write_text("chr1\t1000\t1100\nchr2\t1000\t1100\nchr3\t1000\t1100\n")
    raw["sampler_config"]["sampler_args"]["intervals_path"] = str(specific)
    config = experiment_config(raw)
    _write(fold / "hparams.yaml", config.model_dump(mode="json", by_alias=True))
    model = instantiate_model(config.model_config_, config.data_config)
    torch.save(model.state_dict(), fold / "model.pt")
    peaks = tiny["root"] / "peaks.bed"
    argv = [str(run), "--regions", str(peaks), "--batch-size", "7", "--device", "cpu"]
    standard, contrasts = tmp_path / "standard.json", tmp_path / "contrasts.json"
    export_metrics.main([*argv, "--output", str(standard)])
    export_contrast_metrics.main(
        [*argv, "--branch", branch, "--output", str(contrasts)]
    )
    expected = [json.loads(path.read_text()) for path in (standard, contrasts)]
    assert expected[0]["folds"]["0"]["n_regions"] == 26
    scored = expected[0]["folds"]["0"]
    assert scored["tasks"] == TASKS
    assert "pearson_log_counts" in scored["metric_names"]
    assert "loss" not in scored["metric_names"]
    assert scored["metrics_config"]["metrics_args"]["count_pseudocount"] == 1.0
    assert (
        scored["partition_fingerprint"]
        == expected[1]["folds"]["0"]["partition_fingerprint"]
    )
    assert (
        expected[0]["folds"]["0"]["loss_config"]["loss_cls"]
        == config.model_config_.loss_cls
    )
    seen = {"loads": 0, "iterations": 0, "forward": 0, "branch": 0}
    heldout = import_module("_heldout_cli")
    load = heldout.load_backbone_weights_from_fold_dir
    batches = DataLoader.__iter__

    def count(name: str) -> None:
        seen[name] += 1

    def instrument(backbone: torch.nn.Module, *args: Any, **kwargs: Any):
        count("loads")
        backbone.register_forward_hook(lambda *_: count("forward"))
        backbone.get_submodule("accessibility_model").register_forward_hook(
            lambda *_: count("branch")
        )
        return load(backbone, *args, **kwargs)

    def iterate(loader: DataLoader):
        count("iterations")
        return batches(loader)

    monkeypatch.setattr(heldout, "load_backbone_weights_from_fold_dir", instrument)
    monkeypatch.setattr(DataLoader, "__iter__", iterate)
    for path in (standard, contrasts):
        path.unlink()
    export_contrast_metrics.main(
        [
            *argv,
            "--branch",
            branch,
            "--output",
            str(contrasts),
            "--metrics-output",
            str(standard),
        ]
    )
    assert seen == {"loads": 1, "iterations": 1, "forward": 4, "branch": 4}
    actual = [json.loads(path.read_text()) for path in (standard, contrasts)]
    assert actual == expected
    a, b = (report["folds"]["0"] for report in actual)
    assert a["region_fingerprint"] == b["region_fingerprint"]


def test_external_evaluation_bed_respects_split_summits_and_exclusions(
    tiny: dict[str, Any], tmp_path: Path
):
    from typing import cast

    from cerberus.dataset import CerberusDataset

    raw = load_experiment([tiny["config"]])
    excluded = tmp_path / "exclude.bed"
    excluded.write_text("chr1\t2600\t2610\n")
    raw["genome_config"]["exclude_intervals"] = {"blacklist": str(excluded)}
    config = experiment_config(raw)
    bed = tmp_path / "all.narrowPeak"
    bed.write_text(
        "".join(f"{chrom}\t900\t1900\t.\t90\t.\t8\t3\t2\t130\n" for chrom in _CHROMS)
        + "chr1\t2500\t2700\t.\t90\t.\t8\t3\t2\t100\n"
    )
    for split, chrom in [("test", "chr1"), ("val", "chr2")]:
        loader = split_loader(config, split, seed=1, regions=bed)
        sampler = cast(CerberusDataset, loader.dataset).sampler
        assert sampler is not None
        assert [(i.chrom, i.start, i.end) for i in sampler] == [(chrom, 902, 1158)]
        assert scored_regions(loader)["n_regions"] == 1
    bed.write_text("chr3\t900\t1900\t.\t90\t.\t8\t3\t2\t130\n")
    with pytest.raises(ValueError, match="holds no region"):
        split_loader(config, "test", seed=1, regions=bed)


def test_whole_ensemble_uses_each_exported_version(
    tiny: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from cerberus import model_ensemble
    from cerberus.interval import Interval
    from tools.compare_runs import configuration

    out = _run(tiny, tmp_path / "ensemble", "--set", "run.multi=true")
    # A separate single-fold request last wrote the root design.
    _write(out / "train.yaml", {"genome_config": {"fold_args": {"test_fold": 2}}})
    assert "fold_0" in configuration(out, 0)[1]
    assert "fold_1" in configuration(out, 1)[1]
    (out / "train.yaml").unlink()
    for fold in range(3):
        logs = out / f"fold_{fold}/lightning_logs"
        published = logs / "version_0/hparams.yaml"
        raw = load_experiment([published])
        raw["genome_config"]["fold_args"]["val_fold"] = (fold + 2) % 3
        raw["model_config"]["count_pseudocount"] = fold + 1
        _write(published, raw)
        (logs / "version_5").mkdir()
        raw["model_config"]["count_pseudocount"] = 123
        _write(logs / "version_5/hparams.yaml", raw)
        assert (
            configuration(out, fold)[0]["model_config"]["count_pseudocount"] == fold + 1
        )

    seen = []
    build = model_ensemble.instantiate_model

    def record(model_config: ModelConfig, data_config: DataConfig):
        seen.append(model_config.count_pseudocount)
        return build(model_config, data_config)

    monkeypatch.setattr(model_ensemble, "instantiate_model", record)
    ensemble = model_ensemble.ModelEnsemble(out, device="cpu")
    assert ensemble.cerberus_config.model_config_.count_pseudocount == 1
    assert seen == [1, 2, 3]
    assert ensemble._models_for_interval(Interval("chr1", 422, 678), ["val"]) == ["1"]
    single = model_ensemble.ModelEnsemble(out, device="cpu", fold=2)
    assert single.cerberus_config.model_config_.count_pseudocount == 3


def test_specific_subset_keeps_held_out_window(tiny: dict[str, Any], tmp_path: Path):
    from tests.preprocessing.test_scatac_normalize_pseudobulk import (
        _normalization_args,
        _write_inputs,
    )
    from tools.scatac_normalize_pseudobulk import main as normalize

    _, all_peaks = _write_inputs(tmp_path)
    calls = tmp_path / "all.narrowPeak"
    calls.write_text(
        "".join(
            f"{row}\t.\t20\t.\t1\t2\t3\t10\n"
            for row in all_peaks.read_text().splitlines()
        )
    )
    normalize(
        _normalization_args(
            tmp_path,
            "--num-folds",
            "3",
            "--peaks",
            str(calls),
            "--specific-gini-std",
            "1",
        )
    )
    partition = tmp_path / "partition.bed"
    partition.write_text(
        "chr1\t0\t130\t0\nchr1\t130\t6000\t1\nchr2\t0\t6000\t1\nchr3\t0\t6000\t2\n"
    )
    config = experiment_config(
        load_experiment(
            [tiny["config"]],
            [
                "genome_config.fold_type=bed_partition",
                f"genome_config.fold_args.path={partition}",
                "data_config.input_len=20",
                "data_config.output_len=10",
                "sampler_config.padded_size=20",
            ],
        )
    )

    def windows(path: Path):
        return scored_regions(split_loader(config, "test", seed=1, regions=path))

    scored = windows(calls)
    assert scored["n_regions"] == 1
    assert windows(tmp_path / "out/specific_peaks.bed") == scored
