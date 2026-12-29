"""Checkpoint publication, reuse, recovery and schedule extension."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from cerberus.experiment import experiment_config, load_experiment
from tools import run_experiment as tool

from .experiment_support import _CHROMS, _CPU, _run, _same, _weights, _write


def _logged_epochs(version: Path) -> set[int]:
    """The epochs that trained in one Lightning version directory."""
    return {
        int(row["epoch"])
        for row in csv.DictReader((version / "metrics.csv").read_text().splitlines())
        if row["epoch"]
        and any(value for key, value in row.items() if key.startswith("train_"))
    }


@pytest.mark.parametrize("interrupt,mode", [(False, "min"), (True, "max")])
def test_resume_keeps_progress_and_selects_the_best_across_versions(
    tiny: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interrupt: bool,
    mode: str,
):
    from cerberus.module import CerberusModule

    # The first three epochs get worse. Only the max case improves on resume.
    scores = [1, 2, 3, 4] if mode == "min" else [-1, -2, -3, 0]
    started = []
    tested = []

    def validation(
        module: CerberusModule, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> None:
        module.log(
            "val_score",
            float(scores[module.current_epoch]),
            batch_size=len(batch["inputs"]),
        )

    def start(module: CerberusModule) -> None:
        if interrupt and module.current_epoch == 3:
            raise InterruptedError
        started.append(module.current_epoch)

    def on_test_start(module: CerberusModule) -> None:
        tested.append({k: v.clone() for k, v in module.model.state_dict().items()})

    monkeypatch.setattr(CerberusModule, "validation_step", validation)
    monkeypatch.setattr(CerberusModule, "on_validation_epoch_end", lambda module: None)
    monkeypatch.setattr(CerberusModule, "on_train_epoch_start", start)
    monkeypatch.setattr(CerberusModule, "on_test_start", on_test_start)
    options = [
        "--set",
        "train_config.patience=10",
        "--set",
        "train_config.checkpoint_monitor=val_score",
        "--set",
        f"train_config.checkpoint_mode={mode}",
    ]
    out = tmp_path / "run"
    fold = out / "fold_0"
    logs = fold / "lightning_logs"
    if interrupt:
        with pytest.raises(InterruptedError):
            _run(tiny, out, *options, "--set", "train_config.max_epochs=4")
        assert not (fold / "model.pt").exists()
        interrupt = False
    else:
        _run(tiny, out, *options, "--set", "train_config.max_epochs=3")
    assert started == [0, 1, 2]

    def last(version: int) -> dict[str, Any]:
        return torch.load(
            logs / f"version_{version}/checkpoints/last.ckpt",
            map_location="cpu",
            weights_only=True,
        )

    initial = last(0)
    assert initial["epoch"] == 2
    started.clear()
    resume = [
        *options,
        "--set",
        "train_config.max_epochs=4",
        "--set",
        "run.train.resume=true",
        "--set",
        "run.train.run_test=true",
    ]
    _run(tiny, out, *resume)
    assert started == [3]
    final = last(1)
    assert final["epoch"] == 3
    assert final["global_step"] * 3 == initial["global_step"] * 4
    best = next(c for c in final["callbacks"].values() if "best_model_score" in c)
    best_epoch = 0 if mode == "min" else 3
    assert best["best_model_score"] == scores[best_epoch]
    selected = torch.load(
        best["best_model_path"], map_location="cpu", weights_only=True
    )
    assert selected["epoch"] == best_epoch
    assert _same(tested[-1], _weights(out))
    assert json.loads((fold / "model.json").read_text())["version"] == "version_1"
    _run(tiny, out, *resume)
    assert not (logs / "version_2").exists()


def test_early_stop_publishes_latest_progress_and_skips_same_budget(
    tiny: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from cerberus.module import CerberusModule

    def validation(
        module: CerberusModule, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> None:
        module.log(
            "val_loss", float(module.current_epoch), batch_size=len(batch["inputs"])
        )

    monkeypatch.setattr(CerberusModule, "validation_step", validation)
    monkeypatch.setattr(CerberusModule, "on_validation_epoch_end", lambda module: None)
    args = ["--set", "train_config.patience=1", "--set", "train_config.max_epochs=5"]
    out = _run(tiny, tmp_path / "early", *args)
    logs = out / "fold_0/lightning_logs"
    last = torch.load(
        logs / "version_0/checkpoints/last.ckpt", map_location="cpu", weights_only=True
    )
    assert last["epoch"] == 1
    _run(tiny, out, *args, "--set", "run.train.resume=true")
    assert not (logs / "version_1").exists()


def test_resume_after_last_epoch_only_publishes_once(
    tiny: dict[str, Any], tmp_path: Path
):
    from unittest.mock import patch

    out = tmp_path / "export"
    fold = out / "fold_0"
    with patch("cerberus.train._save_model_pt", side_effect=InterruptedError):
        with pytest.raises(InterruptedError):
            _run(tiny, out)
    assert not (fold / "model.pt").exists()
    resume = ("--set", "run.train.resume=true")
    _run(tiny, out, *resume)
    assert json.loads((fold / "model.json").read_text())["version"] == "version_0"
    assert (fold / "model.pt").exists()
    with patch.object(tool, "train_single") as train:
        _run(tiny, out, *resume)
    train.assert_not_called()


def test_explicit_best_only_checkpoint_publishes_the_new_training_version(
    tiny: dict[str, Any], tmp_path: Path
):
    from pytorch_lightning.callbacks import ModelCheckpoint

    from cerberus.model_ensemble import load_fold_config

    out = tmp_path / "custom"
    fold = out / "fold_0"
    first = fold / "lightning_logs/version_0/checkpoints"
    for budget in (1, 2):
        config = experiment_config(
            load_experiment([tiny["config"]], [f"train_config.max_epochs={budget}"])
        )
        callback = ModelCheckpoint(monitor="val_loss", save_last=False)
        settings = {
            **_CPU,
            "callbacks": [callback],
            "resume": False if budget == 1 else next(first.glob("*.ckpt")),
        }
        tool.train(config, 0, False, out, settings)
        assert not callback.last_model_path
        assert load_fold_config(fold).train_config.max_epochs == budget
        selected = torch.load(
            callback.best_model_path, map_location="cpu", weights_only=True
        )
        assert selected["epoch"] == budget - 1
        assert _same(
            _weights(out),
            {
                k.removeprefix("model."): v
                for k, v in selected["state_dict"].items()
                if k.startswith("model.")
            },
        )


def test_fast_dev_run_writes_no_checkpoints(tiny: dict[str, Any], tmp_path: Path):
    out = _run(tiny, tmp_path / "dev", "--set", "run.train.fast_dev_run=true")
    assert not list(out.rglob("*.ckpt"))
    assert not (out / "fold_0/model.pt").exists()


def test_end_to_end_resumes_an_interrupted_run(tiny: dict[str, Any], tmp_path: Path):
    """A run that stopped after an epoch continues from its last checkpoint instead of
    training those epochs again: ``run.train.resume: true`` on the same configuration."""
    out = _run(tiny, tmp_path / "interrupted", "--set", "train_config.max_epochs=2")
    fold = out / "fold_0"
    assert (fold / "lightning_logs/version_0/checkpoints/last.ckpt").exists()
    assert _logged_epochs(fold / "lightning_logs/version_0") == {0, 1}

    weights_time = (fold / "model.pt").stat().st_mtime_ns
    _run(
        tiny,
        out,
        "--set",
        "train_config.max_epochs=2",
        "--set",
        "run.train.resume=true",
    )
    assert (fold / "model.pt").stat().st_mtime_ns == weights_time
    assert not (fold / "lightning_logs/version_1").exists()
    for override in (
        "data_config.target_scale=9",
        "seed=55",
        "model_config.loss_args.alpha=8",
    ):
        with pytest.raises(SystemExit):
            _run(tiny, out, "--set", "run.train.resume=true", "--set", override)
    assert (fold / "model.pt").stat().st_mtime_ns == weights_time

    # What an interrupted run leaves: the checkpoints of the epochs that ran, and no
    # model.pt, which is written when training ends.
    (fold / "model.pt").unlink()
    _run(
        tiny,
        out,
        "--set",
        "train_config.max_epochs=3",
        "--set",
        "run.train.resume=true",
    )
    assert (fold / "model.pt").exists()
    assert _logged_epochs(fold / "lightning_logs/version_1") == {2}

    # Without it, the two epochs that already ran are trained again.
    (fold / "model.pt").unlink()
    _run(tiny, out, "--set", "train_config.max_epochs=3")
    assert _logged_epochs(fold / "lightning_logs/version_2") == {0, 1, 2}


def test_an_already_trained_fold_is_refused_unless_the_run_is_continued(
    tiny: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """Inference weights alone never authorize restarting training in the same fold."""
    out = tmp_path / "run"
    (out / "fold_0").mkdir(parents=True)
    (out / "fold_0" / "model.pt").touch()

    for extra in ([], ["--set", "run.multi=true"]):
        with pytest.raises(SystemExit):
            _run(tiny, out, "--set", "run.stages=train", "--dry-run", *extra)
        assert "already trained" in capsys.readouterr().err

    for extra in ([], ["--set", "run.multi=true"]):
        with pytest.raises(SystemExit):
            _run(
                tiny, out, "--set", "run.stages=train", "--set", "run.train.resume=true",
                "--dry-run", *extra,
            )  # fmt: skip
        assert "no last.ckpt" in capsys.readouterr().err
    assert not (out / "fold_0" / "lightning_logs").exists()


def test_interrupted_extension_cannot_reuse_an_older_export(
    tiny: dict[str, Any], tmp_path: Path
):
    """An older model.pt survives while the extended version writes new checkpoints."""
    from cerberus.genome import partition_fingerprint
    from cerberus.model_ensemble import load_fold_config

    raw = load_experiment([tiny["config"]], ["train_config.max_epochs=50"])
    config = experiment_config(raw)
    fold = tmp_path / "fold_0"
    logs = fold / "lightning_logs"
    for version, budget in enumerate([10, 50]):
        folder = logs / f"version_{version}"
        (folder / "checkpoints").mkdir(parents=True)
        cfg = config.model_dump(mode="json", by_alias=True)
        cfg["train_config"]["max_epochs"] = budget
        _write(folder / "hparams.yaml", cfg)
        if version == 0:
            (fold / "model.pt").touch()
        checkpoint = folder / "checkpoints/last.ckpt"
        torch.save({"epoch": 9 if version == 0 else 19}, checkpoint)
        os.utime(checkpoint, (100 + version, 100 + version))
    receipt = fold / "model.json"
    genome = config.genome_config
    receipt.write_text(
        json.dumps(
            {
                "version": "version_0",
                "partition_fingerprint": partition_fingerprint(
                    genome.chrom_sizes, genome.fold_type, genome.fold_args
                ),
            }
        )
    )
    # The copied weights even have a later mtime than the interrupted checkpoint.
    assert load_fold_config(fold).train_config.max_epochs == 10
    assert tool._pending_folds(config, tmp_path, False, raw["seed"]) == [
        (0, 1, str(checkpoint))
    ]
    receipt.unlink()
    os.utime(fold / "model.pt", (100, 100))
    assert tool._pending_folds(config, tmp_path, False, raw["seed"]) == [
        (0, 1, str(checkpoint))
    ]
    # A published early stop at the same budget counts as complete.
    (fold / "model.pt").touch()
    receipt.write_text('{"version": "version_1"}')
    assert tool._pending_folds(config, tmp_path, True, raw["seed"]) == [
        (1, 2, None),
        (2, 0, None),
    ]


def test_phase1_reuse_checks_validation_fold_and_partition(
    tiny: dict[str, Any], tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    from cerberus.genome import partition_fingerprint
    from tools._differential_cli import check_phase_split

    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    config = experiment_config(load_experiment([tiny["config"]]))
    genome = config.genome_config.model_copy(
        update={"fold_args": {"k": 4, "test_fold": 2, "val_fold": 0}}
    )
    check_phase_split(checkpoint, genome, 2, 0, multi=False)
    assert "unverified" in caplog.text
    with pytest.raises(ValueError, match="Missing Phase 1"):
        check_phase_split(checkpoint, genome, 2, 0, multi=True)
    raw = config.model_dump(mode="json", by_alias=True)
    raw["genome_config"] = genome.model_dump(mode="json")
    _write(tmp_path / "hparams.yaml", raw)
    check_phase_split(checkpoint, genome, 2, 0, multi=False)
    with pytest.raises(ValueError, match="test=2, val=3"):
        check_phase_split(checkpoint, genome, 2, 3, multi=True)
    altered = genome.model_copy(update={"chrom_sizes": {**_CHROMS, "chr2": 7000}})
    with pytest.raises(ValueError, match="partition"):
        check_phase_split(checkpoint, altered, 2, 0, multi=False)
    bed = tmp_path / "partitions.bed"
    bed.write_text("chr1\t0\t2000\t2\nchr2\t0\t3000\t0\n")
    genome = genome.model_copy(
        update={
            "fold_type": "bed_partition",
            "fold_args": {**genome.fold_args, "path": str(bed)},
        }
    )
    raw["genome_config"] = genome.model_dump(mode="json")
    _write(tmp_path / "hparams.yaml", raw)
    path = tmp_path / "lightning_logs/version_1"
    path.mkdir(parents=True)
    _write(path / "hparams.yaml", raw)
    (tmp_path / "model.json").write_text(
        json.dumps(
            {
                "version": "version_1",
                "partition_fingerprint": partition_fingerprint(
                    genome.chrom_sizes, genome.fold_type, genome.fold_args
                ),
            }
        )
    )
    check_phase_split(checkpoint, genome, 2, 0, multi=True)
    bed.write_text("chr1\t0\t2000\t0\nchr2\t0\t3000\t2\n")
    with pytest.raises(ValueError, match="partition"):
        check_phase_split(checkpoint, genome, 2, 0, multi=True)


def test_resume_checks_the_original_partition_even_before_first_export(
    tiny: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    from cerberus.train import check_resume_config

    bed = tmp_path / "partition.bed"
    original = "chr1\t0\t6000\t0\nchr2\t0\t6000\t1\nchr3\t0\t6000\t2\n"
    bed.write_text(original)
    args = [
        "genome_config.fold_type=bed_partition",
        f"genome_config.fold_args.path={bed}",
    ]
    flags = [item for arg in args for item in ("--set", arg)]
    out = _run(tiny, tmp_path / "out", *flags)
    fold = out / "fold_0"
    checkpoint = fold / "lightning_logs/version_0/checkpoints/last.ckpt"
    config = experiment_config(load_experiment([tiny["config"]], args))
    genome = config.genome_config
    model = config.model_config_
    assert check_resume_config(checkpoint, config, 0).genome_config == genome
    with pytest.raises(ValueError, match="Seed"):
        check_resume_config(checkpoint, config, 4)
    with pytest.raises(ValueError, match="model configuration"):
        check_resume_config(
            checkpoint,
            config.model_copy(
                update={
                    "model_config_": model.model_copy(update={"count_pseudocount": 7})
                }
            ),
            0,
        )
    other = genome.model_copy(
        update={"fold_args": {**genome.fold_args, "test_fold": 2, "val_fold": 0}}
    )
    with pytest.raises(ValueError, match="fold differs"):
        check_resume_config(
            checkpoint, config.model_copy(update={"genome_config": other}), 0
        )

    bed.write_text(original.replace("6000\t0", "6000\t2", 1))
    resume = ["--set", "run.train.resume=true"]
    for extra in (
        [],
        ["--set", "train_config.max_epochs=2"],
        ["--set", "run.multi=true"],
    ):
        with pytest.raises(SystemExit):
            _run(tiny, out, *flags, *resume, *extra)
        assert "Genome partition differs" in capsys.readouterr().err
    assert not (out / "fold_1").exists()
    # A first interruption leaves no export or stage record. A copied
    # checkpoint still carries its own identity without the logs directory.
    for file in (fold / "model.pt", fold / "model.json", out / "train.yaml"):
        file.unlink()
    copied = tmp_path / "copied.ckpt"
    copied.write_bytes(checkpoint.read_bytes())
    for source in ("true", str(copied)):
        with pytest.raises(SystemExit):
            _run(tiny, out, *flags, "--set", f"run.train.resume={source}", "--dry-run")
        assert "Genome partition differs" in capsys.readouterr().err
    bed.write_text(original)
    assert check_resume_config(copied, config, 0).genome_config == genome
    legacy = torch.load(copied, map_location="cpu", weights_only=True)
    del legacy["cerberus_resume"]
    torch.save(legacy, checkpoint)
    with pytest.raises(ValueError, match="Cannot verify"):
        check_resume_config(checkpoint, config, 0)
    from cerberus.genome import partition_fingerprint

    (fold / "model.json").write_text(
        json.dumps(
            {
                "version": "version_0",
                "partition_fingerprint": partition_fingerprint(
                    genome.chrom_sizes, genome.fold_type, genome.fold_args
                ),
            }
        )
    )
    assert check_resume_config(checkpoint, config, 0).genome_config == genome


@pytest.mark.parametrize("multi", [False, True])
def test_reused_phase2_is_checked_before_any_interpretation(
    tiny: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, multi: bool
):
    from tools import train_multitask_differential_bpnet as bp

    data = tiny["root"]
    root = tmp_path / "run"
    saved = root / "phase2" / ("multi-fold" if multi else "single-fold")
    argv = [
        "bpnet",
        "--fasta",
        str(data / "genome.fa"),
        "--data-dir",
        str(data),
        "--bigwig-a",
        str(data / "a.bw"),
        "--bigwig-b",
        str(data / "b.bw"),
        "--peaks",
        str(data / "peaks.bed"),
        "--output-dir",
        str(root),
        "--num-folds",
        "3",
        "--skip-phase1",
        "--phase1-dir",
        str(root / "phase1"),
        "--skip-phase2",
        "--interpret",
        "--test-fold",
        "2",
        "--val-fold",
        "0",
    ]
    if multi:
        argv.append("--multi")
    monkeypatch.setattr(sys, "argv", argv)
    seen = []
    monkeypatch.setattr(
        bp,
        "run_interpretation",
        lambda args, *_: seen.append((args.test_fold, bp._condition_indices(args))),
    )
    raw = experiment_config(load_experiment([tiny["config"]])).model_dump(
        mode="json", by_alias=True
    )
    raw["data_config"]["targets"] = {"Z": str(data / "a.bw"), "A": str(data / "b.bw")}
    raw["model_config"]["model_args"]["output_channels"] = ["A", "Z"]
    raw["model_config"]["loss_args"] = {"cond_a_idx": 1, "cond_b_idx": 0}
    pairs = tool.fold_pairs(3) if multi else [(2, 0)]
    for test, val in pairs:
        folder = saved / f"fold_{test}"
        folder.mkdir(parents=True)
        (folder / "model.pt").touch()
        raw["genome_config"]["fold_args"].update(test_fold=test, val_fold=val)
        _write(folder / "hparams.yaml", raw)
    last = saved / "fold_2/hparams.yaml"
    raw["genome_config"]["fold_args"]["val_fold"] = 1
    _write(last, raw)
    with pytest.raises(ValueError, match="Phase 2 split"):
        bp.main()
    assert not seen
    raw["genome_config"]["fold_args"]["val_fold"] = 0
    raw["genome_config"]["chrom_sizes"]["chr2"] += 100
    _write(last, raw)
    with pytest.raises(ValueError, match="partition"):
        bp.main()
    assert not seen
    raw["genome_config"]["chrom_sizes"]["chr2"] -= 100
    _write(last, raw)
    bp.main()
    assert seen == [(test, (1, 0)) for test, _ in pairs]
    seen.clear()
    if multi:
        raw["model_config"]["loss_args"] = {"cond_a_idx": 0, "cond_b_idx": 1}
        _write(last, raw)
        with pytest.raises(ValueError, match="disagree"):
            bp.main()
        assert not seen
    argv.extend(["--name-a", "A", "--name-b", "Z"])
    bp.main()
    assert seen == [(test, (0, 1)) for test, _ in pairs]
    seen.clear()
    argv[-1] = "unknown"
    with pytest.raises(ValueError, match="saved channels"):
        bp.main()
    assert not seen


def test_resume_checks_inputs_and_actual_optimizer(
    tiny: dict[str, Any], tmp_path: Path
):
    out = _run(tiny, tmp_path / "resume")
    logs = out / "fold_0/lightning_logs"
    checkpoint = logs / "version_0/checkpoints/last.ckpt"
    config = experiment_config(load_experiment([tiny["config"]]))
    different = config.train_config.model_copy(update={"weight_decay": 0.003})
    for source in ("true", str(checkpoint)):
        for override in (
            "train_config.weight_decay=0.003",
            "train_config.optimizer_args={eps: 0.002}",
            f"data_config.targets.a={tiny['root'] / 'b.bw'}",
            "sampler_config.sampler_args.background_ratio=0.5",
        ):
            with pytest.raises(SystemExit):
                _run(
                    tiny, out, "--set", f"run.train.resume={source}", "--set", override
                )
    assert not (logs / "version_1").exists()
    with pytest.raises(ValueError, match="optimizer"):
        tool.train_single(
            config.genome_config,
            config.data_config,
            config.sampler_config,
            config.model_config_,
            different,
            root_dir=out,
            seed=0,
            resume=checkpoint,
        )
    _run(
        tiny,
        out,
        "--set",
        "run.train.resume=true",
        "--set",
        "train_config.max_epochs=2",
    )
    version = logs / "version_1"
    stored = torch.load(
        version / "checkpoints/last.ckpt", map_location="cpu", weights_only=True
    )
    declared = load_experiment([version / "hparams.yaml"])["train_config"]
    assert declared["weight_decay"] == 0.0
    assert {
        g["weight_decay"] for g in stored["optimizer_states"][0]["param_groups"]
    } == {0.0}


def test_resume_checks_training_file_versions_and_accumulation(
    tiny: dict[str, Any], tmp_path: Path
) -> None:
    from cerberus.train import check_resume_config

    out = _run(tiny, tmp_path / "files")
    checkpoint = out / "fold_0/lightning_logs/version_0/checkpoints/last.ckpt"
    config = experiment_config(load_experiment([tiny["config"]]))
    for source in ("true", str(checkpoint)):
        with pytest.raises(SystemExit):
            _run(
                tiny,
                out,
                "--set",
                f"run.train.resume={source}",
                "--set",
                "run.train.accumulate_grad_batches=2",
            )
    with pytest.raises(ValueError, match="accumulate_grad_batches"):
        check_resume_config(checkpoint, config, 0, accumulate_grad_batches=2)
    for file in ["peaks.bed", "a.bw"]:
        path = tiny["root"] / file
        before = path.stat()
        original = path.read_bytes()
        try:
            path.write_bytes(original + b"\n")
            with pytest.raises(ValueError, match="Training files changed"):
                check_resume_config(checkpoint, config, 0)
            for epochs in [1, 2]:
                with pytest.raises(SystemExit):
                    _run(
                        tiny,
                        out,
                        "--set",
                        "run.train.resume=true",
                        "--set",
                        f"train_config.max_epochs={epochs}",
                    )
        finally:
            path.write_bytes(original)
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (
        check_resume_config(checkpoint, config, 0).train_config == config.train_config
    )


def test_resume_extends_actual_cosine_schedule(
    tiny: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cerberus.module import CerberusModule

    settings = [
        "--set",
        "train_config.scheduler_type=cosine",
        "--set",
        "train_config.scheduler_args.num_epochs=${train_config.max_epochs}",
        "--set",
        "train_config.patience=10",
    ]
    out = _run(
        tiny, tmp_path / "cosine", *settings, "--set", "train_config.max_epochs=2"
    )
    # Dropping the linked horizon would silently select timm's default period.
    with pytest.raises(SystemExit):
        _run(
            tiny,
            out,
            *settings,
            "--set",
            "train_config.max_epochs=4",
            "--set",
            "train_config.scheduler_args={}",
            "--set",
            "run.train.resume=true",
        )
    first_lrs = {}

    def observe(module: CerberusModule, optimizer: torch.optim.Optimizer) -> None:
        first_lrs.setdefault(module.current_epoch, optimizer.param_groups[0]["lr"])

    monkeypatch.setattr(CerberusModule, "on_before_optimizer_step", observe)
    _run(
        tiny,
        out,
        *settings,
        "--set",
        "train_config.max_epochs=4",
        "--set",
        "run.train.resume=true",
    )
    last = out / "fold_0/lightning_logs/version_1/checkpoints/last.ckpt"
    saved = torch.load(last, map_location="cpu", weights_only=True)
    assert saved["lr_schedulers"][0]["t_initial"] == 4
    assert (
        saved["hyper_parameters"]["train_config"]["scheduler_args"]["num_epochs"] == 4
    )
    assert first_lrs[2] == pytest.approx(0.0005)
    assert saved["optimizer_states"][0]["param_groups"][0]["lr"] > 0
