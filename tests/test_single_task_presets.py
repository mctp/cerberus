"""Compare the single-task presets to the original tools at the training boundary."""

import importlib
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from cerberus import components
from cerberus.experiment import load_experiment
from cerberus.train import resolve_folds
from tools import run_experiment

ROOT = Path(__file__).resolve().parents[1]
PRESETS = ROOT / "examples" / "configs" / "single_task"
MODELS = [
    "asap",
    "gopher",
    "bpnet",
    "pomeranian",
    "biasnet",
    "chrombpnet_bias",
    "dalmatian",
]


def _fit_args(tool: Any, argv: list[str], patch: pytest.MonkeyPatch, multi: bool):
    """Capture exactly one backend call, resolving folds as train_single does."""
    single, every = Mock(), Mock()
    patch.setattr(tool, "train_single", single)
    patch.setattr(tool, "train_multi", every)
    patch.setattr(sys, "argv", [tool.__file__, *argv])
    tool.main()
    chosen, unused = (every, single) if multi else (single, every)
    unused.assert_not_called()
    chosen.assert_called_once()
    kwargs = dict(chosen.call_args.kwargs)
    kwargs["root_dir"] = Path(kwargs["root_dir"]).resolve()
    if not multi:
        kwargs["folds"] = resolve_folds(
            kwargs["genome_config"],
            kwargs.pop("test_fold", None),
            kwargs.pop("val_fold", None),
        )
    return kwargs


@pytest.fixture
def compare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Only the file paths are supplied by default. Do not download data or start a fit."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(run_experiment.pl, "seed_everything", Mock())
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">chr1\nACGT\n")
    (tmp_path / "genome.fa.fai").write_text("chr1\t4\t6\t4\t5\n")

    def check(
        name: str,
        flags: str = "",
        settings: tuple[str, ...] = (),
        variants: tuple[str, ...] = (),
    ):
        legacy = importlib.import_module(f"tools.train_{name}")
        multi = "--multi" in flags.split()
        run = tmp_path / ("multi-fold" if multi else "single-fold")
        old = [
            "--peaks",
            "peaks.bed",
            "--output-dir",
            str(tmp_path),
            "--fasta",
            str(fasta),
        ]
        overrides = [
            f"run.dir={run}",
            f"genome_config.fasta_path={fasta}",
            "sampler_config.sampler_args.intervals_path=peaks.bed",
        ]
        if "--plus-bigwig" not in flags:
            old += ["--bigwig", "signal.bw"]
            overrides.append("data_config.targets.signal=signal.bw")
        files = [PRESETS / "common.yaml", PRESETS / f"{name}.yaml"]
        files += [PRESETS / "variants" / f"{v}.yaml" for v in variants]
        overrides.extend(settings)
        assert components.unmapped(load_experiment(files, overrides)) == []
        argv = [str(path) for path in files]
        for setting in overrides:
            argv.extend(["--set", setting])
        expected = _fit_args(legacy, old + flags.split(), monkeypatch, multi)
        actual = _fit_args(run_experiment, argv, monkeypatch, multi)
        assert actual == expected

    return check


@pytest.mark.parametrize("name", MODELS)
def test_default_arguments(compare, name: str):
    compare(name)


@pytest.mark.parametrize("name", MODELS)
def test_multi_fold_and_hardware_overrides(compare, name: str):
    compare(
        name,
        "--multi --seed 73 --num-folds 4 --max-epochs 12 --batch-size 5 --silent "
        "--precision bf16 --accelerator gpu --devices 2 --target-scale 2 --count-pseudocount 3",
        (
            "run.multi=true",
            "seed=73",
            "genome_config.fold_args.k=4",
            "train_config.max_epochs=12",
            "train_config.batch_size=5",
            "run.train.val_batch_size=20",
            "run.train.enable_progress_bar=false",
            "run.train.precision=bf16",
            "run.train.accelerator=gpu",
            "run.train.devices=2",
            "data_config.target_scale=2",
            "model_config.count_pseudocount=6",
        ),
    )


@pytest.mark.parametrize(
    "name,flags,variants",
    [
        ("bpnet", "--1024", ("bpnet_1024",)),
        ("bpnet", "--stable", ("bpnet_stable",)),
        ("bpnet", "--1024 --stable", ("bpnet_1024", "bpnet_stable")),
        ("pomeranian", "--k5", ("pomeranian_k5",)),
    ],
)
def test_preset_variants(compare, name: str, flags: str, variants: tuple[str, ...]):
    compare(name, flags, variants=variants)


def test_stranded_targets_replace_signal(compare):
    compare(
        "bpnet",
        "--plus-bigwig plus.bw --minus-bigwig minus.bw --test-fold 2 --val-fold 0",
        (
            "data_config.targets={minus: minus.bw, plus: plus.bw}",
            "data_config.reverse_complement_target_channel_pairs=[[plus, minus]]",
            "model_config.loss_cls=cerberus.loss.MSEMultinomialLoss",
            "model_config.loss_args={count_weight: adaptive, profile_weight: 1.0, "
            "flatten_channels: true, count_per_channel: false}",
            "genome_config.fold_args.test_fold=2",
            "genome_config.fold_args.val_fold=0",
        ),
    )


@pytest.mark.parametrize("name", MODELS)
def test_fold_and_scaled_coverage_overrides(compare, name: str):
    # Two 100 bp reads at 10 M mapped reads, multiplied by a target scale of 2.
    pseudocount = 10 if name in ("asap", "gopher") else 40
    compare(
        name,
        "--fold-type bed_partition --fold-bed splits.bed --test-fold 2 --val-fold 0 "
        "--pseudocount-reads 2 --read-length 100 --input-scale cpm --total-reads 10000000 "
        "--target-scale 2 --blacklist excluded.bed --gaps gaps.bed",
        (
            "genome_config.fold_type=bed_partition",
            "genome_config.fold_args={k: 5, path: splits.bed, test_fold: 2, val_fold: 0}",
            "genome_config.exclude_intervals={blacklist: excluded.bed, gaps: gaps.bed}",
            "data_config.target_scale=2",
            f"model_config.count_pseudocount={pseudocount}",
        ),
    )


def test_biasnet_geometry_and_pretraining(compare):
    compare(
        "biasnet",
        "--pretrained weights.pt --no-residual --no-linear-head --sampler-type peak "
        "--dilations 1 2 --n-layers 2 --conv-kernel-size 11 --jitter 20",
        (
            "model_config.pretrained=[{weights_path: weights.pt, source: null, target: null}]",
            "model_config.model_args.residual=false",
            "model_config.model_args.linear_head=false",
            "model_config.model_args.n_layers=2",
            "model_config.model_args.dilations=[1, 2]",
            "model_config.model_args.conv_kernel_size=[11]",
            "data_config.input_len=1102",
            "data_config.max_jitter=20",
            "sampler_config.padded_size=1142",
            "sampler_config.sampler_type=peak",
        ),
    )


def test_chrombpnet_bias_profile_only(compare):
    compare(
        "chrombpnet_bias",
        "--loss profile-jsd",
        (
            "model_config.name=ChromBPNetBiasBPNet_ProfileJSD",
            "model_config.loss_cls=cerberus.loss.ProfileJSDLoss",
            "model_config.loss_args={flatten_channels: false, average_channels: true}",
            "model_config.count_pseudocount=0",
        ),
    )


def test_dalmatian_frozen_bias(compare):
    compare(
        "dalmatian",
        "--base-loss poisson --pretrained-bias bias.pt --freeze-bias --signal-preset large",
        (
            "model_config.loss_args.base_loss_cls=cerberus.loss.PoissonMultinomialLoss",
            "model_config.pretrained=[{weights_path: bias.pt, source: null, target: bias_model}]",
            "model_config.freeze=[{pattern: bias_model, eval_mode: true}]",
            "model_config.model_args.signal_preset=large",
        ),
    )
