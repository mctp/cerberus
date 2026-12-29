"""Tests for ``cerberus.experiment`` and ``tools/run_experiment.py``: one experiment, from
preprocessing to interpretation, as one configuration.

- the swap matrix builds each combination of trunk, task structure, Tn5 bias and objective
  defined below from configuration alone and runs a forward and a backward pass;
- loading: files merge, ``--set`` replaces, references resolve, unknown keys and malformed
  steps are rejected, stages are selected;
- steps: a step of the configuration becomes the command line of an existing tool;
- labels: every key of the experiment configuration maps to a component;
- the example fragments under ``examples/configs`` compose into a valid experiment;
- end to end on a small synthetic genome on the CPU: the entry trains with the configured folds
  and seed, then evaluates and interprets the run with the existing tools, and runs one stage
  alone.
"""

from __future__ import annotations

import csv
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pybigtools
import pyfaidx
import pytest
import torch
import yaml

from cerberus import ModelSelection, apply_freeze, components
from cerberus.config import DataConfig, GenomeConfig, ModelConfig
from cerberus.contrast import ContrastBasis
from cerberus.experiment import (
    STAGES,
    RunConfig,
    check_steps,
    dump_experiment,
    experiment_config,
    load_experiment,
    resolve_references,
    selected_stages,
    step_arguments,
)
from cerberus.interpret import ReadoutBackend, shuffled_references
from cerberus.module import instantiate_metrics_and_loss, instantiate_model
from cerberus.quantity import Quantity

# The tools import the modules next to them (``_step_cli``), as they do when they run.
_TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from tools import export_contrast_metrics, export_metrics  # noqa: E402
from tools import run_experiment as tool  # noqa: E402
from tools._heldout_cli import fold_model, scored_regions, split_loader  # noqa: E402
from tools._loci_cli import specific_loci  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "configs"
TASKS = ["a", "b", "c"]
INPUT_LEN, OUTPUT_LEN = 256, 128
_CHROMS = {"chr1": 6000, "chr2": 6000, "chr3": 6000}
_SMALL_BPNET = {
    "filters": 8,
    "n_dilated_layers": 2,
    "conv_kernel_size": 7,
    "dil_kernel_size": 3,
    "profile_kernel_size": 7,
}

# ---------------------------------------------------------------- component options
# Each option is the configuration fragment that selects it. ``None`` for the bias means the
# trunk is the whole model; otherwise the trunk is the accessibility branch of the wrapper.

TRUNKS: dict[str, tuple[str, dict[str, Any]]] = {
    "bpnet": ("cerberus.models.bpnet.BPNet", _SMALL_BPNET),
    "pomeranian_rms": (
        "cerberus.models.pomeranian.Pomeranian",
        {"filters": 8, "n_dilated_layers": 2, "dilations": [1, 2], "norm": "rms"},
    ),
    "pomeranian_group": (
        "cerberus.models.pomeranian.Pomeranian",
        {"filters": 8, "n_dilated_layers": 2, "dilations": [1, 2], "norm": "group"},
    ),
    "cherimoya": (
        "cerberus.models.cherimoya_native.CherimoyaNative",
        {"n_filters": 8, "n_layers": 2},
    ),
}
# Multi-task model without a bias branch, per trunk: (model_cls, extra model_args).
NO_BIAS: dict[str, tuple[str, dict[str, Any]]] = {
    "bpnet": ("cerberus.models.bpnet.MultitaskBPNet", {}),
    "pomeranian_rms": (
        "cerberus.models.pomeranian.Pomeranian",
        {"predict_total_count": False},
    ),
    "pomeranian_group": (
        "cerberus.models.pomeranian.Pomeranian",
        {"predict_total_count": False},
    ),
    "cherimoya": ("cerberus.models.cherimoya_native.CherimoyaNative", {}),
}
BIAS_MODES = ("none", "profile_and_counts", "profile_only")
# Task structure. "heads": one output channel per task on a shared trunk. "film": one
# single-output trunk that runs once per task, conditioned on a task embedding at the named
# modules of the trunk (cerberus.models.film.MultitaskFiLM).
TASK_STRUCTURES = ("heads", "film")
FILM_SITES: dict[str, list[str]] = {
    "bpnet": ["iconv_dropout", "res_layers"],
    "pomeranian_rms": ["stem.0", "stem.1", "layers"],
    "pomeranian_group": ["stem.0", "stem.1", "layers"],
    "cherimoya": ["igelu", "blocks"],
}
OBJECTIVES: dict[str, tuple[str, dict[str, Any]]] = {
    "profile_count": (
        "cerberus.models.bpnet.MultitaskBPNetLoss",
        {"alpha": 1.0, "beta": 1.0},
    ),
    "cosine": (
        "cerberus.models.bpnet.MultitaskBPNetCosineLoss",
        {"alpha": 1.0, "beta": 1.0, "cosine_weight": 1.0},
    ),
    "one_vs_rest": (
        "cerberus.models.bpnet.MultitaskBPNetOneVsRestLoss",
        {
            "alpha": 1.0,
            "beta": 1.0,
            "num_tasks": len(TASKS),
            "differential_weight": 1.0,
        },
    ),
    "softmax_kl": (
        "cerberus.models.bpnet.MultitaskBPNetSoftmaxKLLoss",
        {"alpha": 1.0, "beta": 1.0, "classification_weight": 10.0, "temperature": 1.0},
    ),
}


def model_block(
    trunk: str,
    bias: str,
    objective: str = "profile_count",
    task_structure: str = "heads",
) -> dict[str, Any]:
    """The ``model_config`` block of one trunk x task structure x Tn5 bias x objective
    combination."""
    trunk_cls, trunk_args = TRUNKS[trunk]
    no_bias = NO_BIAS[trunk]
    if task_structure == "film":
        # The conditioned model takes the place of the trunk, with or without a bias
        # branch; the trunk and its arguments move into the arguments of that model.
        trunk_args = {
            "trunk_cls": trunk_cls,
            "trunk_args": trunk_args,
            "sites": FILM_SITES[trunk],
        }
        trunk_cls = "cerberus.models.film.MultitaskFiLM"
        no_bias = (trunk_cls, {})
    if bias == "none":
        model_cls, extra = no_bias
        model_args = {**trunk_args, **extra}
    else:
        model_cls = "cerberus.models.chrombpnet.MultitaskChromBPNet"
        model_args = {
            "accessibility_cls": trunk_cls,
            "accessibility_args": trunk_args,
            "bias_args": _SMALL_BPNET,
            "bias_count_mode": bias,
        }
    loss_cls, loss_args = OBJECTIVES[objective]
    return {
        "name": f"{trunk}-{task_structure}-{bias}-{objective}",
        "model_cls": model_cls,
        "loss_cls": loss_cls,
        "loss_args": loss_args,
        "metrics_cls": "cerberus.models.bpnet.BPNetMetricCollection",
        "metrics_args": {},
        "model_args": {"output_channels": TASKS, **model_args},
        "count_pseudocount": 1.0,
    }


def _data_config(
    input_len: int = INPUT_LEN, output_len: int = OUTPUT_LEN
) -> DataConfig:
    return DataConfig.model_construct(
        inputs={},
        targets={task: Path(f"{task}.bw") for task in TASKS},
        input_len=input_len,
        output_len=output_len,
        max_jitter=0,
        output_bin_size=1,
        encoding="ACGT",
        log_transform=False,
        reverse_complement=False,
        use_sequence=True,
        target_scale=1.0,
    )


def _one_step(model_block_: dict[str, Any], data_config: DataConfig) -> torch.Tensor:
    """Build model, loss and metrics from configuration and take one backward pass."""
    # Through YAML, as a configuration file would deliver it.
    model_config = ModelConfig.model_validate(
        yaml.safe_load(yaml.safe_dump(model_block_))
    )
    model = instantiate_model(model_config, data_config)
    metrics, loss_fn = instantiate_metrics_and_loss(model_config)
    x = torch.randn(4, 4, data_config.input_len)
    targets = torch.rand(4, len(TASKS), data_config.output_len) * 5
    outputs = model(x)
    loss = loss_fn(outputs, targets)
    loss.backward()
    metrics.update(outputs, targets)
    return loss


# ---------------------------------------------------------------- swap matrix


def _selection(trunk: str, bias: str, objective: str, structure: str) -> dict[str, Any]:
    """Select a small model from the same file as a real experiment."""
    backbone = trunk.split("_")[0]
    model = load_experiment([EXAMPLES / "model.yaml"])["model_config"]
    model.update(
        backbone=backbone,
        task_structure=structure,
        bias="none" if bias == "none" else "trainable",
        bias_count_mode="profile_only"
        if bias == "profile_only"
        else "profile_and_counts",
        bias_args=_SMALL_BPNET,
        objective=objective,
    )
    model["backbone_args"][backbone] = TRUNKS[trunk][1]
    model["loss_args"]["alpha"] = 1.0
    return model


# Every built-in predictor is selected from the same file. AlphaGenome's
# head is exercised even on machines without its optional pretrained port.
_AUTO = {
    "bpnet": ("BPNet", "MultitaskBPNetLoss", "BPNetMetricCollection"),
    "bpnet_1024": ("BPNet1024", "MultitaskBPNetLoss", "BPNetMetricCollection"),
    "pomeranian": ("Pomeranian", "MultitaskBPNetLoss", "BPNetMetricCollection"),
    "pomeranian_k5": ("PomeranianK5", "MultitaskBPNetLoss", "BPNetMetricCollection"),
    "cherimoya": ("CherimoyaNative", "MultitaskBPNetLoss", "BPNetMetricCollection"),
    "biasnet": ("BiasNet", "MSEMultinomialLoss", "PomeranianMetricCollection"),
    "dalmatian": ("Dalmatian", "DalmatianLoss", "PomeranianMetricCollection"),
    "asap": ("ConvNeXtDCNN", "ProfilePoissonNLLLoss", "DefaultMetricCollection"),
    "gopher": ("GlobalProfileCNN", "ProfilePoissonNLLLoss", "DefaultMetricCollection"),
    "alphagenome": (
        "AlphaGenomeFinetune",
        "LogCountSoftmaxKLLoss",
        "LogCountRegressionMetricCollection",
    ),
    "deeppbmc": ("DeepPBMC", "CosineMSELogLoss", "DeepPBMCMetricCollection"),
}


@pytest.mark.parametrize("backbone", sorted(_AUTO))
@pytest.mark.parametrize("single", [True, False])
def test_auto_model_matrix(tiny: dict[str, Any], backbone: str, single: bool):
    from cerberus.output import LogCountOutput, check_output_contract
    from cerberus.utils import import_class

    raw = load_experiment([tiny["config"]])
    raw["model_config"] = model = load_experiment([EXAMPLES / "model.yaml"])[
        "model_config"
    ]
    assert set(model["backbone_args"]) == set(_AUTO)
    assert model["objective"] == model["metrics"] == "auto"
    model.update(backbone=backbone, task_structure="single" if single else "multitask")
    model["loss_args"]["alpha"] = 1.0
    data = raw["data_config"]
    if single:
        data["targets"] = {"a": "a.bw"}
    args = model["backbone_args"][backbone]
    if backbone in ("bpnet", "bpnet_1024"):
        args.update(_SMALL_BPNET)
    elif backbone in ("pomeranian", "pomeranian_k5"):
        args.update(filters=8, n_dilated_layers=2, dilations=[1, 2])
    elif backbone == "cherimoya":
        args.update(n_filters=8, n_layers=2)
    elif backbone == "biasnet":
        data["input_len"] = OUTPUT_LEN + 104
    elif backbone == "dalmatian":
        raw["sampler_config"]["sampler_args"]["background_ratio"] = 1.0
        args["signal_args"].update(filters=8, n_dilated_layers=2, dilations=[1, 7])
        args["shared_bias"] = not single
    elif backbone == "asap":
        data.update(output_len=INPUT_LEN, output_bin_size=4, log_transform=True)
        args.update(residual_blocks=2, filters0=8, filters1=8, filters3=16)
    elif backbone == "gopher":
        data.update(output_bin_size=4, log_transform=True)
    elif backbone == "alphagenome":
        data["input_len"] = raw["sampler_config"]["padded_size"] = 2048
        args["weights"] = "local.safetensors"
    elif backbone == "deeppbmc":
        args.update(first_conv_filters=8, filters=8, n_dilated_layers=2)
        model["loss_args"]["multiplier"] = 12.0
    assert components.unmapped(raw) == []
    config = experiment_config(raw)
    block = config.model_config_
    expected_model, expected_loss, expected_metrics = _AUTO[backbone]
    if single and expected_loss == "MultitaskBPNetLoss":
        expected_loss = "BPNetLoss"
    assert block.model_cls.endswith("." + expected_model)
    assert block.loss_cls.endswith("." + expected_loss)
    assert block.metrics_cls.endswith("." + expected_metrics)
    assert block.model_args["output_channels"] == sorted(data["targets"])
    assert experiment_config(config.model_dump(mode="json", by_alias=True)) == config
    assert config.data_config.model_dump(mode="json", include=set(data)) == data
    assert config.sampler_config.model_dump(mode="json") == raw["sampler_config"]
    metrics, criterion = instantiate_metrics_and_loss(block)
    check_output_contract(import_class(block.model_cls), criterion, metrics)
    n = len(data["targets"])
    if backbone == "alphagenome":
        assert block.model_args["weights"] == "local.safetensors"
        assert block.metrics_args == ({} if single else {"num_tasks": n})
        outputs = LogCountOutput(predictions=torch.randn(4, n, requires_grad=True))
    else:
        net = instantiate_model(block, config.data_config)
        outputs = net(torch.randn(4, 4, data["input_len"]))
    if backbone == "deeppbmc":
        assert block.metrics_args == {"multiplier": 12.0}
    targets = torch.rand(4, n, data["output_len"] // data["output_bin_size"]) * 4
    context = {"interval_source": ["ListSampler", "RandomSampler"] * 2}
    loss = criterion(outputs, targets, **context)
    assert torch.isfinite(loss)
    loss.backward()
    metrics.update(outputs.detach(), targets)
    assert metrics.compute()
    if data["log_transform"]:
        # The very same linear data should produce the same loss and metrics
        # regardless of the protocol's log1p transform.
        data["log_transform"] = False
        linear_metrics, linear_loss = instantiate_metrics_and_loss(
            experiment_config(raw).model_config_
        )
        linear_metrics.update(outputs.detach(), targets.expm1())
        torch.testing.assert_close(
            linear_metrics.compute(), metrics.compute(), equal_nan=True
        )
        torch.testing.assert_close(linear_loss(outputs, targets.expm1()), loss)


@pytest.mark.parametrize("backbone", ["bpnet_1024", "pomeranian_k5"])
@pytest.mark.parametrize("structure", ["multitask", "film"])
def test_variants_keep_their_heads_under_wrappers(backbone: str, structure: str):
    raw = load_experiment([EXAMPLES / "model.yaml"])["model_config"]
    raw.update(
        backbone=backbone,
        task_structure=structure,
        bias="trainable",
        metrics="pomeranian",
    )
    raw["loss_args"]["alpha"] = 1.0
    raw["backbone_args"][backbone]["filters"] = 8
    block = ModelSelection.model_validate(raw).expand(dict.fromkeys(TASKS))
    assert block.metrics_cls.endswith(".PomeranianMetricCollection")
    assert torch.isfinite(
        _one_step(block.model_dump(mode="json"), _data_config(2112, 1024))
    )


@pytest.mark.parametrize(
    "backbone, setting, message",
    [
        ("gopher", "objective=profile_count", "objective=profile_count"),
        ("asap", "metrics=bpnet", "metrics=bpnet"),
        ("deeppbmc", "metrics=log_count", "metrics=log_count"),
        ("alphagenome", "objective=cosine_mse_log", "objective=cosine_mse_log"),
        ("alphagenome", "metrics=deeppbmc", "metrics=deeppbmc"),
        ("alphagenome", "objective=softmax_kl", "objective=softmax_kl"),
        ("dalmatian", "bias=trainable", "bias=none"),
        ("biasnet", "task_structure=film", "task_structure=film"),
        ("pomeranian", "objective=dalmatian", "objective=dalmatian"),
        ("bpnet", "metrics=unknown", "metrics"),
        ("asap", "backbone_args.asap.bin_size=4", "bin_size"),
        (
            "dalmatian",
            "backbone_args.dalmatian.signal_args.output_channels=[]",
            "output_channels",
        ),
        ("gopher", "backbone_args.gopher.filters=1", "filters"),
        ("bpnet", "task_structure=stranded", "exactly two"),
    ],
)
def test_model_component_mismatches(backbone: str, setting: str, message: str):
    raw = load_experiment(
        [EXAMPLES / "model.yaml"],
        [f"model_config.backbone={backbone}", f"model_config.{setting}"],
    )
    with pytest.raises(ValueError, match=message):
        ModelSelection.model_validate(raw["model_config"]).expand(dict.fromkeys(TASKS))


@pytest.mark.parametrize(
    "backbone, changes, message",
    [
        ("alphagenome", {}, "2048"),
        ("gopher", {"output_bin_size": 3}, "divisible"),
        ("asap", {"output_bin_size": 4}, "output_len=input_len"),
        ("asap", {"output_len": INPUT_LEN}, "even output_bin_size"),
        ("deeppbmc", {}, "input_len"),
        ("deeppbmc", {"log_transform": True}, "log_transform=false"),
        ("cherimoya", {"output_bin_size": 2}, "output_bin_size=1"),
        ("biasnet", {}, "output_len"),
        ("bpnet", {}, "input_len"),
        ("dalmatian", {}, "background_ratio"),
    ],
)
def test_dry_run_validates_selected_protocol(
    tiny: dict[str, Any],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    backbone: str,
    changes: dict[str, Any],
    message: str,
):
    raw = load_experiment([tiny["config"]])
    raw["data_config"].update(changes)
    raw["model_config"] = {"backbone": backbone}
    with pytest.raises(SystemExit):
        tool.main(
            [
                str(_write(tmp_path / "invalid.yaml", raw)),
                "--dry-run",
                "--set",
                f"run.dir={tmp_path}/check",
            ]
        )
    assert message in capsys.readouterr().err


def test_dry_run_shows_auto_choices_and_replays(
    tiny: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    raw = load_experiment([tiny["config"]])
    raw["model_config"] = {"backbone": "gopher", "metrics": "auto", "objective": "auto"}
    tool.main(
        [
            str(_write(tmp_path / "example.yaml", raw)),
            "--dry-run",
            "--set",
            f"run.dir={tmp_path}/check",
        ]
    )
    printed = capsys.readouterr().out
    assert "ProfilePoissonNLLLoss" in printed and "DefaultMetricCollection" in printed
    assert yaml.safe_load(printed)["model_config"] == raw["model_config"]


@pytest.mark.parametrize(
    "backbone, structure, objective",
    [
        ("asap", "multitask", "auto"),
        ("gopher", "single", "auto"),
        ("bpnet", "single", "poisson_multinomial"),
        ("pomeranian", "multitask", "negative_binomial"),
        ("bpnet", "stranded", "auto"),
        ("bpnet", "stranded", "poisson_multinomial"),
        ("dalmatian", "multitask", "dalmatian"),
    ],
)
def test_metrics_score_exact_counts_on_the_training_scale(
    backbone: str, structure: str, objective: str
):
    from cerberus.output import (
        FactorizedProfileCountOutput,
        ProfileCountOutput,
        ProfileLogRates,
        get_log_count_params,
    )

    selection = ModelSelection.model_validate(
        {
            "backbone": backbone,
            "task_structure": structure,
            "objective": objective,
            "count_pseudocount": 3.0,
            "loss_args": {"alpha": 1.0, "base_loss": "poisson_multinomial"},
        }
    )
    targets = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[2.0, 4.0], [6.0, 8.0]]])
    if structure == "single":
        targets = targets[:, :1]
    rates = backbone in ("gopher", "asap")
    block = selection.expand(
        {"a": None} if structure == "single" else {"a": None, "b": None},
        log_transform=rates,
    )
    if backbone == "dalmatian":
        assert get_log_count_params(block) == (False, 0.0)
    scores, _ = instantiate_metrics_and_loss(block)
    if rates:
        outputs = ProfileLogRates(log_rates=targets.log())
        targets = targets.log1p()
    else:
        counts = targets.sum(-1)
        if structure == "stranded":
            counts = counts.sum(-1, keepdim=True)
        if objective == "auto":
            counts += 3
        if backbone == "dalmatian":
            outputs = FactorizedProfileCountOutput(
                logits=targets.log(),
                log_counts=counts.log(),
                bias_logits=targets.log(),
                bias_log_counts=counts.log(),
                signal_logits=targets.log(),
                signal_log_counts=counts.log(),
            )
        else:
            outputs = ProfileCountOutput(logits=targets.log(), log_counts=counts.log())
    for values in (scores(outputs, targets), scores.compute()):
        assert values["mse_log_counts"].item() == pytest.approx(0.0, abs=1e-10)
        assert values["mse_profile"].item() == pytest.approx(0.0, abs=1e-10)
        assert values["pearson_log_counts"].item() == pytest.approx(1.0)
    scores.reset()
    scores.update(outputs, torch.zeros_like(targets))
    assert torch.isfinite(scores.compute()["mse_log_counts"])


def test_profile_only_fit_never_scores_the_untrained_count_head():
    from cerberus.output import ProfileCountOutput

    options = dict(backbone="bpnet", task_structure="single", objective="profile_jsd")
    block = ModelSelection.model_validate(options).expand({"signal": None})
    scores, _ = instantiate_metrics_and_loss(block)
    target = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]])
    preds = ProfileCountOutput(
        logits=target.log(), log_counts=torch.full((2, 1), float("nan"))
    )
    scores.update(preds, target)
    values = scores.compute()
    assert set(values) == {"mse_profile", "pearson"}
    assert values["mse_profile"].item() == pytest.approx(0.0, abs=1e-10)
    with pytest.raises(ValueError, match="profile_jsd"):
        ModelSelection.model_validate({**options, "metrics": "bpnet"})


def test_model_data_and_sampler_dependencies(tiny: dict[str, Any]):
    raw = load_experiment([tiny["config"]])
    raw["model_config"] = {"backbone": "dalmatian"}
    raw["sampler_config"]["sampler_type"] = "sliding_window"
    with pytest.raises(ValueError, match="background"):
        experiment_config(raw)
    raw["model_config"] = {
        "backbone": "cherimoya",
        "bias": "trainable",
        "bias_logcount_offset": "adaptive",
        "bias_args": _SMALL_BPNET,
    }
    raw["sampler_config"]["sampler_type"] = "interval"
    with pytest.raises(ValueError, match="adaptive bias calibration"):
        experiment_config(raw)
    raw["model_config"]["bias_count_mode"] = "profile_only"
    experiment_config(raw)  # No count calibration with profile-only bias.
    with pytest.raises(ValueError, match="ACGT"):
        experiment_config(load_experiment(raw, ["data_config.encoding=AGCT"]))
    raw["model_config"] = {
        "backbone": "bpnet",
        "task_structure": "stranded",
        "backbone_args": {"bpnet": _SMALL_BPNET},
    }
    raw["data_config"]["targets"] = {"plus": "p.bw", "minus": "m.bw"}
    for pairs in ([], [["a", "b"]]):
        raw["data_config"]["reverse_complement_target_channel_pairs"] = pairs
        with pytest.raises(ValueError, match="reverse_complement_target_channel_pairs"):
            experiment_config(raw)
    raw["data_config"]["reverse_complement_target_channel_pairs"] = [["minus", "plus"]]
    experiment_config(raw)


@pytest.mark.parametrize("objective", [*sorted(OBJECTIVES), "composed"])
@pytest.mark.parametrize("bias", BIAS_MODES)
@pytest.mark.parametrize("task_structure", TASK_STRUCTURES)
@pytest.mark.parametrize("trunk", sorted(TRUNKS))
def test_swap_matrix_builds_and_steps(
    tiny: dict[str, Any], trunk: str, task_structure: str, bias: str, objective: str
):
    """Every combination comes from one YAML and runs a forward and backward pass."""
    raw = load_experiment([tiny["config"]])
    raw["model_config"] = _selection(
        trunk, bias, objective, "multitask" if task_structure == "heads" else "film"
    )
    assert components.unmapped(raw) == []
    config = experiment_config(raw)
    block = config.model_config_.model_dump(mode="json")
    assert components.unmapped({"model_config": block}) == []
    assert block["model_args"]["output_channels"] == TASKS
    if objective == "composed":
        assert block["loss_cls"] == "cerberus.loss.ComposedLoss"
        assert len(block["loss_args"]["terms"]) == 2
    else:
        expected = model_block(trunk, bias, objective, task_structure)
        if trunk == "bpnet" and bias == "none" and task_structure == "heads":
            assert block["model_cls"] == TRUNKS["bpnet"][0]
            assert block["model_args"]["predict_total_count"] is False
        else:
            assert block["model_cls"] == expected["model_cls"]
        assert block["loss_cls"] == expected["loss_cls"]
        assert block["loss_args"] == {
            **expected["loss_args"],
            **({"huber_delta": 1.0} if objective == "one_vs_rest" else {}),
        }
    assert torch.isfinite(_one_step(block, config.data_config))


@pytest.mark.parametrize("trunk", ["bpnet", "pomeranian_group", "cherimoya"])
@pytest.mark.parametrize("bias", BIAS_MODES)
def test_single_selection(tiny: dict[str, Any], trunk: str, bias: str):
    raw = load_experiment([tiny["config"]], ["data_config.targets={signal: signal.bw}"])
    raw["model_config"] = _selection(trunk, bias, "profile_count", "single")
    config = experiment_config(raw)
    model = instantiate_model(config.model_config_, config.data_config)
    _, loss = instantiate_metrics_and_loss(config.model_config_)
    outputs = model(torch.randn(2, 4, INPUT_LEN))
    assert outputs.log_counts.shape == (2, 1)
    assert torch.isfinite(loss(outputs, torch.rand(2, 1, OUTPUT_LEN)))


@pytest.mark.parametrize(
    "setting, message",
    [
        ("backbone=unknown", "backbone"),
        ("objective=unknown", "objective"),
        ("task_structure=independent", "task_structure"),
        ("task_structure=single", "exactly one target"),
        ("bias=unknown", "bias"),
        ("bias=frozen", "bias_weights"),
        ("bias_logcount_offset=true", "bias_logcount_offset"),
        ("film_embedding_dim=true", "film_embedding_dim"),
        ("loss_args.alpha=false", "alpha"),
        ("bias_count_mode=both", "bias_count_mode"),
        ("backbone_args.unknown={}", "backbone_args"),
        ("backbone_args.bpnet.norm=group", "backbone_args.bpnet"),
        ("backbone_args.bpnet.output_channels=[a]", "output_channels"),
        ("model_cls=other.Model", "model_cls"),
        ("model_args={}", "model_args"),
        ("loss_cls=other.Loss", "loss_cls"),
        ("loss_args.num_tasks=4", "num_tasks"),
    ],
)
def test_incompatible_selections(tiny: dict[str, Any], setting: str, message: str):
    raw = load_experiment([tiny["config"]])
    raw["model_config"] = {"backbone": "bpnet"}
    with pytest.raises(ValueError, match=message):
        experiment_config(load_experiment(raw, [f"model_config.{setting}"]))


def test_short_form_accepts_only_sequence_inputs(tiny: dict[str, Any]):
    raw = load_experiment([tiny["config"]])
    raw["model_config"] = {"backbone": "bpnet"}
    raw["data_config"]["reverse_complement"] = False
    for override in (
        "data_config.use_sequence=false",
        "data_config.inputs.track=in.bw",
    ):
        with pytest.raises(ValueError, match="DNA sequence input only"):
            experiment_config(load_experiment(raw, [override]))


@pytest.mark.parametrize("mode", ["profile_only", "profile_and_counts"])
def test_trainable_bias_has_no_unused_parameters(mode: str):
    config = ModelSelection.model_validate(
        _selection("bpnet", mode, "profile_count", "multitask")
    ).expand(_data_config().targets)
    model = instantiate_model(config, _data_config())
    apply_freeze(model, config.freeze)
    _, loss = instantiate_metrics_and_loss(config)
    outputs = model(torch.randn(2, 4, INPUT_LEN))
    loss(outputs, torch.rand(2, len(TASKS), OUTPUT_LEN)).backward()
    for name, parameter in model.named_parameters():
        used = mode != "profile_only" or not name.startswith("bias_model.count_dense.")
        assert parameter.requires_grad == used, name
        assert (parameter.grad is not None) == used, name


@pytest.mark.parametrize(
    "kernel, sites", [(11, ["stem", "layers"]), ([7], ["stem.0", "layers"])]
)
def test_film_sites_follow_pomeranian_stem(kernel: int | list[int], sites: list[str]):
    raw = _selection("pomeranian_group", "none", "profile_count", "film")
    raw["backbone_args"]["pomeranian"] = {
        **TRUNKS["pomeranian_group"][1],
        "conv_kernel_size": kernel,
    }
    config = ModelSelection.model_validate(raw).expand({"z": "z.bw", "a": "a.bw"})
    assert config.model_args["output_channels"] == ["a", "z"]
    assert config.model_args["sites"] == sites
    model = instantiate_model(config, _data_config())
    assert model(torch.randn(2, 4, INPUT_LEN)).log_counts.shape == (2, 2)


def test_selection_checks_tasks_and_composed_terms(tiny: dict[str, Any]):
    raw = load_experiment([tiny["config"]], ["data_config.targets={a: a.bw}"])
    raw["model_config"] = {"backbone": "bpnet"}
    with pytest.raises(ValueError, match="at least two targets"):
        experiment_config(raw)
    raw["model_config"].update(task_structure="single", objective="softmax_kl")
    with pytest.raises(ValueError, match="requires multiple targets"):
        experiment_config(raw)
    raw["data_config"]["targets"]["b"] = "b.bw"
    raw["model_config"].update(task_structure="film", objective="composed")
    with pytest.raises(ValueError, match="loss_args.terms"):
        experiment_config(raw)


def test_bpnet_options_survive_switching_bias_and_task_structure(tiny: dict[str, Any]):
    raw = load_experiment([tiny["config"]])
    selection = _selection("bpnet", "none", "profile_count", "multitask")
    selection["backbone_args"]["bpnet"] = {
        **_SMALL_BPNET,
        "batch_norm": True,
        "stem_dropout": 0.1,
        "dropout": 0.2,
    }
    raw["model_config"] = selection
    for structure in ("multitask", "film"):
        for bias in ("none", "trainable"):
            selection.update(task_structure=structure, bias=bias)
            config = experiment_config(raw)
            model = instantiate_model(config.model_config_, config.data_config).eval()
            trunk = (
                model if bias == "none" else model.get_submodule("accessibility_model")
            )
            if structure == "film":
                trunk = trunk.get_submodule("trunk")
            assert isinstance(trunk.iconv_batch_norm, torch.nn.BatchNorm1d)
            assert isinstance(trunk.iconv_dropout, torch.nn.Dropout)
            assert trunk.iconv_dropout.p == 0.1
            assert trunk.residual_architecture == "residual_post-activation_conv"
            assert model(torch.randn(2, 4, INPUT_LEN)).log_counts.shape == (
                2,
                len(TASKS),
            )


def test_switching_selectors_routes_only_active_arguments(tiny: dict[str, Any]):
    raw = load_experiment([tiny["config"]])
    raw["model_config"] = load_experiment([EXAMPLES / "model.yaml"])["model_config"]
    raw["data_config"].update(input_len=2114, output_len=1000)
    raw["sampler_config"]["padded_size"] = 2626
    raw["model_config"].update(
        bias_weights="bias.pt",
        bias_logcount_offset="adaptive",
        bias_calibration_max_batches=8,
        film_sites={"bpnet": ["res_layers"]},
    )
    plain = experiment_config(raw).model_config_
    assert not plain.pretrained and not plain.freeze
    assert plain.model_args == {
        "output_channels": TASKS,
        "norm": "group",
        "gate": True,
        "predict_total_count": False,
    }
    assert plain.loss_args == {"alpha": "adaptive", "beta": 1.0}

    def select(**choices: str) -> ModelConfig:
        overrides = [f"model_config.{key}={value}" for key, value in choices.items()]
        return experiment_config(load_experiment(raw, overrides)).model_config_

    frozen = select(backbone="bpnet", bias="frozen", task_structure="film")
    assert frozen.pretrained[0].target == frozen.freeze[0].pattern == "bias_model"
    assert frozen.freeze[0].eval_mode
    assert frozen.model_args["bias_logcount_offset"] == "adaptive"
    assert frozen.model_args["bias_calibration_max_batches"] == 8
    film = frozen.model_args["accessibility_args"]
    assert film["sites"] == ["res_layers"]
    assert film["trunk_cls"] == TRUNKS["bpnet"][0]
    assert film["trunk_args"] == raw["model_config"]["backbone_args"]["bpnet"]
    trainable = select(bias="trainable")
    assert trainable.pretrained == frozen.pretrained and not trainable.freeze
    for backbone in ("bpnet", "cherimoya", "pomeranian"):
        unwrapped = select(backbone=backbone)
        wrapped = select(backbone=backbone, bias="trainable")
        assert (
            wrapped.model_args["accessibility_cls"]
            == TRUNKS["pomeranian_group" if backbone == "pomeranian" else backbone][0]
        )
        args = wrapped.model_args["accessibility_args"]
        assert args == raw["model_config"]["backbone_args"][backbone]
        assert args.items() <= unwrapped.model_args.items()
    assert experiment_config(raw).model_config_ == plain


@pytest.mark.parametrize("trunk", sorted(TRUNKS))
@pytest.mark.parametrize("task_structure", TASK_STRUCTURES)
def test_swap_matrix_bias_offset_changes_only_bias_counts(
    trunk: str, task_structure: str
):
    block = model_block(trunk, "profile_and_counts", task_structure=task_structure)
    config = ModelConfig.model_validate(block)
    x = torch.randn(2, 4, INPUT_LEN)
    torch.manual_seed(10)
    default = instantiate_model(config, _data_config()).eval()
    args = {**config.model_args, "bias_logcount_offset": -0.7}
    fixed = config.model_copy(update={"model_args": args})
    change = components.diff(
        {"model_config": block}, {"model_config": {**block, "model_args": args}}
    )
    assert components.label(change) == "single component: tn5_bias"
    torch.manual_seed(10)
    shifted = instantiate_model(fixed, _data_config()).eval()
    assert default.state_dict()["bias_logcount_offset"].item() == 0
    acc = default.get_submodule("accessibility_model")(x)
    bias = default.get_submodule("bias_model")(x)
    assert torch.equal(default(x).logits, shifted(x).logits)
    torch.testing.assert_close(
        default(x).log_counts, torch.logaddexp(acc.log_counts, bias.log_counts)
    )
    torch.testing.assert_close(
        shifted(x).log_counts, torch.logaddexp(acc.log_counts, bias.log_counts - 0.7)
    )


@pytest.mark.parametrize(
    ("trunk", "shared_bias", "expected_counts"),
    [("bpnet", True, [14.0]), ("cherimoya", False, [1.0, 4.0, 9.0])],
)
def test_swap_matrix_bias_offset_follows_the_output_head(
    trunk: str, shared_bias: bool, expected_counts: list[float]
):
    """A scalar bias can contribute to a total or to each task."""
    from cerberus.models import ChromBPNet

    args = model_block(trunk, "profile_and_counts")["model_args"]
    model = ChromBPNet(
        input_len=INPUT_LEN, output_len=OUTPUT_LEN, shared_bias=shared_bias, **args
    ).eval()
    x = torch.zeros(1, 4, INPUT_LEN)
    targets = torch.tensor([[[1.0], [4.0], [9.0]]])
    bias = model.bias_model(x).log_counts
    assert bias.shape == (1, 1)
    assert model(x).log_counts.shape == (1, len(expected_counts))
    expected = (torch.tensor(expected_counts) + 0.5).log().mean() - bias.item()
    actual = model.estimate_bias_offset([{"inputs": x, "targets": targets}], 0.5)
    assert actual == pytest.approx(expected.item(), abs=1e-6)


def test_swap_matrix_labels_the_parts_of_a_conditioned_model():
    """Within FiLM conditioning, where the task enters is the task structure and the trunk's
    own arguments are the architecture. Heads against FiLM changes the class that is built,
    and the label says so."""

    def block(**film: Any) -> dict[str, Any]:
        model = model_block(
            "pomeranian_group", "profile_and_counts", task_structure="film"
        )
        model["model_args"]["accessibility_args"].update(film)
        return {"model_config": model}

    def label(a: dict[str, Any], b: dict[str, Any]) -> str:
        return components.label(components.diff(a, b))

    base = block()
    assert label(base, block(sites=["layers"])) == "single component: task_structure"
    assert label(base, block(embedding_dim=4)) == "single component: task_structure"
    wider = block(trunk_args={**TRUNKS["pomeranian_group"][1], "filters": 16})
    assert label(base, wider) == "single component: architecture"
    heads = {"model_config": model_block("pomeranian_group", "profile_and_counts")}
    assert label(base, heads) == "confounded: architecture + task_structure"


def test_swap_matrix_single_task_keeps_the_bias_branch():
    """Independent task structure is one single-output configuration per task."""
    block = model_block("pomeranian_group", "profile_and_counts")
    block["model_cls"] = "cerberus.models.chrombpnet.ChromBPNet"
    block["model_args"]["output_channels"] = ["a"]
    block["loss_cls"] = "cerberus.models.bpnet.BPNetLoss"
    model_config = ModelConfig.model_validate(block)
    data_config = _data_config().model_copy(update={"targets": {"a": Path("a.bw")}})
    model = instantiate_model(model_config, data_config)
    _, loss_fn = instantiate_metrics_and_loss(model_config)
    outputs = model(torch.randn(2, 4, INPUT_LEN))
    assert outputs.logits.shape == (2, 1, OUTPUT_LEN)
    assert torch.isfinite(loss_fn(outputs, torch.rand(2, 1, OUTPUT_LEN)))


# ---------------------------------------------------------------- loading


def _write(path: Path, content: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(content, sort_keys=False))
    return path


def test_files_merge_and_overrides_replace(tmp_path: Path):
    base = _write(
        tmp_path / "base.yaml",
        {
            "model_config": {
                "loss_args": {"alpha": 1.0, "beta": 1.0},
                "model_args": {"filters": 8},
            },
            "train_config": {"learning_rate": 1e-3},
        },
    )
    overlay = _write(
        tmp_path / "overlay.yaml",
        {"model_config": {"loss_args": {"alpha": 2.0}}, "seed": 7},
    )
    merged = load_experiment([base, overlay])
    assert merged["model_config"]["loss_args"] == {"alpha": 2.0, "beta": 1.0}
    assert merged["model_config"]["model_args"] == {"filters": 8}
    assert merged["seed"] == 7

    overridden = load_experiment(
        [base, overlay],
        [
            "model_config.loss_args={classification_weight: 10}",
            "train_config.learning_rate=1e-5",
            "model_config.pretrained=[{weights_path: base.pt, source: null, target: null}]",
            "model_config.model_args.accessibility_args.norm=group",
        ],
    )
    assert overridden["model_config"]["loss_args"] == {"classification_weight": 10}
    assert overridden["train_config"]["learning_rate"] == 1e-5  # a float, not "1e-5"
    assert overridden["model_config"]["pretrained"] == [
        {"weights_path": "base.pt", "source": None, "target": None}
    ]
    assert overridden["model_config"]["model_args"]["accessibility_args"] == {
        "norm": "group"
    }


def test_scientific_notation_is_a_number_in_files_too(tmp_path: Path):
    """PyYAML alone reads ``1e-5`` as a string; ``loss_args`` values are not coerced later."""
    path = tmp_path / "base.yaml"
    path.write_text("model_config:\n  loss_args: {eps: 1e-8, big: 2E+3, name: 1e-x}\n")
    assert load_experiment([path])["model_config"]["loss_args"] == {
        "eps": 1e-8,
        "big": 2000.0,
        "name": "1e-x",
    }


@pytest.mark.parametrize(
    "override, message",
    [
        ("train_config.learning_rate", "key=value"),
        ("=1e-3", "key=value"),
        ("trainconfig.learning_rate=1e-3", "Unknown top-level keys"),
        ("train_config.learning_rate.x=1", "not a mapping"),
        ("run.stage=train", "stage"),  # the run block allows only its own keys
        ("run.stages=train,nothing", "expected one or more of"),
        ("run.stages=[]", "expected one or more of"),
        # The experiment fixes these itself, so the run settings may not override them.
        ("run.train={test_fold: 2}", "cannot be set here"),
        ("run.train={seed: 1, num_workers: 2}", "cannot be set here"),
        ("run.train={max_epochs: 2}", "train_config for the recipe"),
        ("seed=true", "seed must be an integer"),
        ("seed=1.5", "seed must be an integer"),
        ("seed=null", "seed must be an integer"),
        ("seed=-1", "seed must be an integer"),
        # The value of an override is YAML; a broken one is reported with the override.
        ("run.dir=[a", "run.dir=\\[a: "),
        # A step is a mapping with a tool, a list of positional arguments and flags.
        ("interpret=[a]", "must map step names to steps"),
        ("interpret.motifs=run_tfmodisco", "must be a mapping that names its tool"),
        ("interpret.motifs.max-seqlets=10", "interpret.motifs: tool must be the name"),
        ("evaluate.t={tool: ../export_bigwig}", "tool must be the name"),
        ("evaluate.t={tool: export_bigwig, args: runs/a}", "args must be a list"),
        ("evaluate.t={tool: export_bigwig, args: [[a]]}", "args must be a list"),
        ("evaluate.t={tool: export_bigwig, region: {a: 1}}", "region must be true"),
        ("evaluate.t={tool: export_bigwig, region: []}", "region must be true"),
        ("evaluate.t={tool: export_bigwig, overwrite: false}", "no-overwrite: true"),
    ],
)
def test_bad_configurations_are_rejected(tmp_path: Path, override: str, message: str):
    base = _write(tmp_path / "base.yaml", {"train_config": {"learning_rate": 1e-3}})
    with pytest.raises(ValueError, match=message):
        load_experiment([base], [override])


def test_an_override_without_a_value_is_named_before_any_file_is_read():
    """``--set key value`` leaves ``value`` among the files; the message is about the
    override, not about a missing file called ``value``."""
    with pytest.raises(ValueError, match="Expected key=value, got 'seed'"):
        load_experiment(["2"], ["seed"])


def test_a_file_must_hold_a_mapping(tmp_path: Path):
    path = tmp_path / "list.yaml"
    path.write_text("- a\n- b\n")
    with pytest.raises(ValueError, match="does not hold a YAML mapping"):
        load_experiment([path])
    path.write_text("model_config: [a\n")
    with pytest.raises(ValueError, match="list.yaml: "):
        load_experiment([path])


def test_a_file_is_read_as_it_is_written(tmp_path: Path):
    """A key written twice is refused (YAML would keep the last one), and a YAML alias
    used in two places gives two mappings, so an override of one leaves the other."""
    path = tmp_path / "twice.yaml"
    path.write_text("interpret:\n  a: {tool: x}\ninterpret:\n  b: {tool: y}\n")
    with pytest.raises(ValueError, match="the key 'interpret' is written twice"):
        load_experiment([path])

    path.write_text("interpret:\n  a: &step {tool: x, target-channel: 0}\n  b: *step\n")
    steps = load_experiment([path], ["interpret.b.target-channel=1"])["interpret"]
    assert (steps["a"]["target-channel"], steps["b"]["target-channel"]) == (0, 1)


def test_a_dumped_experiment_loads_back_unchanged(tmp_path: Path):
    """The record of a run is read with the same rules it was written with: a string that
    looks like a number stays a string, and no value is written as a YAML alias."""
    shared = ["1e5", "B", "007", "no"]
    experiment = {
        "seed": 3,
        "model_config": {"loss_args": {"eps": 1e-8, "name": "12e3"}},
        "preprocess": {
            "a": {"tool": "x", "groups": shared},
            "b": {"tool": "x", "groups": shared},
        },
    }
    text = dump_experiment(experiment)
    assert "&" not in text and "*" not in text
    path = tmp_path / "record.yaml"
    path.write_text(text)
    assert load_experiment([path]) == experiment
    # The seed is written out, so a record does not depend on the default.
    path.write_text("train_config: {}\n")
    assert load_experiment([path])["seed"] == 42


@pytest.mark.parametrize(
    "content, message",
    [
        ({"seed": 1}, "run.dir is not set"),
        ({"run": {"dir": "runs/a"}}, "describes no stage"),
        (
            {"run": {"dir": "runs/a"}, "evaluate": {"t": {"tool": "export_nothing"}}},
            "No tool named 'export_nothing'",
        ),
        (
            # A reference that names nothing is reported as such, not as a missing run.dir.
            {
                "run": {"dir": "runs/a"},
                "evaluate": {"t": {"tool": "export_bigwig", "args": ["${run.dirs}"]}},
            },
            "no value at 'run.dirs'",
        ),
    ],
)
def test_the_entry_refuses_before_any_stage(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    content: dict[str, Any],
    message: str,
):
    with pytest.raises(SystemExit):
        tool.main([str(_write(tmp_path / "experiment.yaml", content)), "--dry-run"])
    assert message in capsys.readouterr().err


def test_references_follow_their_keys():
    experiment = {
        "seed": 3,
        "run": {"dir": "runs/kl_seed${seed}"},
        "interpret": {
            "motifs": {"tool": "run_tfmodisco", "ohe-path": "${run.dir}/ohe.npz"}
        },
        "evaluate": {"tracks": {"tool": "export_bigwig", "args": ["${run.dir}"]}},
    }
    resolved = resolve_references(experiment)
    assert resolved["run"]["dir"] == "runs/kl_seed3"
    assert resolved["interpret"]["motifs"]["ohe-path"] == "runs/kl_seed3/ohe.npz"
    assert resolved["evaluate"]["tracks"]["args"] == ["runs/kl_seed3"]
    assert (
        experiment["run"]["dir"] == "runs/kl_seed${seed}"
    )  # the input is left as written

    # A value that is one reference keeps its type; inside a string it becomes text.
    typed = resolve_references(
        {
            "seed": 3,
            "genome_config": {"fold_args": {"test_fold": None}},
            "preprocess": {
                "a": {"tool": "x", "groups": ["B", "T"], "seed": "${seed}"},
                "b": {
                    "tool": "x",
                    "groups": "${preprocess.a.groups}",
                    "test-fold": "${genome_config.fold_args.test_fold}",
                },
            },
        }
    )
    assert typed["preprocess"]["a"]["seed"] == 3
    assert typed["preprocess"]["b"] == {"tool": "x", "groups": ["B", "T"], "test-fold": None}  # fmt: skip
    assert step_arguments(typed["preprocess"]["b"]) == ["--groups", "B", "T"]

    for broken, message in (
        ({"run": {"dir": "${run.missing}"}}, "no value at 'run.missing'"),
        ({"run": {"dir": "${run}/x", "multi": True}}, "no value at 'run'"),
        ({"run": {"dir": "${run.dir}/again"}}, "refers to itself"),
        (
            {"run": {"dir": "runs/${run.stages}", "stages": ["train"]}},
            "inside a string",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            resolve_references(broken)


def test_stages_default_to_the_configured_ones_and_can_be_selected():
    step = {"only": {"tool": "export_bigwig"}}
    experiment: dict[str, Any] = {
        "model_config": {"name": "model"},
        "interpret": step,
        "preprocess": step,
    }
    assert selected_stages(experiment) == ["preprocess", "train", "interpret"]
    # A list or a comma-separated string; the order is always the order of STAGES.
    assert selected_stages({**experiment, "run": {"stages": "interpret, train"}}) == [
        "train",
        "interpret",
    ]
    assert selected_stages({**experiment, "run": {"stages": ["interpret"]}}) == [
        "interpret"
    ]
    with pytest.raises(ValueError, match="configured stages are"):
        selected_stages({**experiment, "run": {"stages": ["evaluate"]}})
    # A block without steps is not a stage: it would run nothing and record that.
    with pytest.raises(ValueError, match="configured stages are"):
        selected_stages({**experiment, "evaluate": {}, "run": {"stages": ["evaluate"]}})
    assert set(selected_stages({**experiment, "evaluate": step})) == set(STAGES)


# ---------------------------------------------------------------- a small synthetic genome


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Three 6 kb chromosomes, three coverage tracks, 26 peaks per chromosome, and the
    configuration of a three-task BPNet on them (genome in the short form)."""
    root = tmp_path_factory.mktemp("tiny")
    rng = random.Random(0)
    fasta = root / "genome.fa"
    with fasta.open("w") as handle:
        for chrom, size in _CHROMS.items():
            handle.write(
                f">{chrom}\n{''.join(rng.choice('ACGT') for _ in range(size))}\n"
            )
    pyfaidx.Faidx(str(fasta))  # writes genome.fa.fai

    targets = {}
    for task in TASKS:
        records = [
            (chrom, start, start + 50, float(rng.randint(0, 9)))
            for chrom, size in _CHROMS.items()
            for start in range(0, size, 50)
        ]
        path = root / f"{task}.bw"
        bw = pybigtools.open(str(path), "w")  # type: ignore[attr-defined]
        bw.write(_CHROMS, iter(records))
        targets[task] = str(path)

    peaks = root / "peaks.bed"
    peaks.write_text(
        "".join(
            f"{chrom}\t{start}\t{start + 100}\n"
            for chrom in _CHROMS
            for start in range(500, 5600, 200)
        )
    )

    config = {
        "genome_config": {
            "name": "tiny",
            "fasta_path": str(fasta),
            "species": "human",
            "fold_type": "chrom_partition",
            "fold_args": {"k": 3, "test_fold": 0, "val_fold": 1},
        },
        "data_config": {
            "inputs": {},
            "targets": targets,
            "input_len": INPUT_LEN,
            "output_len": OUTPUT_LEN,
            "max_jitter": 0,
            "output_bin_size": 1,
            "encoding": "ACGT",
            "log_transform": False,
            "reverse_complement": True,
            "use_sequence": True,
            "target_scale": 1.0,
        },
        "sampler_config": {
            "sampler_type": "peak",
            "padded_size": INPUT_LEN,
            "sampler_args": {"intervals_path": str(peaks), "background_ratio": 0.0},
        },
        "model_config": model_block("bpnet", "none"),
        "train_config": {
            "batch_size": 8,
            "max_epochs": 1,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "patience": 1,
            "optimizer": "adamw",
            "scheduler_type": "default",
            "scheduler_args": {},
            "filter_bias_and_bn": False,
            "reload_dataloaders_every_n_epochs": 0,
            "adam_eps": 1e-8,
        },
        "seed": 0,
    }
    return {"root": root, "config": _write(root / "base.yaml", config)}


def test_short_and_full_genome_forms_agree(tiny: dict[str, Any], tmp_path: Path):
    """``species`` reads the chromosomes from the FASTA index; a dumped configuration (the
    ``hparams.yaml`` form) loads back to the same thing."""
    short = experiment_config(load_experiment([tiny["config"]]))
    assert short.genome_config.chrom_sizes == _CHROMS
    full = _write(tmp_path / "full.yaml", short.model_dump(mode="json", by_alias=True))
    assert experiment_config(load_experiment([full])) == short


@pytest.mark.parametrize(
    "override, message",
    [
        ("genome_config.species=hg38", "genome_config with species: .*not supported"),
        ("genome_config.fasta_pth=x", "genome_config with species: .*fasta_pth"),
        ("genome_config.chrom_sizes={chr1: 6000}", "genome_config with species: "),
        ("genome_config=species", "genome_config"),
    ],
)
def test_a_wrong_short_genome_form_is_a_configuration_error(
    tiny: dict[str, Any], override: str, message: str
):
    with pytest.raises(ValueError, match=message):
        experiment_config(load_experiment([tiny["config"]], [override]))


# ---------------------------------------------------------------- steps and the train stage


def test_step_command_spells_flags_as_the_tool_does():
    command = tool.step_command(
        {
            "tool": "export_bigwig",
            "args": ["runs/a"],
            "output": "runs/a/pred.bw",
            "channel-index": 0,
            "use_folds": None,
            "overwrite": True,
            "groups": ["B_cell", "T_cell"],
        }
    )
    assert command == [
        sys.executable,
        str(tool.TOOLS / "export_bigwig.py"),
        "runs/a",
        "--output", "runs/a/pred.bw",
        "--channel-index", "0",
        "--overwrite",
        "--groups", "B_cell", "T_cell",
    ]  # fmt: skip
    assert tool.step_command({"tool": "preprocess_bam_bed_for_cerberus"})[0] == "bash"
    # An unknown tool is named together with the ones that exist.
    with pytest.raises(
        ValueError, match="No tool named 'export_nothing'.*export_bigwig"
    ):
        tool.step_command({"tool": "export_nothing"})
    # Leaving a flag out does not switch off one that is on by default, so false is refused.
    with pytest.raises(ValueError, match="no-run-motifs: true"):
        step_arguments({"tool": "run_tfmodisco", "run-motifs": False})
    assert step_arguments({"tool": "run_tfmodisco", "no-run-motifs": True}) == [
        "--no-run-motifs"
    ]


def test_train_stage_passes_the_run_settings(
    tiny: dict[str, Any], monkeypatch: pytest.MonkeyPatch
):
    calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(tool, "train_single", lambda **kw: calls.append(("single", kw)))
    monkeypatch.setattr(tool, "train_multi", lambda **kw: calls.append(("multi", kw)))
    config = experiment_config(load_experiment([tiny["config"]]))

    run = RunConfig(train={"num_workers": 3, "accumulate_grad_batches": 4})
    tool.train(config, 5, run.multi, Path("runs/a"), tool.train_settings(run))
    kind, kwargs = calls[-1]
    assert kind == "single"
    assert (kwargs["root_dir"], kwargs["seed"], kwargs["num_workers"]) == (
        Path("runs/a"),
        5,
        3,
    )
    assert kwargs["accumulate_grad_batches"] == 4
    assert (kwargs["precision"], kwargs["accelerator"]) == ("32-true", "auto")
    assert kwargs["model_config"] == config.model_config_
    assert "test_fold" not in kwargs  # train_single reads the folds from genome_config

    bf16 = {"precision": "bf16", "accelerator": "gpu", "devices": 2, "strategy": "ddp"}
    run = RunConfig(multi=True, train=bf16)
    tool.train(config, 5, run.multi, Path("runs/a"), tool.train_settings(run))
    kind, kwargs = calls[-1]
    assert kind == "multi"
    assert (kwargs["precision"], kwargs["devices"]) == ("bf16-mixed", 2)
    assert (
        kwargs["strategy"] == "ddp"
    )  # a setting written out wins over the precision preset
    with pytest.raises(ValueError, match="precision must be one of"):
        tool.train_settings(RunConfig(train={"precision": "bf32"}))


# ---------------------------------------------------------------- examples/configs

SHARED_FILES = ["data.yaml", "sampler.yaml", "model.yaml", "train.yaml", "run.yaml"]
MULTITASK_FILES = [*SHARED_FILES, "inputs/hg38.yaml", "inputs/atac_multitask.yaml"]
BIAS_SETTINGS = [
    "model_config.backbone=bpnet",
    "model_config.task_structure=single",
    "model_config.backbone_args.bpnet=${model_config.bias_args}",
    "sampler_config.sampler_type=negative_peak",
    "sampler_config.sampler_args.background_ratio=1.0",
]
MODEL_CHOICES = {
    "alphagenome": ["backbone=alphagenome"],
    "bias": [],
    "bpnet": ["backbone=bpnet"],
    "bpnet_softmax_kl": ["backbone=bpnet", "objective=softmax_kl"],
    "chrombpnet": ["backbone=bpnet", "bias=trainable"],
    "pomeranian_bias_softmax_kl": ["bias=trainable", "objective=softmax_kl"],
    "pomeranian_film_softmax_kl": [
        "task_structure=film",
        "bias=trainable",
        "objective=softmax_kl",
    ],
    "bpnet_composed": ["backbone=bpnet", "objective=composed"],
    "cherimoya_film": ["backbone=cherimoya", "task_structure=film"],
}
STAGE_FILES = [
    "preprocess_scatac.yaml",
    "evaluate_tracks.yaml",
    "evaluate_metrics.yaml",
    "interpret_tfmodisco.yaml",
]
# A stage file that replaces one of those: the same stage, another route through it. It is
# not composed with them (two routes through preprocess would both run), and is checked on
# its own in test_an_alternative_stage_file_is_a_valid_stage.
ALTERNATIVE_STAGE_FILES = ["preprocess_bulk_atac.yaml", "preprocess_tracks.yaml"]


@pytest.mark.parametrize(
    "dataset, structure, targets",
    [
        ("atac_multitask", "multitask", ["B_cell", "Monocyte", "T_cell"]),
        ("atac_k562", "single", ["signal"]),
        ("chip_ar_mdapca2b", "single", ["signal"]),
        ("chip_prox1_tc32", "single", ["signal"]),
        ("scatac_kidney", "single", ["signal"]),
    ],
)
def test_shared_training_files(
    tiny: dict[str, Any], dataset: str, structure: str, targets: list[str]
):
    """Only the dataset and task structure change. No other targets leak in."""
    files = [
        EXAMPLES / f
        for f in (*SHARED_FILES, "inputs/hg38.yaml", f"inputs/{dataset}.yaml")
    ]
    settings = [
        f"genome_config.fasta_path={tiny['root'] / 'genome.fa'}",
        "genome_config.exclude_intervals={}",
        f"model_config.task_structure={structure}",
    ]
    raw = load_experiment(files, settings)
    assert components.unmapped(raw) == []
    config = experiment_config(resolve_references(raw))
    assert sorted(config.data_config.targets) == targets
    assert config.model_config_.model_args["output_channels"] == targets
    assert config.sampler_config.sampler_args["intervals_path"]
    assert config.train_config.optimizer == "adam"
    assert raw["run"]["multi"] is False
    wrong = "single" if structure == "multitask" else "multitask"
    changed = load_experiment(raw, [f"model_config.task_structure={wrong}"])
    with pytest.raises(ValueError, match=f"task_structure={wrong}"):
        experiment_config(resolve_references(changed))


@pytest.mark.parametrize("name", ALTERNATIVE_STAGE_FILES)
def test_an_alternative_stage_file_is_a_valid_stage(name: str):
    """Another route through a stage: every key maps to a component, and every step is a
    command its tool's own parser accepts."""
    experiment = load_experiment(
        [EXAMPLES / f for f in (*SHARED_FILES, "inputs/hg38.yaml", name)],
        ["run.dir=runs/x"],
    )
    assert components.unmapped(experiment) == []
    resolved = resolve_references(experiment)
    stage = next(name for name in STAGES if name in resolved)
    steps = {f"{stage}.{step}": value for step, value in resolved[stage].items()}
    assert _refused_by_the_tools(steps) == {}


@pytest.mark.parametrize("name", sorted(MODEL_CHOICES))
def test_example_models_build(tiny: dict[str, Any], name: str):
    """Build the selected model and loss at the example window size."""
    root = tiny["root"]
    overrides = [
        f"genome_config.fasta_path={root / 'genome.fa'}",
        "genome_config.exclude_intervals={}",
        *(f"model_config.{choice}" for choice in MODEL_CHOICES[name]),
    ]
    if name == "alphagenome":
        pytest.importorskip("alphagenome_pytorch")
        overrides += [
            "data_config.input_len=2048",
            "data_config.max_jitter=0",
            "model_config.backbone_args.alphagenome.weights=null",
            "model_config.backbone_args.alphagenome.precision=fp32",
        ]
    else:
        # "adaptive" is resolved from the training fold by train_single.
        overrides.append("model_config.loss_args.alpha=1.0")
    if name == "bias":
        overrides.extend(BIAS_SETTINGS)
    dataset = "atac_k562" if name == "bias" else "atac_multitask"
    files = [
        EXAMPLES / f
        for f in (*SHARED_FILES, "inputs/hg38.yaml", f"inputs/{dataset}.yaml")
    ]

    config = experiment_config(resolve_references(load_experiment(files, overrides)))
    model_config, data_config = config.model_config_, config.data_config
    # The tasks are named once, by the targets of the protocol.
    tasks = sorted(data_config.targets)
    assert model_config.model_args["output_channels"] == tasks
    model = instantiate_model(model_config, data_config)
    metrics, loss_fn = instantiate_metrics_and_loss(model_config)
    outputs = model(torch.randn(2, 4, data_config.input_len))
    targets = torch.rand(2, len(tasks), data_config.output_len) * 5
    loss = loss_fn(outputs, targets)
    assert torch.isfinite(loss)
    if name == "alphagenome":
        loss.backward()
        assert model.get_parameter("head.weight").grad is not None
        metrics.update(outputs.detach(), targets)
        assert "per_task_pearson_log_counts" in metrics.compute()


def test_example_bias_model_is_the_bias_branch_of_the_wrapper(tiny: dict[str, Any]):
    """The weights of the example bias run load into the example ChromBPNet model and
    compute the same function there. A residual architecture that differs between the two
    changes no parameter name, so only the outputs can show it."""
    paths = [
        f"genome_config.fasta_path={tiny['root'] / 'genome.fa'}",
        "genome_config.exclude_intervals={}",
        "model_config.loss_args.alpha=1.0",
    ]

    def build(*overrides: str, background: bool = False) -> torch.nn.Module:
        files = [EXAMPLES / f for f in MULTITASK_FILES]
        if background:
            overrides = (*BIAS_SETTINGS, *overrides)
        config = experiment_config(
            resolve_references(load_experiment(files, [*paths, *overrides]))
        )
        return instantiate_model(config.model_config_, config.data_config).eval()

    bias = build("data_config.targets={bulk: bulk.bw}", background=True)
    for backbone in ("bpnet", "pomeranian"):
        wrapper = build(
            f"model_config.backbone={backbone}",
            "model_config.bias=trainable",
        )
        branch = wrapper.bias_model
        assert isinstance(branch, torch.nn.Module)
        branch.load_state_dict(bias.state_dict(), strict=True)
        sequence = torch.randn(2, 4, 2114)
        with torch.no_grad():
            expected, got = bias(sequence), branch(sequence)
        assert torch.equal(expected.logits, got.logits)
        assert torch.equal(expected.log_counts, got.log_counts)


def test_tasks_are_named_once_by_the_targets(tiny: dict[str, Any]):
    """``output_channels`` is filled from the sorted target names, so replacing the whole
    ``model_args`` of a run (the way to swap its model) keeps the tasks."""
    swapped = experiment_config(
        load_experiment(
            [tiny["config"]],
            [
                "model_config.model_cls=cerberus.models.pomeranian.Pomeranian",
                "model_config.model_args={predict_total_count: false}",
            ],
        )
    )
    assert swapped.model_config_.model_args == {
        "output_channels": TASKS,
        "predict_total_count": False,
    }

    def channels(value: str) -> list[str]:
        override = f"model_config.model_args.output_channels={value}"
        config = experiment_config(load_experiment([tiny["config"]], [override]))
        return config.model_config_.model_args["output_channels"]

    assert channels("null") == TASKS  # the way to unset it in a recorded run
    assert channels(str(TASKS).replace("'", "")) == TASKS
    # The target channels are in sorted order, and tools name outputs by position in this
    # list: another order would label them wrongly.
    with pytest.raises(ValueError, match="in sorted order"):
        channels(str(TASKS[::-1]).replace("'", ""))
    with pytest.raises(ValueError, match="in sorted order"):
        channels("3")
    # A list that names other tasks than the targets is still refused.
    with pytest.raises(ValueError, match="do not match data targets"):
        channels("[a, b]")


def _refused_by_the_tools(steps: dict[str, dict[str, Any]]) -> dict[str, str]:
    """What the parsers of their tools say against these steps. Every step must be
    checkable: a tool without ``build_parser()`` fails here."""
    commands = {name: tool.step_command(step) for name, step in steps.items()}
    problems, unchecked = check_steps(
        {name: (Path(command[1]), command[2:]) for name, command in commands.items()}
    )
    assert unchecked == []
    return problems


def test_example_stages_compose_into_tool_commands():
    """All fragments together are one experiment with four stages. Every key maps to a
    component, and every step is a command its tool's own parser accepts."""
    files = [*MULTITASK_FILES, *STAGE_FILES]
    assert {*SHARED_FILES, *STAGE_FILES, *ALTERNATIVE_STAGE_FILES} == {
        path.name for path in EXAMPLES.glob("*.yaml")
    }
    for path in (EXAMPLES / "inputs").glob("*.yaml"):
        assert set(load_experiment([path])) <= {
            "genome_config",
            "data_config",
            "sampler_config",
            "seed",
        }
    experiment = load_experiment(
        [EXAMPLES / f for f in files], ["seed=1", "run.dir=runs/pom_seed${seed}"]
    )
    assert components.unmapped(experiment) == []
    resolved = resolve_references(experiment)
    assert selected_stages(resolved) == list(STAGES)
    assert RunConfig.model_validate(resolved["run"]).train["precision"] == "full"

    # References: the run directory, the seed, the folds and the output of an earlier step.
    interpret = resolved["interpret"]
    assert interpret["attributions"]["output-dir"] == "runs/pom_seed1/interpret/B_cell"
    assert interpret["attributions"]["seed"] == 1
    assert interpret["motifs"]["ohe-path"] == "runs/pom_seed1/interpret/B_cell/ohe.npz"
    assert step_arguments(resolved["preprocess"]["normalize"])[-10:] == [
        "--species", "human", "--fold-type", "chrom_partition",
        "--num-folds", "5", "--test-fold", "0", "--val-fold", "1",
    ]  # fmt: skip
    steps = {
        f"{stage}.{name}": step
        for stage in ("preprocess", "evaluate", "interpret")
        for name, step in resolved[stage].items()
    }
    assert _refused_by_the_tools(steps) == {}

    # Changing one flag of a step is a change of one component.
    other = load_experiment(
        [EXAMPLES / f for f in files],
        [
            "seed=1",
            "run.dir=elsewhere",
            "interpret.attributions.attribution-method=ism",
        ],
    )
    assert (
        components.label(components.diff(experiment, other))
        == "single component: attribution"
    )


@pytest.mark.parametrize(
    "override, expected",
    [
        ("model_config.backbone=cherimoya", "single component: architecture"),
        ("model_config.task_structure=film", "single component: task_structure"),
        ("model_config.bias=trainable", "single component: tn5_bias"),
        ("model_config.bias_weights=weights.pt", "confounded: tn5_bias + pretraining"),
        ("model_config.objective=one_vs_rest", "single component: objective"),
        (
            "model_config.film_sites.bpnet=[res_layers]",
            "single component: task_structure",
        ),
        ("run.dir=elsewhere", "identical"),
        ("run.stages=interpret", "identical"),
        ("run.train.num_workers=2", "identical"),
        ("run.train.precision=bf16", "single component: recipe"),
        ("run.train.accumulate_grad_batches=4", "single component: recipe"),
        ("run.multi=true", "protocol differs; no component differs"),
        (
            "preprocess.normalize.fit-peaks=all",
            "protocol differs; no component differs",
        ),
        (
            "interpret.attributions.n-examples=10",
            "protocol differs; no component differs",
        ),
        (
            "interpret.attributions.attribution-method=ism",
            "single component: attribution",
        ),
        ("interpret.attributions.ig-steps=20", "single component: attribution"),
        ("interpret.attributions.dls-n-baselines=5", "single component: attribution"),
        (
            "interpret.attributions.no-off-simplex-gradient-correction=true",
            "single component: attribution",
        ),
        # The readout by name: each part is one key, so swapping it is one component.
        (
            "interpret.attributions.quantity=profile_shape",
            "single component: readout.quantity",
        ),
        ("interpret.attributions.branch=total", "single component: readout.quantity"),
        ("interpret.attributions.basis=pairwise", "single component: readout.basis"),
        (
            "interpret.attributions.basis-row=T_cell_vs_rest",
            "single component: readout.basis",
        ),
        # By --target-mode, one key names the quantity and the kind of basis together.
        ("interpret.attributions.target-channel=1", "single component: readout.basis"),
        (
            "interpret.attributions.window-start=100",
            "single component: readout.quantity",
        ),
        (
            "interpret.attributions.no-chrombpnet-accessibility-only=true",
            "single component: readout.quantity",
        ),
        (
            "interpret.attributions.target-mode=delta_log_counts",
            "confounded: readout.quantity + readout.basis",
        ),
    ],
)
def test_one_changed_key_of_an_experiment_gets_its_label(override: str, expected: str):
    files = [EXAMPLES / f for f in (*MULTITASK_FILES, *STAGE_FILES)]
    base = load_experiment(files)
    assert (
        components.label(components.diff(base, load_experiment(files, [override])))
        == expected
    )


# ---------------------------------------------------------------- end to end on the CPU

_CPU = {
    "accelerator": "cpu",
    "devices": 1,
    "num_workers": 0,
    "enable_progress_bar": False,
}


def _run(tiny: dict[str, Any], out: Path, *extra: str) -> Path:
    settings = yaml.safe_dump(_CPU, default_flow_style=True).strip()
    tool.main(
        [
            str(tiny["config"]),
            "--set",
            f"run.dir={out}",
            "--set",
            f"run.train={settings}",
            *extra,
        ]
    )
    return out


def _weights(run: Path, fold: int = 0) -> dict[str, torch.Tensor]:
    return torch.load(
        run / f"fold_{fold}" / "model.pt", map_location="cpu", weights_only=True
    )


def _same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.filterwarnings("ignore")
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


def test_end_to_end_seed_and_folds(
    tiny: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    first = _run(tiny, tmp_path / "seed0")
    hparams = yaml.safe_load(
        (first / "fold_0" / "lightning_logs" / "version_0" / "hparams.yaml").read_text()
    )
    assert hparams["genome_config"]["fold_args"] == {
        "k": 3,
        "test_fold": 0,
        "val_fold": 1,
    }

    # The record of the stage is the experiment as it was asked for, and runs again.
    record = load_experiment([first / "train.yaml"])
    assert record["seed"] == 0 and record["genome_config"]["species"] == "human"
    assert experiment_config(record) == experiment_config(
        load_experiment([tiny["config"]])
    )

    # Seed: the same seed repeats the run exactly, another seed does not.
    assert _same(_weights(first), _weights(_run(tiny, tmp_path / "seed0_again")))
    assert not _same(
        _weights(first), _weights(_run(tiny, tmp_path / "seed1", "--set", "seed=1"))
    )

    # Folds: the configured fold is the one trained, and it goes next to the first fold.
    # Without a validation fold, the fold after the test fold validates.
    _run(
        tiny,
        first,
        "--set", "genome_config.fold_args.test_fold=2",
        "--set", "genome_config.fold_args.val_fold=null",
    )  # fmt: skip
    assert (first / "fold_2" / "model.pt").exists()
    metadata = yaml.safe_load((first / "ensemble_metadata.yaml").read_text())
    assert sorted(metadata["folds"]) == [0, 2]
    hparams = yaml.safe_load(
        (first / "fold_2" / "lightning_logs" / "version_0" / "hparams.yaml").read_text()
    )
    assert hparams["genome_config"]["fold_args"]["val_fold"] == 0

    # A fold outside the partition stops the run before anything is written.
    outside = tmp_path / "outside"
    with pytest.raises(SystemExit):
        _run(tiny, outside, "--set", "genome_config.fold_args.test_fold=3")
    assert "test_fold=3 is not one of the 3 folds" in capsys.readouterr().err
    assert not outside.exists()


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    ("mode", "offset", "expected"),
    [
        ("profile_and_counts", None, 0.0),
        ("profile_and_counts", "none", 0.0),
        ("profile_and_counts", -0.5, -0.5),
        ("profile_only", "adaptive", 0.0),
    ],
)
def test_bias_offset_without_a_fit_does_not_read_background(
    tiny: dict[str, Any],
    tmp_path: Path,
    mode: str,
    offset: float | str | None,
    expected: float,
    monkeypatch: pytest.MonkeyPatch,
):
    from cerberus.datamodule import CerberusDataModule

    def unexpected_pass(self: CerberusDataModule):
        pytest.fail("No background pass expected")

    monkeypatch.setattr(
        CerberusDataModule, "train_background_dataloader", unexpected_pass
    )
    config = load_experiment([tiny["config"]])
    model = model_block("bpnet", mode)
    if offset is not None:
        model["model_args"]["bias_logcount_offset"] = offset
    config["model_config"] = model
    run = _run({"config": _write(tmp_path / "model.yaml", config)}, tmp_path / "fit")
    assert _weights(run)["bias_logcount_offset"].item() == expected


@pytest.mark.parametrize("ratio", [0.0, 0.5])
def test_training_background_with_or_without_sampled_negatives(
    tiny: dict[str, Any], tmp_path: Path, ratio: float
):
    from cerberus.datamodule import CerberusDataModule
    from cerberus.dataset import CerberusDataset

    peaks = tmp_path / "sparse.bed"
    peaks.write_text(
        "".join(f"{chrom}\t990\t1010\n{chrom}\t2990\t3010\n" for chrom in _CHROMS)
    )
    config = experiment_config(
        load_experiment(
            [tiny["config"]],
            [
                f"sampler_config.sampler_args.intervals_path={peaks}",
                f"sampler_config.sampler_args.background_ratio={ratio}",
                "data_config.reverse_complement_mode=paired",
            ],
        )
    )
    data = CerberusDataModule(
        config.genome_config, config.data_config, config.sampler_config
    )
    data.setup(batch_size=8, num_workers=0)
    assert data.train_dataset is not None and data.train_dataset.sampler is not None
    sampler = data.train_dataset.sampler
    before = list(sampler)

    dataset = data.train_background_dataloader().dataset
    assert isinstance(dataset, CerberusDataset) and dataset.sampler is not None
    background = list(dataset.sampler)
    assert len(dataset) == len(background)
    assert list(sampler) == before
    assert len(background) == (1 if ratio else 2)
    assert all(region.chrom == "chr3" for region in background)
    assert all(
        abs(region.start + INPUT_LEN // 2 - peak) >= INPUT_LEN
        for region in background
        for peak in (1000, 3000)
    )
    if ratio:
        assert background[0] in before


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    ("trunk", "objective", "pc"),
    [
        ("bpnet", {}, 0.5),
        ("pomeranian_group", {}, 0.5),
        ("cherimoya", {}, 0.5),
        ("pomeranian_group", {"loss_args": {"count_pseudocount": 2.5}}, 2.5),
        (
            "cherimoya",
            {
                "loss_cls": "cerberus.loss.UncertaintyWeightedLoss",
                "loss_args": {
                    "base_loss_cls": "cerberus.loss.ComposedLoss",
                    "base_loss_args": {
                        "base_loss_cls": "cerberus.models.bpnet.MultitaskBPNetLoss",
                        "base_loss_args": {"count_pseudocount": 2.5},
                    },
                },
            },
            2.5,
        ),
        (
            "cherimoya",
            {
                "loss_cls": "cerberus.loss.PoissonMultinomialLoss",
                "loss_args": {"count_per_channel": True},
            },
            0.0,
        ),
    ],
)
def test_adaptive_bias_fits_training_background_once_per_fold(
    tiny: dict[str, Any],
    tmp_path: Path,
    trunk: str,
    objective: dict[str, Any],
    pc: float,
    monkeypatch: pytest.MonkeyPatch,
):
    """Only the fixed negative at 250 has the known background signal.
    The three chromosomes rotate through train, validation and test.
    """
    from cerberus.datamodule import CerberusDataModule

    config = load_experiment([tiny["config"]])
    negatives = tmp_path / "fixed.bed"
    negatives.write_text("".join(f"{chrom}\t240\t260\n" for chrom in _CHROMS))
    config["sampler_config"].update(
        sampler_type="peak_fixed_background",
        sampler_args={
            "intervals_path": str(tiny["root"] / "peaks.bed"),
            "background_intervals_path": str(negatives),
        },
    )
    depths = np.array([1, 4, 9])
    scale, predicted = 0.125, 1.25
    config["data_config"]["target_scale"] = scale
    for task, depth in zip(TASKS, depths, strict=True):
        path = tmp_path / f"{task}.bw"
        bw = pybigtools.open(str(path), "w")  # type: ignore[attr-defined]
        bw.write(
            _CHROMS,
            iter(
                row
                for i, chrom in enumerate(_CHROMS, 1)
                for row in [(chrom, 0, 400, float(depth * i)), (chrom, 400, 6000, 20.0)]
            ),
        )
        config["data_config"]["targets"][task] = str(path)

    model = model_block(trunk, "profile_and_counts")
    wrapper = instantiate_model(ModelConfig.model_validate(model), _data_config())
    bias = wrapper.get_submodule("bias_model").state_dict()
    bias["count_dense.weight"].zero_()
    bias["count_dense.bias"].fill_(predicted)
    weights = tmp_path / "bias.pt"
    torch.save(bias, weights)
    model.update(
        pretrained=[
            {"weights_path": str(weights), "target": "bias_model", "source": None}
        ],
        freeze=[{"pattern": "bias_model", "eval_mode": True}],
        count_pseudocount=0.5,
        **objective,
    )
    config["model_config"] = model
    source = {"config": _write(tmp_path / "adapt.yaml", config)}
    settings = (
        "--set",
        "model_config.model_args.bias_logcount_offset=adaptive",
        "--set",
        "run.multi=true",
    )
    out = _run(source, tmp_path / "fit", *settings)
    x = torch.randn(2, 4, INPUT_LEN)
    for fold, chrom in enumerate((3, 1, 2)):
        expected = np.log(depths * chrom * OUTPUT_LEN * scale + pc).mean() - predicted
        restored, hparams = fold_model(out, fold, "cpu")
        assert hparams.model_config_.model_args[
            "bias_logcount_offset"
        ] == pytest.approx(expected)
        state = _weights(out, fold)
        assert state["bias_logcount_offset"].item() == pytest.approx(expected)
        assert all(torch.equal(state[f"bias_model.{k}"], v) for k, v in bias.items())
        acc = restored.get_submodule("accessibility_model")(x)
        raw = restored.get_submodule("bias_model")(x)
        torch.testing.assert_close(restored(x).logits, acc.logits + raw.logits)
        torch.testing.assert_close(
            restored(x).log_counts,
            torch.logaddexp(acc.log_counts, raw.log_counts + expected),
        )

    def unexpected_pass(self: CerberusDataModule):
        pytest.fail("Resume must restore the saved offset without refitting")

    if trunk == "bpnet":
        monkeypatch.setattr(
            CerberusDataModule, "train_background_dataloader", unexpected_pass
        )
        original = _weights(out)["bias_logcount_offset"]
        _run(
            source,
            out,
            *settings,
            "--set",
            "run.train.resume=true",
            "--set",
            "train_config.max_epochs=2",
        )
        assert torch.equal(_weights(out)["bias_logcount_offset"], original)
        _, resumed = fold_model(out, 0, "cpu")
        assert (
            resumed.model_config_.model_args["bias_logcount_offset"] == original.item()
        )


@pytest.mark.filterwarnings("ignore")
def test_end_to_end_trunk_bias_objective_pretraining(
    tiny: dict[str, Any], tmp_path: Path
):
    """Four components changed without a new script: Pomeranian accessibility trunk, a frozen
    pretrained Tn5 bias branch, and the softmax-KL objective."""
    block = model_block("pomeranian_group", "profile_and_counts", "softmax_kl")
    wrapper = instantiate_model(ModelConfig.model_validate(block), _data_config())
    bias_weights = tmp_path / "bias.pt"
    torch.save(wrapper.bias_model.state_dict(), bias_weights)  # type: ignore[union-attr]

    overlay = _write(
        tmp_path / "pomeranian_bias_kl.yaml",
        {
            "model_config": {
                **{key: block[key] for key in ("model_cls", "loss_cls")},
                "pretrained": [
                    {
                        "weights_path": str(bias_weights),
                        "source": None,
                        "target": "bias_model",
                    }
                ],
                "freeze": [{"pattern": "bias_model", "eval_mode": True}],
            }
        },
    )
    out = _run(
        tiny,
        tmp_path / "run",
        str(overlay),
        # --set replaces the whole mapping, so no BPNet argument is left behind.
        "--set", f"model_config.model_args={yaml.safe_dump(block['model_args'], default_flow_style=True).strip()}",
        "--set", f"model_config.loss_args={yaml.safe_dump(block['loss_args'], default_flow_style=True).strip()}",
    )  # fmt: skip
    trained = _weights(out)
    bias_before = torch.load(bias_weights, weights_only=True)
    assert all(
        torch.equal(trained[f"bias_model.{k}"], v) for k, v in bias_before.items()
    )
    assert any(key.startswith("accessibility_model.") for key in trained)
    record = yaml.safe_load((out / "train.yaml").read_text())
    assert record["model_config"]["loss_cls"].endswith("MultitaskBPNetSoftmaxKLLoss")


@pytest.mark.filterwarnings("ignore")
def test_model_yaml_trains_freezes_reloads_and_resumes(
    tiny: dict[str, Any], tmp_path: Path
):
    from cerberus.model_ensemble import load_fold_config

    # Use the actual shared YAML with a tiny protocol, replacing only model sizes.
    protocol = load_experiment([tiny["config"]])
    del protocol["model_config"]
    base = _write(tmp_path / "protocol.yaml", protocol)
    weights = tmp_path / "bias.pt"
    bias = instantiate_model(
        ModelConfig.model_validate(model_block("bpnet", "profile_and_counts")),
        _data_config(),
    ).get_submodule("bias_model")
    torch.save(bias.state_dict(), weights)
    out = tmp_path / "film"
    args = [
        str(base),
        str(EXAMPLES / "model.yaml"),
        "--set",
        f"run.dir={out}",
        "--set",
        f"run.train={json.dumps(_CPU)}",
        "--set",
        "model_config.task_structure=film",
        "--set",
        "model_config.bias=frozen",
        "--set",
        f"model_config.bias_weights={weights}",
        "--set",
        f"model_config.bias_args={json.dumps(_SMALL_BPNET)}",
        "--set",
        f"model_config.backbone_args.pomeranian={json.dumps(TRUNKS['pomeranian_group'][1])}",
        "--set",
        "model_config.objective=one_vs_rest",
    ]
    tool.main(args)
    saved = _weights(out)
    assert all(
        torch.equal(saved[f"bias_model.{key}"], value)
        for key, value in bias.state_dict().items()
    )
    record = load_experiment([out / "train.yaml"])
    assert record["model_config"]["task_structure"] == "film"
    assert "model_cls" not in record["model_config"]
    expanded = experiment_config(record).model_config_
    assert expanded.loss_args["num_tasks"] == len(TASKS)
    built = load_fold_config(out / "fold_0")
    assert built.model_config_.model_args == expanded.model_args
    assert built.model_config_.loss_cls == expanded.loss_cls
    assert isinstance(built.model_config_.loss_args["alpha"], float)
    instantiate_model(built.model_config_, built.data_config).load_state_dict(
        saved, strict=True
    )
    tool.main(
        [
            str(out / "train.yaml"),
            "--set",
            "run.train.resume=true",
            "--set",
            "train_config.max_epochs=2",
        ]
    )
    assert load_experiment([out / "train.yaml"])["train_config"]["max_epochs"] == 2
    resumed = _weights(out)
    assert all(
        torch.equal(resumed[f"bias_model.{key}"], value)
        for key, value in bias.state_dict().items()
    )


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    "backbone, structure, settings",
    [
        (
            "gopher",
            "single",
            ["data_config.output_bin_size=4", "data_config.log_transform=true"],
        ),
        (
            "gopher",
            "multitask",
            ["data_config.output_bin_size=4", "data_config.log_transform=true"],
        ),
        (
            "asap",
            "multitask",
            [
                "data_config.output_len=256",
                "data_config.output_bin_size=4",
                "model_config.backbone_args.asap={residual_blocks: 2, filters0: 8, filters1: 8, filters3: 16}",
            ],
        ),
        (
            "deeppbmc",
            "multitask",
            [
                "model_config.backbone_args.deeppbmc={first_conv_filters: 8, filters: 8, n_dilated_layers: 2}"
            ],
        ),
        (
            "dalmatian",
            "multitask",
            [
                "sampler_config.sampler_args.background_ratio=1.0",
                "model_config.backbone_args.dalmatian.signal_args={filters: 8, n_dilated_layers: 2, dilations: [1, 7]}",
            ],
        ),
    ],
)
def test_auto_training_and_checkpoint_reload(
    tiny: dict[str, Any],
    tmp_path: Path,
    backbone: str,
    structure: str,
    settings: list[str],
):
    """Train through the common entry with real data transforms, batching and logging."""
    from cerberus.model_ensemble import load_fold_config

    root = tiny["root"]
    tasks = TASKS[:1] if structure == "single" else TASKS
    out = tmp_path / backbone
    overrides = [
        f"run.dir={out}",
        f"run.train={json.dumps(_CPU)}",
        f"genome_config.fasta_path={root / 'genome.fa'}",
        "genome_config.fold_args.k=3",
        f"data_config.targets={json.dumps({t: str(root / f'{t}.bw') for t in tasks})}",
        f"data_config.input_len={INPUT_LEN}",
        f"data_config.output_len={OUTPUT_LEN}",
        "data_config.max_jitter=0",
        f"sampler_config.padded_size={INPUT_LEN}",
        f"sampler_config.sampler_args.intervals_path={root / 'peaks.bed'}",
        f"model_config.backbone={backbone}",
        f"model_config.task_structure={structure}",
        "train_config.max_epochs=1",
        "train_config.batch_size=8",
        *settings,
    ]
    tool.main(
        [
            *(str(EXAMPLES / f) for f in SHARED_FILES),
            *(arg for setting in overrides for arg in ("--set", setting)),
        ]
    )
    request = load_experiment([out / "train.yaml"])
    assert (
        request["model_config"]["objective"]
        == request["model_config"]["metrics"]
        == "auto"
    )
    fitted = load_fold_config(out / "fold_0")
    assert fitted.model_config_.model_args["output_channels"] == tasks
    assert fitted.model_config_ == experiment_config(request).model_config_
    net = instantiate_model(fitted.model_config_, fitted.data_config)
    net.load_state_dict(_weights(out), strict=True)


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


@pytest.mark.filterwarnings("ignore")
def test_end_to_end_film_task_structure(tiny: dict[str, Any], tmp_path: Path):
    """The task structure is swapped by configuration too: a FiLM-conditioned Pomeranian
    under a Tn5 bias branch trains, and the stages after training read it like any model."""
    block = model_block("pomeranian_group", "profile_and_counts", "softmax_kl", "film")
    overlay = _write(
        tmp_path / "film.yaml",
        {
            "model_config": {key: block[key] for key in ("model_cls", "loss_cls")},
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
                    "checkpoint-dir": "${run.dir}",
                    "fold": "${genome_config.fold_args.test_fold}",
                    "split": "test",
                    "n-examples": 2,
                    "batch-size": 2,
                    "num-workers": 0,
                    "device": "cpu",
                    "attribution-method": "ism",
                    "quantity": "log_counts",
                    "basis": "one_vs_rest",
                    "basis-row": "b_vs_rest",
                    "output-dir": "${run.dir}/interpret/b",
                }
            },
        },
    )
    out = _run(
        tiny,
        tmp_path / "run",
        str(overlay),
        "--set", f"model_config.model_args={yaml.safe_dump(block['model_args'], default_flow_style=True).strip()}",
        "--set", f"model_config.loss_args={yaml.safe_dump(block['loss_args'], default_flow_style=True).strip()}",
    )  # fmt: skip

    # The trunk keeps the parameter names of its class; the conditioning sits beside it,
    # and training moved it away from zero.
    trained = _weights(out)
    film = "accessibility_model."
    one_task = instantiate_model(
        ModelConfig.model_validate(
            {
                **block,
                "model_cls": TRUNKS["pomeranian_group"][0],
                "model_args": {
                    **TRUNKS["pomeranian_group"][1],
                    "output_channels": ["a"],
                },
            }
        ),
        _data_config(),
    )
    assert {
        key.removeprefix(f"{film}trunk.")
        for key in trained
        if key.startswith(f"{film}trunk.")
    } == set(one_task.state_dict())
    assert f"{film}embedding.weight" in trained
    # A weight and a bias at each of stem.0, stem.1, layers.0 and layers.1.
    generators = [key for key in trained if key.startswith(f"{film}generators.")]
    assert len(generators) == 2 * 4
    assert all(trained[key].abs().sum() > 0 for key in generators)

    scored = json.loads((out / "evaluate" / "test_metrics.json").read_text())
    metrics = scored["folds"]["0"]["metrics"]
    assert all(np.isfinite(metrics[name]) for name in ("loss", "pearson_log_counts"))

    # The readout of a model with a bias branch is its accessibility branch: here the
    # conditioned trunk, one task against the mean of the others.
    attribution = json.loads(
        (out / "interpret" / "b" / "attribution_meta.json").read_text()
    )
    assert attribution["readout"] == {
        "quantity": {"output": "log_counts", "branch": "accessibility"},
        "basis": {"kind": "one_vs_rest", "row": "b_vs_rest"},
    }
    scores = np.load(out / "interpret" / "b" / "shap.npz")["arr_0"]
    assert scores.shape == (2, 4, INPUT_LEN) and np.isfinite(scores).all()
    assert np.abs(scores).sum() > 0


@pytest.mark.filterwarnings("ignore")
def test_end_to_end_train_evaluate_interpret(
    tiny: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """One configuration carries a run through training, evaluation and interpretation with
    the existing tools, and a later invocation runs one stage alone."""
    stages = _write(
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

    # The folds are checked with run.multi too.
    with pytest.raises(SystemExit):
        _run(tiny, out, "--set", "run.multi=true", "--set", "genome_config.fold_args={}")  # fmt: skip
    assert "needs k, the number of folds" in capsys.readouterr().err

    # Equal folds would select the checkpoint on the test fold: refused before training.
    with pytest.raises(SystemExit):
        _run(tiny, out, "--set", "genome_config.fold_args.val_fold=0")
    assert "test_fold and val_fold are both 0" in capsys.readouterr().err
    assert not out.exists()

    # run_test scores the test fold when training ends, with the selected checkpoint.
    _run(tiny, out, str(stages), "--set", "run.train.run_test=true")
    model = out / "fold_0" / "model.pt"
    scores = out / "interpret" / "a" / "shap.npz"
    assert model.exists() and (out / "evaluate" / "a.bw").exists() and scores.exists()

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

    # One stage alone, on the finished run: the model is read, not trained again.
    trained_at, scored_at = model.stat().st_mtime_ns, scores.stat().st_mtime_ns
    _run(tiny, out, str(stages), "--set", "run.stages=interpret")
    assert model.stat().st_mtime_ns == trained_at
    assert scores.stat().st_mtime_ns > scored_at

    # Training a fold that is already trained is refused.
    capsys.readouterr()
    with pytest.raises(SystemExit):
        _run(tiny, out, str(stages))
    assert "fold_0/model.pt exists" in capsys.readouterr().err
    assert model.stat().st_mtime_ns == trained_at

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


def test_dry_run_prints_a_configuration_and_nothing_else(
    tiny: dict[str, Any], tmp_path: Path
):
    """Run as a command: standard output is a configuration file even when the check
    warns, because warnings go to standard error."""
    done = subprocess.run(
        [
            sys.executable,
            str(tool.TOOLS / "run_experiment.py"),
            str(tiny["config"]),
            "--dry-run",
            "--set", f"run.dir={tmp_path / 'run'}",
            "--set", "preprocess={tracks: {tool: scatac_pseudobulk, genome: hg38, "
            "args: [fragments.tsv.gz, cells.tsv, tracks]}}",
        ],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )  # fmt: skip
    assert "preprocess and train run in one invocation" in done.stderr
    printed = tmp_path / "printed.yaml"
    printed.write_text(done.stdout)
    assert selected_stages(load_experiment([printed])) == ["preprocess", "train"]


def test_the_flags_of_every_step_are_checked_before_the_first_stage(
    tiny: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """Every step is parsed by the parser of its own tool before anything runs. A misspelled
    flag and a refused combination of flags stop the run before training, not after it, and
    ``--dry-run`` reports them as well."""
    run = tmp_path / "run"
    metrics = {"tool": "export_metrics", "run-dir": "${run.dir}", "splt": "test"}
    scores = {
        "tool": "export_tfmodisco_inputs",
        "run-dir": "${run.dir}",
        "output-dir": "${run.dir}/interpret",
        "quantity": "log_counts",
        "target-channel": 1,
    }
    arguments = [
        str(tiny["config"]),
        "--set", f"run.dir={run}",
        "--set", f"evaluate={{metrics: {json.dumps(metrics)}}}",
        "--set", f"interpret={{scores: {json.dumps(scores)}}}",
    ]  # fmt: skip
    for extra in ([], ["--dry-run"]):
        with pytest.raises(SystemExit):
            tool.main([*arguments, *extra])
        said = capsys.readouterr().err
        assert "evaluate, step metrics: unrecognized arguments: --splt" in said
        assert "interpret, step scores: --quantity names the whole readout" in said
        assert not run.exists()  # nothing was trained


def test_a_step_whose_flags_cannot_be_checked_is_named(
    tiny: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """A shell script has no parser to ask, and the dry run says so."""
    tool.main(
        [
            str(tiny["config"]),
            "--dry-run",
            "--set", f"run.dir={tmp_path / 'run'}",
            "--set", "run.stages=preprocess",
            "--set", "preprocess={bam: {tool: preprocess_bam_bed_for_cerberus}}",
        ]
    )  # fmt: skip
    printed = capsys.readouterr().out
    assert "# preprocess, step bam: its flags are checked when it runs" in printed


@pytest.mark.parametrize("task_structure", TASK_STRUCTURES)
def test_swap_matrix_resolves_noise_floor_per_fold(task_structure):
    from unittest.mock import Mock

    from cerberus.loss import DifferentialCountLoss
    from cerberus.train import resolve_adaptive_loss_args

    block = model_block("bpnet", "none", task_structure=task_structure)
    block.update(
        loss_cls="cerberus.loss.DifferentialCountLoss",
        metrics_cls="cerberus.models.bpnet.DifferentialBPNetMetricCollection",
        loss_args={"noise_floor": {"quantile": 0.5, "n_samples": 2}},
    )
    original = ModelConfig.model_validate(block)
    for scale in (1, 3):
        dm = Mock(seed=7)
        dm.compute_count_quantile_samples.return_value = (
            np.array([[1, 2], [3, 4]]) * scale
        )
        config = resolve_adaptive_loss_args(original, dm)
        dm.compute_count_quantile_samples.assert_called_once_with(
            n_samples=2, per_channel=True, seed=7
        )
        assert config.count_pseudocount == 3 * scale
        assert config.loss_args == {}
        assert torch.isfinite(_one_step(config.model_dump(), _data_config()))
        _, loss = instantiate_metrics_and_loss(config)
        assert isinstance(loss, DifferentialCountLoss)
        assert loss.delta_count_pseudocount == 3 * scale
    assert original.loss_args == block["loss_args"]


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
