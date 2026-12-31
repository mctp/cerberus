"""Model selection and the experiment component swap matrix."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from cerberus import ModelSelection, apply_freeze, components
from cerberus.config import DataConfig, ModelConfig
from cerberus.experiment import experiment_config, load_experiment
from cerberus.module import instantiate_metrics_and_loss, instantiate_model
from tools import run_experiment as tool

from .experiment_support import (
    _SMALL_BPNET,
    EXAMPLES,
    INPUT_LEN,
    OBJECTIVES,
    OUTPUT_LEN,
    TASKS,
    TRUNKS,
    _data_config,
    _run,
    _write,
    model_block,
)

BIAS_MODES = ("none", "profile_and_counts", "profile_only")


# Task structure. "heads": one output channel per task on a shared trunk. "film": one
# single-output trunk that runs once per task, conditioned on a task embedding at the named
# modules of the trunk (cerberus.models.film.MultitaskFiLM).
TASK_STRUCTURES = ("heads", "film")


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


def test_swap_matrix_joint_chrombpnet_objective(tiny: dict[str, Any]):
    """One YAML fit can supervise both absolute counts and a pairwise difference."""
    raw = load_experiment([tiny["config"]])
    pair = {"cond_a_idx": 0, "cond_b_idx": 1}
    raw["model_config"] = {
        **model_block("bpnet", "profile_and_counts"),
        "loss_cls": "cerberus.models.bpnet.MultitaskBPNetJointDifferentialLoss",
        "loss_args": {"alpha": 1.0, **pair},
        "metrics_cls": "cerberus.models.bpnet.JointBPNetMetricCollection",
        "metrics_args": pair,
    }
    config = experiment_config(raw)
    assert components.unmapped(raw) == []
    assert torch.isfinite(
        _one_step(config.model_config_.model_dump(), config.data_config)
    )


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


def test_swap_matrix_condition_specific_ablation(tiny: dict[str, Any], tmp_path: Path):
    """Two fits differ only in the weight of the one-vs-rest term."""
    from tools import compare_runs

    config = load_experiment([tiny["config"], EXAMPLES / "evaluate_contrasts.yaml"])
    config["model_config"] = _selection("bpnet", "none", "one_vs_rest", "multitask")
    config["evaluate"]["scores"].update(
        regions=str(tiny["root"] / "peaks.bed"), device="cpu"
    )
    assert components.unmapped(config) == []
    inputs = {"config": _write(tmp_path / "experiment.yaml", config)}
    baseline = _run(
        inputs,
        tmp_path / "off",
        "--set",
        "model_config.loss_args.differential_weight=0",
    )
    trial = _run(inputs, tmp_path / "on")
    output = tmp_path / "comparison.json"
    compare_runs.main(
        ["--run-dir", str(trial), "--against", str(baseline), "--output", str(output)]
    )
    comparison = json.loads(output.read_text())["comparisons"][0]
    assert comparison["components"]["label"] == "single component: objective"
    scores = comparison["results"]["evaluate/test_contrast_metrics.json"]["0"]
    assert "measured_differently" not in scores
    for row in (
        "absolute.rows.a",
        "one_vs_rest.rows.a_vs_rest",
        "pairwise.rows.a_minus_b",
    ):
        value = scores["numbers"][f"bases.{row}.pearson"]
        assert value["difference"] == pytest.approx(value["run"] - value["against"])
    standard = comparison["results"]["evaluate/test_metrics.json"]["0"]["numbers"]
    assert standard["metrics.loss"]["difference"] is None
    assert standard["metrics.pearson_log_counts"]["difference"] is not None
