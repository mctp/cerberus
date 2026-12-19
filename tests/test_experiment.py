"""Tests for ``cerberus.experiment``: one experiment, from preprocessing to interpretation, as
one configuration.

- the swap matrix: every combination of accessibility trunk, Tn5 bias option and objective that
  ``docs/experiment_components.md`` marks as implemented builds from configuration alone and
  runs a forward and a backward pass;
- loading: files merge, ``--set`` replaces, references resolve, unknown keys and malformed
  steps are rejected, stages are selected.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pybigtools
import pyfaidx
import pytest
import torch
import yaml

from cerberus.config import DataConfig, ModelConfig
from cerberus.experiment import (
    STAGES,
    dump_experiment,
    experiment_config,
    load_experiment,
    resolve_references,
    selected_stages,
    step_arguments,
)
from cerberus.module import instantiate_metrics_and_loss, instantiate_model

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
    trunk: str, bias: str, objective: str = "profile_count"
) -> dict[str, Any]:
    """The ``model_config`` block of one trunk x Tn5 bias x objective combination."""
    trunk_cls, trunk_args = TRUNKS[trunk]
    if bias == "none":
        model_cls, extra = NO_BIAS[trunk]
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
        "name": f"{trunk}-{bias}-{objective}",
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


@pytest.mark.parametrize("objective", sorted(OBJECTIVES))
@pytest.mark.parametrize("bias", BIAS_MODES)
@pytest.mark.parametrize("trunk", sorted(TRUNKS))
def test_swap_matrix_builds_and_steps(trunk: str, bias: str, objective: str):
    """trunk x Tn5 bias x objective: each cell is a configuration, not a script."""
    loss = _one_step(model_block(trunk, bias, objective), _data_config())
    assert torch.isfinite(loss)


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
