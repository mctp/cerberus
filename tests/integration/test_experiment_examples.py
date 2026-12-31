"""Composition and component labels of the shared example configurations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from cerberus import components
from cerberus.experiment import (
    STAGES,
    RunConfig,
    check_steps,
    experiment_config,
    load_experiment,
    resolve_references,
    selected_stages,
    step_arguments,
)
from cerberus.module import instantiate_metrics_and_loss, instantiate_model
from tools import run_experiment as tool

from .experiment_support import EXAMPLES, SHARED_FILES, TASKS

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
ALTERNATIVE_STAGE_FILES = [
    "preprocess_bulk_atac.yaml",
    "preprocess_tracks.yaml",
    "evaluate_contrasts.yaml",
]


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


def test_offline_workflow_map_includes_the_paired_ablation_commands():
    """Directly opening the map must not require a Markdown viewer."""
    docs = EXAMPLES.parents[1] / "docs"
    prediction = (docs / "prediction.md").read_text()
    guide = prediction.split("### Condition-specific ablation", 1)[1]
    commands = guide.split("```bash\n", 1)[1].split("```", 1)[0].strip()
    assert commands in (docs / "workflow_map.html").read_text()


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
