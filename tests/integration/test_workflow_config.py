"""The offline workflow guide must agree with the real experiment runner."""

from __future__ import annotations

import ast
import importlib
import json
import re
from pathlib import Path

import pytest

from cerberus import ModelSelection, components
from cerberus.experiment import (
    experiment_config,
    load_experiment,
    read_experiment_files,
    resolve_references,
    step_arguments,
)
from docs.internal.workflow_map import MAP, MARKER, refreshed_page
from tools import compare_runs
from tools.run_experiment import write_record

from .experiment_support import EXAMPLES, SHARED_FILES, documented_overrides

_PAGE = MAP.read_text()
_FIELDS = json.loads(_PAGE.split(MARKER)[1].split("</script>")[0])["fields"]
_STEPS = {(r["key"], r["tool"]): r for r in _FIELDS if "tool" in r}
_BASELINE = _PAGE.split('<script id="pair-template" type="text/plain">')[1].split(
    "\n\n"
)[0]
_PAIRS = ast.literal_eval(_PAGE.split("const pairCases = ")[1].split(";")[0])


def test_offline_index_matches_runner_and_examples(monkeypatch: pytest.MonkeyPatch):
    # Generate on a small CPU host too. The builder's device count must not
    # leak into the defaults or be copied into the user's command.
    monkeypatch.setattr("os.cpu_count", lambda: 2)
    assert _PAGE == refreshed_page()
    topics = set(re.findall(r"^  (\w+): topic\(", _PAGE, re.M))
    assert all(
        row["node"] in topics and row["help"] and row["units"] for row in _FIELDS
    )
    assert len({(r["key"], r.get("form"), r.get("tool")) for r in _FIELDS}) == len(
        _FIELDS
    )


def test_index_distinguishes_presets_defaults_and_conditional_options():
    fields = {r["key"]: r for r in _FIELDS if "form" not in r}
    lr = fields["train_config.learning_rate"]
    assert lr["default"] == "Required"
    assert lr["presets"] == {"train.yaml": 0.001}
    assert fields["run.train.precision"]["default"] == "full"
    assert fields["run.train.devices"]["default"] == "auto"
    assert fields["model_config.backbone_args.bpnet.filters"]["default"] == "512"
    assert fields["model_config.backbone_args.dalmatian.bias_args.filters"][
        "presets"
    ] == {"model.yaml": 12}
    assert fields["preprocess.pseudobulk.n-jobs"]["override"] == "null"
    assert {
        r["default"] for r in _FIELDS if r["key"] == "model_config.count_pseudocount"
    } == {"1.0", "0.0"}
    assert set(fields["model_config.backbone"]["choices"]) == set(
        load_experiment([EXAMPLES / "model.yaml"])["model_config"]["backbone_args"]
    )
    assert all("model_config." + name in fields for name in ModelSelection.model_fields)


@pytest.mark.parametrize("title,key,old,new,case,unit", _PAIRS)
def test_pair_changes_one_active_key(
    tiny: dict[str, Path],
    tmp_path: Path,
    title: str,
    key: str,
    old: str,
    new: str,
    case: str,
    unit: str,
):
    """Follow the guide's saved train.yaml path and check the effective training input."""
    base = load_experiment(
        [
            EXAMPLES / name
            for name in [
                *SHARED_FILES,
                "inputs/hg38.yaml",
                "inputs/atac_multitask.yaml",
                "evaluate_contrasts.yaml",
            ]
        ],
        [
            f"genome_config.fasta_path={tiny['root']}/genome.fa",
            "genome_config.exclude_intervals={}",
            "genome_config.fold_args.k=3",
            *documented_overrides(_BASELINE),
            f"run.dir={tmp_path}",
        ],
    )
    write_record(tmp_path, "train", base, ["train", "evaluate"], 0, True)
    baseline = load_experiment([tmp_path / "train.yaml"])
    trial = load_experiment(
        [tmp_path / "train.yaml"], [f"{key}={new}", f"run.dir=runs/{case}_trial"]
    )
    assert (
        components.flatten(baseline)[key]
        == components.flatten(load_experiment(baseline, [f"{key}={old}"]))[key]
    )
    changed = compare_runs.shared_components(trial, baseline)["changed"]
    assert list(changed) == [unit]
    assert [change[0] for change in changed[unit]] == [key]
    configs = [experiment_config(resolve_references(arm)) for arm in (baseline, trial)]
    assert all(cfg.model_config_.loss_args["alpha"] == 10.0 for cfg in configs)
    assert configs[0] != configs[1], f"{title} changed an inactive setting"


def test_documented_overrides_have_settings_and_mappings_are_safe():
    """A mapping in one file may only be a fragment of the merged value."""
    keys = {r["key"] for r in _FIELDS}
    guide = (MAP.parent / "training_settings.md").read_text()
    assert set(re.findall(r"--set '?([\w.-]+)=", guide)) <= keys
    sampler = next(r for r in _FIELDS if r["key"] == "sampler_config.sampler_args")
    assert sampler["override"] == ""
    assert "background_ratio" in sampler["help"]
    assert sampler["type"] == "mapping"


def test_saved_one_file_example_can_change_backbone(
    tiny: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    from tools import run_experiment

    usage = (MAP.parent / "usage.md").read_text().split("### Use one YAML file")[1]
    commands = usage.split("```bash\n")[1].split("```")[0].strip()
    assert commands in _PAGE
    run_experiment.main(
        [
            *(str(EXAMPLES / file) for file in SHARED_FILES),
            str(EXAMPLES / "inputs/atac_multitask.yaml"),
            "--set",
            f"genome_config.fasta_path={tiny['root']}/genome.fa",
            "--set",
            "genome_config.fold_args.k=3",
            "--set",
            f"run.dir={tmp_path}/preview",
            "--dry-run",
        ]
    )
    saved = tmp_path / "experiment.yaml"
    saved.write_text(capsys.readouterr().out)
    actual = load_experiment(
        [saved], ["model_config.backbone=bpnet", "run.dir=runs/bpnet"]
    )
    assert (
        experiment_config(actual).model_config_.model_cls
        == "cerberus.models.bpnet.BPNet"
    )


def test_dalmatian_branch_defaults_work_as_explicit_overrides(tiny: dict[str, Path]):
    """The wrapper computes shrinkage before it creates either branch."""
    from cerberus.module import instantiate_model

    kernels = [
        r
        for r in _FIELDS
        if r["key"].startswith("model_config.backbone_args.dalmatian.")
        and r["key"].endswith(".conv_kernel_size")
    ]
    assert len(kernels) == 2
    raw = load_experiment(
        [
            *(EXAMPLES / file for file in SHARED_FILES),
            EXAMPLES / "inputs/atac_multitask.yaml",
        ],
        [
            f"genome_config.fasta_path={tiny['root']}/genome.fa",
            "genome_config.fold_args.k=3",
            "model_config.backbone=dalmatian",
            "data_config.input_len=2112",
            "data_config.output_len=1024",
            "sampler_config.sampler_args.background_ratio=1",
            *(f"{row['key']}={row['default']}" for row in kernels),
        ],
    )
    config = experiment_config(raw)
    instantiate_model(config.model_config_, config.data_config)


def test_parser_defaults_types_and_choices():
    region = _STEPS["evaluate.scores.regions", "export_contrast_metrics"]
    assert region["node"] == "contrasts"
    assert region["default"] == "null"
    assert region["type"] == "path"
    assert "/path/to/fixed_peaks.bed" in region["presets"].values()

    split = _STEPS["evaluate.scores.split", "export_contrast_metrics"]
    assert split["default"] == "test"
    assert split["choices"] == ["test", "val"]
    run_dir = _STEPS["evaluate.scores.run-dir", "export_contrast_metrics"]
    assert run_dir["default"] == "Required"
    assert "first value in args" in run_dir["note"]
    assert (
        _STEPS["evaluate.scores.args", "export_contrast_metrics"]["default"] == "Omit"
    )


def test_required_arguments_and_bare_negative_flag():
    args = _STEPS["preprocess.tracks.args", "bulk_insertions"]
    assert args["default"] == "Required"
    assert "output_dir (required)" in args["help"]
    values = args["presets"]["preprocess_bulk_atac.yaml"]
    assert step_arguments({"tool": "bulk_insertions", "args": values}) == [
        "${run.dir}/tracks"
    ]
    assert _STEPS["preprocess.tracks.tool", "prepare_multitask"]["node"] == "tracks"
    assert _STEPS["preprocess.tracks.tool", "bulk_insertions"]["node"] == "bulk"

    off = _STEPS["interpret.motifs.no-run-motifs", "run_tfmodisco"]
    assert off["default"] == "run-motifs=true"
    assert not off["presets"] and "override" not in off
    assert "run-report" in off["note"]
    assert "omit this key or set it to null" in off["note"]
    assert step_arguments({"tool": "run_tfmodisco", "no-run-motifs": True}) == [
        "--no-run-motifs"
    ]


@pytest.mark.parametrize("step", ["bias_ism", "bias_pairwise_ism"])
def test_negative_ism_flags_show_the_default_of_the_positive_option(step: str):
    tool = f"plot_biasnet_{step.removeprefix('bias_')}"
    parser = importlib.import_module(tool).build_parser()
    assert (
        _STEPS[f"interpret.{step}.no-background", tool]["default"] == "background=true"
    )
    assert parser.parse_args(["model.pt"]).background is True
    assert parser.parse_args(["model.pt", "--no-background"]).background is False


def test_each_shipped_step_value_appears_under_its_tool():
    for path in EXAMPLES.rglob("*.yaml"):
        config = read_experiment_files([path])
        for stage in ("preprocess", "evaluate", "interpret"):
            for name, step in config.get(stage, {}).items():
                for option, value in step.items():
                    field = _STEPS[f"{stage}.{name}.{option}", step["tool"]]
                    assert (
                        field["presets"][path.relative_to(EXAMPLES).as_posix()] == value
                    )


def test_tools_link_to_their_workflow_map_topic():
    # Ignore helper modules, training scripts and model inspection.
    references: dict[str, set[str]] = {}
    for topic, description in re.findall(r"^  (\w+): topic\(([^\n]+)", _PAGE, re.M):
        for tool in re.findall(r"tools/([a-z]\w+)\.py\b", description):
            if tool not in {
                "run_experiment",
                "print_model_dims",
            } and not tool.startswith("train_"):
                references.setdefault(tool, set()).add(topic)
    assert {row["tool"] for row in _STEPS.values()} == set(references)
    assert all(row["node"] in references[row["tool"]] for row in _STEPS.values())


def test_prefilled_step_overrides_parse_with_the_shipped_files():
    """An optional flag written explicitly can behave differently from omission."""
    parsers = {}
    errors = []
    for path in sorted(EXAMPLES.glob("*.yaml")):
        original = load_experiment(
            [
                EXAMPLES / name
                for name in ("run.yaml", "data.yaml", "inputs/hg38.yaml", path)
            ]
        )
        for (key, tool), row in _STEPS.items():
            stage, name, _ = key.split(".", 2)
            if original.get(stage, {}).get(name, {}).get("tool") != tool:
                continue
            if tool not in parsers:
                parsers[tool] = importlib.import_module(tool).build_parser()
            value = row.get("override")
            if row["presets"]:
                preset = next(iter(row["presets"].values()))
                value = preset if isinstance(preset, str) else json.dumps(preset)
            if not value:
                continue
            experiment = load_experiment(original, [f"{key}={value}"])
            step = resolve_references(experiment)[stage][name]
            try:
                parsers[tool].parse_args(step_arguments(step))
            except SystemExit:
                errors.append((path.name, key, value))
    assert not errors
