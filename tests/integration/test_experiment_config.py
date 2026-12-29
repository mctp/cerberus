"""Loading, overrides, validation, dry runs and step arguments."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from cerberus.experiment import (
    STAGES,
    RunConfig,
    dump_experiment,
    experiment_config,
    load_experiment,
    resolve_references,
    selected_stages,
    step_arguments,
)
from tools import run_experiment as tool

from .experiment_support import _CHROMS, _write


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
