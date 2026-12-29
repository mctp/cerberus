"""One experiment as one configuration.

An experiment is one mapping, usually merged from several YAML files. It holds everything a run
needs, from making the signal tracks to interpreting the trained model:

- ``genome_config``, ``data_config``, ``sampler_config``, ``model_config``, ``train_config``:
  what is trained. These are the blocks every run writes to ``hparams.yaml``, so a finished
  run's ``hparams.yaml`` is a valid experiment. ``seed`` is the seed of the training run.
- ``preprocess``, ``evaluate``, ``interpret``: the steps of the stages around training. A step
  names an existing tool in ``tools/`` and gives its arguments (:func:`step_arguments`).
- ``run``: the run directory, the stages to run and the settings of the training run
  (:class:`RunConfig`).

This module builds and checks that mapping; ``tools/run_experiment.py`` runs it, and
``docs/experiment_components.md`` describes every block::

    from pathlib import Path

    cfg = Path("examples/configs")
    files = [cfg / f"{part}.yaml" for part in ("data", "sampler", "model", "train", "run")]
    files += [cfg / "inputs/hg38.yaml", cfg / "inputs/atac_multitask.yaml"]
    experiment = load_experiment(files, ["seed=1", "run.dir=runs/seed1"])
    config = experiment_config(resolve_references(experiment))  # the five blocks, validated
    text = dump_experiment(experiment)  # what a run records, and load_experiment reads back

The arguments of the steps are checked by the tools themselves, without running them
(:func:`check_steps`): a tool that keeps the tool contract exposes its parser as
``build_parser()``.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import logging
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from cerberus._model_selection import ModelSelection
from cerberus.components import flatten
from cerberus.config import CerberusConfig, DataConfig, SamplerConfig, TrainConfig
from cerberus.genome import create_genome_config

logger = logging.getLogger(__name__)

#: Stages in the order they run. ``train`` is configured by the five blocks of
#: :class:`~cerberus.config.CerberusConfig`, every other stage by a block of its own name.
STAGES = ("preprocess", "train", "evaluate", "interpret")
_STEP_STAGES = tuple(stage for stage in STAGES if stage != "train")
_BLOCKS = tuple(
    field.alias or name for name, field in CerberusConfig.model_fields.items()
)
_TOP_LEVEL = {"run", "seed", *_BLOCKS, *_STEP_STAGES}
#: What the experiment fixes elsewhere, so ``run.train`` may not: the arguments of
#: ``train_single`` that the entry passes, and what ``train_config`` gives the ``Trainer``.
_FIXED_BY_EXPERIMENT = {
    *_BLOCKS,
    *TrainConfig.model_fields,
    "root_dir",
    "seed",
    "test_fold",
    "val_fold",
}
_REFERENCE = re.compile(r"\$\{([^}]+)\}")
_TOOL_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


class RunConfig(BaseModel):
    """The ``run`` block: where an experiment runs, how much of it, and on what hardware.

    ``dir`` and ``stages`` do not define the experiment. ``multi`` does: it decides which folds
    are held out. ``train`` is meant for hardware settings, but it takes any ``Trainer``
    argument, and some of them (precision, devices, gradient accumulation) can change a result.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Run directory. Training writes it; later stages read the model from it.
    dir: str | None = None
    #: Stages to run, a list or ``"train,interpret"``. Default: every configured stage.
    stages: list[str] | None = None
    #: Train every fold in turn (:func:`~cerberus.train.train_multi`) instead of the one fold
    #: of ``genome_config.fold_args``.
    multi: bool = False
    #: Arguments of :func:`~cerberus.train.train_single` that the experiment does not fix:
    #: ``num_workers``, ``in_memory``, ``val_batch_size``, ``precision`` (``full``, ``mps`` or
    #: ``bf16``), ``accelerator``, ``devices`` and any ``pytorch_lightning.Trainer`` argument.
    train: dict[str, Any] = Field(default_factory=dict)
    #: Configuration files that a stage of this run writes, by the stage that writes them
    #: (``{preprocess: [.../data_config.yaml]}``). When the stage has finished, they are laid
    #: over the configuration, as if they had been passed after the files of the command line,
    #: and the overrides are applied again on top. Files of a stage that this invocation does
    #: not run are laid over before the first stage, and must already exist.
    handoff: dict[str, list[str]] = Field(default_factory=dict)

    @field_validator("stages", mode="before")
    @classmethod
    def _split(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [stage.strip() for stage in value.split(",")]
        return value

    @field_validator("stages")
    @classmethod
    def _known(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and (not value or set(value) - set(STAGES)):
            raise ValueError(f"expected one or more of {list(STAGES)}, got {value}")
        return value

    @field_validator("handoff", mode="before")
    @classmethod
    def _one_file(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return {
                stage: [files] if isinstance(files, str) else files
                for stage, files in value.items()
            }
        return value

    @field_validator("handoff")
    @classmethod
    def _written_by_a_stage(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        unknown = sorted(set(value) - set(STAGES))
        if unknown:
            raise ValueError(
                f"{unknown} do not name a stage; expected one or more of {list(STAGES)}"
            )
        return value

    @field_validator("train")
    @classmethod
    def _not_fixed(cls, value: dict[str, Any]) -> dict[str, Any]:
        fixed = sorted(_FIXED_BY_EXPERIMENT & set(value))
        if fixed:
            raise ValueError(
                f"{fixed} cannot be set here: the five blocks (train_config for the "
                f"recipe), seed, run.dir and genome_config.fold_args fix them"
            )
        return value


class _Loader(yaml.SafeLoader):
    """``yaml.SafeLoader`` that reads ``1e-5`` as a number and refuses a repeated key.

    PyYAML follows YAML 1.1, where a float needs a decimal point, so ``eps: 1e-5`` inside
    ``loss_args`` would reach the loss as the string ``"1e-5"``. It also keeps the last of
    two equal keys without a word, so a second ``interpret:`` block in a file would drop the
    steps of the first.
    """

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        keys = [self.construct_object(key, deep=True) for key, _ in node.value]
        repeated = sorted({str(key) for key in keys if keys.count(key) > 1})
        if repeated:
            raise yaml.constructor.ConstructorError(
                None, None, f"the key {repeated[0]!r} is written twice", node.start_mark
            )
        return super().construct_mapping(node, deep)


class _Dumper(yaml.SafeDumper):
    """The writer that matches :class:`_Loader`: a string such as ``"1e5"`` is quoted, so
    it is read back as a string, and a value used in two places is written out twice."""

    def ignore_aliases(self, data: Any) -> bool:
        return True


for _yaml_class in (_Loader, _Dumper):
    _yaml_class.add_implicit_resolver(
        "tag:yaml.org,2002:float",
        re.compile(r"^[-+]?[0-9]+[eE][-+]?[0-9]+$"),
        list("-+0123456789"),
    )


def _merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """``overlay`` laid over ``base``: mappings merge key by key, any other value replaces.

    Every mapping of the result is a new one, so a YAML alias used in two places gives two
    mappings and an override of one does not reach the other.
    """
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, Mapping):
            below = merged.get(key)
            merged[key] = _merge(below if isinstance(below, Mapping) else {}, value)
        else:
            merged[key] = value
    return merged


def _set(config: dict[str, Any], key: str, value: Any) -> None:
    """Replace the value at a dotted ``key``, creating the mappings on the way."""
    *parents, leaf = key.split(".")
    for name in parents:
        config = config.setdefault(name, {})
        if not isinstance(config, dict):
            raise ValueError(f"Cannot set {key!r}: {name!r} is not a mapping")
    config[leaf] = value


def _is_scalar(value: Any) -> bool:
    return isinstance(value, (str, int, float)) and not isinstance(value, bool)


def step_arguments(step: Mapping[str, Any]) -> list[str]:
    """The command-line arguments of one step, after the script of its ``tool``.

    ``args`` is passed as written, before the flags. Every other key is a flag, spelled as in
    the tool's ``--help``: ``true`` gives the bare flag, ``null`` leaves the flag out, a list
    gives the flag followed by its values, a string or a number the flag and that value.
    ``false`` is refused: leaving a flag out does not switch off one that is on by default, so
    the tool's own ``no-<flag>: true`` is written instead.

    Raises:
        ValueError: If ``tool`` is not the name of a script, or ``args`` or the value of a flag
            has another shape.
    """
    tool = step.get("tool")
    if not isinstance(tool, str) or not _TOOL_NAME.fullmatch(tool):
        raise ValueError(
            f"tool must be the name of a script in tools/, without its suffix; got {tool!r}"
        )
    args = step.get("args", [])
    if not isinstance(args, list) or not all(_is_scalar(value) for value in args):
        raise ValueError(f"args must be a list of strings and numbers, got {args!r}")
    arguments = [str(value) for value in args]
    for flag, value in step.items():
        if flag in ("tool", "args") or value is None:
            continue
        if value is False:
            raise ValueError(
                f"{flag}: false has no command-line form. Leave the flag out, or write "
                f"'no-{flag}: true' if the tool has that flag"
            )
        arguments.append(f"--{flag}")
        if value is True:
            continue
        values = value if isinstance(value, list) else [value]
        if not values or not all(_is_scalar(item) for item in values):
            raise ValueError(
                f"{flag} must be true, null, a string, a number or a list of them; "
                f"got {value!r}"
            )
        arguments += [str(item) for item in values]
    return arguments


def read_experiment_files(paths: Sequence[str | Path]) -> dict[str, Any]:
    """Merge YAML files in order, before defaults, overrides and validation."""
    experiment: dict[str, Any] = {}
    for path in paths:
        logger.debug("Reading configuration file %s", path)
        try:
            text = Path(path).read_text()
            loaded = yaml.load(text, Loader=_Loader)
        except yaml.YAMLError as error:
            raise ValueError(f"{path}: {error}") from error
        if not isinstance(loaded, Mapping):
            raise ValueError(f"{path} does not hold a YAML mapping")
        # Only legacy generated fragments need their adjacent fit record.
        data = loaded.get("data_config")
        if (
            isinstance(data, dict)
            and "targets" in data
            and "target_fit" not in data
            and text.startswith("# Written by ")
            and "the normalized tracks" in text.partition("\n")[0]
        ):
            record = Path(path).resolve().with_name("normalization_metadata.json")
            if (
                not record.is_file()
                or json.loads(record.read_text()).get("fit_peaks") != "all"
            ):
                raise ValueError(
                    f"Unverified normalization in {path}. Regenerate with --overwrite."
                )
            data["target_fit"] = str(record)
        experiment = _merge(experiment, loaded)
    return experiment


def load_experiment(
    paths: Sequence[str | Path] | Mapping[str, Any],
    overrides: Sequence[str] = (),
    *,
    overlay: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge configuration files in order, then apply ``key=value`` overrides.

    - Files: each file is laid over the ones before it. Mappings merge key by key; any other
      value (a number, a list) replaces the earlier one. Merging never removes a key.
    - A previously loaded record can replace the file list for a later stage.
    - An optional pre-parsed hand-off (``overlay``) is merged after the files.
    - Overrides: ``"dotted.key=value"`` replaces whatever is at that key, a whole mapping
      included. The value is read as YAML: ``10``, ``1e-5``, ``true``, ``null``, ``[a, b]`` and
      ``{k: v}`` keep their types, anything else is a string.

    ``seed`` defaults to 42. A finished run's ``hparams.yaml``, and the ``<stage>.yaml``
    files a run writes to its directory (:func:`dump_experiment`), are valid configuration
    files.

    Raises:
        ValueError: If a file or the value of an override is not valid YAML, a file is not a
            mapping or writes a key twice, an override is not ``key=value``, a top-level key
            is not a block of an experiment, ``seed`` is not an integer a random generator
            takes, or a step is not a tool with its arguments (:func:`step_arguments`).
        pydantic.ValidationError: If the ``run`` block has an unknown key or a wrong value.
    """
    # Before a file is opened: "--set key value" would otherwise fail as a missing file.
    for override in overrides:
        key, separator, _ = override.partition("=")
        if not separator or not key:
            raise ValueError(f"Expected key=value, got {override!r}")
    experiment = (
        _merge({}, paths)
        if isinstance(paths, Mapping)
        else read_experiment_files(paths)
    )
    if overlay is not None:
        experiment = _merge(experiment, overlay)
    try:
        for source in overrides:
            key, _, text = source.partition("=")
            _set(experiment, key, yaml.load(text, Loader=_Loader))
    except yaml.YAMLError as error:
        raise ValueError(f"{source}: {error}") from error
    logger.info(
        "Experiment from %d file(s) and %d override(s)", len(paths), len(overrides)
    )

    unknown = sorted(set(experiment) - _TOP_LEVEL)
    if unknown:
        raise ValueError(
            f"Unknown top-level keys {unknown}; an experiment has {sorted(_TOP_LEVEL)}"
        )
    seed = experiment.setdefault("seed", 42)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError(f"seed must be an integer from 0 to 2**32 - 1, got {seed!r}")
    RunConfig.model_validate(experiment.get("run", {}))
    for stage in _STEP_STAGES:
        steps = experiment.get(stage, {})
        if not isinstance(steps, Mapping):
            raise ValueError(f"{stage} must map step names to steps")
        for name, step in steps.items():
            if not isinstance(step, Mapping):
                raise ValueError(
                    f"{stage}.{name} must be a mapping that names its tool"
                )
            try:
                step_arguments(step)
            except ValueError as error:
                raise ValueError(f"{stage}.{name}: {error}") from None
    return experiment


def dump_experiment(experiment: Mapping[str, Any]) -> str:
    """An experiment as YAML that :func:`load_experiment` reads back unchanged."""
    return yaml.dump(dict(experiment), Dumper=_Dumper, sort_keys=False)


def resolve_references(experiment: Mapping[str, Any]) -> dict[str, Any]:
    """Replace every ``${dotted.key}`` by the value at that key.

    ``${run.dir}/interpret`` follows the run directory, so one ``--set run.dir=...`` moves every
    path that is written this way. A string that is one reference and nothing else takes the
    value with its type (a number, list, mapping or ``null``); inside a longer string the value must be
    a string or a number. A referenced value may hold references itself.

    Raises:
        ValueError: If a reference names a key without a value, refers to itself, or puts a
            list or ``null`` inside a string.
    """
    values = flatten(experiment)

    def lookup(key: str, seen: tuple[str, ...], *, whole: bool = False) -> Any:
        if key in seen:
            raise ValueError(f"Cannot resolve ${{{key}}}: it refers to itself")
        if key in values:
            return resolve(values[key], (*seen, key))
        # A whole reference can also share a block, e.g. the BPNet arguments
        # used both to train a bias model and to load it into a wrapper.
        if whole:
            node: Any = experiment
            for part in key.split("."):
                if not isinstance(node, Mapping) or part not in node:
                    break
                node = node[part]
            else:
                return resolve(node, (*seen, key))
        raise ValueError(
            f"Cannot resolve ${{{key}}}: the configuration has no value at {key!r}"
        )

    def resolve(node: Any, seen: tuple[str, ...]) -> Any:
        if isinstance(node, Mapping):
            return {key: resolve(value, seen) for key, value in node.items()}
        if isinstance(node, list):
            return [resolve(value, seen) for value in node]
        if not isinstance(node, str):
            return node
        whole = _REFERENCE.fullmatch(node)
        if whole:
            return lookup(whole.group(1), seen, whole=True)

        def as_text(match: re.Match[str]) -> str:
            value = lookup(match.group(1), seen)
            if not _is_scalar(value):
                raise ValueError(
                    f"Cannot put ${{{match.group(1)}}} inside a string: it is {value!r}"
                )
            return str(value)

        return _REFERENCE.sub(as_text, node)

    return resolve(experiment, ())


def experiment_config(experiment: Mapping[str, Any]) -> CerberusConfig:
    """The validated five blocks of an experiment (the ``hparams.yaml`` of its run).

    The experiment can use short forms for the genome and model:

    - ``genome_config`` is either the full block of ``hparams.yaml`` or, with a ``species``
      key, the arguments of :func:`cerberus.genome.create_genome_config`: chromosome names
      and sizes are then read from the FASTA index.
    - With ``model_config.backbone``, expand the selected model components after merging
      files, applying overrides and learning the target names. The full class-path form
      remains the format for saved hyperparameters.
    - ``model_config.model_args.output_channels``, when not written (or ``null``), is the
      sorted names of ``data_config.targets``, the order of the target channels. The tasks
      are then named in one place, and a model is swapped without repeating them. A written
      list must be in that order: tools name a model's outputs by position in it.

    Raises:
        ValueError: If a block does not fit its schema (a ``pydantic.ValidationError``), or
            the short form of ``genome_config`` has an unknown key or species.
        OSError: If the FASTA index of the short form cannot be read.
    """
    blocks = dict(experiment)
    genome = blocks.get("genome_config")
    if isinstance(genome, Mapping) and "species" in genome:
        try:
            blocks["genome_config"] = create_genome_config(**genome)
        except (TypeError, AttributeError, NotImplementedError) as error:
            raise ValueError(f"genome_config with species: {error}") from error
    model, data = blocks.get("model_config"), blocks.get("data_config")
    if isinstance(model, Mapping) and isinstance(data, Mapping):
        model_args, targets = model.get("model_args"), data.get("targets")
        if "backbone" in model and isinstance(targets, Mapping):
            selection = ModelSelection.model_validate(model)
            blocks["data_config"] = DataConfig.model_validate(data)
            blocks["sampler_config"] = SamplerConfig.model_validate(
                blocks.get("sampler_config")
            )
            blocks["model_config"] = selection.for_data(
                blocks["data_config"], blocks["sampler_config"]
            )
        elif isinstance(model_args, Mapping) and isinstance(targets, Mapping):
            tasks = sorted(targets)
            written = model_args.get("output_channels")
            if written is None:
                channels = {**model_args, "output_channels": tasks}
                blocks["model_config"] = {**model, "model_args": channels}
            elif not isinstance(written, list) or (
                written != tasks and sorted(map(str, written)) == tasks
            ):
                raise ValueError(
                    f"model_config.model_args.output_channels must be the names of "
                    f"data_config.targets in sorted order, {tasks}, the order of the target "
                    f"channels (or be left out); got {written!r}"
                )
    return CerberusConfig.model_validate(blocks)


def selected_stages(experiment: Mapping[str, Any]) -> list[str]:
    """The stages an experiment runs, in the order of :data:`STAGES`.

    A stage is configured when its block holds something (``model_config`` for ``train``).
    All configured stages run unless ``run.stages`` names some of them.

    Raises:
        ValueError: If ``run.stages`` names a stage that is not configured.
    """
    configured = [
        stage
        for stage in STAGES
        if experiment.get("model_config" if stage == "train" else stage)
    ]
    chosen = RunConfig.model_validate(experiment.get("run", {})).stages
    if chosen is None:
        return configured
    missing = [stage for stage in chosen if stage not in configured]
    if missing:
        raise ValueError(
            f"run.stages names {missing}, but the configured stages are {configured}"
        )
    left_out = [stage for stage in configured if stage not in chosen]
    if left_out:
        logger.info("Configured but not selected by run.stages: %s", left_out)
    return [stage for stage in configured if stage in chosen]


# ---------------------------------------------------------------------- steps, checked early
#: What :func:`check_steps` says of a step whose tool does not expose its parser.
NOT_CHECKED = "its tool has no build_parser(), so its flags are checked when it runs"
# Run in a child interpreter: importing a tool can start thread pools and set environment
# variables, and the process that checks the steps is the one that trains next.
_CHECK_IN_CHILD = (
    "from cerberus.experiment import _check_steps_from_stdin as check; check()"
)


def _parser_verdict(script: Path, arguments: Sequence[str], index: int) -> str | None:
    """``None`` when the parser of ``script`` accepts ``arguments``; else what is wrong."""
    # A script finds the modules next to it, as it does when it runs.
    directory = str(script.parent)
    if directory not in sys.path:
        sys.path.insert(0, directory)
    name = f"_cerberus_step_{index}"
    spec = importlib.util.spec_from_file_location(name, script)
    if spec is None or spec.loader is None:
        return f"{script} cannot be imported"
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up while it is executed
    try:
        spec.loader.exec_module(module)
    except Exception as error:  # the tool would fail the same way when its step runs
        return f"{script.name} cannot be imported: {type(error).__name__}: {error}"
    build = getattr(module, "build_parser", None)
    if build is None:
        return NOT_CHECKED
    said = io.StringIO()
    try:
        parser = build()
        parser.prog = script.name
        with contextlib.redirect_stderr(said), contextlib.redirect_stdout(said):
            parser.parse_args(list(arguments))
    except SystemExit as exit_:
        if exit_.code in (0, None):  # --help and --version print and leave
            return None
        # argparse prints the usage, then "<prog>: error: <message>".
        return said.getvalue().rsplit(": error: ", 1)[-1].strip() or "refused"
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    return None


def _check_steps_from_stdin() -> None:
    """The child side of :func:`check_steps`: jobs as JSON in, verdicts as one JSON line out."""
    jobs = json.load(sys.stdin)
    out = sys.stdout
    # A tool may print while it is imported; the verdicts are the last line of the output.
    with contextlib.redirect_stdout(sys.stderr):
        verdicts = [
            _parser_verdict(Path(script), arguments, index)
            for index, (script, arguments) in enumerate(jobs)
        ]
    out.write("\n" + json.dumps(verdicts) + "\n")


def check_steps(
    steps: Mapping[str, tuple[Path, Sequence[str]]],
) -> tuple[dict[str, str], list[str]]:
    """Parse the arguments of every step with the parser of its tool, running nothing.

    A tool that keeps the tool contract (``docs/experiment_components.md``) exposes its parser
    as ``build_parser()``, which opens no file. So a misspelled flag, a value that is not one
    of the choices, a missing required flag and a refused combination of flags are found
    before the first stage starts, and not when the step runs, after training.

    The parsers run together in one child interpreter, so importing the tools changes
    nothing in this process. A tool that cannot be imported there (a dependency that is not
    installed) would fail the same way when its step runs, and is a problem here.

    Args:
        steps: For each step, by a label for messages: the script of its tool and its
            arguments (:func:`step_arguments`).

    Returns:
        The problems, by label, and the labels of the steps that could not be checked: those
        whose tool is not a Python script or has no ``build_parser()``.

    Raises:
        RuntimeError: If the child interpreter itself fails.
    """
    unchecked = [
        label for label, (script, _) in steps.items() if script.suffix != ".py"
    ]
    labels = [label for label in steps if label not in unchecked]
    if not labels:
        return {}, unchecked
    jobs = [[str(steps[label][0]), list(steps[label][1])] for label in labels]
    child = subprocess.run(
        [sys.executable, "-c", _CHECK_IN_CHILD],
        input=json.dumps(jobs),
        capture_output=True,
        text=True,
    )
    lines = child.stdout.strip().splitlines()
    if child.returncode or not lines:
        raise RuntimeError(
            f"The steps could not be checked (exit status {child.returncode}):\n"
            f"{child.stderr.strip()}"
        )
    problems: dict[str, str] = {}
    for label, verdict in zip(labels, json.loads(lines[-1]), strict=True):
        if verdict == NOT_CHECKED:
            unchecked.append(label)
        elif verdict is not None:
            problems[label] = verdict
    logger.debug("Checked %d step(s): %d problem(s)", len(labels), len(problems))
    return problems, unchecked
