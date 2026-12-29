#!/usr/bin/env python
"""Run an experiment from one configuration: preprocess, train, evaluate, interpret.

    # Bash, after setting the input paths
    cfg=examples/configs
    python tools/run_experiment.py "$cfg"/{data,sampler,model,train,run}.yaml \\
        "$cfg/inputs/hg38.yaml" "$cfg/inputs/atac_multitask.yaml" \\
        "$cfg/interpret_tfmodisco.yaml" --set run.dir=runs/example

    # one stage of a finished run
    python tools/run_experiment.py runs/example/train.yaml --set run.stages=interpret

    # the same experiment with another seed
    python tools/run_experiment.py runs/example/train.yaml \\
        --set seed=1 --set run.dir=runs/example_seed1

Files are merged in order (mappings merge key by key, other values replace); ``--set
dotted.key=value`` then replaces single values. ``train`` calls
``cerberus.train.train_single`` (``train_multi`` with ``run.multi``); a step of any other stage
runs a tool of this directory. Before the first stage starts, the arguments of every step are
parsed by the parser of its tool, so a misspelled flag stops the run before training and not
after it. A stage that writes a configuration file of its own hands it to the stages after it
(``run.handoff``), so preprocessing and training can run in one invocation.
``docs/experiment_components.md`` describes the configuration.
"""

from __future__ import annotations

import argparse
import json
import logging
import shlex
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
from lightning_fabric.utilities.rank_zero import rank_zero_only

import cerberus
from cerberus.config import CerberusConfig
from cerberus.experiment import (
    RunConfig,
    check_steps,
    dump_experiment,
    experiment_config,
    load_experiment,
    read_experiment_files,
    resolve_references,
    selected_stages,
    step_arguments,
)
from cerberus.train import (
    check_resume_config,
    fold_pairs,
    resolve_folds,
    resume_checkpoint,
    train_multi,
    train_single,
)
from cerberus.utils import get_precision_kwargs

# Under the cerberus logger, which cerberus.setup_logging() shows; a script's own name is not.
logger = logging.getLogger("cerberus.run_experiment")

TOOLS = Path(__file__).resolve().parent
_RUNNERS = {".py": sys.executable, ".sh": "bash"}


def step_command(step: Mapping[str, Any]) -> list[str]:
    """The command line of one step: the script of its tool, then its arguments
    (:func:`cerberus.experiment.step_arguments`)."""
    arguments = step_arguments(step)
    for suffix, runner in _RUNNERS.items():
        script = TOOLS / f"{step['tool']}{suffix}"
        if script.is_file():
            return [runner, str(script), *arguments]
    tools = sorted(path.stem for path in TOOLS.glob("[!_]*") if path.suffix in _RUNNERS)
    raise ValueError(
        f"No tool named {step['tool']!r} in {TOOLS}. Tools: {', '.join(tools)}"
    )


def stage_commands(
    experiment: Mapping[str, Any], stages: Sequence[str]
) -> dict[str, dict[str, list[str]]]:
    """The command line of every step of these stages, by stage and step name."""
    return {
        stage: {name: step_command(step) for name, step in experiment[stage].items()}
        for stage in stages
        if stage != "train"
    }


def check_commands(commands: Mapping[str, Mapping[str, list[str]]]) -> list[str]:
    """Every step parsed by the parser of its tool, running nothing.

    Returns the steps that could not be checked (a tool that is not a Python script, or
    exposes no parser).

    Raises:
        ValueError: If a step would be refused by its tool.
    """
    problems, unchecked = check_steps(
        {
            f"{stage}, step {name}": (Path(command[1]), command[2:])
            for stage, steps in commands.items()
            for name, command in steps.items()
        }
    )
    if problems:
        raise ValueError(
            "\n".join(f"{label}: {problem}" for label, problem in problems.items())
        )
    return unchecked


def train_settings(run: RunConfig) -> dict[str, Any]:
    """``run.train`` as arguments of ``train_single``.

    ``precision``, ``accelerator`` and ``devices`` go through
    :func:`cerberus.utils.get_precision_kwargs`; a setting written out wins over that preset.
    """
    settings = dict(run.train)
    hardware = get_precision_kwargs(
        settings.pop("precision", "full"),
        settings.pop("accelerator", "auto"),
        settings.pop("devices", "auto"),
    )
    return {**hardware, **settings}


# Test fold, validation fold, and the specific checkpoint selected in preflight.
_PendingFold = tuple[int, int, str | None]


def _pending_folds(
    config: CerberusConfig,
    root: Path,
    multi: bool,
    seed: int,
    accumulate_grad_batches: int = 1,
) -> list[_PendingFold]:
    """Preflight every automatic resume before touching any fold."""
    genome = config.genome_config
    pairs = fold_pairs(genome.fold_args["k"]) if multi else [resolve_folds(genome)]
    pending = []
    for test, val in pairs:
        directory = root / f"fold_{test}"
        checkpoint = resume_checkpoint(directory, True)
        if checkpoint:
            version = Path(checkpoint).parents[1]
            expected = genome.model_copy(
                update={
                    "fold_args": {
                        **genome.fold_args,
                        "test_fold": test,
                        "val_fold": val,
                    }
                }
            )
            previous = check_resume_config(
                Path(checkpoint),
                config.model_copy(update={"genome_config": expected}),
                seed,
                accumulate_grad_batches=accumulate_grad_batches,
            )
            weights = directory / "model.pt"
            receipt = directory / "model.json"
            # Older runs have no version record. Only a model published after
            # the selected last.ckpt can complete that training attempt.
            if (
                weights.is_file()
                and previous.train_config.max_epochs >= config.train_config.max_epochs
                and weights.stat().st_mtime_ns >= Path(checkpoint).stat().st_mtime_ns
                and (
                    not receipt.exists()
                    or json.loads(receipt.read_text())["version"] == version.name
                )
            ):
                logger.info("Skipping completed fold %d", test)
                continue
        pending.append((test, val, checkpoint))
    return pending


def train_checks(
    experiment: Mapping[str, Any],
    run: RunConfig,
    run_dir: Path,
    first_rank: bool,
    *,
    dry_run: bool = False,
) -> tuple[CerberusConfig, list[_PendingFold] | None]:
    """What is checked of the five blocks before training: the blocks against their schemas,
    the folds, and that the fold is not already trained.

    It runs before the first stage, or, when a stage hands a configuration file to training
    (``run.handoff``), as soon as that file has been laid over, because the hand-off can
    change the blocks. What it cannot change — the ``run`` block, so the precision preset and
    the settings of ``train_settings`` — is checked before the first stage either way.

    Raises:
        ValueError: If a block or a fold index is wrong, or the fold that would be trained is
            in the run directory already.
    """
    config = experiment_config(experiment)
    # One fold is trained, or every fold in turn with run.multi.
    fold, val_fold = resolve_folds(config.genome_config)
    resume = run.train.get("resume")
    accumulation = run.train.get("accumulate_grad_batches", 1)
    pending = (
        _pending_folds(config, run_dir, run.multi, experiment["seed"], accumulation)
        if resume is True
        else None
    )
    # The public training API checks its own split. A dry run or completed
    # resume never enters it. A multi-fold resume calls train_single directly.
    if dry_run or pending == [] or (run.multi and pending is not None):
        config.data_config.validate_target_fit(
            config.genome_config, None if run.multi else (fold, val_fold)
        )
    if run.multi:
        fold = "*"
    # Only the first rank refuses: a rank that Lightning starts during a later fold
    # of run.multi runs this script again and finds the folds trained before it.
    if pending is not None:
        return config, pending
    if resume:
        if run.multi:
            raise ValueError(
                "run.multi requires a separate checkpoint per fold. Set run.train.resume=true"
            )
        path = resume_checkpoint(run_dir / f"fold_{fold}", resume)
        assert path is not None
        check_resume_config(
            Path(path), config, experiment["seed"], accumulate_grad_batches=accumulation
        )
    elif first_rank and (trained := sorted(run_dir.glob(f"fold_{fold}/model.pt"))):
        raise ValueError(
            f"{trained[0]} exists: this fold is already trained. Choose another "
            f"run.dir, run the later stages alone (e.g. --set run.stages=interpret), "
            f"or continue the run with --set run.train.resume=true"
        )
    return config, None


def lay_over(
    overrides: Sequence[str],
    handed: Sequence[str],
    before: Mapping[str, Any],
    written_after: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply just this stage’s hand-offs to the record already in memory.

    A hand-off file is read like any other file of the command line, after them and before
    the overrides, so what a stage writes reaches the stages that follow. What it may do is
    limited, because the stages before it have already run:

    - the stage wrote every file: it exists, and with ``written_after`` it is no older than
      the stage, so a file an earlier invocation left behind is not read as this one's;
    - the tasks stay as they are: when the configuration names targets, the hand-off names
      the same ones. Files merge key by key, so a target only the configuration names would
      be trained on a track the stage did not write, and a target only the hand-off names
      would be one more task than the configuration asks for;
    - ``run`` and ``seed`` stay as they were, so the stages that follow run where and as they
      were asked to.

    Args:
        overrides: Its ``--set`` overrides, applied again on top.
        handed: The hand-off files, in the order their stages ran.
        before: The record as it stands.
        written_after: The time the stage started, if the stage ran in this invocation.

    Returns:
        The record, references as written, and the resolved experiment.

    Raises:
        ValueError: If a file is missing or stale, or changes more than it may.
    """
    missing = [path for path in handed if not Path(path).is_file()]
    if missing:
        raise ValueError(
            f"the hand-off file(s) {missing} were not written; check the step that writes "
            f"them. Under a launcher that starts every rank at once (torchrun, srun), only "
            f"the first rank runs the steps: run the stage that writes them in an "
            f"invocation of its own"
        )
    if written_after is not None:
        # A second of tolerance: a file system need not keep the clock of this process.
        stale = [
            path for path in handed if Path(path).stat().st_mtime < written_after - 1.0
        ]
        if stale:
            raise ValueError(
                f"the hand-off file(s) {stale} are older than the stage that was to write "
                f"them, so they are of an earlier run; check the step that writes them"
            )
    handoff = read_experiment_files(handed)
    named = set((handoff.get("data_config") or {}).get("targets") or {})
    targets = set((before.get("data_config") or {}).get("targets") or {})
    if named and targets and targets != named:
        raise ValueError(
            f"data_config.targets names {sorted(targets)} and "
            f"{', '.join(map(str, handed))} names {sorted(named)}. Files merge key by key, "
            f"so the run would train on {sorted(targets | named)}: leave "
            f"data_config.targets out of the file that names them, or give it the names "
            f"the stage writes"
        )
    record = load_experiment(before, overrides, overlay=handoff)
    experiment = resolve_references(record)
    previous = resolve_references(before)
    for key in ("run", "seed"):
        if experiment.get(key) != previous.get(key):
            raise ValueError(f"a hand-off file cannot change {key}")
    return record, experiment


def write_record(
    run_dir: Path,
    stage: str,
    record: Mapping[str, Any],
    stages: Sequence[str],
    position: int,
    first_rank: bool,
) -> None:
    """``<run.dir>/<stage>.yaml``, written when the stage has finished: the configuration as
    it was asked for, with what the stages up to this one handed over, and ``run.stages`` set
    to this stage and the ones after it.

    A hand-off that has been laid over is dropped from ``run.handoff``, because its values
    are in the record: the file it names is not read again, and need not still be there.
    """
    if not first_rank:
        return
    run_block = dict(record.get("run") or {})
    run_block["stages"] = list(stages[position:])
    left = {
        name: files
        for name, files in (run_block.get("handoff") or {}).items()
        if name in stages[position + 1 :]
    }
    if run_block.get("handoff") is not None:
        run_block["handoff"] = left
        if not left:
            del run_block["handoff"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / f"{stage}.yaml").write_text(
        dump_experiment({**record, "run": run_block})
    )


def train(
    config: CerberusConfig,
    seed: int,
    multi: bool,
    root_dir: Path,
    settings: Mapping[str, Any],
    pending: list[_PendingFold] | None = None,
) -> None:
    """The train stage: one fold, or every fold in turn with ``multi``.

    The seed also seeds Python, NumPy and torch, so weight initialization repeats;
    ``train_single`` on its own seeds the samplers only. With ``multi`` the seed is set once,
    before the first fold.
    """
    pl.seed_everything(seed)
    kwargs = dict(
        genome_config=config.genome_config,
        data_config=config.data_config,
        sampler_config=config.sampler_config,
        model_config=config.model_config_,
        train_config=config.train_config,
        root_dir=root_dir,
        seed=seed,
        **settings,
    )
    if pending is None:
        fit = train_multi if multi else train_single
        fit(**kwargs)
    else:
        for test, val, checkpoint in pending:
            kwargs["resume"] = checkpoint or False
            train_single(test_fold=test, val_fold=val, **kwargs)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "config",
        nargs="+",
        help="Configuration file(s), YAML. Later files are laid over earlier ones.",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Replace the value at a dotted key, e.g. run.stages=train,interpret "
        "or train_config.learning_rate=1e-4. Repeatable.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check the configuration, print it and exit. The output is a configuration "
        "file; the command of every step follows as a comment, with its references "
        "resolved. The flags of every step are checked by the parser of its tool, as "
        "before a run.",
    )
    # Files and --set may come in any order.
    args = parser.parse_intermixed_args(argv)
    if args.dry_run:
        # Standard output holds the configuration only; warnings go to standard error.
        logging.basicConfig(level=logging.WARNING)
    else:
        cerberus.setup_logging()
    # Under DDP every rank runs this script; only the first one writes and runs the steps.
    first_rank = rank_zero_only.rank == 0

    # Checked before the first stage starts: the shape of the configuration, the tool and the
    # flags of every step, and for training the five blocks, the folds and the precision.
    config: CerberusConfig | None = None
    pending = None
    settings: dict[str, Any] = {}
    unchecked: list[str] = []
    try:
        # The record keeps references (${run.dir}) as written, so it can run again elsewhere.
        record = load_experiment(args.config, args.set)
        experiment = resolve_references(record)
        run = RunConfig.model_validate(experiment.get("run", {}))
        stages = selected_stages(experiment)
        # A stage that this invocation does not run has written its hand-off file already.
        early = [
            path
            for stage, files in run.handoff.items()
            if stage not in stages
            for path in files
        ]
        if early:
            record, experiment = lay_over(args.set, early, record)
            if selected_stages(experiment) != stages:
                raise ValueError(
                    "a hand-off file cannot change the stages; the files of "
                    f"{sorted(set(run.handoff) - set(stages))} name a stage of their own"
                )
        if not run.dir:
            raise ValueError("run.dir is not set (add --set run.dir=<directory>)")
        run_dir = Path(run.dir)
        if not stages:
            raise ValueError(
                "The configuration describes no stage: it has no model_config and no "
                "preprocess, evaluate or interpret block"
            )
        commands = stage_commands(experiment, stages)
        if first_rank:
            # Each step is parsed by the parser of its own tool; nothing runs.
            unchecked = check_commands(commands)
        # A hand-off before training decides what is trained, so the blocks of the training
        # stage are checked when the file that carries them has been laid over.
        handed_to_train = "train" in stages and any(
            run.handoff.get(stage) for stage in stages[: stages.index("train")]
        )
        if "train" in stages:
            settings = train_settings(run)  # run cannot change, so this never waits
            if not handed_to_train:
                config, pending = train_checks(
                    experiment, run, run_dir, first_rank, dry_run=args.dry_run
                )
    except (ValueError, OSError) as error:  # a pydantic.ValidationError is a ValueError
        parser.error(str(error))

    if (
        "preprocess" in stages
        and "train" in stages
        and not run.handoff.get("preprocess")
    ):
        logger.warning(
            "preprocess and train run in one invocation: training reads data_config as "
            "written (tracks, target_scale), not what the preprocess steps produce. Name "
            "the file the preprocess stage writes in run.handoff.preprocess"
        )
    if args.dry_run:
        # The configuration as it would be recorded: references stay as written, so the
        # output can be passed back with another run.dir. The commands show them resolved.
        print(dump_experiment(record), end="")
        print(f"# stages: {', '.join(stages)}")
        if config is not None:
            model = config.model_config_
            print(
                f"# model: {model.model_cls}  loss: {model.loss_cls}  metrics: {model.metrics_cls}"
            )
        for stage, steps in commands.items():
            for name, command in steps.items():
                print(f"# {stage}, step {name}: {shlex.join(command)}")
        for stage, files in run.handoff.items():
            when = (
                "laid over when the stage has finished"
                if stage in stages
                else "laid over already: this invocation does not run that stage"
            )
            for path in files:
                print(f"# {stage} hands over {path}: {when}")
        if handed_to_train:
            print("# train: its blocks are checked when that file has been laid over")
        for label in unchecked:
            print(f"# {label}: its flags are checked when it runs, not here")
        return

    logger.info("Stages: %s", ", ".join(stages))
    for label in unchecked:
        logger.info("%s: its flags are checked when it runs, not before", label)
    for position, stage in enumerate(stages):
        started = time.time()
        if stage == "train":
            if config is None:
                try:
                    config, pending = train_checks(experiment, run, run_dir, first_rank)
                except (ValueError, OSError) as error:
                    sys.exit(f"train: {error}")
            if pending == []:
                continue  # Keep the original train.yaml with the completed weights.
            train(config, experiment["seed"], run.multi, run_dir, settings, pending)
        elif first_rank:
            for name, command in commands[stage].items():
                logger.info("%s, step %s: %s", stage, name, shlex.join(command))
                status = subprocess.run(command).returncode
                if status:
                    sys.exit(
                        f"{stage}, step {name} failed with exit status {status}. "
                        f"The stages and steps before it are done."
                    )
        if run.handoff.get(stage):
            # What this stage wrote reaches the stages after it, and is recorded with them.
            try:
                record, experiment = lay_over(
                    args.set, run.handoff[stage], record, written_after=started
                )
                if selected_stages(experiment) != stages:
                    raise ValueError("a hand-off file cannot change the stages")
                later = stages[position + 1 :]
                commands |= stage_commands(experiment, later)
                if first_rank and later:
                    check_commands(
                        {key: commands[key] for key in later if key in commands}
                    )
            except (ValueError, OSError) as error:
                # The stage itself finished: record it before the run stops here.
                write_record(run_dir, stage, record, stages, position, first_rank)
                sys.exit(f"{stage} hand-off: {error}")
            logger.info("%s hands over %s", stage, ", ".join(run.handoff[stage]))
        write_record(run_dir, stage, record, stages, position, first_rank)
    logger.info("Finished %s in %s", ", ".join(stages), run_dir)


if __name__ == "__main__":
    main()
