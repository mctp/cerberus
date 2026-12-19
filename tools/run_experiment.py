#!/usr/bin/env python
"""Run an experiment from one configuration: preprocess, train, evaluate, interpret.

    # every stage the configuration describes
    python tools/run_experiment.py protocol.yaml recipe.yaml model.yaml interpret.yaml \\
        --set run.dir=runs/bpnet

    # one stage of a finished run
    python tools/run_experiment.py runs/bpnet/train.yaml --set run.stages=interpret

    # the same experiment with another seed
    python tools/run_experiment.py runs/bpnet/train.yaml \\
        --set seed=1 --set run.dir=runs/bpnet_seed1

Files are merged in order (mappings merge key by key, other values replace); ``--set
dotted.key=value`` then replaces single values. ``train`` calls
``cerberus.train.train_single`` (``train_multi`` with ``run.multi``); a step of any other stage
runs a tool of this directory. Before the first stage starts, the arguments of every step are
parsed by the parser of its tool, so a misspelled flag stops the run before training and not
after it. ``docs/experiment_components.md`` describes the configuration.
"""

from __future__ import annotations

import argparse
import logging
import shlex
import subprocess
import sys
from collections.abc import Mapping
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
    resolve_references,
    selected_stages,
    step_arguments,
)
from cerberus.train import resolve_folds, train_multi, train_single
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


def train(
    config: CerberusConfig,
    seed: int,
    multi: bool,
    root_dir: Path,
    settings: Mapping[str, Any],
) -> None:
    """The train stage: one fold, or every fold in turn with ``multi``.

    The seed also seeds Python, NumPy and torch, so weight initialization repeats;
    ``train_single`` on its own seeds the samplers only. With ``multi`` the seed is set once,
    before the first fold.
    """
    pl.seed_everything(seed)
    fit = train_multi if multi else train_single
    fit(
        genome_config=config.genome_config,
        data_config=config.data_config,
        sampler_config=config.sampler_config,
        model_config=config.model_config_,
        train_config=config.train_config,
        root_dir=root_dir,
        seed=seed,
        **settings,
    )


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
    settings: dict[str, Any] = {}
    unchecked: list[str] = []
    try:
        # The record keeps references (${run.dir}) as written, so it can run again elsewhere.
        record = load_experiment(args.config, args.set)
        experiment = resolve_references(record)
        run = RunConfig.model_validate(experiment.get("run", {}))
        if not run.dir:
            raise ValueError("run.dir is not set (add --set run.dir=<directory>)")
        run_dir = Path(run.dir)
        stages = selected_stages(experiment)
        if not stages:
            raise ValueError(
                "The configuration describes no stage: it has no model_config and no "
                "preprocess, evaluate or interpret block"
            )
        commands = {
            stage: {
                name: step_command(step) for name, step in experiment[stage].items()
            }
            for stage in stages
            if stage != "train"
        }
        if first_rank:
            # Each step is parsed by the parser of its own tool; nothing runs.
            problems, unchecked = check_steps(
                {
                    f"{stage}, step {name}": (Path(command[1]), command[2:])
                    for stage, steps in commands.items()
                    for name, command in steps.items()
                }
            )
            if problems:
                raise ValueError(
                    "\n".join(
                        f"{label}: {problem}" for label, problem in problems.items()
                    )
                )
        if "train" in stages:
            config = experiment_config(experiment)
            settings = train_settings(run)
            # One fold is trained, or every fold in turn with run.multi.
            fold, val_fold = resolve_folds(config.genome_config)
            if run.multi:
                fold = "*"
            elif fold == val_fold and config.genome_config.fold_args["k"] > 1:
                raise ValueError(
                    f"test_fold and val_fold are both {fold}: the checkpoint would be "
                    f"selected on the test fold. Set genome_config.fold_args.val_fold, "
                    f"or leave it out to validate on the fold after the test fold"
                )
            trained = sorted(run_dir.glob(f"fold_{fold}/model.pt"))
            # Only the first rank refuses: a rank that Lightning starts during a later fold
            # of run.multi runs this script again and finds the folds trained before it.
            if trained and first_rank:
                raise ValueError(
                    f"{trained[0]} exists: this fold is already trained. Choose another "
                    f"run.dir, or run the later stages alone, "
                    f"e.g. --set run.stages=interpret"
                )
    except (ValueError, OSError) as error:  # a pydantic.ValidationError is a ValueError
        parser.error(str(error))

    if "preprocess" in stages and config:
        logger.warning(
            "preprocess and train run in one invocation: training reads data_config as "
            "written (tracks, target_scale), not what the preprocess steps produce"
        )
    if args.dry_run:
        # The configuration as it would be recorded: references stay as written, so the
        # output can be passed back with another run.dir. The commands show them resolved.
        print(dump_experiment(record), end="")
        print(f"# stages: {', '.join(stages)}")
        for stage, steps in commands.items():
            for name, command in steps.items():
                print(f"# {stage}, step {name}: {shlex.join(command)}")
        for label in unchecked:
            print(f"# {label}: its flags are checked when it runs, not here")
        return

    logger.info("Stages: %s", ", ".join(stages))
    for label in unchecked:
        logger.info("%s: its flags are checked when it runs, not before", label)
    for position, stage in enumerate(stages):
        if stage == "train" and config is not None:
            train(config, experiment["seed"], run.multi, run_dir, settings)
        elif first_rank:
            for name, command in commands[stage].items():
                logger.info("%s, step %s: %s", stage, name, shlex.join(command))
                status = subprocess.run(command).returncode
                if status:
                    sys.exit(
                        f"{stage}, step {name} failed with exit status {status}. "
                        f"The stages and steps before it are done."
                    )
        if first_rank:
            # Written when the stage has finished. It repeats the run from this stage on.
            later = {**record["run"], "stages": stages[position:]}
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / f"{stage}.yaml").write_text(
                dump_experiment({**record, "run": later})
            )
    logger.info("Finished %s in %s", ", ".join(stages), run_dir)


if __name__ == "__main__":
    main()
