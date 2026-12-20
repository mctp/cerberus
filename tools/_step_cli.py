"""Command-line pieces shared by the tools that run as steps of an experiment.

A tool in this directory is a step of ``tools/run_experiment.py`` when it keeps the tool
contract (``docs/experiment_components.md``, "The tool contract"):

- ``build_parser()`` returns the parser of the tool. It opens no file and loads no model, so
  the entry parses every step of a configuration with it before the first stage starts.
- ``main(argv=None)`` runs the tool on those arguments.

This module holds what several tools would otherwise each write: a parser that also checks
flags against each other (:class:`StepParser`), the run directory under one spelling
(:func:`add_run_dir_argument`) and the result file (:func:`write_record`). It imports the
standard library only, so a tool that plots or converts files stays light. The flags that
name a readout are in ``_readout_cli``. A tool imports both as sibling modules, like
``_fold_cli``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: A check of a parsed command line: the namespace, and the destinations of the flags that
#: were written on it. It raises ``ValueError`` to refuse the command line, and may complete
#: the namespace.
Check = Callable[[argparse.Namespace, frozenset[str]], None]

# Actions that store one value. Only for these can "written on the command line" be told
# from "left at its default" by parsing into a marked namespace (see StepParser._written).
_STORING = (
    argparse._StoreAction,
    argparse._StoreConstAction,
    argparse.BooleanOptionalAction,
)


class StepParser(argparse.ArgumentParser):
    """An ``ArgumentParser`` that also checks the flags against each other.

    argparse checks one flag at a time. A check added with :meth:`add_check` sees the whole
    parsed command line, so a combination that cannot run is refused by ``parse_args``: when
    the tool starts, and when ``tools/run_experiment.py`` checks the steps of a configuration
    before its first stage.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._checks: list[Check] = []

    def add_check(self, check: Check) -> None:
        """Run ``check(args, written)`` after every successful parse.

        ``written`` holds the destinations of the single-value flags that the command line
        gives, so a check can tell a flag that was written from one left at its default.
        A ``ValueError`` raised by the check becomes the parser's error message.
        """
        self._checks.append(check)

    def parse_args(self, args=None, namespace=None):  # type: ignore[override]
        parsed = super().parse_args(args, namespace)
        if self._checks:
            written = self._written(args)
            for check in self._checks:
                try:
                    check(parsed, written)
                except ValueError as error:
                    self.error(str(error))
        return parsed

    def _written(self, args: Sequence[str] | None) -> frozenset[str]:
        # argparse fills in a default only where the namespace has no value yet, so a
        # destination that the command line does not give still holds the marker.
        marker = object()
        destinations = {
            action.dest
            for action in self._actions
            if action.option_strings and isinstance(action, _STORING)
        }
        probe = super().parse_args(
            args, argparse.Namespace(**dict.fromkeys(destinations, marker))
        )
        return frozenset(
            dest for dest in destinations if getattr(probe, dest) is not marker
        )


def add_run_dir_argument(
    parser: StepParser, positional: str, help: str, *, default: Path | None = None
) -> None:
    """The run directory as ``--run-dir``, and as the first argument where a tool had it so.

    ``--run-dir`` is the spelling every step tool shares, so a step of a configuration
    writes ``run-dir: ${run.dir}`` whatever its tool. The command line gives the directory
    once, either way; the tool reads it from ``args.run_dir`` or ``args.<positional>``.

    Args:
        parser: The parser of the tool.
        positional: The name the first argument has in the tool's usage.
        help: What the directory holds.
        default: The directory of a tool that also runs without one. Without a default, a
            command line that gives no directory is refused.
    """
    # Each spelling has a destination of its own: with a shared one, argparse writes the
    # default of the first argument over the value of the flag.
    parser.add_argument(
        "_run_dir_first",
        metavar=positional,
        type=Path,
        nargs="?",
        default=None,
        help=f"{help} Or --run-dir.",
    )
    parser.add_argument(
        "--run-dir",
        dest="_run_dir_flag",
        metavar="DIR",
        type=Path,
        default=None,
        help=help,
    )

    def check(args: argparse.Namespace, written: frozenset[str]) -> None:
        given = [
            value
            for value in (args._run_dir_first, args._run_dir_flag)
            if value is not None
        ]
        if len(given) > 1 or (not given and default is None):
            raise ValueError(
                "give the run directory once: --run-dir DIR, or as the first argument"
            )
        args.run_dir = given[0] if given else default
        setattr(args, positional, args.run_dir)

    parser.add_check(check)


def _finite(value: Any) -> Any:
    """``value`` as JSON can hold it: a scalar of an array library as a plain number, and
    every float that is not finite (NaN, infinity) as ``None``."""
    if isinstance(value, dict):
        return {str(key): _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    if not isinstance(value, (str, bytes)) and hasattr(value, "item"):
        value = value.item()  # a NumPy scalar or a tensor with one element
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_record(path: Path, record: dict[str, Any]) -> None:
    """Write the result of a tool as JSON, whole or not at all.

    The directory is created. The file is written next to its place and then moved there,
    so a step that is interrupted leaves no half-written result for the next step to read.
    A value that is not finite is written as ``null``: ``NaN`` is not JSON.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    partial.write_text(json.dumps(_finite(record), indent=2, allow_nan=False) + "\n")
    os.replace(partial, path)
    logger.info("Wrote %s", path)
