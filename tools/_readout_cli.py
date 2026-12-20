"""The flags that name a readout, shared by the tools that read one from a trained model.

A readout is a :class:`~cerberus.quantity.Quantity` (the value read per task) and a row of a
:class:`~cerberus.contrast.ContrastBasis` (how the tasks are combined). Every tool that
attributes, edits or scores a readout names it with the same flags, ``--quantity``,
``--branch``, ``--basis`` and ``--basis-row`` (:func:`add_readout_arguments`), and builds it
with the same functions (:func:`named_quantity`, :func:`named_row`, and
:func:`named_readout` for the two as one module), so a step of a configuration writes one
readout for all of them. A tool that scores every row of its bases takes the two halves
apart (:func:`add_quantity_arguments`, :func:`add_basis_arguments`).
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import torch

from cerberus import ContrastBasis
from cerberus.interpret import WeightedReadout
from cerberus.quantity import BRANCHES, OUTPUTS, Quantity

logger = logging.getLogger(__name__)


def add_quantity_arguments(
    parser: argparse.ArgumentParser,
    *,
    outputs: Sequence[str] = OUTPUTS,
    default_quantity: str | None = "log_counts",
    default_branch: str | None = None,
    window: bool = True,
    note: str = "",
) -> None:
    """The flags that name a quantity: ``--quantity``, ``--branch``, and the window of
    output bins of a ``*_window_sum`` quantity.

    Args:
        parser: The parser of the tool.
        outputs: The quantities the tool can read. Default: every one.
        default_quantity: Default of ``--quantity``. ``None`` for a tool that also names
            its readout another way.
        default_branch: Default of ``--branch``. ``None``: the accessibility branch of a
            model that has one, which is what an attribution reads.
        window: Add ``--window-start`` and ``--window-end``. False for a tool that defines
            them itself, or whose quantities take no window.
        note: Put before the help of ``--quantity``.
    """
    parser.add_argument(
        "--quantity",
        choices=tuple(outputs),
        default=default_quantity,
        help=(
            f"{note}The value read per task (cerberus.quantity.Quantity)."
            + (" A window of output bins is --window-start and --window-end." * window)
            + ("" if default_quantity is None else f" Default: {default_quantity}.")
        ),
    )
    parser.add_argument(
        "--branch",
        choices=BRANCHES,
        default=default_branch,
        help=(
            "The branch that is read. total is the model's output; accessibility is a "
            "bias-factorized model's accessibility branch, without the Tn5 bias. Default: "
            + (
                "accessibility when the model has that branch."
                if default_branch is None
                else f"{default_branch}."
            )
        ),
    )
    if window:
        parser.add_argument(
            "--window-start",
            type=int,
            default=None,
            help="First output bin of a *_window_sum quantity. Default: the first bin.",
        )
        parser.add_argument(
            "--window-end",
            type=int,
            default=None,
            help="End (exclusive) of that window. Default: after the last bin.",
        )


def add_basis_arguments(
    parser: argparse.ArgumentParser,
    *,
    rows: bool = True,
    several: bool = False,
    kinds: Sequence[str] | None = None,
) -> None:
    """The flags that name how the tasks are combined: ``--basis`` and ``--basis-row``.

    Args:
        parser: The parser of the tool.
        rows: Add ``--basis-row``. False for a tool that reads every row of its basis.
        several: ``--basis`` takes one basis or more. For a tool that reads every row of
            every basis it is given, and chooses its default when none is.
        kinds: The bases a tool with ``several`` can read, when it cannot read every one.
            Default: the three built from the task names, and any saved basis.
    """
    if several:
        parser.add_argument(
            "--basis",
            type=str,
            nargs="+",
            choices=None if kinds is None else tuple(kinds),
            default=None,
            help=(
                "How the tasks are combined (cerberus.contrast.ContrastBasis), one basis "
                "or several"
                + (
                    ": absolute, one_vs_rest, pairwise, or the path of a basis saved "
                    "with ContrastBasis.save (lineage, PCA, custom rows)."
                    if kinds is None
                    else f". Default: {' '.join(kinds)}."
                )
            ),
        )
    else:
        parser.add_argument(
            "--basis",
            type=str,
            default=None,
            help=(
                "How the tasks are combined (cerberus.contrast.ContrastBasis). absolute "
                "(default), one_vs_rest, pairwise, or the path of a basis saved with "
                "ContrastBasis.save (lineage, PCA, custom rows)."
            ),
        )
    if rows:
        parser.add_argument(
            "--basis-row",
            type=str,
            default=None,
            help=(
                "The row of the basis that is read, by name. Tasks are the names of "
                "data_config.targets: <task> (absolute), <task>_vs_rest (one_vs_rest), "
                "<a>_minus_<b> (pairwise), or a row name of a saved basis. Not needed "
                "for a basis with one row."
            ),
        )


def add_readout_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_quantity: str | None = "log_counts",
    window: bool = True,
    note: str = "",
) -> None:
    """The flags that name one readout by its parts: a quantity
    (:func:`add_quantity_arguments`) and one row of a basis (:func:`add_basis_arguments`)."""
    add_quantity_arguments(
        parser, default_quantity=default_quantity, window=window, note=note
    )
    add_basis_arguments(parser)


#: What integrates the gradients of expected integrated gradients.
IG_ENGINES = ("auto", "captum", "backend")


def add_expected_ig_arguments(
    parser: argparse.ArgumentParser,
    *,
    steps: int,
    references: int = 25,
    group: str = "expected integrated gradients",
) -> None:
    """The settings of expected integrated gradients: ``--n-references``, ``--ig-steps``
    and ``--ig-engine``.

    Every tool that integrates gradients takes them under these spellings; the number of
    steps differs between tools (the panel integrates finely, the check integrates at the
    setting it checks), so each gives its own default.

    Args:
        parser: The parser of the tool.
        steps: Default of ``--ig-steps``.
        references: Default of ``--n-references``.
        group: Argument group to put them in; ``""`` adds them to the parser itself.
    """
    target = parser.add_argument_group(group) if group else parser
    target.add_argument(
        "--n-references",
        type=int,
        default=references,
        help=f"Shuffled references per sequence (default: {references}). Each one is "
        "seeded by --seed plus the index of the sequence, so a rerun on the same split "
        "and seed draws the same ones.",
    )
    target.add_argument(
        "--ig-steps",
        type=int,
        default=steps,
        help=f"Integration steps per reference (default: {steps}).",
    )
    target.add_argument(
        "--ig-engine",
        choices=IG_ENGINES,
        default="auto",
        help="What integrates the gradients: captum, the readout's own gradients, or "
        "auto (Captum when it is installed). Default: auto.",
    )


def named_quantity(
    args: argparse.Namespace, model: torch.nn.Module, n_bins: int
) -> Quantity:
    """The :class:`~cerberus.quantity.Quantity` that ``--quantity``, ``--branch`` and the
    window flags name. The branch defaults to the accessibility branch of a model that has
    one, so the same step is valid with and without a bias branch.

    Args:
        args: The parsed command line.
        model: The trained model.
        n_bins: Output bins of the model, to complete a window given by one of its ends.
    """
    has_branch = getattr(model, "accessibility_model", None) is not None
    branch = args.branch or ("accessibility" if has_branch else "total")
    # A tool whose quantities take no window has no window flags.
    start, end = getattr(args, "window_start", None), getattr(args, "window_end", None)
    window = None
    if start is not None or end is not None:
        window = (start or 0, n_bins if end is None else end)
    return Quantity(args.quantity, branch=branch, window=window)


def named_row(
    args: argparse.Namespace, tasks: Sequence[str]
) -> tuple[ContrastBasis, str]:
    """The basis that ``--basis`` names, and the row of it that ``--basis-row`` names.

    Args:
        args: The parsed command line.
        tasks: Task names in the order of the model's output channels.

    Raises:
        ValueError: If the basis has several rows and none is named, or the named row is
            not one of them.
    """
    basis = ContrastBasis.from_name(args.basis or "absolute", tasks)
    row = args.basis_row
    if row is None:
        if len(basis.names) != 1:
            raise ValueError(
                f"--basis-row is needed: the {basis.kind} basis has the rows {basis.names}"
            )
        row = basis.names[0]
    elif row not in basis.names:
        raise ValueError(
            f"--basis-row {row!r} is not a row of the {basis.kind} basis; its rows are "
            f"{basis.names}"
        )
    return basis, row


class NamedReadout(NamedTuple):
    """What the readout flags of a command line name.

    Attributes:
        target: Maps sequences ``(B, 4, L)`` to one scalar each ``(B,)``: the readout, with
            the row of the basis as its weights. This is what an estimator attributes.
        readout: The same without the weights, ``(B, 4, L)`` to ``(B, T)``. An estimator of
            :mod:`cerberus.interpret` takes this and ``weights`` apart.
        weights: ``(T,)``, the row of the basis.
        attributed: The module whose layers the scalar runs through: the accessibility
            branch of a bias-factorized model, or the whole model.
        record: The ``score_config.readout`` record of the run (:mod:`cerberus.components`).
    """

    target: torch.nn.Module
    readout: torch.nn.Module
    weights: np.ndarray
    attributed: torch.nn.Module
    record: dict[str, Any]


def named_readout(
    args: argparse.Namespace,
    model: torch.nn.Module,
    tasks: Sequence[str],
    n_bins: int,
) -> NamedReadout:
    """The readout that ``--quantity``, ``--branch``, ``--basis`` and ``--basis-row`` name.

    Args:
        args: The parsed command line.
        model: The trained model.
        tasks: Task names in the order of the model's output channels: the sorted names
            of ``data_config.targets``.
        n_bins: Output bins of the model, to complete a window given by one of its ends.
    """
    quantity = named_quantity(args, model, n_bins)
    basis, row = named_row(args, tasks)
    readout = quantity.readout(model)
    weights = basis.row(row)
    attributed = (
        model
        if quantity.branch == "total"
        else getattr(model, "accessibility_model", None)
    )
    assert attributed is not None  # Quantity.readout refused the branch otherwise
    record = {"quantity": quantity.to_dict(), "basis": {"kind": basis.kind, "row": row}}
    logger.info("Readout: %s", record)
    return NamedReadout(
        WeightedReadout(readout, weights), readout, weights, attributed, record
    )
