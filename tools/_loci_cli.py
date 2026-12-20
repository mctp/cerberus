"""The loci a tool reads from a trained run, shared by the tools that score single sequences.

An edit panel and an attribution check run a model on a set of sequences from the held-out
regions of a run. The tools that do so name the set with the same flags
(:func:`add_loci_arguments`) and draw it with the same functions, so two steps of a
configuration, and two runs that are compared, read the same loci:

- :func:`first_loci`: the first regions of a loader, in its order. These are the regions an
  attribution step with the same split and seed attributes.
- :func:`specific_loci`: for each task, the regions most specific to it by the *observed*
  one-vs-rest log-count contrast. The choice uses no model, so every run trained on the same
  data gets the same loci.
- :func:`listed_loci`: the loci of a table, each with the task it is specific to.

A locus is a peak of the run's sampler whose sequence has no undefined base: an edit of an
undefined base has no meaning.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import logging
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cerberus import ContrastBasis
from cerberus.interval import Interval
from cerberus.quantity import observed_counts
from cerberus.samplers import PEAK_INTERVAL_SOURCES, owning_fold

logger = logging.getLogger(__name__)

#: Width of the genomic blocks that are resampled together in a bootstrap interval.
BLOCK_SIZE = 1_000_000


@dataclass(frozen=True)
class Locus:
    """One sequence of a run, and the task it is specific to.

    Attributes:
        name: The region, ``chrom:start-end``.
        x: One-hot DNA ``(4, L)``, the input of the model.
        task: The task the locus is specific to, or ``None``.
        contrast: The observed one-vs-rest log-count contrast of that task, or ``None``.
    """

    name: str
    x: np.ndarray
    task: str | None = None
    contrast: float | None = None

    @property
    def block(self) -> str:
        """The 1-Mb block of the locus, ``chrom:index``.

        The name is split at its last colon, so a contig whose own name holds one
        (``HLA-A*01:01:01:01``) keeps it.
        """
        chrom, _, coordinates = self.name.rpartition(":")
        return f"{chrom}:{int(coordinates.split('-')[0]) // BLOCK_SIZE}"

    def record(self) -> dict[str, Any]:
        """What every row of the locus carries: its name, its block and its task."""
        row: dict[str, Any] = {"locus": self.name, "block": self.block}
        if self.task is not None:
            row["task"] = self.task
        if self.contrast is not None:
            row["observed_contrast"] = self.contrast
        return row


def add_loci_arguments(
    parser: argparse.ArgumentParser, *, specific: bool, default: int = 50
) -> None:
    """``--n-loci``, and for a tool whose loci are specific to a task, ``--loci``.

    Args:
        parser: The parser of the tool.
        specific: The tool reads loci that are specific to one task each: ``--n-loci`` is
            then a number per task, and ``--loci`` names a table of loci instead.
        default: Default of ``--n-loci``.
    """
    if specific:
        parser.add_argument(
            "--n-loci",
            type=int,
            default=default,
            help="Loci per task: the held-out peaks most specific to the task by the "
            f"observed one-vs-rest log-count contrast (default: {default}).",
        )
        parser.add_argument(
            "--loci",
            type=Path,
            default=None,
            help="A tab-separated table of loci to read instead, with a header and the "
            "columns chrom, start, end, task. A region is read around its centre, at "
            "the input length of the model; loci outside the held-out fold are left out.",
        )
    else:
        parser.add_argument(
            "--n-loci",
            type=int,
            default=default,
            help="Loci: the first held-out peaks of the split, in the order of the run's "
            "sampler. An attribution step with the same split and seed starts with "
            f"the same regions (default: {default}).",
        )


def _name(interval: str) -> str:
    """``chrom:start-end`` of the dataset's ``chrom:start-end(strand)``."""
    return interval.split("(")[0]


def _one_hot(inputs: torch.Tensor) -> np.ndarray | None:
    """The sequence channels of one region, or ``None`` when a base is undefined."""
    x = inputs[:4].numpy().astype(np.float32)
    return x if bool((x.sum(axis=0) == 1).all()) else None


def peak_regions(
    loader: Iterable[dict[str, Any]],
) -> Iterator[tuple[str, np.ndarray, torch.Tensor]]:
    """The peaks of a loader whose sequence is fully defined.

    Yields:
        The name of the region, its one-hot sequence ``(4, L)`` and its observed tracks
        ``(T, L_out)``. Background regions are left out when the sampler labels its
        regions; a sampler that does not label them yields every region.
    """
    for batch in loader:
        sources = batch.get("interval_source") or ["unknown"] * len(batch["inputs"])
        for interval, inputs, targets, source in zip(
            batch["intervals"], batch["inputs"], batch["targets"], sources, strict=True
        ):
            if source != "unknown" and source not in PEAK_INTERVAL_SOURCES:
                continue
            x = _one_hot(inputs)
            if x is not None:
                yield _name(interval), x, targets


def first_loci(loader: Iterable[dict[str, Any]], n: int) -> list[Locus]:
    """The first ``n`` peaks of a loader, in its order."""
    loci: list[Locus] = []
    for name, x, _ in peak_regions(loader):
        if len(loci) == n:
            break
        loci.append(Locus(name, x))
    if not loci:
        raise ValueError("The split holds no peak with a fully defined sequence")
    return loci


def specific_loci(
    loader: Iterable[dict[str, Any]],
    tasks: Sequence[str],
    n: int,
    *,
    pseudocount: float,
    log1p_targets: bool = False,
) -> list[Locus]:
    """For each task, the ``n`` peaks of a loader most specific to it.

    Specificity is the observed one-vs-rest log-count contrast, ``log(count + pseudocount)``
    of the task minus its mean over the other tasks. That contrast is largest for the task
    with the most reads, and a peak is kept for it only when it has strictly more reads
    there than in every other task, so a peak that is open everywhere is left out and a task
    with fewer than ``n`` specific peaks gets fewer loci.

    Args:
        loader: The regions of a held-out fold.
        tasks: Task names in the order of the target channels.
        n: Loci per task.
        pseudocount: Pseudocount of the log-count space, in the units of the tracks.
        log1p_targets: The loader yields ``log1p`` of the tracks.

    Returns:
        The loci, task by task in the order of ``tasks``, most specific first.
    """
    if len(tasks) < 2:
        raise ValueError("A locus is specific to one task among several: one task only")
    basis = ContrastBasis.one_vs_rest(tasks)
    # Per task, a heap of the n best (contrast, -order, name) and the sequence of each name.
    # The sequences of the regions that did not make it are not kept.
    best: list[list[tuple[float, int, str]]] = [[] for _ in tasks]
    sequences: list[dict[str, np.ndarray]] = [{} for _ in tasks]
    for order, (name, x, targets) in enumerate(peak_regions(loader)):
        linear = torch.expm1(targets) if log1p_targets else targets
        counts = observed_counts(linear.float().unsqueeze(0))[0].numpy()
        contrasts = basis.project_log(counts.astype(float) + pseudocount)
        # The contrast is largest for the task with the most reads; it counts as specific
        # only when that task is ahead of every other one.
        ranked = np.argsort(counts)
        target = int(ranked[-1])
        if counts[target] <= counts[ranked[-2]]:
            continue
        # A heap of the n largest; the order of the loader breaks ties, earliest first.
        entry = (float(contrasts[target]), -order, name)
        if len(best[target]) < n:
            heapq.heappush(best[target], entry)
            sequences[target][name] = x
        elif entry > best[target][0]:
            evicted = heapq.heapreplace(best[target], entry)
            sequences[target].pop(evicted[2], None)
            sequences[target][name] = x
    loci = [
        Locus(name, kept[name], task, contrast)
        for task, heap, kept in zip(tasks, best, sequences, strict=True)
        for contrast, _, name in sorted(heap, reverse=True)
    ]
    if not loci:
        raise ValueError("No held-out peak is specific to a task")
    logger.info(
        "Loci: %s",
        {task: len(heap) for task, heap in zip(tasks, best, strict=True)},
    )
    return loci


def listed_loci(
    dataset: Any, path: Path, tasks: Sequence[str], padded_size: int, fold: int
) -> list[Locus]:
    """The loci of a table that lie in one held-out fold, with the sequence the model reads
    at each. A locus of another fold was seen in training, or belongs to the other held-out
    fold: it is left out, and the number left out is logged.

    Args:
        dataset: The held-out dataset of the run: ``get_interval`` returns the inputs of a
            region as the model reads them, without augmentation.
        path: Tab-separated table with a header and the columns ``chrom``, ``start``,
            ``end`` and ``task``.
        tasks: The tasks of the run.
        padded_size: Width of a region of the run's sampler (``sampler_config.padded_size``).
            Each locus is that width around its centre, and the dataset crops it to the
            input of the model as it does for the regions of the sampler.
        fold: Index of the held-out fold that is scored.

    Raises:
        ValueError: If a column is missing, a task is unknown, a region is listed twice, no
            locus of the table lies in the fold, or a sequence has an undefined base.
    """
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise ValueError(f"{path} holds no locus")
    missing = {"chrom", "start", "end", "task"} - set(rows[0])
    if missing:
        raise ValueError(
            f"{path} needs the columns chrom, start, end, task; missing: {sorted(missing)}"
        )
    loci: list[Locus] = []
    for row in rows:
        if row["task"] not in tasks:
            raise ValueError(
                f"{path}: {row['task']!r} is not a task of the run ({list(tasks)})"
            )
        start = (int(row["start"]) + int(row["end"])) // 2 - padded_size // 2
        end = start + padded_size
        if owning_fold(dataset.folds, row["chrom"], start, end) != fold:
            continue
        region = dataset.get_interval(Interval(row["chrom"], start, end))
        name = _name(region["intervals"])
        x = _one_hot(region["inputs"])
        if x is None:
            raise ValueError(f"{path}: the sequence of {name} has an undefined base")
        if any(locus.name == name for locus in loci):
            raise ValueError(
                f"{path}: {name} is listed twice. A locus is scored for one task, and the "
                "rows of two runs are paired by its name"
            )
        loci.append(Locus(name, x, row["task"]))
    if not loci:
        raise ValueError(f"No locus of {path} lies in the held-out fold {fold}")
    if len(loci) < len(rows):
        logger.info(
            "%s: %d of %d loci lie in fold %d; the others are left out",
            path,
            len(loci),
            len(rows),
            fold,
        )
    return loci
