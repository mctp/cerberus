"""Contrast bases: named linear readouts over a model's task outputs.

A multi-task model predicts ``T`` values per locus (one per task, e.g. one log count per cell
type). A :class:`ContrastBasis` names ``K`` directions over those tasks and holds their
``(K, T)`` weight matrix; row ``k`` is read out as ``sum_t weights[k, t] * values[..., t]``.
The same object can define a loss axis, a metric and an attribution target, so all three refer
to the same contrast.

Constructors:

- :meth:`ContrastBasis.absolute`: one row per task (identity).
- :meth:`ContrastBasis.one_vs_rest`: each task minus the mean of the others.
- :meth:`ContrastBasis.pairwise`: differences between pairs of tasks.
- :meth:`ContrastBasis.lineage`: a shared (mean) row plus one balance per split of a task tree.
- :meth:`ContrastBasis.pca`: principal directions fitted on a ``(N, T)`` target matrix.
- :meth:`ContrastBasis.from_rows`: any user-given rows.
- :meth:`ContrastBasis.from_name`: the basis a configuration or a command line names, by its
  kind (``absolute``, ``one_vs_rest``, ``pairwise``) or by the file a basis was saved to.

``K`` need not equal ``T``. A basis used to reweight a loss should be orthonormal
(:meth:`ContrastBasis.is_orthonormal`): the lineage basis of a sequential binary partition and the
full PCA basis are; one-vs-rest and pairwise rows are not.

Example::

    basis = ContrastBasis.lineage(cells, [("lymphoid_vs_myeloid", lymphoid, myeloid), ...])
    coordinates = basis.project(log_counts)          # (B, T) -> (B, K), numpy or torch
    weights = basis.row("lymphoid_vs_myeloid")       # (T,) attribution weights
    basis.save("contrast_basis.json")                # a fitted basis travels with the run
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path
from typing import Any

import numpy as np
import torch

KINDS = ("absolute", "one_vs_rest", "pairwise", "lineage", "pca", "custom")


def _task_names(tasks: Sequence[str] | int) -> tuple[str, ...]:
    if isinstance(tasks, int):
        if tasks < 1:
            raise ValueError(f"Need at least one task, got {tasks}")
        return tuple(str(i) for i in range(tasks))
    names = tuple(str(t) for t in tasks)
    if not names:
        raise ValueError("Need at least one task")
    if len(set(names)) != len(names):
        raise ValueError(f"Task names must be unique, got {names}")
    return names


def one_vs_rest_exact[A: (np.ndarray, torch.Tensor)](values: A, axis: int = -1) -> A:
    """``values[t] - mean(values[others])`` along ``axis``, computed without a weight matrix.

    This is the arithmetic of the original ``cerberus.layers.one_vs_rest_contrast`` and is kept
    so that the one-vs-rest projection is bit-identical to it.
    """
    n = values.shape[axis]
    if n < 2:
        raise ValueError("one-vs-rest needs at least two tasks")
    if isinstance(values, torch.Tensor):
        total = values.sum(dim=axis, keepdim=True)
    else:
        total = values.sum(axis=axis, keepdims=True)
    return values - (total - values) / (n - 1)  # type: ignore[return-value]


@dataclass(frozen=True, eq=False)
class ContrastBasis:
    """``K`` named linear readouts over ``T`` named tasks.

    Args:
        tasks: Task names, in the order of the model's output channels.
        names: One name per row.
        weights: ``(K, T)`` weight matrix. Stored as a read-only float64 copy.
        kind: Which constructor made the basis (``"custom"`` for user rows).
        info: Constructor details worth saving with the basis (e.g. PCA explained variance).
    """

    tasks: tuple[str, ...]
    names: tuple[str, ...]
    weights: np.ndarray
    kind: str = "custom"
    info: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        weights = np.array(self.weights, dtype=np.float64)
        if weights.ndim != 2:
            raise ValueError(f"weights must be (K, T), got shape {weights.shape}")
        if weights.shape != (len(self.names), len(self.tasks)):
            raise ValueError(
                f"weights shape {weights.shape} does not match "
                f"{len(self.names)} names x {len(self.tasks)} tasks"
            )
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"Row names must be unique, got {self.names}")
        if len(set(self.tasks)) != len(self.tasks):
            raise ValueError(f"Task names must be unique, got {self.tasks}")
        if not np.isfinite(weights).all():
            raise ValueError("weights must be finite")
        if self.kind not in KINDS:
            raise ValueError(f"Unknown kind {self.kind!r}; expected one of {KINDS}")
        weights.setflags(write=False)
        object.__setattr__(self, "tasks", tuple(self.tasks))
        object.__setattr__(self, "names", tuple(self.names))
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "info", dict(self.info))

    # ------------------------------------------------------------------ constructors

    @classmethod
    def absolute(cls, tasks: Sequence[str] | int) -> ContrastBasis:
        """One row per task: each task's own value."""
        names = _task_names(tasks)
        return cls(names, names, np.eye(len(names)), "absolute")

    @classmethod
    def one_vs_rest(cls, tasks: Sequence[str] | int) -> ContrastBasis:
        """One row per task: the task minus the mean of the other ``T - 1`` tasks."""
        names = _task_names(tasks)
        n = len(names)
        if n < 2:
            raise ValueError("one-vs-rest needs at least two tasks")
        weights = np.full((n, n), -1.0 / (n - 1))
        np.fill_diagonal(weights, 1.0)
        return cls(names, tuple(f"{t}_vs_rest" for t in names), weights, "one_vs_rest")

    @classmethod
    def pairwise(
        cls,
        tasks: Sequence[str] | int,
        pairs: Sequence[tuple[str, str]] | None = None,
    ) -> ContrastBasis:
        """Rows ``a - b`` for each pair; by default every unordered pair in task order."""
        names = _task_names(tasks)
        if pairs is None:
            pairs = list(combinations(names, 2))
        if not pairs:
            raise ValueError("pairwise needs at least one pair")
        index = {t: i for i, t in enumerate(names)}
        weights = np.zeros((len(pairs), len(names)))
        for k, (a, b) in enumerate(pairs):
            if a not in index or b not in index:
                raise ValueError(f"Unknown task in pair {(a, b)}; tasks are {names}")
            if a == b:
                raise ValueError(f"A pair needs two different tasks, got {(a, b)}")
            weights[k, index[a]], weights[k, index[b]] = 1.0, -1.0
        rows = tuple(f"{a}_minus_{b}" for a, b in pairs)
        return cls(
            names, rows, weights, "pairwise", {"pairs": [list(p) for p in pairs]}
        )

    @classmethod
    def lineage(
        cls,
        tasks: Sequence[str],
        splits: Sequence[tuple[str, Sequence[str], Sequence[str]]],
        shared: bool = True,
    ) -> ContrastBasis:
        """A shared row plus one unit-norm balance per split of a task tree.

        Each split ``(name, left, right)`` gives the isometric log-ratio balance
        ``sqrt(r*s/(r+s)) * (mean(left) - mean(right))`` with ``r = len(left)``,
        ``s = len(right)``. The shared row is ``1/sqrt(T)`` for every task. When the splits are a
        sequential binary partition of all tasks (every split divides one group of the previous
        level in two), the ``T`` rows are orthonormal.
        """
        names = _task_names(tasks)
        index = {t: i for i, t in enumerate(names)}
        rows, row_names = [], []
        if shared:
            rows.append(np.full(len(names), 1.0 / math.sqrt(len(names))))
            row_names.append("shared")
        for split_name, left, right in splits:
            left, right = tuple(left), tuple(right)
            if not left or not right:
                raise ValueError(f"Split {split_name!r} needs tasks on both sides")
            unknown = [t for t in left + right if t not in index]
            if unknown:
                raise ValueError(f"Split {split_name!r} names unknown tasks {unknown}")
            if set(left) & set(right) or len(set(left + right)) != len(left + right):
                raise ValueError(f"Split {split_name!r} repeats a task")
            r, s = len(left), len(right)
            vector = np.zeros(len(names))
            for t in left:
                vector[index[t]] = math.sqrt(s / (r * (r + s)))
            for t in right:
                vector[index[t]] = -math.sqrt(r / (s * (r + s)))
            rows.append(vector)
            row_names.append(str(split_name))
        if not rows:
            raise ValueError("lineage needs a shared row or at least one split")
        spec = [[str(n), list(lft), list(rgt)] for n, lft, rgt in splits]
        return cls(
            names,
            tuple(row_names),
            np.stack(rows),
            "lineage",
            {"splits": spec, "shared": shared},
        )

    @classmethod
    def pca(
        cls,
        tasks: Sequence[str],
        values: np.ndarray,
        n_components: int | None = None,
    ) -> ContrastBasis:
        """Principal directions of a ``(N, T)`` target matrix, largest variance first.

        Columns are centered (each task's mean over loci is removed) before the SVD. Each row's
        sign is fixed so that its largest-magnitude entry is positive. Fit on training data only
        and save the basis with the run (:meth:`save`); a basis refitted on other loci is a
        different readout.
        """
        names = _task_names(tasks)
        data = np.asarray(values, dtype=np.float64)
        if data.ndim != 2 or data.shape[1] != len(names):
            raise ValueError(
                f"values must be (N, {len(names)}), got shape {data.shape}"
            )
        if data.shape[0] < 2 or not np.isfinite(data).all():
            raise ValueError("values need at least two finite rows")
        rank = len(names) if n_components is None else int(n_components)
        if not 1 <= rank <= len(names):
            raise ValueError(
                f"n_components must be in [1, {len(names)}], got {n_components}"
            )
        centered = data - data.mean(0)
        _, singular, vt = np.linalg.svd(centered, full_matrices=False)
        rows = vt[:rank]
        signs = np.sign(rows[np.arange(rank), np.abs(rows).argmax(1)])
        signs[signs == 0] = 1.0
        explained = singular**2 / np.sum(singular**2)
        info = {"explained": explained[:rank].tolist(), "n_fit": int(data.shape[0])}
        return cls(
            names,
            tuple(f"pc{i + 1}" for i in range(rank)),
            rows * signs[:, None],
            "pca",
            info,
        )

    @classmethod
    def from_rows(
        cls,
        tasks: Sequence[str],
        rows: Mapping[str, Mapping[str, float] | Sequence[float] | np.ndarray],
    ) -> ContrastBasis:
        """Rows given by name, each as ``{task: weight}`` (missing tasks are 0) or a full vector."""
        names = _task_names(tasks)
        index = {t: i for i, t in enumerate(names)}
        matrix = np.zeros((len(rows), len(names)))
        for k, (row_name, row) in enumerate(rows.items()):
            if isinstance(row, Mapping):
                unknown = [t for t in row if t not in index]
                if unknown:
                    raise ValueError(f"Row {row_name!r} names unknown tasks {unknown}")
                for t, w in row.items():
                    matrix[k, index[t]] = float(w)
            else:
                vector = np.asarray(row, dtype=np.float64)
                if vector.shape != (len(names),):
                    raise ValueError(
                        f"Row {row_name!r} needs {len(names)} weights, got {vector.shape}"
                    )
                matrix[k] = vector
        return cls(names, tuple(str(n) for n in rows), matrix, "custom")

    @classmethod
    def from_name(cls, name: str | Path, tasks: Sequence[str]) -> ContrastBasis:
        """The basis that a configuration or a command line names.

        - ``"absolute"``, ``"one_vs_rest"``: one row per task (:meth:`absolute`,
          :meth:`one_vs_rest`), named ``<task>`` and ``<task>_vs_rest``.
        - ``"pairwise"``: both orders of every pair of tasks, so that ``b_minus_a`` is a row as
          well as ``a_minus_b``.
        - Any other value: the path of a basis written by :meth:`save`. A lineage, PCA or
          custom basis is built from data that a name does not hold (splits, a fitted target
          matrix, rows), so it is built once in Python, saved, and named by its file.

        Args:
            name: One of the three kinds above, or the path of a saved basis.
            tasks: Task names in the order of the model's output channels. A saved basis must
                be over these tasks in this order: its rows are weights by position.

        Raises:
            ValueError: If ``name`` is neither a buildable kind nor a file, or a saved basis
                is over other tasks.
        """
        names = _task_names(tasks)
        if name == "absolute":
            return cls.absolute(names)
        if name == "one_vs_rest":
            return cls.one_vs_rest(names)
        if name == "pairwise":
            return cls.pairwise(names, list(permutations(names, 2)))
        if name in KINDS:
            raise ValueError(
                f"A {name} basis is not built from its name: build it in Python, save it "
                f"with ContrastBasis.save and name the file"
            )
        path = Path(name)
        if not path.is_file():
            raise ValueError(
                f"Unknown basis {str(name)!r}: expected absolute, one_vs_rest, pairwise or "
                f"the path of a basis saved with ContrastBasis.save"
            )
        basis = cls.load(path)
        if basis.tasks != names:
            raise ValueError(
                f"The basis in {path} is over the tasks {basis.tasks}; the tasks here are "
                f"{names}. Its rows are weights by position, so the two must be equal"
            )
        return basis

    # ------------------------------------------------------------------ use

    @property
    def n_tasks(self) -> int:
        return len(self.tasks)

    @property
    def n_rows(self) -> int:
        return len(self.names)

    def row(self, name: str) -> np.ndarray:
        """The ``(T,)`` weights of one named row."""
        if name not in self.names:
            raise KeyError(f"No row {name!r}; rows are {self.names}")
        return self.weights[self.names.index(name)].copy()

    def subset(self, names: Sequence[str]) -> ContrastBasis:
        """A basis with only the named rows, in the given order."""
        missing = [n for n in names if n not in self.names]
        if missing:
            raise KeyError(f"No rows {missing}; rows are {self.names}")
        picked = self.weights[[self.names.index(n) for n in names]]
        return ContrastBasis(
            self.tasks, tuple(names), picked, "custom", {"subset_of": self.kind}
        )

    def is_orthonormal(self, atol: float = 1e-8) -> bool:
        """Rows have unit norm and are mutually orthogonal."""
        gram = self.weights @ self.weights.T
        return bool(np.allclose(gram, np.eye(self.n_rows), atol=atol))

    def project[A: (np.ndarray, torch.Tensor)](self, values: A, axis: int = -1) -> A:
        """Read out every row: ``values`` with ``T`` entries on ``axis`` -> ``K`` entries there.

        Works on numpy arrays and torch tensors (differentiable; dtype and device are kept for
        floating inputs). Absolute, one-vs-rest and pairwise bases are computed by indexing and
        subtraction, so they are exact; other bases use a matrix product.
        """
        if values.shape[axis] != self.n_tasks:
            raise ValueError(
                f"values have {values.shape[axis]} entries on axis {axis}, basis has {self.n_tasks} tasks"
            )
        is_torch = isinstance(values, torch.Tensor)
        moved = values.movedim(axis, -1) if is_torch else np.moveaxis(values, axis, -1)
        out = self._project_last(moved)
        return out.movedim(-1, axis) if is_torch else np.moveaxis(out, -1, axis)  # type: ignore[return-value]

    def project_log[A: (np.ndarray, torch.Tensor)](
        self, values: A, axis: int = -1
    ) -> A:
        """``project(log(values))`` for positive ``values``, e.g. counts plus a pseudocount.

        A pairwise basis returns the log of the ratio, ``log(values[a] / values[b])``, which
        rounds once where the difference of two logs rounds twice. Other bases project the logs.
        """
        if self.kind != "pairwise":
            if isinstance(values, torch.Tensor):
                return self.project(torch.log(values), axis)
            return self.project(np.log(values), axis)
        if values.shape[axis] != self.n_tasks:
            raise ValueError(
                f"values have {values.shape[axis]} entries on axis {axis}, basis has {self.n_tasks} tasks"
            )
        a, b = self._pair_indices()
        if isinstance(values, torch.Tensor):
            moved = values.movedim(axis, -1)
            return torch.log(moved[..., a] / moved[..., b]).movedim(-1, axis)
        moved = np.moveaxis(values, axis, -1)
        return np.moveaxis(np.log(moved[..., a] / moved[..., b]), -1, axis)

    def _pair_indices(self) -> tuple[list[int], list[int]]:
        pairs = self.info["pairs"]
        return (
            [self.tasks.index(p[0]) for p in pairs],
            [self.tasks.index(p[1]) for p in pairs],
        )

    def _project_last[A: (np.ndarray, torch.Tensor)](self, values: A) -> A:
        if self.kind == "absolute":
            return values.clone() if isinstance(values, torch.Tensor) else values.copy()  # type: ignore[return-value]
        if self.kind == "one_vs_rest":
            return one_vs_rest_exact(values, axis=-1)
        if self.kind == "pairwise":
            a, b = self._pair_indices()
            return values[..., a] - values[..., b]  # type: ignore[return-value]
        if isinstance(values, torch.Tensor):
            dtype = values.dtype if values.is_floating_point() else torch.float64
            weights = torch.as_tensor(
                self.weights.copy(), dtype=dtype, device=values.device
            )
            return values.to(dtype) @ weights.T  # type: ignore[return-value]
        dtype = values.dtype if np.issubdtype(values.dtype, np.floating) else np.float64
        return values.astype(dtype, copy=False) @ self.weights.T.astype(dtype)  # type: ignore[return-value]

    # ------------------------------------------------------------------ persistence

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "cerberus.contrast_basis/0",
            "kind": self.kind,
            "tasks": list(self.tasks),
            "names": list(self.names),
            "weights": self.weights.tolist(),
            "info": dict(self.info),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ContrastBasis:
        if data.get("schema") != "cerberus.contrast_basis/0":
            raise ValueError(
                f"Not a contrast basis record: schema={data.get('schema')!r}"
            )
        return cls(
            tuple(data["tasks"]),
            tuple(data["names"]),
            np.asarray(data["weights"], dtype=np.float64),
            data["kind"],
            data.get("info", {}),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> ContrastBasis:
        return cls.from_dict(json.loads(Path(path).read_text()))


@lru_cache(maxsize=64)
def standard_basis(kind: str, n_tasks: int) -> ContrastBasis:
    """Cached absolute or one-vs-rest basis over ``n_tasks`` unnamed tasks."""
    if kind == "absolute":
        return ContrastBasis.absolute(n_tasks)
    if kind == "one_vs_rest":
        return ContrastBasis.one_vs_rest(n_tasks)
    raise ValueError(
        f"standard_basis supports 'absolute' and 'one_vs_rest', got {kind!r}"
    )


@lru_cache(maxsize=256)
def pair_basis(n_tasks: int, minus: int, plus: int) -> ContrastBasis:
    """Cached one-row pairwise basis ``values[plus] - values[minus]`` over ``n_tasks`` unnamed tasks.

    This is the delta between two conditions by channel index, as used by
    :class:`cerberus.loss.DifferentialCountLoss` (``cond_a_idx`` is ``minus``, ``cond_b_idx`` is
    ``plus``) and the ``delta_*`` reductions of :class:`cerberus.interpret.AttributionTarget`.
    """
    for name, index in (("minus", minus), ("plus", plus)):
        if not 0 <= index < n_tasks:
            raise ValueError(f"{name}={index} is out of range for {n_tasks} tasks")
    return ContrastBasis.pairwise(n_tasks, [(str(plus), str(minus))])
