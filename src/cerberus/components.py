"""Experiment components: which part of a run's design each configuration key belongs to.

A run is described by nine components. Two runs that differ in exactly one component form a
single-component comparison; runs that differ in more are confounded. This module holds the
component list, the table that maps every configuration key to its component, and the helpers that
use the table to describe one run and to compare two.

The readout is two independent choices, so it is compared as two units, ``readout.quantity`` and
``readout.basis``: which per-task output is read, and how the tasks are combined.

=================  ==========================================================================
Component          Options
=================  ==========================================================================
architecture       CNN, Pomeranian (``norm``: rms or group), Cherimoya; AlphaGenome 1 fine-tuning
                   (``AlphaGenomeFinetune``)
task_structure     shared trunk with one head per task, FiLM, independent (N single-task models
                   stacked as one N-output model)
tn5_bias           none, frozen, profile_only, fixed or adaptive bias count offset
objective          profile + count, plus any combination of terms (softmax KL, cosine, PCA or
                   lineage weighting, ...)
recipe             optimizer, schedule, Base/Fine stages, checkpoint selection rule, augmentation
pretraining        scratch, initialized from a checkpoint
readout.quantity   output: log counts, profile window sum, predicted count window sum, profile
                   shape; branch: total, accessibility (Tn5 bias branch left out) (score time)
readout.basis      absolute, one-vs-rest, pairwise, lineage, PCA, custom rows (score time)
attribution        saliency, Integrated Gradients, Expected IG, ISM, occlusion, DeepLIFT-SHAP
                   (score time)
seed               random seed
=================  ==========================================================================

Two further categories are not components:

- ``protocol``: the data, genome and split a run is trained and scored on. A difference here means
  the runs are not on the same benchmark, so no component label applies.
- ``record``: provenance, names and logging options that cannot change a result.

Keys are dotted paths into the configuration (``model_config.loss_args.alpha``). The table covers
the experiment configuration of :mod:`cerberus.experiment` (``run.dir`` and ``run.stages`` are
``record``, ``run.multi`` is ``protocol``, the settings of ``run.train`` that can change a result
are ``recipe``; the steps of ``preprocess``, ``evaluate`` and ``interpret`` are ``protocol``,
except the flags that choose the estimator and the readout of an ``interpret`` step),
the library's own configuration (``hparams.yaml``, ``*_config.json``) and the normalized run
configuration used for runs trained outside :func:`cerberus.train.train_single` (top-level
``schema`` key, see :data:`RUN_CONFIG_SCHEMA`). The two score-time components are read from a
``score_config`` block::

    "score_config": {
        "readout": {
            "quantity": {"output": "log_counts", "branch": "accessibility"},
            "basis": {"kind": "one_vs_rest", "row": "B_cell_vs_rest"},
        },
        "attribution": {"method": "expected_ig"},
    }

The ``quantity`` block is what :meth:`cerberus.quantity.Quantity.to_dict` writes, and the basis
``kind`` is a :class:`cerberus.contrast.ContrastBasis` kind.

The quantity and the Tn5 bias are linked: ``branch="accessibility"`` exists only on a model with a
bias branch, and a model trained without one predicts accessibility as its total. Comparing a
bias-factorized model with a no-bias model on ``branch="total"`` therefore compares two different
quantities although the readout keys are equal.

Example::

    from cerberus.components import diff, label, unmapped

    assert not unmapped(config_a)          # every key belongs somewhere
    label(diff(config_a, config_b))        # 'single component: architecture'
                                           # 'single component: readout.basis'
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any

from cerberus.contrast import KINDS as BASIS_KINDS
from cerberus.quantity import BRANCHES as QUANTITY_BRANCHES
from cerberus.quantity import OUTPUTS as QUANTITY_OUTPUTS

RUN_CONFIG_SCHEMA = "cerberus.run_config/0"


@dataclass(frozen=True)
class Part:
    """One independent choice inside a component, and the fields that define it.

    ``fields`` pairs each field name with its allowed values. A part is compared on its own:
    its unit name is ``<component>.<part>`` (``readout.basis``).
    """

    name: str
    title: str
    fields: tuple[tuple[str, tuple[str, ...]], ...]


@dataclass(frozen=True)
class Component:
    """One component of an experiment and the options it can take.

    A component made of several independent choices lists them in ``parts`` and leaves
    ``options`` empty.
    """

    name: str
    title: str
    options: tuple[str, ...]
    stage: str  # "train" (fixed by the trained model) or "score" (chosen when scoring)
    parts: tuple[Part, ...] = ()

    @property
    def units(self) -> tuple[str, ...]:
        """Names this component is compared under: itself, or one per part."""
        if not self.parts:
            return (self.name,)
        return tuple(f"{self.name}.{part.name}" for part in self.parts)


COMPONENTS: tuple[Component, ...] = (
    Component(
        "architecture",
        "Architecture",
        ("cnn", "pomeranian", "cherimoya", "alphagenome1_finetune"),
        "train",
    ),
    Component(
        "task_structure",
        "Task structure",
        ("shared", "film", "independent"),
        "train",
    ),
    Component(
        "tn5_bias",
        "Tn5 bias",
        ("none", "frozen", "profile_only", "fixed_offset", "adaptive_offset"),
        "train",
    ),
    Component(
        "objective",
        "Objective",
        ("profile_count", "softmax_kl", "cosine", "pca_weighting", "lineage_weighting"),
        "train",
    ),
    Component(
        "recipe",
        "Optimizer / recipe",
        ("optimizer", "schedule", "stages", "selection_rule", "augmentation"),
        "train",
    ),
    Component("pretraining", "Pretraining", ("scratch", "checkpoint"), "train"),
    Component(
        "readout",
        "Readout",
        (),
        "score",
        parts=(
            Part(
                "quantity",
                "Output quantity",
                (("output", QUANTITY_OUTPUTS), ("branch", QUANTITY_BRANCHES)),
            ),
            Part("basis", "Contrast basis", (("kind", BASIS_KINDS),)),
        ),
    ),
    Component(
        "attribution",
        "Attribution",
        (
            "saliency",
            "integrated_gradients",
            "expected_ig",
            "ism",
            "occlusion",
            "deep_lift_shap",
        ),
        "score",
    ),
    Component("seed", "Seed", (), "train"),
)

NAMES: tuple[str, ...] = tuple(c.name for c in COMPONENTS)
# What a configuration key is assigned to and what two runs are compared on: a component, or one
# part of a component that has parts.
UNITS: tuple[str, ...] = tuple(unit for c in COMPONENTS for unit in c.units)
PROTOCOL = "protocol"
RECORD = "record"
CATEGORIES: tuple[str, ...] = UNITS + (PROTOCOL, RECORD)

# The ``reduction`` names of :class:`cerberus.attribution.AttributionTarget`, each written as
# (quantity output, basis kind). A single bin is a window of one bin.
TARGET_REDUCTION_READOUT: dict[str, tuple[str, str]] = {
    "log_counts": ("log_counts", "absolute"),
    "profile_bin": ("profile_window_sum", "absolute"),
    "profile_window_sum": ("profile_window_sum", "absolute"),
    "pred_count_bin": ("pred_count_window_sum", "absolute"),
    "pred_count_window_sum": ("pred_count_window_sum", "absolute"),
    "profile_shape": ("profile_shape", "absolute"),
    "one_vs_rest_log_counts": ("log_counts", "one_vs_rest"),
    "delta_log_counts": ("log_counts", "pairwise"),
    "delta_profile_window_sum": ("profile_window_sum", "pairwise"),
}

# Ordered (pattern, categories): the first pattern that matches a key decides. ``*`` matches across
# dots. Categories are unit names (:data:`UNITS`), ``protocol`` or ``record``. A key that belongs to
# several components at once (``model_cls`` fixes the trunk, the task
# structure and the bias wrapper together) lists all of them, so changing it is never reported as a
# single-component change.
RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    # Bookkeeping, either format.
    ("schema", (RECORD,)),
    ("provenance*", (RECORD,)),
    ("notes*", (RECORD,)),
    ("data_config.target_fit_id", (RECORD,)),
    ("model_config.name", (RECORD,)),
    ("model_config.metrics_cls", (RECORD,)),
    ("model_config.metrics_args*", (RECORD,)),
    ("train_config.reload_dataloaders_every_n_epochs", (RECORD,)),
    ("seed", ("seed",)),
    # Normalized run configuration (schema cerberus.run_config/0).
    ("model_config.trunk.args.random_state", ("seed",)),
    ("model_config.trunk*", ("architecture",)),
    ("model_config.tasks.outputs", (PROTOCOL,)),
    ("model_config.tasks*", ("task_structure",)),
    ("model_config.bias*", ("tn5_bias",)),
    ("model_config.objective*", ("objective",)),
    ("model_config.pretraining*", ("pretraining",)),
    ("data_config.augmentation*", ("recipe",)),
    # Score-time choices, either format.
    ("score_config.readout.quantity*", ("readout.quantity",)),
    ("score_config.readout.basis*", ("readout.basis",)),
    ("score_config.attribution*", ("attribution",)),
    # Experiment configuration (cerberus.experiment): the run and the stages around training.
    # run.multi decides the held-out folds. In run.train only the listed keys cannot change a
    # result; precision, devices and any other Trainer argument can.
    ("run.dir", (RECORD,)),
    ("run.stages", (RECORD,)),
    ("run.multi", (PROTOCOL,)),
    # The hand-off names the files a stage writes; through them it decides what is trained.
    ("run.handoff*", (PROTOCOL,)),
    ("run.train.num_workers", (RECORD,)),
    ("run.train.in_memory", (RECORD,)),
    ("run.train.val_batch_size", (RECORD,)),
    ("run.train.accelerator", (RECORD,)),
    ("run.train.enable_progress_bar", (RECORD,)),
    # Continuing an interrupted run reaches the same model as training it in one go.
    ("run.train.resume", (RECORD,)),
    ("run.train*", ("recipe",)),
    # A step is a tool and its flags, so the score-time components of a step are matched by
    # the flag names of the tools that read a model. target-mode names the quantity and the
    # kind of basis together (TARGET_REDUCTION_READOUT); quantity, branch, basis and
    # basis-row name the two parts apart. The same flags name the same components in an
    # evaluate step, which is why they are matched in both stages: the edit panel
    # (score_edit_panel) reads a readout and runs an estimator as the attribution step does.
    ("evaluate.*.quantity", ("readout.quantity",)),
    ("evaluate.*.branch", ("readout.quantity",)),
    ("evaluate.*.window-*", ("readout.quantity",)),
    ("evaluate.*.basis", ("readout.basis",)),
    ("evaluate.*.basis-row", ("readout.basis",)),
    ("evaluate.*.n-references", ("attribution",)),
    ("evaluate.*.ig-*", ("attribution",)),
    ("evaluate.*no-expected-ig", ("attribution",)),
    ("interpret.*.attribution-method", ("attribution",)),
    ("interpret.*.n-references", ("attribution",)),
    ("interpret.*.ig-steps", ("attribution",)),
    ("interpret.*.ig-steps-fine", ("attribution",)),
    ("interpret.*.ig-engine", ("attribution",)),
    ("interpret.*.ism-*", ("attribution",)),
    ("interpret.*.dls-*", ("attribution",)),
    ("interpret.*off-simplex-gradient-correction", ("attribution",)),
    ("interpret.*.target-mode", ("readout.quantity", "readout.basis")),
    ("interpret.*.target-channel", ("readout.basis",)),
    ("interpret.*.target-cond-*", ("readout.basis",)),
    ("interpret.*.window-*", ("readout.quantity",)),
    ("interpret.*.bin-index", ("readout.quantity",)),
    ("interpret.*chrombpnet-accessibility-only", ("readout.quantity",)),
    ("interpret.*.quantity", ("readout.quantity",)),
    ("interpret.*.branch", ("readout.quantity",)),
    ("interpret.*.basis", ("readout.basis",)),
    ("interpret.*.basis-row", ("readout.basis",)),
    ("preprocess*", (PROTOCOL,)),
    ("evaluate*", (PROTOCOL,)),
    ("interpret*", (PROTOCOL,)),
    # Library configuration (cerberus.config).
    ("model_config.model_cls", ("architecture", "task_structure", "tn5_bias")),
    ("model_config.loss_cls", ("objective",)),
    ("model_config.loss_args*", ("objective",)),
    ("model_config.count_pseudocount", ("objective",)),
    ("model_config.model_args.count_pseudocount", ("objective",)),
    ("model_config.model_args.accessibility_l2", ("objective",)),
    ("model_config.model_args.bias_*", ("tn5_bias",)),
    # FiLM conditioning (cerberus.models.film.MultitaskFiLM), as the model or as the
    # accessibility branch: where the task enters and the size of its embedding. Its
    # trunk_cls and trunk_args are architecture, by the rule for model_args below.
    ("model_config.model_args.sites", ("task_structure",)),
    ("model_config.model_args.embedding_dim", ("task_structure",)),
    ("model_config.model_args.accessibility_args.sites", ("task_structure",)),
    ("model_config.model_args.accessibility_args.embedding_dim", ("task_structure",)),
    ("model_config.model_args.output_channels", (PROTOCOL,)),
    ("model_config.model_args.input_channels", (PROTOCOL,)),
    ("model_config.model_args*", ("architecture",)),
    ("model_config.freeze*", ("tn5_bias",)),
    ("model_config.pretrained*", ("tn5_bias", "pretraining")),
    ("data_config.max_jitter", ("recipe",)),
    ("data_config.reverse_complement*", ("recipe",)),
    # Shared by both formats.
    ("train_config*", ("recipe",)),
    ("data_config*", (PROTOCOL,)),
    ("genome_config*", (PROTOCOL,)),
    ("sampler_config*", (PROTOCOL,)),
)


def flatten(config: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Dotted key -> leaf value. Lists are leaves; an empty mapping is a leaf ``{}``."""
    out: dict[str, Any] = {}
    for key, value in config.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping) and value:
            out.update(flatten(value, path))
        else:
            out[path] = value
    return out


def categories_of(key: str) -> tuple[str, ...] | None:
    """Units (or ``protocol`` / ``record``) a dotted key belongs to; ``None`` if unmapped."""
    for pattern, categories in RULES:
        if fnmatchcase(key, pattern):
            return categories
    return None


def unmapped(config: Mapping[str, Any]) -> list[str]:
    """Keys of ``config`` that no rule covers. A complete table returns ``[]``."""
    return sorted(k for k in flatten(config) if categories_of(k) is None)


def describe(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Group a configuration's leaf values by unit (``record`` keys left out)."""
    missing = unmapped(config)
    if missing:
        raise KeyError(f"Keys with no component: {missing}")
    grouped: dict[str, dict[str, Any]] = {c: {} for c in CATEGORIES if c != RECORD}
    for key, value in flatten(config).items():
        for category in categories_of(key) or ():
            if category != RECORD:
                grouped[category][key] = value
    return {c: values for c, values in grouped.items() if values}


def diff(
    a: Mapping[str, Any], b: Mapping[str, Any]
) -> dict[str, list[tuple[str, Any, Any]]]:
    """Changed keys between two configurations, grouped by unit.

    A key present in only one configuration counts as changed (its missing side is ``None``).
    ``record`` keys are ignored.
    """
    missing = sorted(set(unmapped(a)) | set(unmapped(b)))
    if missing:
        raise KeyError(f"Keys with no component: {missing}")
    fa, fb = flatten(a), flatten(b)
    changed: dict[str, list[tuple[str, Any, Any]]] = {}
    for key in sorted(set(fa) | set(fb)):
        if fa.get(key) == fb.get(key):
            continue
        for category in categories_of(key) or ():
            if category != RECORD:
                changed.setdefault(category, []).append((key, fa.get(key), fb.get(key)))
    return {c: changed[c] for c in CATEGORIES if c in changed}


def label(changes: Mapping[str, Any]) -> str:
    """One-line verdict for a :func:`diff` result.

    The parts of one component count separately: a change to both readout parts is
    ``confounded: readout.quantity + readout.basis``.
    """
    components = [c for c in UNITS if c in changes]
    prefix = "protocol also differs; " if PROTOCOL in changes else ""
    if not components:
        return "protocol differs; no component differs" if prefix else "identical"
    if len(components) == 1:
        return f"{prefix}single component: {components[0]}"
    return f"{prefix}confounded: {' + '.join(components)}"
