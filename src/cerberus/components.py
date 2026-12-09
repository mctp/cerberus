"""Experiment components: which part of a run's design each configuration key belongs to.

A run is described by nine components. Two runs that differ in exactly one component form a
single-component comparison; runs that differ in more are confounded. This module holds the
component list, the table that maps every configuration key to its component, and the helpers that
use the table to describe one run and to compare two.

=================  ==========================================================================
Component          Options
=================  ==========================================================================
architecture       CNN, Pomeranian (``norm``: rms or group), Cherimoya; AlphaGenome 1 fine-tuning
                   (adapter)
task_structure     shared trunk with one head per task, FiLM, independent (N single-task models
                   stacked as one N-output model)
tn5_bias           none, frozen, profile_only
objective          profile + count, plus any combination of terms (softmax KL, cosine, PCA or
                   lineage weighting, ...)
recipe             optimizer, schedule, Base/Fine stages, checkpoint selection rule, augmentation
pretraining        scratch, initialized from a checkpoint
readout            absolute, one-vs-rest, pairwise, lineage, PCA (score time)
attribution        saliency, Integrated Gradients, Expected IG, ISM, occlusion, DeepLIFT-SHAP
                   (score time)
seed               random seed
=================  ==========================================================================

Two further categories are not components:

- ``protocol``: the data, genome and split a run is trained and scored on. A difference here means
  the runs are not on the same benchmark, so no component label applies.
- ``record``: provenance, names and logging options that cannot change a result.

Keys are dotted paths into the configuration (``model_config.loss_args.alpha``). The table covers
both the library's own configuration (``hparams.yaml``, ``*_config.json``) and the normalized run
configuration used for runs trained outside :func:`cerberus.train.train_single` (top-level
``schema`` key, see :data:`RUN_CONFIG_SCHEMA`).

Example::

    from cerberus.components import diff, label, unmapped

    assert not unmapped(config_a)          # every key belongs somewhere
    label(diff(config_a, config_b))        # 'single component: architecture'
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any

RUN_CONFIG_SCHEMA = "cerberus.run_config/0"


@dataclass(frozen=True)
class Component:
    """One component of an experiment and the options it can take."""

    name: str
    title: str
    options: tuple[str, ...]
    stage: str  # "train" (fixed by the trained model) or "score" (chosen when scoring)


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
    Component("tn5_bias", "Tn5 bias", ("none", "frozen", "profile_only"), "train"),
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
        ("absolute", "one_vs_rest", "pairwise", "lineage", "pca"),
        "score",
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
PROTOCOL = "protocol"
RECORD = "record"
CATEGORIES: tuple[str, ...] = NAMES + (PROTOCOL, RECORD)

# Ordered (pattern, categories): the first pattern that matches a key decides. ``*`` matches across
# dots. A key that belongs to several components at once (``model_cls`` fixes the trunk, the task
# structure and the bias wrapper together) lists all of them, so changing it is never reported as a
# single-component change.
RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    # Bookkeeping, either format.
    ("schema", (RECORD,)),
    ("provenance*", (RECORD,)),
    ("notes*", (RECORD,)),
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
    # Library configuration (cerberus.config).
    ("model_config.model_cls", ("architecture", "task_structure", "tn5_bias")),
    ("model_config.loss_cls", ("objective",)),
    ("model_config.loss_args*", ("objective",)),
    ("model_config.count_pseudocount", ("objective",)),
    ("model_config.model_args.count_pseudocount", ("objective",)),
    ("model_config.model_args.accessibility_l2", ("objective",)),
    ("model_config.model_args.bias_*", ("tn5_bias",)),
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
    """Components (or ``protocol`` / ``record``) a dotted key belongs to; ``None`` if unmapped."""
    for pattern, categories in RULES:
        if fnmatchcase(key, pattern):
            return categories
    return None


def unmapped(config: Mapping[str, Any]) -> list[str]:
    """Keys of ``config`` that no rule covers. A complete table returns ``[]``."""
    return sorted(k for k in flatten(config) if categories_of(k) is None)


def describe(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Group a configuration's leaf values by component (``record`` keys left out)."""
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
    """Changed keys between two configurations, grouped by component.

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
    """One-line verdict for a :func:`diff` result."""
    components = [c for c in NAMES if c in changes]
    prefix = "protocol also differs; " if PROTOCOL in changes else ""
    if not components:
        return "protocol differs; no component differs" if prefix else "identical"
    if len(components) == 1:
        return f"{prefix}single component: {components[0]}"
    return f"{prefix}confounded: {' + '.join(components)}"
