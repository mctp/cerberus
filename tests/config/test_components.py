"""Tests for cerberus.components: the key -> component table and the run comparison helpers."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import pytest

from cerberus import COMPONENTS, Component, Part
from cerberus.attribution import TARGET_REDUCTIONS
from cerberus.components import (
    CATEGORIES,
    NAMES,
    PROTOCOL,
    RECORD,
    RULES,
    RUN_CONFIG_SCHEMA,
    TARGET_REDUCTION_READOUT,
    UNITS,
    categories_of,
    describe,
    diff,
    flatten,
    label,
    unmapped,
)
from cerberus.contrast import KINDS as CONTRAST_KINDS


def library_config() -> dict:
    """A trimmed library configuration in the shape of a saved ``*_config.json``."""
    return {
        "genome_config": {"name": "hg38", "fold_args": {"k": 8, "val_fold": 3, "test_fold": 4}},
        "data_config": {
            "input_len": 2114,
            "output_len": 1000,
            "max_jitter": 3,
            "reverse_complement": True,
            "reverse_complement_mode": "paired",
            "targets": {"B_cell": "b.bw", "NK": "nk.bw"},
        },
        "sampler_config": {"sampler_type": "peak", "sampler_args": {"background_ratio": 0.0}},
        "model_config": {
            "name": "MultitaskChromBPNet_SoftmaxKL",
            "model_cls": "cerberus.models.chrombpnet.MultitaskChromBPNet",
            "model_args": {
                "accessibility_args": {"filters": 512, "n_dilated_layers": 8},
                "accessibility_l2": 1e-5,
                "bias_args": {"filters": 128},
                "bias_count_mode": "profile_and_counts",
                "output_channels": ["B_cell", "NK"],
                "count_pseudocount": 1.0,
            },
            "loss_cls": "cerberus.models.bpnet.MultitaskBPNetSoftmaxKLLoss",
            "loss_args": {"alpha": 14.5, "classification_weight": 10.0},
            "metrics_cls": "cerberus.models.bpnet.BPNetMetricCollection",
            "metrics_args": {},
            "count_pseudocount": 1.0,
            "freeze": [{"pattern": "bias_model", "eval_mode": True}],
            "pretrained": [{"target": "bias_model", "weights_path": "bias.pt"}],
        },
        "train_config": {"optimizer": "adam", "learning_rate": 3e-4, "batch_size": 256},
    }


def run_config() -> dict:
    """A trimmed normalized run configuration (schema cerberus.run_config/0)."""
    return {
        "schema": RUN_CONFIG_SCHEMA,
        "seed": 42,
        "genome_config": {"name": "hg38"},
        "data_config": {"panel": "pbmc", "augmentation": {"max_jitter": 3}},
        "model_config": {
            "trunk": {"cls": "pomeranian", "args": {"norm": "rms", "random_state": 42}},
            "tasks": {"structure": "shared", "outputs": ["B_cell", "NK"]},
            "bias": {"mode": "frozen", "count_semantics": "accessibility"},
            "objective": {"alpha": 14.5, "terms": {"softmax_kl": {"weight": 10.0}}},
            "pretraining": {"init": "scratch"},
        },
        "train_config": {"optimizer": {"name": "adam"}, "selection": {"metric": "val_loss"}},
        "score_config": {
            "readout": {
                "quantity": {"output": "log_counts", "branch": "accessibility"},
                "basis": {"kind": "one_vs_rest", "row": "B_cell_vs_rest"},
            },
            "attribution": {"method": "expected_ig", "n_steps": 5},
        },
        "provenance": {"model_config": "runner.py:52"},
    }


def test_component_list_matches_the_design_table():
    assert NAMES == (
        "architecture",
        "task_structure",
        "tn5_bias",
        "objective",
        "recipe",
        "pretraining",
        "readout",
        "attribution",
        "seed",
    )
    assert all(isinstance(c, Component) for c in COMPONENTS)
    assert {c.name for c in COMPONENTS if c.stage == "score"} == {"readout", "attribution"}
    assert UNITS == (
        "architecture",
        "task_structure",
        "tn5_bias",
        "objective",
        "recipe",
        "pretraining",
        "readout.quantity",
        "readout.basis",
        "attribution",
        "seed",
    )
    assert set(CATEGORIES) == set(UNITS) | {PROTOCOL, RECORD}
    for _, categories in RULES:
        assert categories and set(categories) <= set(CATEGORIES)


def test_readout_is_a_quantity_and_a_basis():
    readout = next(c for c in COMPONENTS if c.name == "readout")
    assert readout.options == ()
    assert all(isinstance(part, Part) for part in readout.parts)
    assert readout.units == ("readout.quantity", "readout.basis")
    quantity, basis = (dict(part.fields) for part in readout.parts)
    assert quantity == {
        "output": (
            "log_counts",
            "profile_window_sum",
            "pred_count_window_sum",
            "profile_shape",
        ),
        "branch": ("total", "accessibility"),
    }
    assert basis == {"kind": CONTRAST_KINDS}
    # Every other component is compared as one unit.
    assert all(c.units == (c.name,) for c in COMPONENTS if c.name != "readout")


def test_every_attribution_target_reduction_is_a_quantity_and_a_basis():
    readout = next(c for c in COMPONENTS if c.name == "readout")
    quantity, basis = (dict(part.fields) for part in readout.parts)
    assert set(TARGET_REDUCTION_READOUT) == TARGET_REDUCTIONS
    for output, kind in TARGET_REDUCTION_READOUT.values():
        assert output in quantity["output"]
        assert kind in basis["kind"]


def test_flatten_keeps_lists_and_empty_mappings_as_leaves():
    flat = flatten({"a": {"b": [1, 2], "c": {}, "d": {"e": 1}}})
    assert flat == {"a.b": [1, 2], "a.c": {}, "a.d.e": 1}


@pytest.mark.parametrize(
    "key, categories",
    [
        ("model_config.model_args.accessibility_args.filters", ("architecture",)),
        ("model_config.model_args.bias_args.filters", ("tn5_bias",)),
        ("model_config.model_args.bias_logcount_offset", ("tn5_bias",)),
        ("model_config.model_args.bias_calibration_max_batches", ("tn5_bias",)),
        ("model_config.model_args.accessibility_l2", ("objective",)),
        ("model_config.model_args.output_channels", (PROTOCOL,)),
        ("model_config.model_cls", ("architecture", "task_structure", "tn5_bias")),
        ("model_config.pretrained", ("tn5_bias", "pretraining")),
        ("data_config.max_jitter", ("recipe",)),
        ("data_config.targets.B_cell", (PROTOCOL,)),
        ("data_config.target_fit_id", (RECORD,)),
        ("model_config.metrics_args", (RECORD,)),
        ("model_config.trunk.args.random_state", ("seed",)),
        ("model_config.trunk.args.norm", ("architecture",)),
        ("model_config.tasks.outputs", (PROTOCOL,)),
        ("model_config.tasks.structure", ("task_structure",)),
        ("data_config.augmentation.max_jitter", ("recipe",)),
        ("provenance.model_config", (RECORD,)),
        ("train_config.selection.metric", ("recipe",)),
        ("score_config.readout.quantity.output", ("readout.quantity",)),
        ("score_config.readout.quantity.branch", ("readout.quantity",)),
        ("score_config.readout.basis.kind", ("readout.basis",)),
        ("score_config.readout.basis.row", ("readout.basis",)),
        ("score_config.attribution.method", ("attribution",)),
        ("score_config.loci", None),
        ("something_else.key", None),
    ],
)
def test_categories_of(key: str, categories: tuple[str, ...] | None):
    assert categories_of(key) == categories


@pytest.mark.parametrize("make", [library_config, run_config])
def test_both_formats_are_fully_mapped(make: Callable[[], dict]):
    assert unmapped(make()) == []


def test_unmapped_lists_new_keys():
    config = run_config()
    config["extra_block"] = {"knob": 1}
    assert unmapped(config) == ["extra_block.knob"]
    with pytest.raises(KeyError, match="extra_block.knob"):
        describe(config)
    with pytest.raises(KeyError, match="extra_block.knob"):
        diff(config, run_config())


def test_describe_groups_values_and_drops_record_keys():
    groups = describe(library_config())
    assert groups["objective"]["model_config.loss_args.alpha"] == 14.5
    assert "model_config.model_cls" in groups["architecture"]
    assert "model_config.model_cls" in groups["tn5_bias"]
    assert RECORD not in groups
    assert all(values for values in groups.values())


def _changed(config: dict, path: str, value: Any) -> dict:
    out = copy.deepcopy(config)
    *parents, leaf = path.split(".")
    node = out
    for part in parents:
        node = node[part]
    node[leaf] = value
    return out


@pytest.mark.parametrize(
    "path, value, expected",
    [
        ("model_config.trunk.args.norm", "group", "single component: architecture"),
        ("model_config.tasks.structure", "independent", "single component: task_structure"),
        ("model_config.bias.mode", "none", "single component: tn5_bias"),
        ("model_config.objective.alpha", 1.0, "single component: objective"),
        ("train_config.selection.metric", "ovr_r", "single component: recipe"),
        ("model_config.pretraining.init", "checkpoint", "single component: pretraining"),
        ("seed", 43, "single component: seed"),
        ("model_config.trunk.args.random_state", 7, "single component: seed"),
        ("score_config.readout.quantity.branch", "total", "single component: readout.quantity"),
        ("score_config.readout.quantity.output", "profile_window_sum", "single component: readout.quantity"),
        ("score_config.readout.basis.kind", "pairwise", "single component: readout.basis"),
        ("score_config.attribution.method", "ism", "single component: attribution"),
        ("data_config.panel", "tang", "protocol differs; no component differs"),
        ("provenance.model_config", "elsewhere.py:1", "identical"),
    ],
)
def test_one_change_gives_one_label(path: str, value: Any, expected: str):
    a = run_config()
    assert label(diff(a, _changed(a, path, value))) == expected


def test_several_changes_are_confounded_and_in_component_order():
    a = run_config()
    b = _changed(_changed(a, "train_config.optimizer.name", "muon"), "model_config.trunk.cls", "cherimoya")
    changes = diff(a, b)
    assert list(changes) == ["architecture", "recipe"]
    assert changes["recipe"] == [("train_config.optimizer.name", "adam", "muon")]
    assert label(changes) == "confounded: architecture + recipe"


def test_changing_both_readout_parts_is_confounded():
    a = run_config()
    b = _changed(
        _changed(a, "score_config.readout.quantity.branch", "total"),
        "score_config.readout.basis.kind",
        "absolute",
    )
    changes = diff(a, b)
    assert list(changes) == ["readout.quantity", "readout.basis"]
    assert label(changes) == "confounded: readout.quantity + readout.basis"


def test_a_key_on_one_side_only_counts_as_changed():
    a = run_config()
    b = copy.deepcopy(a)
    b["train_config"]["ema_decay"] = 0.999
    assert diff(a, b) == {"recipe": [("train_config.ema_decay", None, 0.999)]}


def test_protocol_difference_is_reported_next_to_the_component_label():
    a = run_config()
    b = _changed(_changed(a, "data_config.panel", "tang"), "model_config.bias.mode", "none")
    assert label(diff(a, b)) == "protocol also differs; single component: tn5_bias"


def test_model_cls_change_is_never_a_single_component():
    a = library_config()
    b = _changed(a, "model_config.model_cls", "cerberus.models.chrombpnet.ChromBPNet")
    assert label(diff(a, b)) == "confounded: architecture + task_structure + tn5_bias"
