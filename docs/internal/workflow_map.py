"""Refresh the values in the offline map. Edit component links and guidance in HTML."""

import argparse
import importlib
import json
import logging
import sys
from inspect import Parameter, signature
from pathlib import Path
from typing import get_args

import yaml

from cerberus import ModelSelection, components
from cerberus.config import (
    DataConfig,
    GenomeConfig,
    ModelConfig,
    SamplerConfig,
    TrainConfig,
)
from cerberus.experiment import RunConfig, load_experiment, read_experiment_files
from cerberus.genome import create_genome_config
from cerberus.train import train_single
from cerberus.utils import import_class

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
MAP = ROOT / "docs/workflow_map.html"
EXAMPLES = ROOT / "examples/configs"
MARKER = '<script id="config-data" type="application/json">'


def _display(value):
    return value if isinstance(value, str) else json.dumps(value)


def _training(rows):
    """Take closed blocks from Pydantic and ordinary arguments from their constructors."""
    fields = {(r["key"], r.get("form")): r for r in rows}
    fields["seed", None]["default"] = str(load_experiment({})["seed"])
    for prefix, schema, form in [
        ("run", RunConfig, None),
        ("data_config", DataConfig, None),
        ("sampler_config", SamplerConfig, None),
        ("model_config", ModelSelection, None),
        (
            "model_config.loss_args",
            type(ModelSelection(backbone="bpnet").loss_args),
            None,
        ),
        ("train_config", TrainConfig, None),
        ("model_config", ModelConfig, "Class paths"),
        ("genome_config", GenomeConfig, "Full genome"),
    ]:
        for name, field in schema.model_fields.items():
            key = f"{prefix}.{name}"
            row = fields[key, form]
            if field.is_required() or key == "run.dir":
                row["default"] = "Required"
            elif key == "model_config.loss_args":
                row["default"] = "{}"
            else:
                row["default"] = _display(field.get_default(call_default_factory=True))
            if row["type"] == "choice":
                row["choices"] = list(get_args(field.annotation))

    def arguments(prefix, defaults):
        for name, value in defaults.items():
            row = fields.get((f"{prefix}.{name}", None))
            # Constructor sentinels select conditional defaults described in the map.
            if row and row["type"] != "runtime" and type(value) is not object:
                row["default"] = (
                    "Required" if value is Parameter.empty else _display(value)
                )

    def defaults(fn):
        return {k: v.default for k, v in signature(fn).parameters.items()}

    arguments("genome_config", defaults(create_genome_config))
    arguments("run.train", defaults(train_single))
    for name in get_args(ModelSelection.model_fields["backbone"].annotation):
        model = ModelSelection(backbone=name).expand({"a": "", "b": ""})
        cls = import_class(model.model_cls)
        options = cls.DEFAULTS if name == "asap" else defaults(cls)
        arguments(f"model_config.backbone_args.{name}", {**options, **model.model_args})


def _literal(value):
    return (
        yaml.safe_dump(
            str(value) if isinstance(value, Path) else value,
            default_flow_style=True,
            width=100_000,
        )
        .removesuffix("...\n")
        .strip()
    )


def _step(rows, tool):
    """Match each documented spelling, including --no-* flags, to the live parser."""
    parser = importlib.import_module(tool).build_parser()
    options = {
        row["key"].split(".")[-1]: row for row in rows if row.get("tool") == tool
    }
    for action in parser._actions:
        if action.help == argparse.SUPPRESS or isinstance(action, argparse._HelpAction):
            continue
        for flag in action.option_strings:
            if not flag.startswith("--"):
                continue
            row = options[flag[2:]]
            # The run directory can also be positional. Worker count depends on the host.
            if action.dest == "_run_dir_flag" or (
                tool == "scatac_pseudobulk" and flag == "--n-jobs"
            ):
                continue
            if action.help:
                row["help"] = " ".join(
                    parser._get_formatter()._expand_help(action).split()
                )
            value = action.default
            default = (
                "Required"
                if action.required
                else "Omit"
                if value == argparse.SUPPRESS
                else _literal(value)
            )
            if flag.startswith("--no-") and flag[5:] == action.dest.replace("_", "-"):
                default = f"{flag[5:]}={default}"
                if isinstance(action, argparse.BooleanOptionalAction):
                    row["help"] = f"Disable --{flag[5:]}. {row['help']}"
            row["default"] = default
            if action.choices is not None:
                row["choices"] = list(map(str, action.choices))
            else:
                row.pop("choices", None)


def refreshed_page():
    before, body = MAP.read_text().split(MARKER)
    raw, after = body.split("</script>", 1)
    rows = json.loads(raw)["fields"]
    paths = {
        p.relative_to(EXAMPLES).as_posix(): p for p in sorted(EXAMPLES.rglob("*.yaml"))
    }
    files = {name: read_experiment_files([p]) for name, p in paths.items()}
    _training(rows)
    for tool in sorted({row["tool"] for row in rows if "tool" in row}):
        _step(rows, tool)
    for row in rows:
        row["units"] = components.categories_of(row["key"])
        row["presets"] = {}
        if "form" in row:
            continue
        for name, config in files.items():
            value = config
            for part in row["key"].split("."):
                if not isinstance(value, dict) or part not in value:
                    break
                if "tool" in row and "tool" in value and value["tool"] != row["tool"]:
                    break
                value = value[part]
            else:
                row["presets"][name] = value
    # One row per line so a config change produces a small, readable diff.
    fields = ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    examples = json.dumps(
        {k: p.read_text().strip() for k, p in paths.items()}, ensure_ascii=False
    )
    data = '{"fields":[\n' + fields + '\n],"files":' + examples + "}"
    return before + MARKER + "\n" + data.replace("<", r"\u003c") + "\n</script>" + after


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "tools"))
    MAP.write_text(refreshed_page())
    logger.info("Updated %s", MAP)
