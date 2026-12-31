"""Shared model configurations and helpers for CPU experiment tests."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

import torch
import yaml

from cerberus.config import DataConfig
from tools import run_experiment as tool

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "configs"
SHARED_FILES = ["data.yaml", "sampler.yaml", "model.yaml", "train.yaml", "run.yaml"]
TASKS = ["a", "b", "c"]
INPUT_LEN, OUTPUT_LEN = 256, 128
_CHROMS = {"chr1": 6000, "chr2": 6000, "chr3": 6000}
_CPU = {
    "accelerator": "cpu",
    "devices": 1,
    "num_workers": 0,
    "enable_progress_bar": False,
}

_SMALL_BPNET = {
    "filters": 8,
    "n_dilated_layers": 2,
    "conv_kernel_size": 7,
    "dil_kernel_size": 3,
    "profile_kernel_size": 7,
}
TRUNKS: dict[str, tuple[str, dict[str, Any]]] = {
    "bpnet": ("cerberus.models.bpnet.BPNet", _SMALL_BPNET),
    "pomeranian_rms": (
        "cerberus.models.pomeranian.Pomeranian",
        {"filters": 8, "n_dilated_layers": 2, "dilations": [1, 2], "norm": "rms"},
    ),
    "pomeranian_group": (
        "cerberus.models.pomeranian.Pomeranian",
        {"filters": 8, "n_dilated_layers": 2, "dilations": [1, 2], "norm": "group"},
    ),
    "cherimoya": (
        "cerberus.models.cherimoya_native.CherimoyaNative",
        {"n_filters": 8, "n_layers": 2},
    ),
}


# Multi-task model without a bias branch, per trunk: (model_cls, extra model_args).
NO_BIAS: dict[str, tuple[str, dict[str, Any]]] = {
    "bpnet": ("cerberus.models.bpnet.MultitaskBPNet", {}),
    "pomeranian_rms": (
        "cerberus.models.pomeranian.Pomeranian",
        {"predict_total_count": False},
    ),
    "pomeranian_group": (
        "cerberus.models.pomeranian.Pomeranian",
        {"predict_total_count": False},
    ),
    "cherimoya": ("cerberus.models.cherimoya_native.CherimoyaNative", {}),
}
FILM_SITES: dict[str, list[str]] = {
    "bpnet": ["iconv_dropout", "res_layers"],
    "pomeranian_rms": ["stem.0", "stem.1", "layers"],
    "pomeranian_group": ["stem.0", "stem.1", "layers"],
    "cherimoya": ["igelu", "blocks"],
}
OBJECTIVES: dict[str, tuple[str, dict[str, Any]]] = {
    "profile_count": (
        "cerberus.models.bpnet.MultitaskBPNetLoss",
        {"alpha": 1.0, "beta": 1.0},
    ),
    "cosine": (
        "cerberus.models.bpnet.MultitaskBPNetCosineLoss",
        {"alpha": 1.0, "beta": 1.0, "cosine_weight": 1.0},
    ),
    "one_vs_rest": (
        "cerberus.models.bpnet.MultitaskBPNetOneVsRestLoss",
        {
            "alpha": 1.0,
            "beta": 1.0,
            "num_tasks": len(TASKS),
            "differential_weight": 1.0,
        },
    ),
    "softmax_kl": (
        "cerberus.models.bpnet.MultitaskBPNetSoftmaxKLLoss",
        {"alpha": 1.0, "beta": 1.0, "classification_weight": 10.0, "temperature": 1.0},
    ),
}


def model_block(
    trunk: str,
    bias: str,
    objective: str = "profile_count",
    task_structure: str = "heads",
) -> dict[str, Any]:
    """The ``model_config`` block of one trunk x task structure x Tn5 bias x objective
    combination."""
    trunk_cls, trunk_args = TRUNKS[trunk]
    no_bias = NO_BIAS[trunk]
    if task_structure == "film":
        # The conditioned model takes the place of the trunk, with or without a bias
        # branch; the trunk and its arguments move into the arguments of that model.
        trunk_args = {
            "trunk_cls": trunk_cls,
            "trunk_args": trunk_args,
            "sites": FILM_SITES[trunk],
        }
        trunk_cls = "cerberus.models.film.MultitaskFiLM"
        no_bias = (trunk_cls, {})
    if bias == "none":
        model_cls, extra = no_bias
        model_args = {**trunk_args, **extra}
    else:
        model_cls = "cerberus.models.chrombpnet.MultitaskChromBPNet"
        model_args = {
            "accessibility_cls": trunk_cls,
            "accessibility_args": trunk_args,
            "bias_args": _SMALL_BPNET,
            "bias_count_mode": bias,
        }
    loss_cls, loss_args = OBJECTIVES[objective]
    return {
        "name": f"{trunk}-{task_structure}-{bias}-{objective}",
        "model_cls": model_cls,
        "loss_cls": loss_cls,
        "loss_args": loss_args,
        "metrics_cls": "cerberus.models.bpnet.BPNetMetricCollection",
        "metrics_args": {},
        "model_args": {"output_channels": TASKS, **model_args},
        "count_pseudocount": 1.0,
    }


def _data_config(
    input_len: int = INPUT_LEN, output_len: int = OUTPUT_LEN
) -> DataConfig:
    return DataConfig.model_construct(
        inputs={},
        targets={task: Path(f"{task}.bw") for task in TASKS},
        input_len=input_len,
        output_len=output_len,
        max_jitter=0,
        output_bin_size=1,
        encoding="ACGT",
        log_transform=False,
        reverse_complement=False,
        use_sequence=True,
        target_scale=1.0,
    )


def _write(path: Path, content: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(content, sort_keys=False))
    return path


def _run(tiny: dict[str, Any], out: Path, *extra: str) -> Path:
    settings = yaml.safe_dump(_CPU, default_flow_style=True).strip()
    tool.main(
        [
            str(tiny["config"]),
            "--set",
            f"run.dir={out}",
            "--set",
            f"run.train={settings}",
            *extra,
        ]
    )
    return out


def _weights(run: Path, fold: int = 0) -> dict[str, torch.Tensor]:
    return torch.load(
        run / f"fold_{fold}" / "model.pt", map_location="cpu", weights_only=True
    )


def _same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def documented_overrides(block: str) -> list[str]:
    """Read --set values from documented commands without executing shell code."""
    args = shlex.split(block.replace("\\\n", " "))
    return [args[i + 1] for i, arg in enumerate(args) if arg == "--set"]
