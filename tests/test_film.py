"""Tests for ``cerberus.models.film.MultitaskFiLM``: the task as an input of one shared trunk."""

from __future__ import annotations

import copy
import pickle
from functools import partial
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from cerberus.models import MultitaskFiLM
from cerberus.models.chrombpnet import MultitaskChromBPNet
from cerberus.output import ProfileCountOutput
from cerberus.utils import accepts_keyword, import_class

TASKS = ["B_cell", "Monocyte", "T_cell"]
INPUT_LEN, OUTPUT_LEN = 256, 128
_SMALL_BPNET = {
    "filters": 8,
    "n_dilated_layers": 2,
    "conv_kernel_size": 7,
    "dil_kernel_size": 3,
    "profile_kernel_size": 7,
}
_SMALL_POMERANIAN = {"filters": 8, "n_dilated_layers": 2, "dilations": [1, 2]}

# Trunk: (class, arguments, sites that condition the stream from the stem on).
TRUNKS: dict[str, tuple[str, dict[str, Any], list[str]]] = {
    "bpnet": (
        "cerberus.models.bpnet.BPNet",
        _SMALL_BPNET,
        ["iconv_dropout", "res_layers"],
    ),
    "bpnet_batch_norm": (
        "cerberus.models.bpnet.BPNet",
        {**_SMALL_BPNET, "batch_norm": True},
        ["res_layers"],
    ),
    "pomeranian_rms": (
        "cerberus.models.pomeranian.Pomeranian",
        {**_SMALL_POMERANIAN, "norm": "rms"},
        ["stem.0", "stem.1", "layers"],
    ),
    "pomeranian_group": (
        "cerberus.models.pomeranian.Pomeranian",
        {**_SMALL_POMERANIAN, "norm": "group"},
        ["stem.0", "stem.1", "layers"],
    ),
    "pomeranian_k5": (
        "cerberus.models.pomeranian.PomeranianK5",
        {},
        ["stem", "layers"],
    ),
    "cherimoya": (
        "cerberus.models.cherimoya_native.CherimoyaNative",
        {"n_filters": 8, "n_layers": 2},
        ["igelu", "blocks"],
    ),
}
# The sites of each trunk above, in forward order.
SITES = {
    "bpnet": ("iconv_dropout", "res_layers.0", "res_layers.1"),
    "bpnet_batch_norm": ("res_layers.0", "res_layers.1"),
    "pomeranian_rms": ("stem.0", "stem.1", "layers.0", "layers.1"),
    "pomeranian_group": ("stem.0", "stem.1", "layers.0", "layers.1"),
    "cherimoya": ("igelu", "blocks.0", "blocks.1"),
}


def _lengths(trunk: str) -> tuple[int, int]:
    """PomeranianK5 is one fixed architecture; the other trunks are built small."""
    return (2112, 1024) if trunk == "pomeranian_k5" else (INPUT_LEN, OUTPUT_LEN)


def film(
    trunk: str = "pomeranian_group", seed: int = 0, **changes: Any
) -> MultitaskFiLM:
    trunk_cls, trunk_args, sites = TRUNKS[trunk]
    input_len, output_len = _lengths(trunk)
    torch.manual_seed(seed)
    arguments: dict[str, Any] = {
        "output_channels": TASKS,
        "trunk_cls": trunk_cls,
        "trunk_args": trunk_args,
        "sites": sites,
        **changes,
    }
    return MultitaskFiLM(input_len, output_len, **arguments).eval()


def plain_trunk(trunk: str, like: MultitaskFiLM) -> nn.Module:
    """The trunk class built on its own with one output channel, with the weights of
    ``like.trunk``: what a one-task model of that trunk is."""
    trunk_cls, trunk_args, _ = TRUNKS[trunk]
    cls = import_class(trunk_cls)
    input_len, output_len = _lengths(trunk)
    arguments = dict(trunk_args, output_channels=["task"])
    if accepts_keyword(cls, "predict_total_count"):
        arguments["predict_total_count"] = False
    model = cls(input_len=input_len, output_len=output_len, **arguments)
    model.load_state_dict(
        like.trunk.state_dict()
    )  # strict: the keys are the trunk's own
    return model.eval()


def conditioned_one_task(trunk: str, model: MultitaskFiLM, task: int) -> nn.Module:
    """Task ``task`` of ``model`` without its row bookkeeping: the one-task trunk in which
    the output of every site is ``y * (1 + gamma[task]) + beta[task]``."""
    single = plain_trunk(trunk, model)
    modules = dict(single.named_modules())
    for site, (gamma, beta) in zip(model.sites, model.modulations(), strict=True):
        scale, shift = (1 + gamma[task]).detach(), beta[task].detach()
        modules[site].register_forward_hook(
            lambda _module, _args, y, scale=scale, shift=shift: (
                y * scale[None, :, None] + shift[None, :, None]
            )
        )
    return single


def randomize_conditioning(model: MultitaskFiLM, seed: int = 1) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for linear in model.generators:
            assert isinstance(linear, nn.Linear)
            linear.weight.normal_(std=0.5, generator=generator)
            linear.bias.normal_(std=0.2, generator=generator)


def sequences(trunk: str, n: int = 2, seed: int = 2) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(n, 4, _lengths(trunk)[0], generator=generator)


# --------------------------------------------------------------------------- the model


@pytest.mark.parametrize("trunk", list(TRUNKS))
def test_output_is_that_of_a_multitask_model(trunk: str):
    model = film(trunk)
    x = sequences(trunk)
    with torch.no_grad():
        output = model(x)
    assert isinstance(output, ProfileCountOutput)
    assert output.logits.shape == (2, len(TASKS), _lengths(trunk)[1])
    assert output.log_counts.shape == (2, len(TASKS))
    assert model.tasks == TASKS
    assert len(model.generators) == len(model.sites)
    assert model.embedding.weight.shape == (len(TASKS), 16)
    for gamma, beta in model.modulations():
        assert gamma.shape == beta.shape and gamma.shape[0] == len(TASKS)
    if trunk in SITES:
        assert model.sites == SITES[trunk]


@pytest.mark.parametrize("trunk", list(TRUNKS))
def test_unconditioned_at_initialization(trunk: str):
    """The layers that give gamma and beta start at zero: every task gets the prediction
    of the one-task trunk with the same weights."""
    model = film(trunk)
    x = sequences(trunk)
    with torch.no_grad():
        output, single = model(x), plain_trunk(trunk, model)(x)
    for task in range(len(TASKS)):
        torch.testing.assert_close(
            output.logits[:, task], single.logits[:, 0], rtol=1e-4, atol=1e-5
        )
        torch.testing.assert_close(
            output.log_counts[:, task], single.log_counts[:, 0], rtol=1e-4, atol=1e-5
        )


@pytest.mark.parametrize("trunk", [name for name in TRUNKS if name != "pomeranian_k5"])
def test_each_task_is_the_trunk_with_its_scale_and_shift(trunk: str):
    """Task ``t`` of the output is one pass of the one-task trunk in which the output of
    every site is ``y * (1 + gamma[t]) + beta[t]``. The reference runs the tasks one at a
    time, without the row bookkeeping of the model."""
    model = film(trunk)
    randomize_conditioning(model)
    x = sequences(trunk, n=3)
    with torch.no_grad():
        output = model(x)
        for task in range(len(TASKS)):
            reference = conditioned_one_task(trunk, model, task)(x)
            torch.testing.assert_close(
                output.logits[:, task], reference.logits[:, 0], rtol=1e-4, atol=1e-4
            )
            torch.testing.assert_close(
                output.log_counts[:, task],
                reference.log_counts[:, 0],
                rtol=1e-4,
                atol=1e-4,
            )
    # The tasks differ once the conditioning is not zero.
    assert not torch.allclose(output.log_counts[:, 0], output.log_counts[:, 1])


def test_trunk_before_the_first_site_runs_once_per_sequence():
    """Rows become (sequence, task) at the first site: what is before it is shared work."""
    model = film(sites=["layers.1"])
    assert model.sites == ("layers.1",)
    rows: dict[str, int] = {}

    def record(name: str, _module: nn.Module, _args: Any, output: torch.Tensor) -> None:
        rows[name] = output.shape[0]

    modules = dict(model.trunk.named_modules())
    for name in ("stem", "layers.0", "layers.1", "profile_spatial"):
        modules[name].register_forward_hook(partial(record, name))
    with torch.no_grad():
        model(sequences("pomeranian_group", n=5))
    # The hook above is added after the model's own, so it sees the conditioned rows.
    assert rows == {"stem": 5, "layers.0": 5, "layers.1": 15, "profile_spatial": 15}


@pytest.mark.parametrize("trunk", list(TRUNKS))
def test_every_module_returns_as_many_rows_as_it_receives(trunk: str):
    """The rows per task are added to the input of the first site, not to its output. A
    tool that hooks modules (the DeepLIFT rescale rule on an activation) compares the two."""
    model = film(trunk)
    rows: dict[str, tuple[int, int]] = {}

    def record(name: str, _module: nn.Module, args: Any, output: torch.Tensor) -> None:
        rows[name] = (args[0].shape[0], output.shape[0])

    for name, module in model.trunk.named_modules():
        if name and not list(module.children()):
            module.register_forward_hook(partial(record, name))
    with torch.no_grad():
        model(sequences(trunk, n=2))
    assert rows and all(received == returned for received, returned in rows.values())
    assert {returned for _, returned in rows.values()} <= {2, 2 * len(TASKS)}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("trunk", ["bpnet", "pomeranian_group", "cherimoya"])
def test_estimators_attribute_a_task_like_the_one_task_trunk(trunk: str):
    """Gradient, integrated gradients and DeepLIFT-SHAP of one task equal those of the
    one-task trunk with that task's scale and shift. The first site of the Cherimoya trunk
    is an activation, which DeepLIFT hooks itself."""
    pytest.importorskip("captum")
    pytest.importorskip("tangermeme")
    from cerberus.interpret import (
        LogCountsReadout,
        ReadoutBackend,
        deep_lift_shap,
        expected_integrated_gradients,
        saliency,
        shuffled_references,
    )

    model = film(trunk)
    randomize_conditioning(model)
    generator = np.random.default_rng(0)
    x = np.eye(4, dtype=np.float32)[generator.integers(0, 4, size=(2, INPUT_LEN))]
    x = np.ascontiguousarray(x.transpose(0, 2, 1))
    references = shuffled_references(x[0], 3, seed=0)

    task = 2
    weights = np.zeros(len(TASKS), dtype=np.float32)
    weights[task] = 1.0
    one = np.ones(1, dtype=np.float32)
    conditioned = LogCountsReadout(model)
    reference = LogCountsReadout(conditioned_one_task(trunk, model, task))

    expected = saliency(reference, x, one)
    assert np.abs(expected).max() > 0
    np.testing.assert_allclose(
        saliency(conditioned, x, weights), expected, rtol=1e-5, atol=1e-8
    )
    np.testing.assert_allclose(
        expected_integrated_gradients(
            ReadoutBackend(conditioned), x[0], references, weights, steps=4
        ).expected_ig,
        expected_integrated_gradients(
            ReadoutBackend(reference), x[0], references, one, steps=4
        ).expected_ig,
        rtol=1e-5,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        deep_lift_shap(conditioned, x, weights, references=references),
        deep_lift_shap(reference, x, one, references=references),
        rtol=1e-5,
        atol=1e-8,
    )


def test_gradients_reach_the_conditioning():
    model = film().train()
    x = sequences("pomeranian_group")
    model(x).log_counts[:, 1].sum().backward()
    # At initialization the generators are zero: they get a gradient, the embedding
    # (which acts through them) does not yet.
    for linear in model.generators:
        assert isinstance(linear, nn.Linear) and linear.weight.grad is not None
        assert linear.weight.grad.abs().sum() > 0
    assert model.embedding.weight.grad is not None
    assert model.embedding.weight.grad.abs().sum() == 0

    model.zero_grad()
    randomize_conditioning(model)
    model(x).log_counts[:, 1].sum().backward()
    gradient = model.embedding.weight.grad
    assert gradient is not None
    # Only the row of the task that was read.
    assert gradient[1].abs().sum() > 0
    assert gradient[0].abs().sum() == 0 and gradient[2].abs().sum() == 0


# --------------------------------------------------------------------------- weights


def test_state_dict_keeps_the_names_of_the_trunk():
    model = film()
    keys = set(model.state_dict())
    conditioning = {"embedding.weight"} | {
        f"generators.{i}.{part}"
        for i in range(len(model.sites))
        for part in ("weight", "bias")
    }
    single = plain_trunk("pomeranian_group", model)
    assert keys == conditioning | {f"trunk.{key}" for key in single.state_dict()}

    # A trained one-task trunk loads into the trunk; a whole model loads into another.
    randomize_conditioning(model)
    other = film(seed=7)
    other.trunk.load_state_dict(single.state_dict())
    other.load_state_dict(model.state_dict())
    x = sequences("pomeranian_group")
    with torch.no_grad():
        torch.testing.assert_close(other(x).logits, model(x).logits, rtol=0, atol=0)


@pytest.mark.parametrize(
    "duplicate", [copy.deepcopy, lambda model: pickle.loads(pickle.dumps(model))]
)
def test_a_copy_conditions_on_its_own_embedding(duplicate: Any):
    """The conditioning is a hook on the trunk's modules. In a copy of the model it must
    read the copy's embedding and generators, once per site."""
    model = film()
    randomize_conditioning(model)
    clone = duplicate(model)
    x = sequences("pomeranian_group")
    with torch.no_grad():
        before = model(x).log_counts.clone()
        torch.testing.assert_close(clone(x).log_counts, before, rtol=0, atol=0)

        randomize_conditioning(clone, seed=5)
        assert not torch.allclose(clone(x).log_counts, before)
        torch.testing.assert_close(model(x).log_counts, before, rtol=0, atol=0)
    modules = dict(clone.trunk.named_modules())
    assert [len(modules[site]._forward_hooks) for site in clone.sites] == [1] * len(
        clone.sites
    )
    # The rows per task are added once, at the input of the first site.
    assert [len(modules[site]._forward_pre_hooks) for site in clone.sites] == [1] + [
        0
    ] * (len(clone.sites) - 1)


# --------------------------------------------------------------------------- composition


@pytest.mark.parametrize("trunk", [name for name in TRUNKS if name != "pomeranian_k5"])
def test_as_the_accessibility_branch_of_a_bias_model(trunk: str):
    """The Tn5 bias wrapper builds it like any accessibility class, and the two branches
    combine as they do for per-task heads."""
    trunk_cls, trunk_args, sites = TRUNKS[trunk]
    torch.manual_seed(0)
    model = MultitaskChromBPNet(
        input_len=INPUT_LEN,
        output_len=OUTPUT_LEN,
        output_channels=TASKS,
        accessibility_cls="cerberus.models.film.MultitaskFiLM",
        accessibility_args={
            "trunk_cls": trunk_cls,
            "trunk_args": trunk_args,
            "sites": sites,
        },
        bias_args=_SMALL_BPNET,
    ).eval()
    assert isinstance(model.accessibility_model, MultitaskFiLM)
    randomize_conditioning(model.accessibility_model)
    x = sequences(trunk)
    with torch.no_grad():
        output, accessibility = model(x), model.accessibility_output(x)
    assert output.logits.shape == (2, len(TASKS), OUTPUT_LEN)
    assert output.log_counts.shape == accessibility.log_counts.shape == (2, len(TASKS))
    torch.testing.assert_close(
        accessibility.log_counts, model.accessibility_log_counts(x), rtol=0, atol=0
    )
    # One bias profile for every task: the tasks differ by the accessibility branch only.
    difference = output.logits[:, 0] - output.logits[:, 1]
    expected = accessibility.logits[:, 0] - accessibility.logits[:, 1]
    torch.testing.assert_close(difference, expected, rtol=1e-4, atol=1e-4)


# --------------------------------------------------------------------------- errors


class _Scalar(nn.Module):
    """A model with the constructor of a trunk that returns a tensor, not an output."""

    def __init__(self, input_len: int, output_len: int, **_: Any) -> None:
        super().__init__()
        self.conv = nn.Conv1d(4, 2, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).mean(dim=(1, 2))


class _Scale(nn.Module):
    def forward(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * scale


class _TwoArguments(nn.Module):
    """A trunk whose module ``mix`` takes the stream and a second argument."""

    def __init__(self, input_len: int, output_len: int, **_: Any) -> None:
        super().__init__()
        self.conv = nn.Conv1d(4, 2, kernel_size=1)
        self.mix = _Scale()
        self.head = nn.Conv1d(2, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> ProfileCountOutput:
        logits = self.head(self.mix(self.conv(x), torch.ones(())))
        return ProfileCountOutput(logits=logits, log_counts=logits.mean(dim=2))


@pytest.mark.parametrize(
    "changes, error, message",
    [
        ({"output_channels": ["only"]}, ValueError, "at least two output_channels"),
        ({"output_channels": None}, ValueError, "at least two output_channels"),
        ({"sites": ["tower"]}, ValueError, "has no sub-module 'tower'.*'stem', 'layers'"),
        ({"sites": [""]}, ValueError, "has no sub-module ''"),
        ({"sites": []}, ValueError, "sites must be a list of sub-module paths"),
        ({"sites": "layers"}, ValueError, "sites must be a list of sub-module paths"),
        ({"sites": ["layers", "layers.0"]}, ValueError, "more than once"),
        ({"sites": ["stem", "stem.0"]}, ValueError, "'stem' contains site 'stem.0'"),
        # The count head returns (B, 1): not the stream.
        ({"sites": ["count_mlp"]}, ValueError, "must return the .B, C, L. stream"),
        ({"trunk_cls": "cerberus.models.film.logger"}, TypeError, "trunk_cls must name"),
        ({"trunk_cls": _Scalar, "trunk_args": {}, "sites": ["conv"]}, ValueError,
         "one-channel ProfileCountOutput; _Scalar returned Tensor"),
        # The rows per task are added to the one argument of the first site.
        ({"trunk_cls": _TwoArguments, "trunk_args": {}, "sites": ["mix"]}, ValueError,
         "'mix' of _TwoArguments is the first to run and must take the stream as its one"),
        ({"trunk_cls": _TwoArguments, "trunk_args": {}, "sites": ["conv", "mix"]},
         None, ""),
    ],
)  # fmt: skip
def test_rejects(changes: dict[str, Any], error: type[Exception] | None, message: str):
    if error is None:  # a later site may take more than the stream
        film(**changes)
        return
    with pytest.raises(error, match=message):
        film(**changes)


def test_rejects_a_site_that_does_not_run():
    """BPNet with pre-activation blocks owns an input activation it does not call."""
    with pytest.raises(ValueError, match=r"\['iconv_act'\] of BPNet do not run"):
        film("bpnet", sites=["iconv_act", "res_layers"])
