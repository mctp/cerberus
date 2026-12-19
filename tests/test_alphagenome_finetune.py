"""AlphaGenomeFinetune against the alphagenome-pytorch port it wraps.

Uses random initialization (no released weights); parity of the released fold-1
weights with the JAX checkpoint is an experiment, not a unit test.
"""

from typing import Any, cast

import pytest
import torch
from torch import nn

pytest.importorskip("alphagenome_pytorch")

import alphagenome_pytorch as port  # noqa: E402  # pyright: ignore[reportMissingImports]

from cerberus import Quantity  # noqa: E402
from cerberus.config import DataConfig, ModelConfig  # noqa: E402
from cerberus.contrast import ContrastBasis  # noqa: E402
from cerberus.interpret import (  # noqa: E402
    AttributionTarget,
    ContrastReadout,
    LogCountsReadout,
)
from cerberus.models import AlphaGenomeFinetune  # noqa: E402
from cerberus.models.alphagenome import EMBEDDING_DIM, dtype_policy  # noqa: E402
from cerberus.module import instantiate_model  # noqa: E402
from cerberus.output import LogCountOutput, PeakRegressionOutput  # noqa: E402

TASKS = ["a", "b", "c"]


def _onehot(batch: int, length: int = 2048, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 4, (batch, length), generator=g)
    return torch.nn.functional.one_hot(codes, 4).float().transpose(1, 2)


@pytest.fixture(scope="module")
def model() -> AlphaGenomeFinetune:
    torch.manual_seed(0)
    return AlphaGenomeFinetune(output_channels=TASKS, precision="fp32").eval()


@pytest.fixture(scope="module")
def reference(model: AlphaGenomeFinetune) -> Any:
    """The full port model carrying the wrapper's trunk weights."""
    full = port.AlphaGenome(dtype_policy=dtype_policy("fp32")).eval()
    state = full.state_dict()
    for name in ("encoder", "organism_embed", "tower", "embedder_128bp"):
        for key, value in getattr(model, name).state_dict().items():
            state[f"{name}.{key}"] = value
    full.load_state_dict(state)
    return full


@pytest.fixture
def restore_precision(model: AlphaGenomeFinetune, reference: Any):
    yield
    model.policy = dtype_policy("fp32")
    reference.dtype_policy = dtype_policy("fp32")


def _port_embeddings(reference: Any, x: torch.Tensor) -> torch.Tensor:
    organism = torch.zeros(x.shape[0], dtype=torch.long)
    return reference.encode(x.transpose(1, 2), organism, resolutions=(128,))["embeddings_128bp"]


def test_embeddings_equal_port_encode_fp32(model: AlphaGenomeFinetune, reference: Any) -> None:
    x = _onehot(2)
    with torch.no_grad():
        ours = model.embed(x)
        theirs = _port_embeddings(reference, x)
    assert ours.shape == (2, 16, EMBEDDING_DIM)
    assert torch.equal(ours, theirs)


def test_embeddings_equal_port_bf16_under_autocast(model: AlphaGenomeFinetune, reference: Any, restore_precision: None) -> None:
    model.policy = dtype_policy("bf16")
    reference.dtype_policy = dtype_policy("bf16")
    x = _onehot(2, seed=1)
    with torch.no_grad():
        ours = model.embed(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            theirs = _port_embeddings(reference, x)
    assert ours.dtype == torch.bfloat16
    assert model.compute_dtype == torch.bfloat16
    assert torch.equal(ours, theirs)


def test_head_reads_flattened_embeddings_bin_major(model: AlphaGenomeFinetune) -> None:
    x = _onehot(2, seed=2)
    with torch.no_grad():
        model.offset.copy_(torch.tensor([0.5, -1.0, 2.0]))
        out = model(x)
        flat = model.embed(x).float().reshape(2, -1)
        expected = flat @ model.head.weight.T + model.head.bias + model.offset
        model.offset.zero_()
    assert isinstance(out, PeakRegressionOutput)
    assert out.predictions.shape == (2, len(TASKS))
    assert out.predictions.dtype == torch.float32
    torch.testing.assert_close(out.predictions, expected)


def test_bf16_trunk_keeps_float32_predictions(model: AlphaGenomeFinetune, restore_precision: None) -> None:
    model.policy = dtype_policy("bf16")
    with torch.no_grad():
        out = model(_onehot(1, seed=3))
    assert out.predictions.dtype == torch.float32


def test_only_the_128bp_path_is_kept(model: AlphaGenomeFinetune) -> None:
    children = {name for name, _ in model.named_children()}
    assert children == {"encoder", "organism_embed", "tower", "embedder_128bp", "head"}
    trunk = sum(p.numel() for p in model.trunk_parameters())
    total = sum(p.numel() for p in model.parameters())
    assert total - trunk == sum(p.numel() for p in model.head.parameters())
    assert model.head.in_features == 16 * EMBEDDING_DIM


def test_batchnorm_statistics_stay_fixed_in_training(model: AlphaGenomeFinetune) -> None:
    buffers = {k: v.clone() for k, v in model.named_buffers() if k.endswith("running_var")}
    assert buffers
    model.train()
    try:
        model(_onehot(1, seed=4)).predictions.sum().backward()
    finally:
        model.eval()
        model.zero_grad(set_to_none=True)
    for key, value in model.named_buffers():
        if key in buffers:
            assert torch.equal(value, buffers[key]), key


def test_gradients_reach_the_first_convolution(model: AlphaGenomeFinetune) -> None:
    model.zero_grad(set_to_none=True)
    model(_onehot(1, seed=5)).predictions.sum().backward()
    conv = cast(nn.Conv1d, model.encoder.get_submodule("dna_embedder.conv1"))
    grad = conv.weight.grad
    model.zero_grad(set_to_none=True)
    assert grad is not None and torch.count_nonzero(grad) > 0


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"input_len": 2000}, "multiple of 2048"),
        ({"precision": "fp16"}, "precision"),
        ({"organism_index": 2}, "organism_index"),
        ({"input_channels": ["A", "C", "G", "T", "atac"]}, "one-hot DNA only"),
        ({"input_channels": ["T", "G", "C", "A"]}, "one-hot DNA only"),
    ],
)
def test_invalid_construction(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        AlphaGenomeFinetune(output_channels=TASKS, **kwargs)


def test_built_by_instantiate_model() -> None:
    """``ModelConfig.model_cls`` can name the class: the shared arguments are accepted."""
    model_config = ModelConfig.model_construct(
        name="ag",
        model_cls="cerberus.models.AlphaGenomeFinetune",
        loss_cls="cerberus.loss.LogCountSoftmaxKLLoss",
        loss_args={},
        metrics_cls="cerberus.metrics.LogCountRegressionMetricCollection",
        metrics_args={},
        model_args={"input_channels": ["A", "C", "G", "T"], "output_channels": TASKS, "precision": "fp32"},
        pretrained=[],
        count_pseudocount=0.0,
    )
    data_config = DataConfig.model_construct(
        input_len=2048,
        output_len=1000,
        output_bin_size=4,
        inputs={},
        targets={},
        encoding="ACGT",
        max_jitter=0,
        log_transform=False,
        reverse_complement=False,
        target_scale=1.0,
        use_sequence=True,
    )
    model = instantiate_model(model_config, data_config)
    assert isinstance(model, AlphaGenomeFinetune)
    assert (model.input_len, model.output_len, model.output_bin_size) == (2048, 1000, 4)
    assert model.output_channels == TASKS and model.precision == "fp32"
    with torch.no_grad():
        assert model(_onehot(1, seed=6)).predictions.shape == (1, len(TASKS))


def test_quantity_and_readouts_read_the_log_count_head(model: AlphaGenomeFinetune) -> None:
    """The fine-tuned head is read through the same ``Quantity`` as a profile + count model."""
    x = _onehot(2, seed=7)
    with torch.no_grad():
        assert isinstance(model(x), LogCountOutput)
        predictions = model(x).predictions
        torch.testing.assert_close(
            Quantity("log_counts").predicted(model(x)), predictions, rtol=0, atol=0
        )
        torch.testing.assert_close(
            Quantity("log_counts").readout(model)(x), predictions, rtol=0, atol=0
        )
        torch.testing.assert_close(LogCountsReadout(model)(x), predictions, rtol=0, atol=0)
        basis = ContrastBasis.one_vs_rest(len(TASKS))
        one_vs_rest = ContrastReadout(LogCountsReadout(model), basis)(x)
        torch.testing.assert_close(one_vs_rest, basis.project(predictions), rtol=0, atol=0)
        torch.testing.assert_close(
            AttributionTarget(model, "one_vs_rest_log_counts", 1)(x),
            one_vs_rest[:, 1],
            rtol=0,
            atol=0,
        )
        with pytest.raises(ValueError, match="reads profile logits and LogCountOutput"):
            Quantity("profile_shape").readout(model)(x)
        with pytest.raises(ValueError, match="reads profile logits"):
            AttributionTarget(model, "profile_window_sum", 1)(x)


def test_input_gradient_of_a_log_count_contrast(model: AlphaGenomeFinetune) -> None:
    """What an attribution method differentiates: one contrast of the log counts."""
    x = _onehot(1, seed=8).requires_grad_(True)
    AttributionTarget(model, "delta_log_counts", (0, 2))(x).sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape
    assert torch.count_nonzero(x.grad) > 0


def test_input_shape_is_checked(model: AlphaGenomeFinetune) -> None:
    with pytest.raises(ValueError, match="input length"):
        model(_onehot(1, length=4096))
    with pytest.raises(ValueError, match=r"\(B, 4, L\)"):
        model(torch.zeros(1, 2048, 4))
