"""Tests for MultitaskBPNet, MultitaskBPNetLoss, and DifferentialCountLoss.

Covers:
- MultitaskBPNet forward pass shape and per-channel count outputs
- MultitaskBPNet validation (requires ≥2 output channels, predict_total_count=False)
- MultitaskBPNetLoss fixed hyperparameter enforcement
- DifferentialCountLoss: delta derived from (B, N, L) targets
- DifferentialCountLoss validation errors
- Round-trip: MultitaskBPNet → MultitaskBPNetLoss (Phase 1)
- Round-trip: MultitaskBPNet → DifferentialCountLoss (Phase 2)
"""

import pytest
import torch

from cerberus.loss import CosineMSELogLoss, DifferentialCountLoss
from cerberus.models.bpnet import (
    JointBPNetMetricCollection,
    MultitaskBPNet,
    MultitaskBPNetCosineLoss,
    MultitaskBPNetCosineMSELogLoss,
    MultitaskBPNetDynamicCosineLoss,
    MultitaskBPNetJointDifferentialLoss,
    MultitaskBPNetLoss,
)
from cerberus.output import ProfileCountOutput

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

BATCH = 4
INPUT_LEN = 1200
OUTPUT_LEN = 1000
FILTERS = 16
N_LAYERS = 2
CONDITIONS = ["ctrl", "treat"]


@pytest.fixture
def model():
    return MultitaskBPNet(
        output_channels=CONDITIONS,
        input_len=INPUT_LEN,
        output_len=OUTPUT_LEN,
        filters=FILTERS,
        n_dilated_layers=N_LAYERS,
    )


@pytest.fixture
def seq():
    return torch.zeros(BATCH, 4, INPUT_LEN)


@pytest.fixture
def targets_2cond():
    """Absolute count targets for 2 conditions, (B, N, L)."""
    return torch.rand(BATCH, len(CONDITIONS), OUTPUT_LEN) * 10


# ---------------------------------------------------------------------------
# MultitaskBPNet
# ---------------------------------------------------------------------------


def test_multitask_bpnet_forward_shape(model, seq):
    out = model(seq)
    assert isinstance(out, ProfileCountOutput)
    assert out.logits.shape == (BATCH, len(CONDITIONS), OUTPUT_LEN)
    assert out.log_counts.shape == (BATCH, len(CONDITIONS))


def test_multitask_bpnet_predict_total_count_is_false(model):
    """predict_total_count must always be False."""
    assert model.predict_total_count is False


@pytest.mark.parametrize("channels", [[], ["only_one"]])
def test_multitask_bpnet_requires_at_least_two_channels(channels):
    with pytest.raises(ValueError, match="at least 2"):
        MultitaskBPNet(output_channels=channels, input_len=500, output_len=300)


def test_multitask_bpnet_three_conditions():
    model3 = MultitaskBPNet(
        output_channels=["a", "b", "c"],
        input_len=INPUT_LEN,
        output_len=OUTPUT_LEN,
        filters=FILTERS,
        n_dilated_layers=N_LAYERS,
    )
    seq = torch.zeros(BATCH, 4, INPUT_LEN)
    out = model3(seq)
    assert out.logits.shape == (BATCH, 3, OUTPUT_LEN)
    assert out.log_counts.shape == (BATCH, 3)


# ---------------------------------------------------------------------------
# MultitaskBPNetLoss
# ---------------------------------------------------------------------------


def test_multitask_bpnet_loss_fixed_params():
    loss = MultitaskBPNetLoss()
    assert loss.count_per_channel is True
    assert loss.average_channels is True
    assert loss.flatten_channels is False
    assert loss.log1p_targets is False


def test_multitask_bpnet_loss_alpha_beta():
    loss = MultitaskBPNetLoss(alpha=2.0, beta=0.5)
    assert loss.count_weight == 2.0
    assert loss.profile_weight == 0.5


@pytest.mark.parametrize(
    "override_kwarg,conflicting_value",
    [
        ("count_per_channel", False),
        ("log1p_targets", True),
        ("flatten_channels", True),
    ],
)
def test_multitask_bpnet_loss_warns_on_override(override_kwarg, conflicting_value):
    """Override a pinned kwarg → a warning record is emitted on the bpnet logger.

    Attaches a local handler to the ``cerberus.models.bpnet`` logger so the
    assertion is independent of whether ``cerberus.setup_logging`` has been
    called elsewhere in the test session (which sets propagate=False and
    breaks caplog capture of ``cerberus.*`` loggers).
    """
    import logging

    records: list[logging.LogRecord] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _ListHandler(level=logging.WARNING)
    bpnet_logger = logging.getLogger("cerberus.models.bpnet")
    bpnet_logger.addHandler(handler)
    try:
        MultitaskBPNetLoss(**{override_kwarg: conflicting_value})
    finally:
        bpnet_logger.removeHandler(handler)

    assert any(override_kwarg in r.getMessage() for r in records)


def test_multitask_bpnet_loss_phase1_roundtrip(model, seq, targets_2cond):
    loss_fn = MultitaskBPNetLoss()
    out = model(seq)
    loss = loss_fn(out, targets_2cond)
    assert loss.ndim == 0
    assert loss.item() > 0
    loss.backward()


def test_multitask_cosine_loss_matches_linear_count_formula():
    targets = torch.zeros(2, 3, 4)
    target_counts = torch.tensor([[1.0, 2.0, 3.0], [4.0, 1.0, 2.0]])
    targets[:, :, 0] = target_counts
    predicted_counts = torch.tensor([[3.0, 2.0, 1.0], [2.0, 1.0, 4.0]])
    output = ProfileCountOutput(
        logits=torch.zeros_like(targets),
        log_counts=torch.log(predicted_counts + 7.0),
    )
    loss_fn = MultitaskBPNetCosineLoss(
        alpha=2.0,
        beta=0.5,
        cosine_weight=11.0,
        count_pseudocount=7.0,
    )
    components = loss_fn.loss_components(output, targets)
    expected_cosine = (
        1.0
        - torch.nn.functional.cosine_similarity(predicted_counts, target_counts, dim=-1)
    ).mean()
    expected_total = (
        0.5 * components["profile_loss"]
        + 2.0 * components["count_loss"]
        + 11.0 * expected_cosine
    )

    torch.testing.assert_close(components["cosine_loss"], expected_cosine)
    torch.testing.assert_close(loss_fn(output, targets), expected_total)


def test_multitask_cosine_loss_survives_count_head_overshoot():
    """An overshooting count head must not overflow float32 into NaN."""
    targets = torch.zeros(2, 3, 4)
    targets[:, :, 0] = torch.tensor([[1.0, 2.0, 3.0], [4.0, 1.0, 2.0]])
    # 120 is far past float32's exp ceiling of ~88 and is reachable within a
    # handful of optimizer steps when the count head starts orders of magnitude
    # below the target scale.
    log_counts = torch.full((2, 3), 120.0, requires_grad=True)
    output = ProfileCountOutput(logits=torch.zeros_like(targets), log_counts=log_counts)
    loss_fn = MultitaskBPNetCosineLoss(
        alpha=2.0, beta=0.5, cosine_weight=11.0, count_pseudocount=1.0
    )

    loss = loss_fn(output, targets)
    assert torch.isfinite(loss)
    loss.backward()
    gradient = log_counts.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()


def test_multitask_cosine_weight_zero_is_standard_loss():
    targets = torch.rand(3, 2, 8)
    output = ProfileCountOutput(
        logits=torch.randn(3, 2, 8),
        log_counts=torch.randn(3, 2),
    )
    standard = MultitaskBPNetLoss(alpha=2.0, beta=0.5, count_pseudocount=3.0)
    cosine = MultitaskBPNetCosineLoss(
        alpha=2.0,
        beta=0.5,
        cosine_weight=0.0,
        count_pseudocount=3.0,
    )
    torch.testing.assert_close(cosine(output, targets), standard(output, targets))


@pytest.mark.parametrize(
    ("count_anchor_weight", "dynamic_cosine_scale"),
    [(1.0, 1.0), (0.0, 4.5)],
)
def test_multitask_dynamic_cosine_loss_matches_declared_objective(
    count_anchor_weight: float,
    dynamic_cosine_scale: float,
):
    targets = torch.zeros(2, 3, 4)
    target_counts = torch.tensor([[1.0, 2.0, 3.0], [4.0, 1.0, 2.0]])
    targets[:, :, 0] = target_counts
    predicted_counts = torch.tensor(
        [[3.0, 2.0, 1.0], [2.0, 1.0, 4.0]], requires_grad=True
    )
    output = ProfileCountOutput(
        logits=torch.zeros_like(targets),
        log_counts=torch.log(predicted_counts + 7.0),
    )
    alpha = 2.0
    beta = 0.5
    loss_fn = MultitaskBPNetDynamicCosineLoss(
        alpha=alpha,
        beta=beta,
        dynamic_cosine_scale=dynamic_cosine_scale,
        count_anchor_weight=count_anchor_weight,
        count_pseudocount=7.0,
    )

    components = loss_fn.loss_components(output, targets)
    weighted_count = alpha * components["count_loss"]
    expected_dynamic_weight = dynamic_cosine_scale * weighted_count
    expected_dynamic_loss = expected_dynamic_weight * components["cosine_loss"]
    expected_total = (
        beta * components["profile_loss"]
        + count_anchor_weight * weighted_count
        + expected_dynamic_loss
    )

    torch.testing.assert_close(components["weighted_count_loss"], weighted_count)
    torch.testing.assert_close(
        components["dynamic_cosine_weight"], expected_dynamic_weight
    )
    torch.testing.assert_close(components["dynamic_cosine_loss"], expected_dynamic_loss)
    torch.testing.assert_close(loss_fn(output, targets), expected_total)
    expected_total.backward()
    assert predicted_counts.grad is not None
    assert torch.isfinite(predicted_counts.grad).all()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dynamic_cosine_scale": -1.0}, "dynamic_cosine_scale"),
        ({"count_anchor_weight": -1.0}, "count_anchor_weight"),
    ],
)
def test_multitask_dynamic_cosine_loss_rejects_negative_weights(
    kwargs: dict[str, float], message: str
):
    with pytest.raises(ValueError, match=message):
        MultitaskBPNetDynamicCosineLoss(**kwargs)


def test_multitask_cosine_component_is_scale_invariant_and_differentiable():
    targets = torch.rand(3, 4, 9)
    log_counts = torch.randn(3, 4, requires_grad=True)
    output = ProfileCountOutput(
        logits=torch.randn(3, 4, 9),
        log_counts=log_counts,
    )
    loss_fn = MultitaskBPNetCosineLoss(cosine_weight=100.0, count_pseudocount=0.0)
    original = loss_fn.loss_components(output, targets)["cosine_loss"]
    scaled = loss_fn.loss_components(output, targets * 13.0)["cosine_loss"]
    torch.testing.assert_close(original, scaled)

    (100.0 * original).backward()
    assert log_counts.grad is not None
    assert torch.isfinite(log_counts.grad).all()
    assert log_counts.grad.abs().sum() > 0


def test_multitask_crested_loss_matches_mean_count_formula_and_ignores_profiles():
    targets = torch.zeros(2, 3, 4)
    target_totals = torch.tensor([[1.0, 2.0, 3.0], [4.0, 1.0, 2.0]])
    targets[:, :, 0] = target_totals
    predicted_totals = torch.tensor(
        [[3.0, 2.0, 1.0], [2.0, 1.0, 4.0]], requires_grad=True
    )
    log_counts = torch.log(predicted_totals + 7.0)
    first = ProfileCountOutput(
        logits=torch.randn_like(targets),
        log_counts=log_counts,
    )
    second = ProfileCountOutput(
        logits=torch.randn_like(targets) * 100.0,
        log_counts=log_counts,
    )
    observed = MultitaskBPNetCosineMSELogLoss(
        max_weight=100.0,
        multiplier=1000.0,
        count_pseudocount=7.0,
    )
    expected = CosineMSELogLoss(max_weight=100.0, multiplier=1000.0)

    observed_components = observed.loss_components(first, targets)
    expected_components = expected.loss_components(
        predicted_totals / targets.shape[-1], targets.mean(dim=-1)
    )
    assert observed.uses_count_pseudocount is True
    for key in expected_components:
        torch.testing.assert_close(observed_components[key], expected_components[key])
    torch.testing.assert_close(observed(first, targets), observed(second, targets))

    observed(first, targets).backward()
    assert predicted_totals.grad is not None
    assert torch.isfinite(predicted_totals.grad).all()


def test_multitask_crested_loss_rejects_wrong_contracts():
    loss_fn = MultitaskBPNetCosineMSELogLoss()
    with pytest.raises(TypeError, match="requires ProfileCountOutput"):
        loss_fn(torch.zeros(2, 3), torch.zeros(2, 3, 4))
    output = ProfileCountOutput(
        logits=torch.zeros(2, 3, 4),
        log_counts=torch.zeros(2, 3),
    )
    with pytest.raises(ValueError, match=r"requires targets shaped \(B, C, L\)"):
        loss_fn(output, torch.zeros(2, 3))


def test_multitask_crested_loss_adds_chrombpnet_accessibility_l2():
    targets = torch.rand(2, 3, 4)
    output = ProfileCountOutput(
        logits=torch.randn_like(targets),
        log_counts=torch.randn(2, 3),
        regularization_loss=torch.full((2,), 0.25),
    )
    unregularized_output = ProfileCountOutput(
        logits=output.logits,
        log_counts=output.log_counts,
    )
    loss_fn = MultitaskBPNetCosineMSELogLoss()

    regularized_components = loss_fn.loss_components(output, targets)
    torch.testing.assert_close(
        regularized_components["regularization_loss"], torch.tensor(0.25)
    )
    torch.testing.assert_close(
        loss_fn(output, targets) - loss_fn(unregularized_output, targets),
        torch.tensor(0.25),
    )


def test_multitask_cosine_inversion_matches_direct_formula():
    log_counts = torch.tensor(
        [[1.2, 2.4, 0.7], [3.1, 1.8, 2.2]],
        requires_grad=True,
    )
    targets = torch.rand(2, 3, 5)
    output = ProfileCountOutput(
        logits=torch.randn(2, 3, 5),
        log_counts=log_counts,
    )
    loss_fn = MultitaskBPNetCosineLoss(
        cosine_weight=100.0,
        count_pseudocount=7.0,
    )
    observed = loss_fn.loss_components(output, targets)["cosine_loss"]
    direct_counts = torch.exp(log_counts) - 7.0
    expected = (
        1.0
        - torch.nn.functional.cosine_similarity(
            direct_counts, targets.sum(dim=-1), dim=-1
        )
    ).mean()

    torch.testing.assert_close(observed, expected)


def test_joint_differential_loss_adds_delta_with_count_weight():
    """Joint loss = beta*profile + alpha*count + alpha*delta by default."""
    alpha = 2.0
    beta = 0.5
    loss_fn = MultitaskBPNetJointDifferentialLoss(alpha=alpha, beta=beta)
    out = _make_output(torch.zeros(2, 2))
    targets = _bnl_targets_with_known_delta(
        torch.tensor([3.0, 7.0]),
        torch.tensor([15.0, 1.0]),
        n_channels=2,
        output_len=OUTPUT_LEN,
    )

    components = loss_fn.loss_components(out, targets)
    expected = (
        beta * components["profile_loss"]
        + alpha * components["count_loss"]
        + alpha * components["delta_loss"]
    )

    assert loss_fn.delta_weight == alpha
    torch.testing.assert_close(loss_fn(out, targets), expected)


def test_joint_metric_collection_reports_absolute_and_delta_metrics():
    metrics = JointBPNetMetricCollection(cond_a_idx=0, cond_b_idx=1)
    assert "mse_profile" in metrics
    assert "pearson_log_counts" in metrics
    assert "mse_delta_log_counts" in metrics
    assert "rmse_delta_log_counts" in metrics
    assert "pearson_delta_log_counts" in metrics


def test_joint_classes_exported_from_models_package():
    """The joint loss/metrics are part of the public cerberus.models API."""
    from cerberus import models

    assert (
        models.MultitaskBPNetJointDifferentialLoss
        is MultitaskBPNetJointDifferentialLoss
    )
    assert models.JointBPNetMetricCollection is JointBPNetMetricCollection


def test_joint_differential_loss_can_use_separate_delta_count_pseudocount():
    loss_fn = MultitaskBPNetJointDifferentialLoss(
        count_pseudocount=1.0,
        delta_count_pseudocount=7.0,
    )
    assert loss_fn.count_pseudocount == 1.0
    assert loss_fn.delta_count_pseudocount == 7.0
    assert loss_fn._differential_loss.delta_count_pseudocount == 7.0


def test_joint_metrics_can_use_separate_delta_count_pseudocount():
    metrics = JointBPNetMetricCollection(
        count_pseudocount=1.0,
        delta_count_pseudocount=7.0,
    )
    assert metrics["mse_log_counts"].count_pseudocount == 1.0
    assert metrics["mse_delta_log_counts"].delta_count_pseudocount == 7.0


def test_joint_delta_count_pseudocount_is_forwarded_to_metrics_from_loss_args():
    from cerberus.config import ModelConfig
    from cerberus.module import instantiate_metrics_and_loss

    config = ModelConfig.model_construct(
        name="joint",
        model_cls="cerberus.models.bpnet.MultitaskBPNet",
        loss_cls="cerberus.models.bpnet.MultitaskBPNetJointDifferentialLoss",
        loss_args={
            "cond_a_idx": 0,
            "cond_b_idx": 1,
            "delta_count_pseudocount": 7.0,
        },
        metrics_cls="cerberus.models.bpnet.JointBPNetMetricCollection",
        metrics_args={"cond_a_idx": 0, "cond_b_idx": 1},
        model_args={"output_channels": ["a", "b"]},
        pretrained=[],
        count_pseudocount=1.0,
    )

    metrics, criterion = instantiate_metrics_and_loss(config)
    assert isinstance(criterion, MultitaskBPNetJointDifferentialLoss)
    assert criterion.count_pseudocount == 1.0
    assert criterion.delta_count_pseudocount == 7.0
    assert metrics["mse_log_counts"].count_pseudocount == 1.0
    assert metrics["mse_delta_log_counts"].delta_count_pseudocount == 7.0


# ---------------------------------------------------------------------------
# DifferentialCountLoss — basic
# ---------------------------------------------------------------------------


def _make_output(
    log_counts: torch.Tensor, output_len: int = OUTPUT_LEN
) -> ProfileCountOutput:
    """Create a ProfileCountOutput with dummy logits."""
    B, N = log_counts.shape
    logits = torch.zeros(B, N, output_len)
    return ProfileCountOutput(logits=logits, log_counts=log_counts)


def _pred_delta_from_log_counts(
    log_counts: torch.Tensor,
    pc: float,
    cond_a_idx: int = 0,
    cond_b_idx: int = 1,
) -> torch.Tensor:
    if pc == 0:
        return log_counts[:, cond_b_idx] - log_counts[:, cond_a_idx]
    log_pc = log_counts.new_tensor(float(pc)).log()
    return torch.logaddexp(log_counts[:, cond_b_idx], log_pc) - torch.logaddexp(
        log_counts[:, cond_a_idx], log_pc
    )


def _bnl_targets_with_known_delta(
    sum_a: torch.Tensor,
    sum_b: torch.Tensor,
    n_channels: int,
    output_len: int,
) -> torch.Tensor:
    """Build a ``(B, N, L)`` target tensor whose per-channel length-sums are exact.

    Channels 0 (``A``) and 1 (``B``) get constant per-length values so their
    length-sums equal ``sum_a`` and ``sum_b`` (non-negative) exactly. All
    other channels are zero.
    """
    B = sum_a.shape[0]
    t = torch.zeros(B, n_channels, output_len)
    t[:, 0, :] = (sum_a / output_len).view(B, 1)
    t[:, 1, :] = (sum_b / output_len).view(B, 1)
    return t


def test_differential_count_loss_derives_delta_from_targets():
    """Delta is derived from (B, N, L) targets: log((sum_B + pc) / (sum_A + pc))."""
    pc = 1.0
    loss_fn = DifferentialCountLoss(
        cond_a_idx=0, cond_b_idx=1, delta_count_pseudocount=pc
    )
    sum_a = torch.tensor([3.0, 1.0, 7.0, 2.0])
    sum_b = torch.tensor([15.0, 3.0, 1.0, 2.0])
    targets = _bnl_targets_with_known_delta(
        sum_a, sum_b, n_channels=2, output_len=OUTPUT_LEN
    )
    # If the model's count-scale predictions match the target sums, MSE is zero.
    log_counts = torch.stack([sum_a.log(), sum_b.log()], dim=1)
    out = _make_output(log_counts)

    loss = loss_fn(out, targets)
    assert loss.ndim == 0
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_differential_count_loss_nonzero_when_prediction_off():
    """Shifting the prediction by a constant moves MSE predictably."""
    pc = 1.0
    loss_fn = DifferentialCountLoss(
        cond_a_idx=0, cond_b_idx=1, delta_count_pseudocount=pc
    )
    sum_a = torch.tensor([3.0, 7.0])
    sum_b = torch.tensor([15.0, 1.0])
    targets = _bnl_targets_with_known_delta(sum_a, sum_b, 2, OUTPUT_LEN)
    # Zero prediction → MSE equals mean(expected_delta ** 2).
    expected_delta = torch.log((sum_b + pc) / (sum_a + pc))
    out = _make_output(torch.zeros(2, 2))
    loss = loss_fn(out, targets)
    assert loss.item() == pytest.approx((expected_delta**2).mean().item(), rel=1e-6)


def test_differential_count_loss_pseudocount_affects_target():
    """Changing ``delta_count_pseudocount`` changes the derived delta target."""
    sum_a = torch.tensor([0.0])
    sum_b = torch.tensor([1.0])
    targets = _bnl_targets_with_known_delta(sum_a, sum_b, 2, OUTPUT_LEN)
    out = _make_output(torch.zeros(1, 2))
    loss_small = DifferentialCountLoss(delta_count_pseudocount=0.1)(out, targets)
    loss_large = DifferentialCountLoss(delta_count_pseudocount=100.0)(out, targets)
    # Larger pseudocount → smaller |log ratio| → smaller MSE
    assert loss_large.item() < loss_small.item()


def test_differential_count_loss_components_has_only_delta_loss():
    loss_fn = DifferentialCountLoss(cond_a_idx=0, cond_b_idx=1)
    out = _make_output(torch.zeros(2, 2))
    targets = torch.zeros(2, 2, OUTPUT_LEN)
    comps = loss_fn.loss_components(out, targets)
    assert set(comps.keys()) == {"delta_loss"}


def test_differential_count_loss_same_idx_raises():
    with pytest.raises(ValueError, match="must differ"):
        DifferentialCountLoss(cond_a_idx=1, cond_b_idx=1)


def test_differential_count_loss_out_of_range_idx():
    loss_fn = DifferentialCountLoss(cond_a_idx=0, cond_b_idx=5)
    out = _make_output(torch.zeros(2, 2))  # only 2 channels
    targets = torch.zeros(2, 2, OUTPUT_LEN)
    with pytest.raises(ValueError, match="out of range"):
        loss_fn(out, targets)


def test_differential_count_loss_wrong_output_type():
    loss_fn = DifferentialCountLoss()
    with pytest.raises(TypeError, match="ProfileCountOutput"):
        loss_fn("not_an_output", torch.zeros(2, 2, OUTPUT_LEN))


def test_differential_count_loss_rejects_2d_targets():
    """Targets must be (B, N, L); a (B, N) shape must raise clearly."""
    loss_fn = DifferentialCountLoss(cond_a_idx=0, cond_b_idx=1)
    out = _make_output(torch.zeros(2, 2))
    with pytest.raises(ValueError, match="shape \\(B, N, L\\)"):
        loss_fn(out, torch.zeros(2, 2))


def test_differential_count_loss_rejects_too_few_target_channels():
    """Targets with fewer channels than max(cond_a, cond_b)+1 must raise."""
    loss_fn = DifferentialCountLoss(cond_a_idx=0, cond_b_idx=1)
    out = _make_output(torch.zeros(2, 2))
    with pytest.raises(ValueError, match="at least 2 channels"):
        loss_fn(out, torch.zeros(2, 1, OUTPUT_LEN))


@pytest.mark.parametrize(
    "cond_a,cond_b",
    [(-1, 1), (0, -2), (-3, -1)],
)
def test_differential_count_loss_rejects_negative_idx(cond_a, cond_b):
    """Negative indices silently select the last channel — reject at init."""
    with pytest.raises(ValueError, match="must be non-negative"):
        DifferentialCountLoss(cond_a_idx=cond_a, cond_b_idx=cond_b)


# ---------------------------------------------------------------------------
# DifferentialCountLoss — hidden-assumption regression guards
# ---------------------------------------------------------------------------


def test_differential_count_loss_swapping_idx_negates_prediction_term():
    """Sign convention: ``delta = log((exp(log_B) + pc) / (exp(log_A) + pc))``.

    Swapping ``cond_a_idx`` and ``cond_b_idx`` must negate the predicted-
    delta term. Regression guard against anyone flipping the subtraction
    order in :meth:`DifferentialCountLoss._delta_loss` (which would produce
    numerically-valid but sign-inverted supervision).
    """
    pc = 1.0
    sum_a = torch.tensor([3.0, 7.0])
    sum_b = torch.tensor([15.0, 1.0])
    targets = _bnl_targets_with_known_delta(sum_a, sum_b, 2, OUTPUT_LEN)

    log_counts = torch.tensor([[0.0, 2.0], [1.0, 3.0]])  # B - A is positive here
    out = _make_output(log_counts)

    ab = DifferentialCountLoss(cond_a_idx=0, cond_b_idx=1)(out, targets)
    ba = DifferentialCountLoss(cond_a_idx=1, cond_b_idx=0)(out, targets)

    # target_delta also flips sign under the swap, and MSE is invariant to a
    # shared sign flip (since (-x) - (-y) == -(x - y) and MSE squares). The
    # two calls should produce IDENTICAL scalars — if they diverge, either
    # the predicted or target term isn't symmetric with respect to the swap.
    torch.testing.assert_close(ab, ba)

    # Stronger: sanity-check the reversed (B, A) loss against hand-computed.
    expected_delta_ba = torch.log((sum_a + pc) / (sum_b + pc))
    delta_pred_ba = _pred_delta_from_log_counts(
        log_counts, pc, cond_a_idx=1, cond_b_idx=0
    )
    expected_loss_ba = ((delta_pred_ba - expected_delta_ba) ** 2).mean()
    assert ba.item() == pytest.approx(expected_loss_ba.item(), rel=1e-6)


def test_differential_count_loss_ignores_batch_context_kwargs():
    """``forward`` must accept arbitrary batch-context kwargs without raising.

    :class:`cerberus.module.CerberusModule._shared_step` passes the full
    batch context (everything except ``inputs`` / ``targets``) as kwargs;
    :class:`DalmatianLoss` uses ``interval_source``. If a future refactor
    makes ``DifferentialCountLoss.forward`` strict about kwargs, multi-task
    training with e.g. a peak sampler would break at the first batch.
    """
    loss_fn = DifferentialCountLoss(cond_a_idx=0, cond_b_idx=1)
    out = _make_output(torch.zeros(2, 2))
    targets = torch.zeros(2, 2, OUTPUT_LEN)
    # Typical batch-context keys that flow through _shared_step.
    loss = loss_fn(
        out,
        targets,
        interval_source=["IntervalSampler"] * 2,
        intervals=None,
        log2fc=torch.zeros(
            2
        ),  # formerly a supported kwarg — must be ignored, not raise.
    )
    assert loss.ndim == 0


def test_differential_count_loss_components_matches_forward():
    """``loss_components['delta_loss']`` and ``forward`` return equal scalars.

    Both paths share ``_delta_loss``; this guards against anyone introducing
    divergence (e.g. applying a reduction in one path and not the other).
    """
    loss_fn = DifferentialCountLoss(cond_a_idx=0, cond_b_idx=1)
    log_counts = torch.tensor([[1.0, 2.5], [0.0, 1.0]])
    out = _make_output(log_counts)
    targets = _bnl_targets_with_known_delta(
        torch.tensor([3.0, 5.0]),
        torch.tensor([11.0, 1.0]),
        2,
        OUTPUT_LEN,
    )
    loss = loss_fn(out, targets)
    components = loss_fn.loss_components(out, targets)
    torch.testing.assert_close(components["delta_loss"], loss)


def test_differential_count_loss_gradient_reaches_log_counts():
    """Gradient of the loss wrt ``outputs.log_counts`` must be nonzero
    for a nonzero residual. Regression guard against anyone detaching
    ``log_counts`` before the subtraction or otherwise breaking the
    differentiable path from loss → model count head.
    """
    loss_fn = DifferentialCountLoss(cond_a_idx=0, cond_b_idx=1)
    log_counts = torch.tensor([[0.0, 0.5], [1.0, 2.0]], requires_grad=True)
    out = ProfileCountOutput(
        logits=torch.zeros(2, 2, OUTPUT_LEN),
        log_counts=log_counts,
    )
    # Non-trivial target so the residual is nonzero.
    targets = _bnl_targets_with_known_delta(
        torch.tensor([3.0, 7.0]),
        torch.tensor([15.0, 3.0]),
        2,
        OUTPUT_LEN,
    )
    loss_fn(out, targets).backward()
    assert log_counts.grad is not None
    assert torch.any(log_counts.grad != 0.0)
    # Gradient on the unused channels (there are none here — only 2 conds)
    # would also be zero; channels 0 and 1 should both see signal.
    assert log_counts.grad[:, 0].abs().sum() > 0
    assert log_counts.grad[:, 1].abs().sum() > 0


def test_differential_count_loss_prediction_pseudocount_dampens_low_counts():
    """The same predicted fold-change is penalized less at low abundance."""
    pc = 1.4
    loss_fn = DifferentialCountLoss(delta_count_pseudocount=pc)
    targets = _bnl_targets_with_known_delta(
        torch.tensor([5.0]),
        torch.tensor([5.0]),
        2,
        OUTPUT_LEN,
    )

    low_counts = torch.tensor([[0.1, 1.0]]).log()
    high_counts = torch.tensor([[100.0, 1000.0]]).log()

    low_loss = loss_fn(_make_output(low_counts), targets)
    high_loss = loss_fn(_make_output(high_counts), targets)
    assert low_loss.item() < high_loss.item()


def test_differential_count_loss_integer_targets_work():
    """Integer-dtype targets must produce the right answer (not crash)."""
    pc = 1.0
    loss_fn = DifferentialCountLoss(delta_count_pseudocount=pc)
    # ``targets.float().sum(-1)`` should cast correctly.
    targets = torch.zeros(1, 2, OUTPUT_LEN, dtype=torch.int64)
    targets[0, 0, :3] = 1  # sum_a = 3
    targets[0, 1, :7] = 1  # sum_b = 7

    log_counts = torch.zeros(1, 2)
    out = _make_output(log_counts)
    loss = loss_fn(out, targets)
    expected = torch.log(torch.tensor((7.0 + pc) / (3.0 + pc))) ** 2
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)


def test_differential_count_loss_rejects_1d_targets():
    """Shape contract: targets must be 3-D. A bare ``(B,)`` raises cleanly."""
    loss_fn = DifferentialCountLoss(cond_a_idx=0, cond_b_idx=1)
    out = _make_output(torch.zeros(2, 2))
    with pytest.raises(ValueError, match=r"shape \(B, N, L\)"):
        loss_fn(out, torch.zeros(2))


def test_differential_count_loss_rejects_4d_targets():
    """Shape contract: 4-D inputs are not supported even if one dim == 1."""
    loss_fn = DifferentialCountLoss(cond_a_idx=0, cond_b_idx=1)
    out = _make_output(torch.zeros(2, 2))
    with pytest.raises(ValueError, match=r"shape \(B, N, L\)"):
        loss_fn(out, torch.zeros(2, 2, OUTPUT_LEN, 1))


def test_differential_count_loss_pseudocount_injected_via_model_config():
    """``ModelConfig.count_pseudocount`` must reach
    :class:`DifferentialCountLoss` as ``delta_count_pseudocount``.

    This is the contract that keeps Phase 1 and Phase 2 log-spaces aligned
    under the standard :func:`cerberus.train.train_single` pipeline — a
    future refactor that bypasses the injection would silently mis-scale
    Phase 2's derived delta target.
    """
    from cerberus.config import ModelConfig
    from cerberus.module import instantiate_metrics_and_loss

    config = ModelConfig.model_construct(
        name="p2",
        model_cls="cerberus.models.bpnet.MultitaskBPNet",
        loss_cls="cerberus.loss.DifferentialCountLoss",
        loss_args={"cond_a_idx": 0, "cond_b_idx": 1},
        metrics_cls="cerberus.models.bpnet.DifferentialBPNetMetricCollection",
        metrics_args={"cond_a_idx": 0, "cond_b_idx": 1},
        model_args={"output_channels": ["a", "b"]},
        pretrained=[],
        count_pseudocount=42.0,
    )
    metrics, criterion = instantiate_metrics_and_loss(config)
    assert isinstance(criterion, DifferentialCountLoss)
    assert criterion.delta_count_pseudocount == 42.0
    assert criterion.cond_a_idx == 0
    assert criterion.cond_b_idx == 1
    # The collection wires the three delta-log-counts metrics expected by
    # C11's val-end scatter dispatch.
    assert "mse_delta_log_counts" in metrics
    assert "rmse_delta_log_counts" in metrics
    assert "pearson_delta_log_counts" in metrics


# ---------------------------------------------------------------------------
# Phase 2 round-trip
# ---------------------------------------------------------------------------


def test_phase2_roundtrip_backward(model, seq, targets_2cond):
    """Phase 2: freeze trunk + profile heads, fine-tune count heads on delta."""
    # Simulate partial fine-tuning: only count_dense receives gradients
    for name, param in model.named_parameters():
        param.requires_grad = name == "count_dense.weight" or name == "count_dense.bias"

    loss_fn = DifferentialCountLoss(cond_a_idx=0, cond_b_idx=1)
    out = model(seq)
    loss = loss_fn(out, targets_2cond)
    assert loss.ndim == 0
    loss.backward()

    # Only count_dense should have gradients
    for name, param in model.named_parameters():
        if name in ("count_dense.weight", "count_dense.bias"):
            assert param.grad is not None, f"{name} should have grad"
        else:
            assert param.grad is None, f"{name} should not have grad"


@pytest.mark.integration
def test_phase2_end_to_end_all_weights(model, seq, targets_2cond):
    """Phase 2 end-to-end: trunk and count_dense update; profile_conv does not.

    DifferentialCountLoss sets profile loss weight to 0 (following Naqvi et al.).
    Gradients flow through: count_dense → global avg pool → res_layers → iconv.
    profile_conv is a separate branch that does not feed into log_counts and
    therefore correctly receives no gradient.
    """
    loss_fn = DifferentialCountLoss(cond_a_idx=0, cond_b_idx=1)
    out = model(seq)
    loss = loss_fn(out, targets_2cond)
    loss.backward()

    # Trunk parameters (iconv, res_layers) and count_dense must have gradients
    trunk_and_count = {"iconv", "count_dense"}
    for name, param in model.named_parameters():
        is_trunk_or_count = any(k in name for k in trunk_and_count)
        if is_trunk_or_count:
            assert param.grad is not None, f"{name} should have gradient"

    # profile_conv has no gradient: it is a separate branch not used by count loss
    for name, param in model.named_parameters():
        if "profile_conv" in name:
            assert param.grad is None, (
                f"{name} should not have gradient when profile loss weight is 0"
            )
