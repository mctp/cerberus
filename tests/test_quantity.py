"""Tests for cerberus.quantity and the readouts that now call it."""

from __future__ import annotations

import pytest
import torch

from cerberus import Quantity, QuantityReadout
from cerberus.components import COMPONENTS, TARGET_REDUCTION_READOUT
from cerberus.contrast import ContrastBasis, pair_basis, standard_basis
from cerberus.interpret import (
    TARGET_REDUCTIONS,
    AttributionTarget,
    ContrastReadout,
    LogCountsReadout,
    WeightedReadout,
)
from cerberus.loss import DifferentialCountLoss
from cerberus.metrics import (
    _extract_differential_log_count_pairs,
    _extract_one_vs_rest_log_count_pairs,
)
from cerberus.models.bpnet import MultitaskBPNetOneVsRestLoss
from cerberus.models.chrombpnet import MultitaskChromBPNet
from cerberus.output import LogCountOutput, PeakRegressionOutput, ProfileCountOutput
from cerberus.pseudocount import _log_count_plus_pseudocount
from cerberus.quantity import (
    BRANCHES,
    OUTPUTS,
    log_count_contrasts,
    log_count_deltas,
    observed_counts,
    observed_log_counts,
    predicted_log_counts,
    profile_shape,
    total_log_counts,
)

B, T, L = 5, 4, 37
INPUT_LEN = 2114


def model_output(seed: int = 0, shared_count: bool = False) -> ProfileCountOutput:
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(B, T, L, generator=generator) * 2
    log_counts = torch.randn(B, 1 if shared_count else T, generator=generator) + 4
    return ProfileCountOutput(logits=logits, log_counts=log_counts)


def observed_tracks(seed: int = 1) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.poisson(
        torch.rand(B, T, L, generator=generator) * 6, generator=generator
    )


class FixedOutputModel(torch.nn.Module):
    """Ignores the input and returns one stored output, like the attribution test models."""

    def __init__(self, output: ProfileCountOutput) -> None:
        super().__init__()
        self.output = output

    def forward(self, x: torch.Tensor) -> ProfileCountOutput:
        return self.output


class ScalarLogCountModel(torch.nn.Module):
    """A model with a scalar log-count head and no profile, like AlphaGenomeFinetune."""

    def __init__(self, log_counts: torch.Tensor) -> None:
        super().__init__()
        self.log_counts = log_counts

    def forward(self, x: torch.Tensor) -> LogCountOutput:
        return LogCountOutput(predictions=self.log_counts)


class LinearSignalModel(torch.nn.Module):
    """A scalar model whose values are not log counts, like DeepPBMC."""

    def __init__(self, signal: torch.Tensor) -> None:
        super().__init__()
        self.signal = signal

    def forward(self, x: torch.Tensor) -> PeakRegressionOutput:
        return PeakRegressionOutput(predictions=self.signal)


# --------------------------------------------------------------------------- log-count contract


@pytest.mark.parametrize("pseudocount", [0.5, 1.0, 37.0])
def test_observed_log_counts_is_the_formula_written_in_losses_and_metrics(
    pseudocount: float,
):
    targets = observed_tracks()
    torch.testing.assert_close(
        observed_log_counts(targets, pseudocount),
        torch.log(targets.sum(dim=2) + pseudocount),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        observed_log_counts(targets, pseudocount, per_task=False),
        torch.log(targets.sum(dim=(1, 2)) + pseudocount),
        rtol=0,
        atol=0,
    )
    assert observed_counts(targets).shape == (B, T)
    assert observed_counts(targets, per_task=False).shape == (B,)


def test_observed_counts_rejects_tracks_without_a_length_axis():
    with pytest.raises(ValueError, match=r"\(B, T, L\)"):
        observed_counts(torch.ones(B, T))


def test_predicted_log_counts_adds_the_pseudocount_only_when_it_is_missing():
    log_counts = model_output().log_counts.double()
    included = predicted_log_counts(log_counts, 3.0, includes_pseudocount=True)
    assert included.dtype == torch.float32
    torch.testing.assert_close(included, log_counts.float(), rtol=0, atol=0)
    added = predicted_log_counts(log_counts, 3.0, includes_pseudocount=False)
    torch.testing.assert_close(
        added, _log_count_plus_pseudocount(log_counts, 3.0), rtol=0, atol=0
    )
    torch.testing.assert_close(added, torch.log(torch.exp(log_counts.float()) + 3.0))


def test_total_log_counts_removes_each_task_pseudocount_before_summing():
    counts = torch.tensor([[3.0, 5.0, 0.0], [10.0, 0.0, 1.0]])
    pseudocount = 2.0
    with_pseudocount = torch.log(counts + pseudocount)
    torch.testing.assert_close(
        total_log_counts(with_pseudocount, pseudocount, includes_pseudocount=True),
        torch.log(counts.sum(1) + pseudocount),
    )
    plain = torch.log(counts + 1e-3)
    torch.testing.assert_close(
        total_log_counts(plain, pseudocount, includes_pseudocount=False),
        torch.logsumexp(plain, dim=1),
        rtol=0,
        atol=0,
    )


def test_one_vs_rest_log_count_contrasts_equal_the_previous_loss_and_metric_arithmetic():
    log_counts, targets, pseudocount = model_output().log_counts, observed_tracks(), 1.5
    basis = standard_basis("one_vs_rest", T)

    def legacy_ovr(values: torch.Tensor) -> torch.Tensor:
        return values - (values.sum(dim=-1, keepdim=True) - values) / (
            values.shape[-1] - 1
        )

    predicted, observed = log_count_contrasts(
        log_counts, targets, basis, pseudocount=pseudocount, includes_pseudocount=True
    )
    torch.testing.assert_close(
        predicted, legacy_ovr(log_counts.float()), rtol=0, atol=0
    )
    torch.testing.assert_close(
        observed,
        legacy_ovr(torch.log(targets.sum(dim=-1) + pseudocount)),
        rtol=0,
        atol=0,
    )
    predicted, _ = log_count_contrasts(
        log_counts, targets, basis, pseudocount=pseudocount, includes_pseudocount=False
    )
    torch.testing.assert_close(
        predicted,
        legacy_ovr(_log_count_plus_pseudocount(log_counts, pseudocount)),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(("a", "b"), [(0, 1), (3, 1), (2, 0)])
def test_pair_log_count_contrasts_equal_the_previous_delta_arithmetic(a: int, b: int):
    log_counts, targets, pseudocount = model_output().log_counts, observed_tracks(), 7.0
    predicted, observed = log_count_contrasts(
        log_counts,
        targets,
        pair_basis(T, a, b),
        pseudocount=pseudocount,
        includes_pseudocount=False,
    )
    counts = targets.sum(dim=-1)
    legacy_observed = torch.log(
        (counts[:, b] + pseudocount) / (counts[:, a] + pseudocount)
    )
    legacy_predicted = _log_count_plus_pseudocount(
        log_counts[:, b], pseudocount
    ) - _log_count_plus_pseudocount(log_counts[:, a], pseudocount)
    assert predicted.shape == observed.shape == (B, 1)
    torch.testing.assert_close(observed[:, 0], legacy_observed, rtol=0, atol=0)
    torch.testing.assert_close(predicted[:, 0], legacy_predicted, rtol=0, atol=0)


def legacy_delta_pair(
    log_counts: torch.Tensor, targets: torch.Tensor, a: int, b: int, pseudocount: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """DifferentialCountLoss and the differential metric extractor as they were written before."""
    counts = targets.sum(dim=-1)
    observed = torch.log((counts[:, b] + pseudocount) / (counts[:, a] + pseudocount))
    predicted = _log_count_plus_pseudocount(
        log_counts[:, b], pseudocount
    ) - _log_count_plus_pseudocount(log_counts[:, a], pseudocount)
    return predicted, observed


@pytest.mark.parametrize(("a", "b"), [(0, 1), (3, 1)])
@pytest.mark.parametrize("pseudocount", [0.0, 1.0, 42.0])
def test_log_count_deltas_feed_the_delta_loss_and_its_metrics_unchanged(
    a: int, b: int, pseudocount: float
):
    output, targets = model_output(), observed_tracks() + 1.0
    legacy_predicted, legacy_observed = legacy_delta_pair(
        output.log_counts, targets, a, b, pseudocount
    )
    predicted, observed = log_count_deltas(
        output.log_counts, targets, a, b, pseudocount=pseudocount
    )
    assert predicted.shape == observed.shape == (B,)
    torch.testing.assert_close(predicted, legacy_predicted, rtol=0, atol=0)
    torch.testing.assert_close(observed, legacy_observed, rtol=0, atol=0)

    metric_predicted, metric_observed = _extract_differential_log_count_pairs(
        output, targets, a, b, pseudocount
    )
    torch.testing.assert_close(metric_predicted, legacy_predicted, rtol=0, atol=0)
    torch.testing.assert_close(metric_observed, legacy_observed, rtol=0, atol=0)

    loss = DifferentialCountLoss(a, b, pseudocount)(output, targets)
    torch.testing.assert_close(
        loss,
        torch.nn.functional.mse_loss(legacy_predicted, legacy_observed),
        rtol=0,
        atol=0,
    )


def test_log_count_deltas_accept_targets_with_more_channels_than_the_count_head():
    output, targets = model_output(), observed_tracks()
    wider = torch.cat([targets, targets[:, :1]], dim=1)
    narrow = log_count_deltas(output.log_counts, targets, 0, 2, pseudocount=1.0)
    wide = log_count_deltas(output.log_counts, wider, 0, 2, pseudocount=1.0)
    torch.testing.assert_close(wide[0], narrow[0], rtol=0, atol=0)
    torch.testing.assert_close(wide[1], narrow[1], rtol=0, atol=0)


@pytest.mark.parametrize("pseudocount", [1.0, 13.5])
def test_one_vs_rest_loss_and_metric_use_the_same_unchanged_pair(pseudocount: float):
    output, targets = model_output(), observed_tracks()

    def legacy_ovr(values: torch.Tensor) -> torch.Tensor:
        return values - (values.sum(dim=-1, keepdim=True) - values) / (
            values.shape[-1] - 1
        )

    legacy_predicted = legacy_ovr(output.log_counts.float())
    legacy_observed = legacy_ovr(torch.log(targets.sum(dim=-1) + pseudocount))
    predicted, observed = _extract_one_vs_rest_log_count_pairs(
        output, targets, num_tasks=T, count_pseudocount=pseudocount
    )
    torch.testing.assert_close(predicted, legacy_predicted, rtol=0, atol=0)
    torch.testing.assert_close(observed, legacy_observed, rtol=0, atol=0)

    criterion = MultitaskBPNetOneVsRestLoss(
        num_tasks=T,
        differential_weight=1.0,
        huber_delta=0.5,
        count_pseudocount=pseudocount,
    )
    torch.testing.assert_close(
        criterion.loss_components(output, targets)["differential_loss"],
        torch.nn.functional.huber_loss(legacy_predicted, legacy_observed, delta=0.5),
        rtol=0,
        atol=0,
    )


# --------------------------------------------------------------------------- Quantity


def test_quantity_options_are_the_ones_in_the_component_schema():
    readout = next(c for c in COMPONENTS if c.name == "readout")
    fields = dict(next(p for p in readout.parts if p.name == "quantity").fields)
    assert fields == {"output": OUTPUTS, "branch": BRANCHES}


def test_quantity_validates_its_arguments():
    with pytest.raises(ValueError, match="Unknown output"):
        Quantity("counts")
    with pytest.raises(ValueError, match="Unknown branch"):
        Quantity("log_counts", branch="bias")
    with pytest.raises(ValueError, match="not log_counts"):
        Quantity("log_counts", window=(0, 4))
    with pytest.raises(ValueError, match="not profile_shape"):
        Quantity("profile_shape", window=(0, 4))
    with pytest.raises(ValueError, match="0 <= start < end"):
        Quantity("profile_window_sum", window=(4, 4))


def test_quantity_round_trips_through_the_run_record():
    for quantity in (
        Quantity(),
        Quantity("log_counts", branch="accessibility"),
        Quantity("pred_count_window_sum", window=(3, 9)),
    ):
        assert Quantity.from_dict(quantity.to_dict()) == quantity
    assert Quantity("profile_window_sum", window=(3, 9)).to_dict() == {
        "output": "profile_window_sum",
        "branch": "total",
        "window": [3, 9],
    }


def test_predicted_reads_one_value_per_task():
    output = model_output()
    torch.testing.assert_close(
        Quantity("log_counts").predicted(output), output.log_counts, rtol=0, atol=0
    )
    torch.testing.assert_close(
        Quantity("profile_window_sum", window=(4, 20)).predicted(output),
        output.logits[:, :, 4:20].sum(-1),
        rtol=0,
        atol=0,
    )
    counts = torch.softmax(output.logits, -1) * torch.exp(output.log_counts)[:, :, None]
    torch.testing.assert_close(
        Quantity("pred_count_window_sum").predicted(output), counts.sum(-1)
    )
    # The whole-window predicted count of a task is exp(log_counts).
    torch.testing.assert_close(
        Quantity("pred_count_window_sum").predicted(output),
        torch.exp(output.log_counts),
        rtol=1e-5,
        atol=0,
    )
    with pytest.raises(ValueError, match="Invalid window"):
        Quantity("profile_window_sum", window=(4, L + 1)).predicted(output)


def test_predicted_reads_the_log_counts_of_a_scalar_output():
    """A scalar log-count head (AlphaGenomeFinetune) has the log-count quantity and no other."""
    log_counts = model_output().log_counts
    output = LogCountOutput(predictions=log_counts)
    assert output.log_counts is log_counts
    assert Quantity("log_counts").predicted(output) is log_counts
    for name in OUTPUTS:
        if name == "log_counts":
            continue
        with pytest.raises(ValueError, match="reads profile logits and LogCountOutput"):
            Quantity(name).predicted(output)
    detached = output.detach()
    assert isinstance(detached, LogCountOutput)
    torch.testing.assert_close(detached.log_counts, log_counts, rtol=0, atol=0)


def test_a_scalar_output_that_is_not_a_log_count_is_not_read():
    """A plain PeakRegressionOutput may hold linear signal (DeepPBMC). Reading it as log counts
    would turn a difference of signals into a "log fold change", so it is refused."""
    signal = torch.rand(B, T) * 50
    with pytest.raises(AttributeError, match="log_counts"):
        Quantity("log_counts").predicted(PeakRegressionOutput(predictions=signal))  # type: ignore[arg-type]
    model = LinearSignalModel(signal)
    x = torch.zeros(B, 4, 8)
    with pytest.raises(AttributeError, match="log_counts"):
        LogCountsReadout(model)(x)
    for reduction in ("log_counts", "one_vs_rest_log_counts"):
        with pytest.raises(AttributeError, match="log_counts"):
            AttributionTarget(model, reduction, 0)(x)
    with pytest.raises(AttributeError, match="log_counts"):
        AttributionTarget(model, "delta_log_counts", (0, 1))(x)


def test_observed_matches_the_predicted_quantity():
    targets = observed_tracks()
    torch.testing.assert_close(
        Quantity("log_counts").observed(targets, 2.0),
        torch.log(targets.sum(-1) + 2.0),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        Quantity("pred_count_window_sum", window=(4, 20)).observed(targets),
        targets[:, :, 4:20].sum(-1),
        rtol=0,
        atol=0,
    )
    assert Quantity("log_counts").has_observed
    assert Quantity("pred_count_window_sum").has_observed
    for output in ("profile_window_sum", "profile_shape"):
        profile = Quantity(output)
        assert not profile.has_observed
        with pytest.raises(ValueError, match="no observed value"):
            profile.observed(targets)


# --------------------------------------------------------------------------- profile shape


def test_profile_shape_is_the_probability_weighted_mean_centred_logit_sum():
    logits = model_output().logits.double()
    probs = torch.softmax(logits, dim=-1)
    centred = logits - logits.mean(dim=-1, keepdim=True)
    shape = profile_shape(logits)
    assert shape.shape == (B, T)
    torch.testing.assert_close(shape, (probs * centred).sum(-1))
    torch.testing.assert_close(
        Quantity("profile_shape").predicted(model_output()),
        profile_shape(model_output().logits),
        rtol=0,
        atol=0,
    )
    # The worked example of docs/interpret.md.
    example = torch.tensor([[[2.0, 0.0, 0.0, -2.0]]], dtype=torch.float64)
    assert profile_shape(example).item() == pytest.approx(1.5232, abs=1e-4)
    with pytest.raises(ValueError, match=r"\(B, T, L\)"):
        profile_shape(logits[0, 0])


def test_profile_shape_measures_the_distance_from_a_flat_profile():
    logits = model_output().logits.double()
    shape = profile_shape(logits)
    # Symmetric KL divergence between the predicted profile and the uniform one.
    log_probs = torch.log_softmax(logits, dim=-1)
    probs, log_uniform = log_probs.exp(), -torch.log(torch.tensor(float(L)))
    symmetric_kl = (probs * (log_probs - log_uniform)).sum(-1) + (
        (log_uniform - log_probs) / L
    ).sum(-1)
    torch.testing.assert_close(shape, symmetric_kl)
    assert bool((shape > 0).all())
    # A flat profile scores 0; a constant added to one task's logits changes nothing.
    torch.testing.assert_close(
        profile_shape(torch.full((B, T, L), 3.5, dtype=torch.float64)),
        torch.zeros(B, T, dtype=torch.float64),
    )
    offset = torch.randn(B, T, 1, dtype=torch.float64) * 10
    torch.testing.assert_close(profile_shape(logits + offset), shape)


def test_profile_shape_does_not_depend_on_the_count_head():
    output = model_output()
    doubled = ProfileCountOutput(
        logits=output.logits, log_counts=output.log_counts + 0.7
    )
    quantity = Quantity("profile_shape")
    torch.testing.assert_close(
        quantity.predicted(doubled), quantity.predicted(output), rtol=0, atol=0
    )


def test_profile_shape_gradient_treats_the_probabilities_as_fixed_weights():
    logits = model_output().logits.double().requires_grad_()
    (gradient,) = torch.autograd.grad(profile_shape(logits).sum(), logits)
    # d/dz_l of sum_l w_l (z_l - mean z) with w fixed is w_l - 1 / L.
    torch.testing.assert_close(gradient, torch.softmax(logits.detach(), -1) - 1.0 / L)
    # With the weights attached the gradient differs: the definition is BPNet's, not the
    # gradient of the symmetric KL divergence.
    logits2 = logits.detach().clone().requires_grad_()
    centred = logits2 - logits2.mean(-1, keepdim=True)
    (attached,) = torch.autograd.grad(
        (torch.softmax(centred, -1) * centred).sum(), logits2
    )
    assert not torch.allclose(gradient, attached)


# --------------------------------------------------------------------------- readouts


def bias_factorized_model() -> MultitaskChromBPNet:
    torch.manual_seed(0)
    return MultitaskChromBPNet(
        input_len=INPUT_LEN,
        output_len=1000,
        output_channels=["a", "b", "c"],
        accessibility_cls="cerberus.models.pomeranian.Pomeranian",
        accessibility_args={"filters": 8},
        bias_args={"filters": 4, "n_dilated_layers": 1},
    ).eval()


def test_quantity_readout_reads_the_total_and_the_accessibility_branch():
    model = bias_factorized_model()
    x = torch.randn(2, 4, INPUT_LEN)
    with torch.no_grad():
        total, accessibility = model(x), model.accessibility_output(x)
        torch.testing.assert_close(
            accessibility.log_counts, model.accessibility_log_counts(x), rtol=0, atol=0
        )
        torch.testing.assert_close(
            accessibility.logits, model.accessibility_model(x).logits, rtol=0, atol=0
        )
        for output in OUTPUTS:
            torch.testing.assert_close(
                Quantity(output).readout(model)(x),
                Quantity(output).predicted(total),
                rtol=0,
                atol=0,
            )
            quantity = Quantity(output, branch="accessibility")
            torch.testing.assert_close(
                QuantityReadout(model, quantity)(x),
                quantity.predicted(accessibility),
                rtol=0,
                atol=0,
            )
    assert not torch.equal(total.logits, accessibility.logits)


def test_quantity_readout_needs_a_model_with_an_accessibility_branch():
    model = bias_factorized_model()
    for output in OUTPUTS:
        with pytest.raises(ValueError, match="no accessibility branch"):
            QuantityReadout(
                model.accessibility_model, Quantity(output, branch="accessibility")
            )


def test_readouts_read_a_scalar_log_count_model():
    log_counts = model_output().log_counts
    model = ScalarLogCountModel(log_counts)
    x = torch.zeros(B, 4, 8)
    torch.testing.assert_close(
        Quantity("log_counts").readout(model)(x), log_counts, rtol=0, atol=0
    )
    torch.testing.assert_close(LogCountsReadout(model)(x), log_counts, rtol=0, atol=0)
    basis = ContrastBasis.one_vs_rest(T)
    torch.testing.assert_close(
        ContrastReadout(LogCountsReadout(model), basis)(x),
        basis.project(log_counts),
        rtol=0,
        atol=0,
    )
    with pytest.raises(ValueError, match="no accessibility branch"):
        LogCountsReadout(model, "accessibility")
    with pytest.raises(ValueError, match="reads profile logits and LogCountOutput"):
        Quantity("profile_shape").readout(model)(x)


def test_log_counts_readout_is_the_log_count_quantity_readout():
    model = bias_factorized_model()
    x = torch.randn(2, 4, INPUT_LEN)
    for branch in BRANCHES:
        readout = LogCountsReadout(model, branch)  # type: ignore[arg-type]
        assert isinstance(readout, QuantityReadout)
        assert readout.branch == branch and readout.quantity == Quantity(
            "log_counts", branch
        )
        with torch.no_grad():
            expected = (
                model(x).log_counts
                if branch == "total"
                else model.accessibility_log_counts(x)
            )
            torch.testing.assert_close(readout(x), expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="branch must be"):
        LogCountsReadout(model, "bias")  # type: ignore[arg-type]


def legacy_attribution_target(
    output: ProfileCountOutput,
    reduction: str,
    channels: int | tuple[int, int],
    bin_index: int,
    start: int,
    end: int,
) -> torch.Tensor:
    """AttributionTarget.forward as it was before cerberus.quantity."""
    logits, log_counts = output.logits, output.log_counts

    def predicted_counts(channel: int) -> torch.Tensor:
        probs = torch.softmax(logits, dim=-1)
        column = 0 if log_counts.shape[1] == 1 else channel
        return probs[:, channel, :] * torch.exp(log_counts[:, column]).unsqueeze(-1)

    if isinstance(channels, tuple):
        a, b = channels
        if reduction == "delta_log_counts":
            return log_counts[:, b] - log_counts[:, a]
        return (logits[:, b, start:end] - logits[:, a, start:end]).sum(dim=-1)
    if reduction == "log_counts":
        return log_counts[:, 0] if log_counts.shape[1] == 1 else log_counts[:, channels]
    if reduction == "profile_bin":
        return logits[:, channels, bin_index]
    if reduction == "profile_window_sum":
        return logits[:, channels, start:end].sum(dim=-1)
    if reduction == "pred_count_bin":
        return predicted_counts(channels)[:, bin_index]
    if reduction == "pred_count_window_sum":
        return predicted_counts(channels)[:, start:end].sum(dim=-1)
    if reduction == "profile_shape":
        # Added after cerberus.quantity; the formula, written out.
        row = logits[:, channels, :]
        centred = row - row.mean(dim=-1, keepdim=True)
        return (torch.softmax(centred, dim=-1) * centred).sum(dim=-1)
    assert reduction == "one_vs_rest_log_counts"
    target = log_counts[:, channels]
    return target - (log_counts.sum(dim=-1) - target) / (log_counts.shape[-1] - 1)


def reduction_channels(reduction: str) -> list[int | tuple[int, int]]:
    return [(0, 2), (3, 1)] if reduction.startswith("delta_") else [0, 2, 3]


@pytest.mark.parametrize("reduction", sorted(TARGET_REDUCTIONS))
def test_attribution_target_values_are_unchanged(reduction: str):
    bin_index, start, end = 11, 5, 29
    for seed in range(3):
        output = model_output(seed)
        for channels in reduction_channels(reduction):
            target = AttributionTarget(
                FixedOutputModel(output),
                reduction,
                channels,
                bin_index=bin_index,
                window_start=start,
                window_end=end,
            )
            torch.testing.assert_close(
                target(torch.zeros(B, 4, 8)),
                legacy_attribution_target(
                    output, reduction, channels, bin_index, start, end
                ),
                rtol=0,
                atol=0,
            )


@pytest.mark.parametrize(
    "reduction", ["log_counts", "pred_count_bin", "pred_count_window_sum"]
)
def test_attribution_target_values_are_unchanged_with_one_shared_count(reduction: str):
    output = model_output(shared_count=True)
    channels = [0] if reduction == "log_counts" else [0, 3]
    for channel in channels:
        target = AttributionTarget(
            FixedOutputModel(output),
            reduction,
            channel,
            bin_index=7,
            window_start=2,
            window_end=30,
        )
        torch.testing.assert_close(
            target(torch.zeros(B, 4, 8)),
            legacy_attribution_target(output, reduction, channel, 7, 2, 30),
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("reduction", sorted(TARGET_REDUCTIONS))
def test_every_attribution_target_is_a_quantity_read_on_a_basis_row(reduction: str):
    """The composed readout that replaces a named reduction gives the same scalar."""
    output_name, kind = TARGET_REDUCTION_READOUT[reduction]
    bin_index, start, end = 11, 5, 29
    window = None
    if output_name.endswith("_window_sum"):
        window = (
            (bin_index, bin_index + 1) if reduction.endswith("_bin") else (start, end)
        )
    quantity = Quantity(output_name, window=window)
    model = FixedOutputModel(model_output())
    x = torch.zeros(B, 4, 8)
    for channels in reduction_channels(reduction):
        if isinstance(channels, tuple):
            weights = pair_basis(T, *channels).weights[0]
        else:
            weights = standard_basis(kind, T).weights[channels]
        composed = WeightedReadout(quantity.readout(model), weights)
        target = AttributionTarget(
            model,
            reduction,
            channels,
            bin_index=bin_index,
            window_start=start,
            window_end=end,
        )
        torch.testing.assert_close(composed(x), target(x), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("reduction", sorted(TARGET_REDUCTIONS))
def test_attribution_target_reads_a_scalar_log_count_model(reduction: str):
    """The log-count reductions give what a profile + count model with the same log counts
    gives; the reductions that read a profile say the model has none."""
    output = model_output()
    scalar_model = ScalarLogCountModel(output.log_counts)
    x = torch.zeros(B, 4, 8)
    for channels in reduction_channels(reduction):
        scalar_target = AttributionTarget(
            scalar_model,
            reduction,
            channels,
            bin_index=11,
            window_start=5,
            window_end=29,
        )
        if TARGET_REDUCTION_READOUT[reduction][0] != "log_counts":
            with pytest.raises(ValueError, match="reads profile logits"):
                scalar_target(x)
            continue
        profile_target = AttributionTarget(
            FixedOutputModel(output), reduction, channels
        )
        torch.testing.assert_close(scalar_target(x), profile_target(x), rtol=0, atol=0)


def test_contrast_readout_composes_with_any_quantity():
    model = FixedOutputModel(model_output())
    basis = ContrastBasis.one_vs_rest(T)
    quantity = Quantity("profile_window_sum", window=(5, 29))
    every_row = ContrastReadout(quantity.readout(model), basis)(torch.zeros(B, 4, 8))
    torch.testing.assert_close(
        every_row,
        basis.project(model.output.logits[:, :, 5:29].sum(-1)),
        rtol=0,
        atol=0,
    )
