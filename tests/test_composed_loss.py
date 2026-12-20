"""``cerberus.loss.ComposedLoss``: a per-task objective plus cross-task terms.

The three classes that each added one cross-task term are the reference: a composed loss
with the matching term must return their number exactly. What they could not do — two terms
at once, a term on a saved basis — is tested here too.
"""

from __future__ import annotations

import pytest
import torch

from cerberus.contrast import ContrastBasis
from cerberus.loss import ComposedLoss, CrossTaskTerm
from cerberus.models.bpnet import (
    MultitaskBPNetCosineLoss,
    MultitaskBPNetLoss,
    MultitaskBPNetOneVsRestLoss,
    MultitaskBPNetSoftmaxKLLoss,
)
from cerberus.output import ProfileCountOutput

TASKS = 3
BATCH, BINS = 4, 8
PSEUDOCOUNT = 1.0


def _batch(seed: int = 0) -> tuple[ProfileCountOutput, torch.Tensor]:
    """Predictions and targets of a three-task profile/count model."""
    generator = torch.Generator().manual_seed(seed)
    outputs = ProfileCountOutput(
        logits=torch.randn(BATCH, TASKS, BINS, generator=generator),
        log_counts=torch.randn(BATCH, TASKS, generator=generator) + 3.0,
    )
    targets = torch.randint(
        0, 20, (BATCH, TASKS, BINS), generator=generator, dtype=torch.float32
    )
    return outputs, targets


def _composed(**term: object) -> ComposedLoss:
    return ComposedLoss(
        base_loss_cls="cerberus.models.bpnet.MultitaskBPNetLoss",
        base_loss_args={"alpha": 0.7, "beta": 1.3},
        terms=[term],
        count_pseudocount=PSEUDOCOUNT,
    )


# ---------------------------------------------------------------- the terms that had a class


def test_a_one_vs_rest_huber_term_is_the_one_vs_rest_loss():
    outputs, targets = _batch()
    composed = _composed(basis="one_vs_rest", distance="huber", weight=0.5)
    reference = MultitaskBPNetOneVsRestLoss(
        alpha=0.7,
        beta=1.3,
        num_tasks=TASKS,
        differential_weight=0.5,
        count_pseudocount=PSEUDOCOUNT,
    )
    assert composed(outputs, targets) == pytest.approx(
        float(reference(outputs, targets)), rel=1e-6
    )
    components = composed.loss_components(outputs, targets)
    assert components["one_vs_rest_huber_loss"] == pytest.approx(
        float(reference.loss_components(outputs, targets)["differential_loss"]),
        rel=1e-6,
    )


def test_a_softmax_kl_term_is_the_softmax_kl_loss():
    outputs, targets = _batch(1)
    for temperature in (1.0, 2.0):
        composed = _composed(
            basis="absolute", distance="kl", weight=10.0, temperature=temperature
        )
        reference = MultitaskBPNetSoftmaxKLLoss(
            alpha=0.7,
            beta=1.3,
            classification_weight=10.0,
            temperature=temperature,
            count_pseudocount=PSEUDOCOUNT,
        )
        assert composed(outputs, targets) == pytest.approx(
            float(reference(outputs, targets)), rel=1e-6
        )


def test_a_linear_cosine_term_is_the_cosine_loss():
    """The cosine term is not relative to the count weight: scale='absolute'."""
    outputs, targets = _batch(2)
    composed = _composed(
        basis="absolute",
        space="linear",
        distance="cosine",
        weight=0.3,
        scale="absolute",
    )
    reference = MultitaskBPNetCosineLoss(
        alpha=0.7, beta=1.3, cosine_weight=0.3, count_pseudocount=PSEUDOCOUNT
    )
    assert composed(outputs, targets) == pytest.approx(
        float(reference(outputs, targets)), rel=1e-6
    )


def test_no_term_is_the_base_objective():
    outputs, targets = _batch(3)
    composed = ComposedLoss(
        base_loss_args={"alpha": 0.7, "beta": 1.3}, count_pseudocount=PSEUDOCOUNT
    )
    reference = MultitaskBPNetLoss(alpha=0.7, beta=1.3, count_pseudocount=PSEUDOCOUNT)
    assert composed(outputs, targets) == pytest.approx(
        float(reference(outputs, targets)), rel=1e-6
    )


# ---------------------------------------------------------------- what no class could do


def test_two_cross_task_terms_add_up():
    outputs, targets = _batch(4)
    both = ComposedLoss(
        base_loss_args={"alpha": 0.7, "beta": 1.3},
        terms=[
            {"basis": "absolute", "distance": "kl", "weight": 10.0},
            {"basis": "one_vs_rest", "distance": "huber", "weight": 0.5},
        ],
        count_pseudocount=PSEUDOCOUNT,
    )
    kl = MultitaskBPNetSoftmaxKLLoss(
        alpha=0.7, beta=1.3, classification_weight=10.0, count_pseudocount=PSEUDOCOUNT
    )
    ovr = MultitaskBPNetOneVsRestLoss(
        alpha=0.7,
        beta=1.3,
        num_tasks=TASKS,
        differential_weight=0.5,
        count_pseudocount=PSEUDOCOUNT,
    )
    base = MultitaskBPNetLoss(alpha=0.7, beta=1.3, count_pseudocount=PSEUDOCOUNT)
    # The two terms are added to the same per-task objective, which is counted once.
    expected = (
        float(kl(outputs, targets))
        + float(ovr(outputs, targets))
        - float(base(outputs, targets))
    )
    assert float(both(outputs, targets)) == pytest.approx(expected, rel=1e-6)
    components = both.loss_components(outputs, targets)
    assert {"absolute_kl_loss", "one_vs_rest_huber_loss"} <= set(components)


def test_a_term_on_a_saved_basis(tmp_path):
    """A lineage or PCA basis is a file; the term reads it and the number of tasks must
    match."""
    basis = ContrastBasis.from_rows(["a", "b", "c"], {"ab_vs_c": [0.5, 0.5, -1.0]})
    path = tmp_path / "lineage.json"
    basis.save(path)
    outputs, targets = _batch(5)
    composed = _composed(basis=str(path), distance="mse", weight=1.0, name="lineage")
    value = composed.loss_components(outputs, targets)["lineage_loss"]
    assert torch.isfinite(value) and value > 0

    small = ContrastBasis.from_rows(["a", "b"], {"a_vs_b": [1.0, -1.0]})
    small.save(tmp_path / "small.json")
    with pytest.raises(ValueError, match="basis of 2 tasks"):
        _composed(basis=str(tmp_path / "small.json"), distance="mse").loss_components(
            outputs, targets
        )


def test_a_term_is_three_choices():
    term = CrossTaskTerm(basis="pairwise", distance="l1", weight=2.0)
    assert (term.name, term.scale) == ("pairwise_l1", "count")
    outputs, targets = _batch(6)
    predicted, observed = term.vectors(outputs.log_counts, targets, PSEUDOCOUNT)
    assert (
        predicted.shape == observed.shape == (BATCH, TASKS)
    )  # one row per pair of three
    assert term.contrast_basis(TASKS).names == ("0_minus_1", "0_minus_2", "1_minus_2")


# ---------------------------------------------------------------- what is refused


def test_a_combination_that_cannot_be_read_is_refused():
    with pytest.raises(ValueError, match="Unknown distance"):
        CrossTaskTerm(distance="kendall")
    with pytest.raises(ValueError, match="Unknown space"):
        CrossTaskTerm(space="counts")
    with pytest.raises(ValueError, match="space='linear'"):
        CrossTaskTerm(basis="one_vs_rest", space="linear", distance="cosine")
    with pytest.raises(ValueError, match="weight must be non-negative"):
        CrossTaskTerm(weight=-1.0)
    with pytest.raises(ValueError, match="temperature must be positive"):
        CrossTaskTerm(distance="kl", temperature=0.0)


def test_an_objective_that_does_not_read_log_counts_is_refused():
    with pytest.raises(ValueError, match="does not use that contract"):
        ComposedLoss(base_loss_cls="cerberus.loss.PoissonMultinomialLoss")
    with pytest.raises(ValueError, match="same name"):
        ComposedLoss(
            terms=[
                {"basis": "one_vs_rest", "distance": "huber"},
                {"basis": "one_vs_rest", "distance": "huber", "weight": 2.0},
            ]
        )


def test_a_single_task_model_has_no_cross_task_term():
    generator = torch.Generator().manual_seed(7)
    outputs = ProfileCountOutput(
        logits=torch.randn(BATCH, 1, BINS, generator=generator),
        log_counts=torch.randn(BATCH, 1, generator=generator) + 3.0,
    )
    targets = torch.rand(BATCH, 1, BINS, generator=generator) * 10
    with pytest.raises(ValueError, match="tasks >= 2"):
        _composed().loss_components(outputs, targets)


def test_the_adaptive_sentinel_belongs_next_to_base_loss_cls():
    """``cerberus.train`` resolves ``adaptive`` in the top level of ``loss_args``; inside
    ``base_loss_args`` it would reach the base loss as the string."""
    with pytest.raises(ValueError, match="resolved from the training fold"):
        ComposedLoss(base_loss_args={"alpha": "adaptive", "beta": 1.0})
    # Where the entry resolves it, the number reaches the base loss and the terms read it.
    composed = ComposedLoss(
        alpha=0.7, beta=1.3, terms=[{"basis": "one_vs_rest", "distance": "huber"}]
    )
    assert composed.base.count_weight == 0.7
