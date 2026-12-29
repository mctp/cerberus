"""Output contracts: the type a model returns, and the types a loss or a collection reads.

``docs/experiment_components.md`` pairs them in a table; this file holds the code to that
table, and holds the check to the one mismatch that trains without an error — a subclass on
another scale.
"""

from __future__ import annotations

import pytest
import torch

from cerberus import output_consumer
from cerberus.loss import (
    BPAITACPoissonNLLLoss,
    ComposedLoss,
    CosineMSELogLoss,
    CoupledMSEMultinomialLoss,
    CoupledPoissonMultinomialLoss,
    DalmatianLoss,
    LogCountSoftmaxKLLoss,
    MSEMultinomialLoss,
    ProfilePoissonNLLLoss,
    UncertaintyWeightedLoss,
)
from cerberus.metrics import DefaultMetricCollection, LogCountRegressionMetricCollection
from cerberus.models.alphagenome import AlphaGenomeFinetune
from cerberus.models.asap import ConvNeXtDCNN
from cerberus.models.bpnet import BPNet, BPNetMetricCollection, MultitaskBPNet
from cerberus.models.chrombpnet import MultitaskChromBPNet
from cerberus.models.dalmatian import Dalmatian
from cerberus.models.deeppbmc import DeepPBMC, DeepPBMCMetricCollection
from cerberus.models.gopher import GlobalProfileCNN
from cerberus.models.pomeranian import Pomeranian, PomeranianMetricCollection
from cerberus.module import CerberusModule, check_task_count
from cerberus.output import (
    FactorizedProfileCountOutput,
    LogCountOutput,
    PeakRegressionOutput,
    ProfileCountOutput,
    ProfileLogRates,
    accepted_outputs,
    check_output_contract,
    declared_output,
)

# The rows of the output-contract table of the plan: the models that return a type, and the
# losses and metric collections that read it.
TABLE = [
    (
        ProfileCountOutput,
        [BPNet, MultitaskBPNet, Pomeranian, MultitaskChromBPNet],
        [MSEMultinomialLoss, BPAITACPoissonNLLLoss],
        [BPNetMetricCollection, PomeranianMetricCollection, DefaultMetricCollection],
    ),
    (LogCountOutput, [AlphaGenomeFinetune], [LogCountSoftmaxKLLoss], [LogCountRegressionMetricCollection]),
    (PeakRegressionOutput, [DeepPBMC], [CosineMSELogLoss], [DeepPBMCMetricCollection]),
    (
        ProfileLogRates,
        [GlobalProfileCNN, ConvNeXtDCNN],
        [ProfilePoissonNLLLoss, CoupledMSEMultinomialLoss, CoupledPoissonMultinomialLoss],
        [DefaultMetricCollection],
    ),
    (FactorizedProfileCountOutput, [Dalmatian], [DalmatianLoss], [BPNetMetricCollection]),
]  # fmt: skip


# ---------------------------------------------------------------- what the code declares


@pytest.mark.parametrize(
    "output_type, models",
    [(output_type, models) for output_type, models, _, _ in TABLE],
    ids=[output_type.__name__ for output_type, _, _, _ in TABLE],
)
def test_every_model_declares_the_type_of_its_table_row(
    output_type: type, models: list
):
    """The type is read from the model's own ``forward`` annotation."""
    for model in models:
        assert declared_output(model) is output_type, model.__name__


@pytest.mark.parametrize(
    "output_type, parts",
    [
        (output_type, losses + collections)
        for output_type, _, losses, collections in TABLE
    ],
    ids=[output_type.__name__ for output_type, _, _, _ in TABLE],
)
def test_every_loss_and_collection_reads_the_type_of_its_table_row(
    output_type: type, parts: list
):
    for part in parts:
        accepts = accepted_outputs(part)
        assert accepts is not None, part.__name__
        assert output_type in accepts, (part.__name__, accepts)


def test_a_wrapper_reads_what_it_wraps():
    """``UncertaintyWeightedLoss`` and ``ComposedLoss`` declare the loss they hold."""
    wrapper = UncertaintyWeightedLoss(
        base_loss_cls="cerberus.loss.ComposedLoss",
        base_loss_args={"base_loss_cls": "cerberus.models.bpnet.MultitaskBPNetLoss"},
    )
    assert isinstance(wrapper.base, ComposedLoss)
    assert output_consumer(wrapper) is wrapper.base.base
    assert accepted_outputs(wrapper) == (
        ProfileCountOutput,
        FactorizedProfileCountOutput,
    )
    assert accepted_outputs(wrapper.base) == accepted_outputs(wrapper)
    # The class alone holds no wrapped loss, so it declares nothing.
    assert accepted_outputs(UncertaintyWeightedLoss) is None


def test_a_coupled_loss_does_not_inherit_what_its_parent_reads():
    """``CoupledMSEMultinomialLoss`` is an ``MSEMultinomialLoss`` that refuses the output
    its parent reads: the declaration follows the guard, not the class hierarchy."""
    assert accepted_outputs(CoupledMSEMultinomialLoss) == (ProfileLogRates,)
    assert accepted_outputs(MSEMultinomialLoss) == (
        ProfileCountOutput,
        FactorizedProfileCountOutput,
    )
    with pytest.raises(ValueError, match="returns ProfileCountOutput"):
        check_output_contract(MultitaskBPNet, CoupledMSEMultinomialLoss())
    # And the loss that reads a profile and a count is not in the log-rates row.
    assert accepted_outputs(BPAITACPoissonNLLLoss) == (ProfileCountOutput,)
    assert check_output_contract(MultitaskChromBPNet, BPAITACPoissonNLLLoss())


def test_a_part_that_declares_nothing_is_left_alone():
    assert accepted_outputs(torch.nn.Identity()) is None
    assert declared_output(torch.nn.Identity()) is None
    # Nothing to compare: the check passes and says what the model returns.
    assert check_output_contract(torch.nn.Identity(), MSEMultinomialLoss()) is None
    assert (
        check_output_contract(MultitaskBPNet, torch.nn.Identity()) is ProfileCountOutput
    )


# ---------------------------------------------------------------- what the check refuses


def test_a_subclass_on_another_scale_is_refused():
    """``LogCountOutput`` is a ``PeakRegressionOutput``: one holds log counts and the other
    counts, so a loss of one row reads the other on the wrong scale, without an error."""
    assert issubclass(LogCountOutput, PeakRegressionOutput)
    with pytest.raises(ValueError, match="not a subclass of one another"):
        check_output_contract(AlphaGenomeFinetune, CosineMSELogLoss())
    with pytest.raises(ValueError, match="LogCountRegressionMetricCollection"):
        check_output_contract(
            DeepPBMC, CosineMSELogLoss(), LogCountRegressionMetricCollection()
        )
    # Each row of the table passes.
    for output_type, models, losses, collections in TABLE:
        for model in models:
            assert (
                check_output_contract(model, losses[0], collections[0]) is output_type
            )


def test_a_part_built_for_another_number_of_tasks_is_refused():
    model = MultitaskBPNet(
        output_channels=["a", "b", "c"], input_len=64, output_len=32, filters=4
    )

    class _Loss:
        num_tasks = 2

    with pytest.raises(ValueError, match="built for 2 tasks.*predicts 3"):
        check_task_count(model, _Loss())
    _Loss.num_tasks = 3
    assert check_task_count(model, _Loss()) == 3
    assert check_task_count(torch.nn.Identity(), _Loss()) is None


def test_the_module_checks_the_combination_before_training():
    """The check runs where every entry passes: building the Lightning module."""
    model = MultitaskBPNet(
        output_channels=["a", "b"], input_len=64, output_len=32, filters=4
    )
    with pytest.raises(ValueError, match="returns ProfileCountOutput"):
        CerberusModule(
            model=model,
            criterion=CosineMSELogLoss(),
            metrics=BPNetMetricCollection(),
            train_config=None,
        )
    module = CerberusModule(
        model=model,
        criterion=MSEMultinomialLoss(count_pseudocount=1.0),
        metrics=BPNetMetricCollection(),
        train_config=None,
    )
    assert module.model is model
