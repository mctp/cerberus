import torch

from cerberus.loss import (
    CoupledNegativeBinomialMultinomialLoss,
    CoupledPoissonMultinomialLoss,
    NegativeBinomialMultinomialLoss,
    PoissonMultinomialLoss,
)
from cerberus.output import ProfileCountOutput, ProfileLogRates


class TestLossPseudocountCompat:
    """Regression: all loss classes must accept count_pseudocount without crashing."""

    B, C, L = 2, 3, 64

    def _make_profile_count_inputs(self):
        logits = torch.randn(self.B, self.C, self.L)
        log_counts = torch.randn(self.B, self.C)
        targets = torch.randint(0, 10, (self.B, self.C, self.L)).float()
        outputs = ProfileCountOutput(logits=logits, log_counts=log_counts)
        return outputs, targets

    def _make_log_rates_inputs(self):
        log_rates = torch.randn(self.B, self.C, self.L)
        targets = torch.randint(0, 10, (self.B, self.C, self.L)).float()
        outputs = ProfileLogRates(log_rates=log_rates)
        return outputs, targets

    def test_poisson_accepts_count_pseudocount(self):
        """PoissonMultinomialLoss must not crash when given count_pseudocount."""
        loss_fn = PoissonMultinomialLoss(count_pseudocount=0.5, count_per_channel=True)
        outputs, targets = self._make_profile_count_inputs()
        loss = loss_fn(outputs, targets)
        assert loss.ndim == 0
        assert not torch.isnan(loss)

    def test_nb_accepts_count_pseudocount(self):
        """NegativeBinomialMultinomialLoss must not crash when given count_pseudocount."""
        loss_fn = NegativeBinomialMultinomialLoss(
            total_count=10.0,
            count_pseudocount=0.5,
            count_per_channel=True,
        )
        outputs, targets = self._make_profile_count_inputs()
        loss = loss_fn(outputs, targets)
        assert loss.ndim == 0
        assert not torch.isnan(loss)

    def test_coupled_poisson_accepts_count_pseudocount(self):
        loss_fn = CoupledPoissonMultinomialLoss(count_pseudocount=0.5)
        outputs, targets = self._make_log_rates_inputs()
        loss = loss_fn(outputs, targets)
        assert loss.ndim == 0
        assert not torch.isnan(loss)

    def test_coupled_nb_accepts_count_pseudocount(self):
        loss_fn = CoupledNegativeBinomialMultinomialLoss(
            total_count=10.0,
            count_pseudocount=0.5,
        )
        outputs, targets = self._make_log_rates_inputs()
        loss = loss_fn(outputs, targets)
        assert loss.ndim == 0
        assert not torch.isnan(loss)

    def test_propagate_pseudocount_all_loss_classes(self):
        """Simulate what propagate_pseudocount does: inject count_pseudocount into kwargs."""
        loss_classes = [
            PoissonMultinomialLoss,
            NegativeBinomialMultinomialLoss,
            CoupledPoissonMultinomialLoss,
            CoupledNegativeBinomialMultinomialLoss,
        ]
        kwargs_base = {"count_pseudocount": 2.0}
        for cls in loss_classes:
            extra = {"total_count": 10.0} if "NegativeBinomial" in cls.__name__ else {}
            instance = cls(**kwargs_base, **extra)
            assert instance is not None, f"{cls.__name__} failed to instantiate"
