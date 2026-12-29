"""Native Cherimoya components against values recorded from upstream.

Reference values were recorded on CPU from upstream ``cherimoya==0.2.1``
(jmschrei/cherimoya 3d2e5da), which the native model replaced; the upstream
package is not a dependency.
"""

import copy
import math

import pytest
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.optim.lr_scheduler import (
    ConstantLR,
    CosineAnnealingLR,
    LinearLR,
    SequentialLR,
)
from torch.utils.data import DataLoader

from cerberus.config import TrainConfig
from cerberus.ema import ExponentialMovingAverage
from cerberus.loss import UncertaintyWeightedLoss
from cerberus.models import BPNetMetricCollection, CherimoyaNative
from cerberus.module import CerberusModule, configure_callbacks
from cerberus.optim import (
    CompositeOptimizer,
    build_optimizer,
    split_muon_parameters,
    warmup_cosine_scheduler,
)
from cerberus.output import ProfileCountOutput

SMALL = dict(n_filters=8, n_layers=3, random_state=7)

# Upstream Cherimoya(n_filters=8, n_layers=3, trimming=32, random_state=7):
# (sum, sum of squares) of each initial tensor, in state-dict order.
UPSTREAM_INIT = {
    "iconv.weight": (0.6939579064419377, 0.2845960683254359),
    "iconv.bias": (0.0, 0.0),
    "blocks.0.conv_weight": (0.012077169260010123, 0.006241923115365268),
    "blocks.0.linear1.weight": (-0.11063317281514173, 0.04111587972184985),
    "blocks.0.linear2.weight": (0.03570468071848154, 0.053254176155490926),
    "blocks.1.conv_weight": (0.0015523387228313368, 0.010047855048570989),
    "blocks.1.linear1.weight": (-0.06222798726776091, 0.0540826195694875),
    "blocks.1.linear2.weight": (0.2013066132349195, 0.0519319942141447),
    "blocks.2.conv_weight": (-0.04403406064375304, 0.005650912348411739),
    "blocks.2.linear1.weight": (-0.1906626335985493, 0.054809174359757185),
    "blocks.2.linear2.weight": (-0.01435732896788977, 0.05972155954260188),
    "fconv.weight": (0.22908874903532706, 0.218725345440217),
    "fconv.bias": (0.0, 0.0),
    "linear.weight": (0.047547451104037464, 0.006310185820610117),
    "linear.bias": (0.0, 0.0),
}
# Same model after ``perturb``, on ``one_hot(3)``: log counts, logits[:, 0, ::16],
# and the input gradient of counts.sum() + logits.square().sum().
UPSTREAM_LOG_COUNTS = [0.0057863, 0.0003068, 0.0013805]
UPSTREAM_LOGITS_SAMPLE = [
    [-0.0333903, 0.3304483, 0.1689262, 0.1741806],
    [0.263975, 0.3406864, 0.2840248, -0.000545],
    [0.3575191, 0.1901191, -0.1309145, -0.0862558],
]
UPSTREAM_GRAD_SAMPLE = [  # gradient[0, :, 60:64]
    [-0.0189068, -0.1344732, -0.0572098, 0.0308667],
    [-0.1042514, 0.0218973, 0.0214334, -0.0943653],
    [-0.0657655, 0.0243503, -0.0411246, -0.0144765],
    [-0.0515173, -0.0171872, 0.0468392, 0.010925],
]
UPSTREAM_GRAD_ABS_SUM = 58.92395


def native_model(**kwargs):
    return CherimoyaNative(input_len=128, output_len=64, **{**SMALL, **kwargs})


def perturb(model):
    """Add seeded noise to every tensor, in state-dict order (as recorded)."""
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for value in model.state_dict().values():
            value.add_(0.05 * torch.randn(value.shape, generator=g))
    return model


def one_hot(batch, length=128, seed=0):
    g = torch.Generator().manual_seed(seed)
    index = torch.randint(0, 4, (batch, length), generator=g)
    return torch.nn.functional.one_hot(index, 4).transpose(1, 2).float()


def train_config(**kwargs):
    base = dict(
        batch_size=4,
        max_epochs=2,
        learning_rate=1e-3,
        weight_decay=0.0,
        patience=10,
        optimizer="muon_adamw",
        scheduler_type="default",
        scheduler_args={},
        filter_bias_and_bn=False,
        reload_dataloaders_every_n_epochs=0,
        adam_eps=1e-8,
        optimizer_args=dict(muon_lr=0.025, muon_weight_decay=0.03, muon_exclude=["linear"]),
    )
    return TrainConfig(**{**base, **kwargs})


def test_seeded_initialization_matches_upstream():
    state = native_model().state_dict()
    assert list(state) == list(UPSTREAM_INIT)
    for key, (total, squares) in UPSTREAM_INIT.items():
        value = state[key].double()
        assert value.sum().item() == pytest.approx(total, rel=1e-6, abs=1e-12)
        assert value.square().sum().item() == pytest.approx(squares, rel=1e-6, abs=1e-12)


def test_forward_and_input_gradients_match_upstream():
    model = perturb(native_model())
    x = one_hot(3).requires_grad_(True)
    output = model(x)
    torch.testing.assert_close(
        output.log_counts.flatten(), torch.tensor(UPSTREAM_LOG_COUNTS), rtol=0, atol=2e-6
    )
    torch.testing.assert_close(
        output.logits[:, 0, ::16], torch.tensor(UPSTREAM_LOGITS_SAMPLE), rtol=0, atol=1e-5
    )
    grad = torch.autograd.grad(output.log_counts.sum() + output.logits.square().sum(), x)[0]
    torch.testing.assert_close(
        grad[0, :, 60:64], torch.tensor(UPSTREAM_GRAD_SAMPLE), rtol=0, atol=1e-5
    )
    assert grad.abs().sum().item() == pytest.approx(UPSTREAM_GRAD_ABS_SUM, rel=1e-5)


def test_upstream_checkpoint_format_loads(tmp_path):
    """Upstream ``Cherimoya.save`` payload: config plus state dict with lw0/lw1."""
    model = perturb(native_model())
    config = dict(n_filters=8, n_layers=3, signal_groups=[1], n_control_tracks=0,
                  expansion=2, residual_scale=0.15, name="m", trimming=32, verbose=False)
    state = {**model.state_dict(), "lw0": torch.ones(1), "lw1": torch.ones(1)}
    path = tmp_path / "model.torch"
    torch.save({"config": config, "state_dict": state}, path)
    loaded = CherimoyaNative.from_upstream_checkpoint(
        path, output_channels=["signal"], input_len=128, output_len=64
    )
    x = one_hot(2)
    torch.testing.assert_close(loaded(x).log_counts, model(x).log_counts, rtol=0, atol=0)
    with pytest.raises(ValueError, match="signal groups"):
        CherimoyaNative.from_upstream_checkpoint(
            path, output_channels=["a", "b"], input_len=128, output_len=64
        )


def test_uncertainty_loss_matches_upstream_objective():
    """Upstream: per-group MNLL and log1p MSE, weighted 1/(2 lw^2) + log(lw)^2."""
    logits = torch.randn(4, 1, 64, requires_grad=True)
    counts = torch.randn(4, 1, requires_grad=True)
    targets = torch.rand(4, 1, 64) * 3
    lw0 = torch.tensor([2.5], requires_grad=True)
    lw1 = torch.tensor([0.7], requires_grad=True)
    log_probs = torch.log_softmax(logits, dim=-1)
    profile = (
        -torch.lgamma(targets.sum(-1) + 1)
        + torch.lgamma(targets + 1).sum(-1)
        - (targets * log_probs).sum(-1)
    ).mean(0)
    count = (torch.log(targets.sum(-1) + 1) - counts).square().mean(0)
    expected = (
        (profile / (2 * lw0**2)).sum()
        + (count / (2 * lw1**2)).sum()
        + torch.log(lw0) ** 2
        + torch.log(lw1) ** 2
    ).sum()
    loss_fn = UncertaintyWeightedLoss(
        initial_sigma={"profile_loss": 2.5, "count_loss": 0.7}
    )
    loss = loss_fn(ProfileCountOutput(logits=logits, log_counts=counts), targets)
    torch.testing.assert_close(loss, expected)
    grads = torch.autograd.grad(loss, [logits, counts, loss_fn.sigma])
    reference = torch.autograd.grad(expected, [logits, counts, lw0, lw1])
    torch.testing.assert_close(grads[0], reference[0])
    torch.testing.assert_close(grads[1], reference[1])
    torch.testing.assert_close(grads[2], torch.cat(reference[2:]))


def test_uncertainty_loss_freezes_on_small_profile_gradient():
    loss_fn = UncertaintyWeightedLoss(freeze_grad_threshold=1.0)
    loss_fn.on_train_epoch_end()  # No recorded gradient: nothing to test.
    assert loss_fn.sigma.requires_grad
    loss_fn.sigma.grad = torch.tensor([2.0, 0.0])
    loss_fn.on_after_backward()
    loss_fn.sigma.grad = None  # Lightning clears gradients before validation.
    loss_fn.on_train_epoch_end()
    assert loss_fn.sigma.requires_grad
    loss_fn.sigma.grad = torch.tensor([0.5, 5.0])
    loss_fn.on_after_backward()
    loss_fn.sigma.grad = None
    loss_fn.on_train_epoch_end()
    assert not loss_fn.sigma.requires_grad
    outputs = ProfileCountOutput(logits=torch.zeros(2, 1, 8), log_counts=torch.zeros(2, 1))
    targets = torch.ones(2, 1, 8)
    components = loss_fn.base.loss_components(outputs, targets)
    unregularized = (components["profile_loss"] + components["count_loss"]) / 2
    torch.testing.assert_close(loss_fn(outputs, targets), unregularized)


def test_uncertainty_loss_rejects_invalid_configuration():
    with pytest.raises(ValueError, match="pseudocount"):
        UncertaintyWeightedLoss(base_loss_cls="cerberus.loss.ProfilePoissonNLLLoss")
    with pytest.raises(ValueError, match="unknown components"):
        UncertaintyWeightedLoss(initial_sigma={"shape_loss": 1.0})


def test_muon_routing_matches_upstream():
    """Upstream routes the block projections to Muon and the rest to AdamW."""
    native = native_model()
    names = {id(p): n for n, p in native.named_parameters()}
    matrices, other = split_muon_parameters(native, exclude=["linear"])
    projections = {f"blocks.{i}.linear{j}.weight" for i in range(3) for j in (1, 2)}
    assert {names[id(p)] for p in matrices} == projections
    assert {names[id(p)] for p in other} == set(UPSTREAM_INIT) - projections
    with pytest.raises(ValueError, match="names no module"):
        split_muon_parameters(native, exclude=["head"])


def upstream_schedules(optimizers, steps, epochs, warmup_epochs, eta_min):
    """The schedulers of the pinned upstream run (Muon, AdamW, then SGD)."""
    warmup = steps * warmup_epochs
    decay = steps * max(1, epochs - warmup_epochs)
    schedulers = []
    for i, optimizer in enumerate(optimizers):
        tail = (
            ConstantLR(optimizer, factor=1.0, total_iters=1)
            if i == 2
            else CosineAnnealingLR(optimizer, T_max=decay, eta_min=eta_min)
        )
        schedulers.append(
            SequentialLR(
                optimizer,
                [LinearLR(optimizer, start_factor=0.01, total_iters=warmup), tail],
                milestones=[warmup],
            )
        )
    return schedulers


def test_warmup_cosine_matches_upstream_schedulers():
    def optimizers():
        w = [torch.nn.Parameter(torch.zeros(2, 2)) for _ in range(3)]
        return [
            torch.optim.Muon([{"params": [w[0]], "name": "muon"}], lr=0.025),
            torch.optim.AdamW([{"params": [w[1]], "name": "adamw"}], lr=1e-3),
            torch.optim.SGD([{"params": [w[2]], "name": "loss_weights"}], lr=1e-3),
        ]

    reference = optimizers()
    schedulers = upstream_schedules(reference, steps=7, epochs=5, warmup_epochs=2, eta_min=1e-5)
    composite = CompositeOptimizer(optimizers())
    scheduler = warmup_cosine_scheduler(
        composite, steps_per_epoch=7, max_epochs=5, warmup_epochs=2,
        min_lr=1e-5, constant_groups=["loss_weights"],
    )
    for _ in range(35):
        expected = [o.param_groups[0]["lr"] for o in reference]
        actual = [g["lr"] for g in composite.param_groups]
        assert actual == pytest.approx(expected, rel=1e-9, abs=1e-12)
        for optimizer in reference:
            optimizer.step()
        for s in schedulers:
            s.step()
        composite.step()
        scheduler.step()
    assert composite.param_groups[0]["lr"] == pytest.approx(1e-5)
    with pytest.raises(ValueError, match="constant_groups"):
        warmup_cosine_scheduler(composite, 7, 5, constant_groups=["head"])


def test_composite_optimizer_matches_separate_optimizers():
    torch.manual_seed(0)
    model_a = native_model()
    model_b = copy.deepcopy(model_a)
    loss_a = UncertaintyWeightedLoss()
    loss_b = copy.deepcopy(loss_a)
    composite = build_optimizer(model_a, loss_a, train_config())
    assert isinstance(composite, CompositeOptimizer)
    assert [g["name"] for g in composite.param_groups] == ["muon", "adamw", "loss_weights"]
    matrices, other = split_muon_parameters(model_b, exclude=["linear"])
    separate = [
        torch.optim.Muon(matrices, lr=0.025, weight_decay=0.03),
        torch.optim.AdamW(other, lr=1e-3, weight_decay=0.0, eps=1e-8),
        torch.optim.SGD(loss_b.parameters(), lr=1e-3, momentum=0.9),
    ]
    x, y = one_hot(4), torch.rand(4, 1, 64) * 2
    for _ in range(3):
        composite.zero_grad()
        composite.step(lambda: loss_a(model_a(x), y).backward())
        for o in separate:
            o.zero_grad()
        loss_b(model_b(x), y).backward()
        for o in separate:
            o.step()
    for a, b in zip(model_a.parameters(), model_b.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(loss_a.sigma, loss_b.sigma, rtol=0, atol=0)

    state = composite.state_dict()
    restored = build_optimizer(copy.deepcopy(model_a), copy.deepcopy(loss_a), train_config())
    assert isinstance(restored, CompositeOptimizer)
    restored.load_state_dict(state)
    assert len(restored.state) == len(composite.state)
    assert restored.param_groups[1] is restored.optimizers[1].param_groups[0]


def test_build_optimizer_validates_options():
    model = native_model()
    with pytest.raises(ValueError, match="requires optimizer_args"):
        build_optimizer(model, None, train_config(optimizer_args={"muon_lr": 0.02}))
    with pytest.raises(ValueError, match="Unsupported optimizer_args"):
        build_optimizer(model, None, train_config(optimizer="adamw", optimizer_args={"muon_lr": 1}))
    plain = build_optimizer(model, None, train_config(optimizer="adamw", optimizer_args={}))
    assert isinstance(plain, torch.optim.AdamW)


def test_ema_matches_upstream_update_rule():
    """Upstream: shadow = d * shadow + (1 - d) * p after each step, no bias correction."""
    module = torch.nn.Module()
    module.model = native_model()
    callback = ExponentialMovingAverage(decay=0.9)
    trainer = type("T", (), {"accumulate_grad_batches": 1})()
    callback.on_fit_start(trainer, module)  # type: ignore[arg-type]
    expected = [p.detach().clone() for p in module.parameters()]
    for step in range(4):
        with torch.no_grad():
            for p in module.parameters():
                p.add_(torch.randn_like(p) * (step + 1))
        callback.on_train_batch_end(trainer, module, None, None, step)  # type: ignore[arg-type]
        expected = [0.9 * e + 0.1 * p.detach() for e, p in zip(expected, module.parameters(), strict=True)]
    trained = [p.detach().clone() for p in module.parameters()]
    callback._apply_shadow(module)  # type: ignore[arg-type]
    for a, b in zip(module.parameters(), expected, strict=True):
        torch.testing.assert_close(a, b)
    callback.on_train_batch_start(trainer, module, None, 0)  # type: ignore[arg-type]
    for a, b in zip(module.parameters(), trained, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_configure_callbacks_uses_monitor_and_ema():
    config = train_config(
        ema_decay=0.99, checkpoint_monitor="val_pearson_log_counts", checkpoint_mode="max"
    )
    callbacks = configure_callbacks(config, use_logger=False)
    checkpoint = [c for c in callbacks if isinstance(c, ModelCheckpoint)][0]
    stopping = [c for c in callbacks if isinstance(c, EarlyStopping)][0]
    assert checkpoint.monitor == stopping.monitor == "val_pearson_log_counts"
    assert checkpoint.mode == "max"
    assert any(isinstance(c, ExponentialMovingAverage) for c in callbacks)
    assert not any(
        isinstance(c, ExponentialMovingAverage)
        for c in configure_callbacks(train_config(), use_logger=False)
    )


@pytest.mark.integration
def test_full_recipe_trains_with_lightning(tmp_path):
    """All switches together: routed optimizer, schedule, learned weights, EMA."""
    torch.manual_seed(0)
    examples = [
        {"inputs": one_hot(1, seed=i)[0], "targets": torch.rand(1, 64) * (1 + i % 5)}
        for i in range(24)
    ]
    loader = DataLoader(examples, batch_size=4)  # type: ignore[arg-type]
    config = train_config(
        max_epochs=3,
        scheduler_type="warmup_cosine",
        scheduler_args=dict(warmup_epochs=1, min_lr=1e-5, constant_groups=["loss_weights"]),
        ema_decay=0.9,
        checkpoint_monitor="val_pearson_log_counts",
        checkpoint_mode="max",
    )
    model = native_model()
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    criterion = UncertaintyWeightedLoss(freeze_grad_threshold=None)
    module = CerberusModule(model, criterion, BPNetMetricCollection(), train_config=config)
    callbacks = configure_callbacks(config, use_logger=False)
    trainer = pl.Trainer(
        max_epochs=3,
        callbacks=callbacks,
        logger=False,
        default_root_dir=tmp_path,
        enable_progress_bar=False,
        enable_model_summary=False,
        accelerator="cpu",
        num_sanity_val_steps=0,
    )
    trainer.fit(module, train_dataloaders=loader, val_dataloaders=loader)

    ema = [c for c in callbacks if isinstance(c, ExponentialMovingAverage)][0]
    best = [c for c in callbacks if isinstance(c, ModelCheckpoint)][0]
    for name, param in module.named_parameters():
        torch.testing.assert_close(param, ema.shadow[name], rtol=0, atol=0)
    assert any(not torch.equal(initial[k], v) for k, v in model.state_dict().items())
    assert not torch.equal(criterion.sigma.detach(), torch.ones(2))
    lrs = trainer.lr_scheduler_configs[0].scheduler.get_last_lr()
    assert lrs[0] == pytest.approx(1e-5) and lrs[2] == pytest.approx(1e-3)
    checkpoint = torch.load(best.best_model_path, weights_only=False)
    assert "criterion.sigma" in checkpoint["state_dict"]
    ema_state = next(v for k, v in checkpoint["callbacks"].items() if "ExponentialMovingAverage" in k)
    assert set(ema_state["backup"]) == set(ema_state["shadow"])
    assert best.best_model_score is not None
    assert math.isfinite(float(best.best_model_score))


@pytest.mark.integration
def test_loss_scales_freeze_after_first_epoch_with_lightning(tmp_path):
    """Lightning clears gradients before validation; freezing must still fire."""
    examples = [
        {"inputs": one_hot(1, seed=i)[0], "targets": torch.rand(1, 64) * 3} for i in range(16)
    ]
    loader = DataLoader(examples, batch_size=4)  # type: ignore[arg-type]
    config = train_config(max_epochs=2, ema_decay=0.9)
    criterion = UncertaintyWeightedLoss(freeze_grad_threshold=1e9)
    module = CerberusModule(native_model(), criterion, BPNetMetricCollection(), train_config=config)
    seen = []

    class Record(pl.Callback):
        def on_train_epoch_start(self, trainer, pl_module):
            seen.append((criterion.sigma.requires_grad, criterion.sigma.detach().clone()))

    pl.Trainer(
        max_epochs=2,
        callbacks=[*configure_callbacks(config, use_logger=False), Record()],
        logger=False,
        default_root_dir=tmp_path,
        enable_progress_bar=False,
        enable_model_summary=False,
        accelerator="cpu",
    ).fit(module, train_dataloaders=loader, val_dataloaders=loader)
    assert seen[0][0] and not seen[1][0]
    assert not criterion.sigma.requires_grad
