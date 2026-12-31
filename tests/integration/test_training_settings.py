"""Build the training configurations and models shown in the settings guide."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from cerberus import components
from cerberus.experiment import RunConfig, load_experiment
from cerberus.loss import DalmatianLoss, PoissonMultinomialLoss
from cerberus.module import instantiate_metrics_and_loss, instantiate_model
from cerberus.optim import build_optimizer
from cerberus.train import resolve_folds
from tools import run_experiment

from .experiment_support import EXAMPLES, SHARED_FILES, documented_overrides

SHARED = [EXAMPLES / name for name in SHARED_FILES]
GUIDE = (EXAMPLES.parents[1] / "docs/training_settings.md").read_text()


def _documented_settings(heading: str) -> list[str]:
    """Read the --set examples without running shell code from the guide."""
    section = GUIDE.split(f"### {heading}\n", 1)[1].split("\n##", 1)[0]
    block = section.split("```bash\n", 1)[1].split("```", 1)[0]
    return documented_overrides(block)


@pytest.fixture
def recipe(tmp_path: Path, tiny: dict[str, Path], monkeypatch: pytest.MonkeyPatch):
    fasta = tiny["root"] / "genome.fa"
    monkeypatch.setattr(run_experiment.pl, "seed_everything", Mock())

    def capture(*headings: str, overrides: tuple[str, ...] = (), multi: bool = False):
        settings = [
            *_documented_settings("Shared single-task arguments"),
            *(
                option
                for heading in headings
                for option in _documented_settings(heading)
            ),
            f"run.dir={tmp_path / 'run'}",
            f"genome_config.fasta_path={fasta}",
            *overrides,
        ]
        paths = [
            *SHARED,
            EXAMPLES / "inputs/hg38.yaml",
            EXAMPLES / "inputs/atac_k562.yaml",
        ]
        assert components.unmapped(load_experiment(paths, settings)) == []
        single, every = Mock(), Mock()
        monkeypatch.setattr(run_experiment, "train_single", single)
        monkeypatch.setattr(run_experiment, "train_multi", every)
        argv = [str(path) for path in paths]
        for setting in settings:
            argv.extend(("--set", setting))
        run_experiment.main(argv)
        chosen, unused = (every, single) if multi else (single, every)
        chosen.assert_called_once()
        unused.assert_not_called()
        fit = chosen.call_args.kwargs
        assert fit["root_dir"] == tmp_path / "run"
        return fit

    return capture


@pytest.mark.parametrize(
    "headings,model_name,optimizer_cls",
    [
        (("BPNet",), "BPNet", torch.optim.Adam),
        (("BPNet", "BPNet 1024"), "BPNet1024", torch.optim.Adam),
        (("BPNet", "Stable BPNet"), "BPNet", torch.optim.AdamW),
        (("BPNet", "BPNet 1024", "Stable BPNet"), "BPNet1024", torch.optim.AdamW),
        (("Pomeranian",), "Pomeranian", torch.optim.AdamW),
        (("Pomeranian", "Pomeranian K5"), "PomeranianK5", torch.optim.AdamW),
        (("Gopher",), "GlobalProfileCNN", torch.optim.AdamW),
        (("ASAP",), "ConvNeXtDCNN", torch.optim.AdamW),
        (("BiasNet",), "BiasNet", torch.optim.AdamW),
        (("ChromBPNet bias pretraining",), "BPNet", torch.optim.Adam),
        (("Dalmatian",), "Dalmatian", torch.optim.AdamW),
    ],
)
def test_documented_settings_build_model_and_optimizer(
    recipe, headings: tuple[str, ...], model_name: str, optimizer_cls: type
):
    fit = recipe(*headings)
    config, data, train = (
        fit[key] for key in ("model_config", "data_config", "train_config")
    )
    model = instantiate_model(config, data)
    assert type(model).__name__ == model_name
    assert config.model_args["output_channels"] == ["signal"]
    _, loss = instantiate_metrics_and_loss(config)
    optimizer = build_optimizer(model, loss, train)
    assert type(optimizer) is optimizer_cls
    assert optimizer.defaults["lr"] == train.learning_rate
    assert optimizer.defaults["eps"] == train.adam_eps

    if "Stable BPNet" in headings:
        assert config.model_args["weight_norm"] is True
        assert config.model_args["activation"] == "gelu"
    if headings[0] in ("Gopher", "ASAP"):
        assert data.log_transform and data.output_bin_size == 4
        assert config.loss_args["log1p_targets"] is True
        assert config.metrics_args["log1p_targets"] is True
    if headings[0] in ("BiasNet", "ChromBPNet bias pretraining"):
        assert fit["sampler_config"].sampler_type == "negative_peak"


def test_stranded_targets_and_region_folds(recipe):
    fit = recipe(
        "BPNet",
        overrides=(
            "data_config.targets={minus: minus.bw, plus: plus.bw}",
            "data_config.reverse_complement_target_channel_pairs=[[plus, minus]]",
            "model_config.task_structure=stranded",
            "genome_config.fold_type=bed_partition",
            "genome_config.fold_args={k: 5, path: splits.bed, test_fold: 2, val_fold: 0}",
            "data_config.target_scale=2",
            "model_config.count_pseudocount=40",
        ),
    )
    genome, data, config = (
        fit[key] for key in ("genome_config", "data_config", "model_config")
    )
    assert genome.fold_type == "bed_partition"
    assert Path(genome.fold_args["path"]) == Path("splits.bed")
    assert resolve_folds(genome) == (2, 0)
    assert data.target_scale == 2 and config.count_pseudocount == 40
    assert config.model_args["output_channels"] == ["minus", "plus"]
    assert config.loss_args["flatten_channels"] is True
    assert config.metrics_args["flatten_channels"] is True
    instantiate_model(config, data)


def test_multi_fold_runtime_overrides(recipe):
    fit = recipe(
        "BPNet",
        overrides=(
            "run.multi=true",
            "seed=73",
            "genome_config.fold_args.k=4",
            "train_config.max_epochs=12",
            "train_config.batch_size=5",
            "run.train.val_batch_size=20",
            "run.train.enable_progress_bar=false",
            "run.train.precision=bf16",
            "run.train.accelerator=gpu",
            "run.train.devices=2",
        ),
        multi=True,
    )
    assert fit["seed"] == 73
    assert fit["genome_config"].fold_args["k"] == 4
    assert fit["train_config"].scheduler_args["num_epochs"] == 12
    assert fit["train_config"].batch_size == 5
    assert fit["val_batch_size"] == 20
    assert fit["enable_progress_bar"] is False
    assert (fit["precision"], fit["accelerator"], fit["devices"]) == (
        "bf16-mixed",
        "gpu",
        2,
    )


def test_documented_alphagenome_finetuning():
    """Check the recipe settings without requiring AlphaGenome weights."""
    raw = load_experiment(
        [
            *SHARED,
            EXAMPLES / "inputs/hg38.yaml",
            EXAMPLES / "inputs/atac_multitask.yaml",
        ],
        _documented_settings("AlphaGenome fine-tuning"),
    )
    runtime = run_experiment.train_settings(RunConfig.model_validate(raw["run"]))
    assert runtime == {**run_experiment.train_settings(RunConfig()), "num_workers": 0}
    assert raw["model_config"]["backbone"] == "alphagenome"
    assert raw["model_config"]["backbone_args"]["alphagenome"]["weights"]
    assert raw["data_config"]["input_len"] == 2048
    assert raw["data_config"]["max_jitter"] == 0
    assert raw["train_config"]["checkpoint_monitor"] == "val_count_loss"
    assert raw["train_config"]["learning_rate"] == 1e-5


def test_biasnet_geometry_and_pretraining(recipe):
    fit = recipe(
        "BiasNet",
        overrides=(
            "model_config.pretrained=[{weights_path: weights.pt, source: null, target: null}]",
            "model_config.backbone_args.biasnet.residual=false",
            "model_config.backbone_args.biasnet.linear_head=false",
            "model_config.backbone_args.biasnet.n_layers=2",
            "model_config.backbone_args.biasnet.dilations=[1, 2]",
            "model_config.backbone_args.biasnet.conv_kernel_size=[11]",
            "data_config.input_len=1102",
            "data_config.max_jitter=20",
            "sampler_config.padded_size=1142",
            "sampler_config.sampler_type=peak",
        ),
    )
    config, data = fit["model_config"], fit["data_config"]
    assert config.pretrained[0].weights_path == "weights.pt"
    assert fit["sampler_config"].sampler_type == "peak"
    assert fit["sampler_config"].padded_size == data.input_len + 2 * data.max_jitter
    assert config.model_args["residual"] is False
    assert config.model_args["linear_head"] is False
    model = instantiate_model(config, data)
    with torch.no_grad():
        assert model(torch.zeros(1, 4, data.input_len)).logits.shape == (1, 1, 1024)


def test_dalmatian_poisson_objective_and_frozen_bias(recipe):
    fit = recipe(
        "Dalmatian",
        overrides=(
            "model_config.loss_args.base_loss=poisson_multinomial",
            "model_config.pretrained=[{weights_path: bias.pt, source: null, target: bias_model}]",
            "model_config.freeze=[{pattern: bias_model, eval_mode: true}]",
            "model_config.backbone_args.dalmatian.signal_preset=large",
        ),
    )
    config = fit["model_config"]
    model = instantiate_model(config, fit["data_config"])
    assert model.get_submodule("bias_model") is not None
    assert config.pretrained[0].target == config.freeze[0].pattern == "bias_model"
    assert config.freeze[0].eval_mode
    _, loss = instantiate_metrics_and_loss(config)
    assert isinstance(loss, DalmatianLoss)
    assert isinstance(loss.base_loss, PoissonMultinomialLoss)
