"""Training on CPU with seeds, fold selection, bias, pretraining and FiLM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pybigtools
import pytest
import torch
import yaml

from cerberus.config import ModelConfig
from cerberus.experiment import experiment_config, load_experiment
from cerberus.module import instantiate_model
from tools import run_experiment as tool
from tools._heldout_cli import fold_model

from .experiment_support import (
    _CHROMS,
    _CPU,
    _SMALL_BPNET,
    EXAMPLES,
    INPUT_LEN,
    OUTPUT_LEN,
    SHARED_FILES,
    TASKS,
    TRUNKS,
    _data_config,
    _run,
    _same,
    _weights,
    _write,
    model_block,
)


def test_end_to_end_seed_and_folds(
    tiny: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    first = _run(tiny, tmp_path / "seed0")
    hparams = yaml.safe_load(
        (first / "fold_0" / "lightning_logs" / "version_0" / "hparams.yaml").read_text()
    )
    assert hparams["genome_config"]["fold_args"] == {
        "k": 3,
        "test_fold": 0,
        "val_fold": 1,
    }

    # The record of the stage is the experiment as it was asked for, and runs again.
    record = load_experiment([first / "train.yaml"])
    assert record["seed"] == 0 and record["genome_config"]["species"] == "human"
    assert experiment_config(record) == experiment_config(
        load_experiment([tiny["config"]])
    )

    # Seed: the same seed repeats the run exactly, another seed does not.
    assert _same(_weights(first), _weights(_run(tiny, tmp_path / "seed0_again")))
    assert not _same(
        _weights(first), _weights(_run(tiny, tmp_path / "seed1", "--set", "seed=1"))
    )

    # Folds: the configured fold is the one trained, and it goes next to the first fold.
    # Without a validation fold, the fold after the test fold validates.
    _run(
        tiny,
        first,
        "--set", "genome_config.fold_args.test_fold=2",
        "--set", "genome_config.fold_args.val_fold=null",
    )  # fmt: skip
    assert (first / "fold_2" / "model.pt").exists()
    metadata = yaml.safe_load((first / "ensemble_metadata.yaml").read_text())
    assert sorted(metadata["folds"]) == [0, 2]
    hparams = yaml.safe_load(
        (first / "fold_2" / "lightning_logs" / "version_0" / "hparams.yaml").read_text()
    )
    assert hparams["genome_config"]["fold_args"]["val_fold"] == 0

    # A fold outside the partition stops the run before anything is written.
    outside = tmp_path / "outside"
    with pytest.raises(SystemExit):
        _run(tiny, outside, "--set", "genome_config.fold_args.test_fold=3")
    assert "test_fold=3 is not one of the 3 folds" in capsys.readouterr().err
    assert not outside.exists()


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    ("mode", "offset", "expected"),
    [
        ("profile_and_counts", None, 0.0),
        ("profile_and_counts", "none", 0.0),
        ("profile_and_counts", -0.5, -0.5),
        ("profile_only", "adaptive", 0.0),
    ],
)
def test_bias_offset_without_a_fit_does_not_read_background(
    tiny: dict[str, Any],
    tmp_path: Path,
    mode: str,
    offset: float | str | None,
    expected: float,
    monkeypatch: pytest.MonkeyPatch,
):
    from cerberus.datamodule import CerberusDataModule

    def unexpected_pass(self: CerberusDataModule):
        pytest.fail("No background pass expected")

    monkeypatch.setattr(
        CerberusDataModule, "train_background_dataloader", unexpected_pass
    )
    config = load_experiment([tiny["config"]])
    model = model_block("bpnet", mode)
    if offset is not None:
        model["model_args"]["bias_logcount_offset"] = offset
    config["model_config"] = model
    run = _run({"config": _write(tmp_path / "model.yaml", config)}, tmp_path / "fit")
    assert _weights(run)["bias_logcount_offset"].item() == expected


@pytest.mark.parametrize("ratio", [0.0, 0.5])
def test_training_background_with_or_without_sampled_negatives(
    tiny: dict[str, Any], tmp_path: Path, ratio: float
):
    from cerberus.datamodule import CerberusDataModule
    from cerberus.dataset import CerberusDataset

    peaks = tmp_path / "sparse.bed"
    peaks.write_text(
        "".join(f"{chrom}\t990\t1010\n{chrom}\t2990\t3010\n" for chrom in _CHROMS)
    )
    config = experiment_config(
        load_experiment(
            [tiny["config"]],
            [
                f"sampler_config.sampler_args.intervals_path={peaks}",
                f"sampler_config.sampler_args.background_ratio={ratio}",
                "data_config.reverse_complement_mode=paired",
            ],
        )
    )
    data = CerberusDataModule(
        config.genome_config, config.data_config, config.sampler_config
    )
    data.setup(batch_size=8, num_workers=0)
    assert data.train_dataset is not None and data.train_dataset.sampler is not None
    sampler = data.train_dataset.sampler
    before = list(sampler)

    dataset = data.train_background_dataloader().dataset
    assert isinstance(dataset, CerberusDataset) and dataset.sampler is not None
    background = list(dataset.sampler)
    assert len(dataset) == len(background)
    assert list(sampler) == before
    assert len(background) == (1 if ratio else 2)
    assert all(region.chrom == "chr3" for region in background)
    assert all(
        abs(region.start + INPUT_LEN // 2 - peak) >= INPUT_LEN
        for region in background
        for peak in (1000, 3000)
    )
    if ratio:
        assert background[0] in before


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    ("trunk", "objective", "pc"),
    [
        ("bpnet", {}, 0.5),
        ("pomeranian_group", {}, 0.5),
        ("cherimoya", {}, 0.5),
        ("pomeranian_group", {"loss_args": {"count_pseudocount": 2.5}}, 2.5),
        (
            "cherimoya",
            {
                "loss_cls": "cerberus.loss.UncertaintyWeightedLoss",
                "loss_args": {
                    "base_loss_cls": "cerberus.loss.ComposedLoss",
                    "base_loss_args": {
                        "base_loss_cls": "cerberus.models.bpnet.MultitaskBPNetLoss",
                        "base_loss_args": {"count_pseudocount": 2.5},
                    },
                },
            },
            2.5,
        ),
        (
            "cherimoya",
            {
                "loss_cls": "cerberus.loss.PoissonMultinomialLoss",
                "loss_args": {"count_per_channel": True},
            },
            0.0,
        ),
    ],
)
def test_adaptive_bias_fits_training_background_once_per_fold(
    tiny: dict[str, Any],
    tmp_path: Path,
    trunk: str,
    objective: dict[str, Any],
    pc: float,
    monkeypatch: pytest.MonkeyPatch,
):
    """Only the fixed negative at 250 has the known background signal.
    The three chromosomes rotate through train, validation and test.
    """
    from cerberus.datamodule import CerberusDataModule

    config = load_experiment([tiny["config"]])
    negatives = tmp_path / "fixed.bed"
    negatives.write_text("".join(f"{chrom}\t240\t260\n" for chrom in _CHROMS))
    config["sampler_config"].update(
        sampler_type="peak_fixed_background",
        sampler_args={
            "intervals_path": str(tiny["root"] / "peaks.bed"),
            "background_intervals_path": str(negatives),
        },
    )
    depths = np.array([1, 4, 9])
    scale, predicted = 0.125, 1.25
    config["data_config"]["target_scale"] = scale
    for task, depth in zip(TASKS, depths, strict=True):
        path = tmp_path / f"{task}.bw"
        bw = pybigtools.open(str(path), "w")  # type: ignore[attr-defined]
        bw.write(
            _CHROMS,
            iter(
                row
                for i, chrom in enumerate(_CHROMS, 1)
                for row in [(chrom, 0, 400, float(depth * i)), (chrom, 400, 6000, 20.0)]
            ),
        )
        config["data_config"]["targets"][task] = str(path)

    model = model_block(trunk, "profile_and_counts")
    wrapper = instantiate_model(ModelConfig.model_validate(model), _data_config())
    bias = wrapper.get_submodule("bias_model").state_dict()
    bias["count_dense.weight"].zero_()
    bias["count_dense.bias"].fill_(predicted)
    weights = tmp_path / "bias.pt"
    torch.save(bias, weights)
    model.update(
        pretrained=[
            {"weights_path": str(weights), "target": "bias_model", "source": None}
        ],
        freeze=[{"pattern": "bias_model", "eval_mode": True}],
        count_pseudocount=0.5,
        **objective,
    )
    config["model_config"] = model
    source = {"config": _write(tmp_path / "adapt.yaml", config)}
    settings = (
        "--set",
        "model_config.model_args.bias_logcount_offset=adaptive",
        "--set",
        "run.multi=true",
    )
    out = _run(source, tmp_path / "fit", *settings)
    x = torch.randn(2, 4, INPUT_LEN)
    for fold, chrom in enumerate((3, 1, 2)):
        expected = np.log(depths * chrom * OUTPUT_LEN * scale + pc).mean() - predicted
        restored, hparams = fold_model(out, fold, "cpu")
        assert hparams.model_config_.model_args[
            "bias_logcount_offset"
        ] == pytest.approx(expected)
        state = _weights(out, fold)
        assert state["bias_logcount_offset"].item() == pytest.approx(expected)
        assert all(torch.equal(state[f"bias_model.{k}"], v) for k, v in bias.items())
        acc = restored.get_submodule("accessibility_model")(x)
        raw = restored.get_submodule("bias_model")(x)
        torch.testing.assert_close(restored(x).logits, acc.logits + raw.logits)
        torch.testing.assert_close(
            restored(x).log_counts,
            torch.logaddexp(acc.log_counts, raw.log_counts + expected),
        )

    def unexpected_pass(self: CerberusDataModule):
        pytest.fail("Resume must restore the saved offset without refitting")

    if trunk == "bpnet":
        monkeypatch.setattr(
            CerberusDataModule, "train_background_dataloader", unexpected_pass
        )
        original = _weights(out)["bias_logcount_offset"]
        _run(
            source,
            out,
            *settings,
            "--set",
            "run.train.resume=true",
            "--set",
            "train_config.max_epochs=2",
        )
        assert torch.equal(_weights(out)["bias_logcount_offset"], original)
        _, resumed = fold_model(out, 0, "cpu")
        assert (
            resumed.model_config_.model_args["bias_logcount_offset"] == original.item()
        )


@pytest.mark.filterwarnings("ignore")
def test_end_to_end_trunk_bias_objective_pretraining(
    tiny: dict[str, Any], tmp_path: Path
):
    """Four components changed without a new script: Pomeranian accessibility trunk, a frozen
    pretrained Tn5 bias branch, and the softmax-KL objective."""
    block = model_block("pomeranian_group", "profile_and_counts", "softmax_kl")
    wrapper = instantiate_model(ModelConfig.model_validate(block), _data_config())
    bias_weights = tmp_path / "bias.pt"
    torch.save(wrapper.bias_model.state_dict(), bias_weights)  # type: ignore[union-attr]

    overlay = _write(
        tmp_path / "pomeranian_bias_kl.yaml",
        {
            "model_config": {
                **{key: block[key] for key in ("model_cls", "loss_cls")},
                "pretrained": [
                    {
                        "weights_path": str(bias_weights),
                        "source": None,
                        "target": "bias_model",
                    }
                ],
                "freeze": [{"pattern": "bias_model", "eval_mode": True}],
            }
        },
    )
    out = _run(
        tiny,
        tmp_path / "run",
        str(overlay),
        # --set replaces the whole mapping, so no BPNet argument is left behind.
        "--set", f"model_config.model_args={yaml.safe_dump(block['model_args'], default_flow_style=True).strip()}",
        "--set", f"model_config.loss_args={yaml.safe_dump(block['loss_args'], default_flow_style=True).strip()}",
    )  # fmt: skip
    trained = _weights(out)
    bias_before = torch.load(bias_weights, weights_only=True)
    assert all(
        torch.equal(trained[f"bias_model.{k}"], v) for k, v in bias_before.items()
    )
    assert any(key.startswith("accessibility_model.") for key in trained)
    record = yaml.safe_load((out / "train.yaml").read_text())
    assert record["model_config"]["loss_cls"].endswith("MultitaskBPNetSoftmaxKLLoss")


@pytest.mark.filterwarnings("ignore")
def test_model_yaml_trains_freezes_reloads_and_resumes(
    tiny: dict[str, Any], tmp_path: Path
):
    from cerberus.model_ensemble import load_fold_config

    # Use the actual shared YAML with a tiny protocol, replacing only model sizes.
    protocol = load_experiment([tiny["config"]])
    del protocol["model_config"]
    base = _write(tmp_path / "protocol.yaml", protocol)
    weights = tmp_path / "bias.pt"
    bias = instantiate_model(
        ModelConfig.model_validate(model_block("bpnet", "profile_and_counts")),
        _data_config(),
    ).get_submodule("bias_model")
    torch.save(bias.state_dict(), weights)
    out = tmp_path / "film"
    args = [
        str(base),
        str(EXAMPLES / "model.yaml"),
        "--set",
        f"run.dir={out}",
        "--set",
        f"run.train={json.dumps(_CPU)}",
        "--set",
        "model_config.task_structure=film",
        "--set",
        "model_config.bias=frozen",
        "--set",
        f"model_config.bias_weights={weights}",
        "--set",
        f"model_config.bias_args={json.dumps(_SMALL_BPNET)}",
        "--set",
        f"model_config.backbone_args.pomeranian={json.dumps(TRUNKS['pomeranian_group'][1])}",
        "--set",
        "model_config.objective=one_vs_rest",
    ]
    tool.main(args)
    saved = _weights(out)
    assert all(
        torch.equal(saved[f"bias_model.{key}"], value)
        for key, value in bias.state_dict().items()
    )
    record = load_experiment([out / "train.yaml"])
    assert record["model_config"]["task_structure"] == "film"
    assert "model_cls" not in record["model_config"]
    expanded = experiment_config(record).model_config_
    assert expanded.loss_args["num_tasks"] == len(TASKS)
    built = load_fold_config(out / "fold_0")
    assert built.model_config_.model_args == expanded.model_args
    assert built.model_config_.loss_cls == expanded.loss_cls
    assert isinstance(built.model_config_.loss_args["alpha"], float)
    instantiate_model(built.model_config_, built.data_config).load_state_dict(
        saved, strict=True
    )
    tool.main(
        [
            str(out / "train.yaml"),
            "--set",
            "run.train.resume=true",
            "--set",
            "train_config.max_epochs=2",
        ]
    )
    assert load_experiment([out / "train.yaml"])["train_config"]["max_epochs"] == 2
    resumed = _weights(out)
    assert all(
        torch.equal(resumed[f"bias_model.{key}"], value)
        for key, value in bias.state_dict().items()
    )


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    "backbone, structure, settings",
    [
        (
            "gopher",
            "single",
            ["data_config.output_bin_size=4", "data_config.log_transform=true"],
        ),
        (
            "gopher",
            "multitask",
            ["data_config.output_bin_size=4", "data_config.log_transform=true"],
        ),
        (
            "asap",
            "multitask",
            [
                "data_config.output_len=256",
                "data_config.output_bin_size=4",
                "model_config.backbone_args.asap={residual_blocks: 2, filters0: 8, filters1: 8, filters3: 16}",
            ],
        ),
        (
            "deeppbmc",
            "multitask",
            [
                "model_config.backbone_args.deeppbmc={first_conv_filters: 8, filters: 8, n_dilated_layers: 2}"
            ],
        ),
        (
            "dalmatian",
            "multitask",
            [
                "sampler_config.sampler_args.background_ratio=1.0",
                "model_config.backbone_args.dalmatian.signal_args={filters: 8, n_dilated_layers: 2, dilations: [1, 7]}",
            ],
        ),
    ],
)
def test_auto_training_and_checkpoint_reload(
    tiny: dict[str, Any],
    tmp_path: Path,
    backbone: str,
    structure: str,
    settings: list[str],
):
    """Train through the common entry with real data transforms, batching and logging."""
    from cerberus.model_ensemble import load_fold_config

    root = tiny["root"]
    tasks = TASKS[:1] if structure == "single" else TASKS
    out = tmp_path / backbone
    overrides = [
        f"run.dir={out}",
        f"run.train={json.dumps(_CPU)}",
        f"genome_config.fasta_path={root / 'genome.fa'}",
        "genome_config.fold_args.k=3",
        f"data_config.targets={json.dumps({t: str(root / f'{t}.bw') for t in tasks})}",
        f"data_config.input_len={INPUT_LEN}",
        f"data_config.output_len={OUTPUT_LEN}",
        "data_config.max_jitter=0",
        f"sampler_config.padded_size={INPUT_LEN}",
        f"sampler_config.sampler_args.intervals_path={root / 'peaks.bed'}",
        f"model_config.backbone={backbone}",
        f"model_config.task_structure={structure}",
        "train_config.max_epochs=1",
        "train_config.batch_size=8",
        *settings,
    ]
    tool.main(
        [
            *(str(EXAMPLES / f) for f in SHARED_FILES),
            *(arg for setting in overrides for arg in ("--set", setting)),
        ]
    )
    request = load_experiment([out / "train.yaml"])
    assert (
        request["model_config"]["objective"]
        == request["model_config"]["metrics"]
        == "auto"
    )
    fitted = load_fold_config(out / "fold_0")
    assert fitted.model_config_.model_args["output_channels"] == tasks
    assert fitted.model_config_ == experiment_config(request).model_config_
    net = instantiate_model(fitted.model_config_, fitted.data_config)
    net.load_state_dict(_weights(out), strict=True)


@pytest.mark.filterwarnings("ignore")
def test_end_to_end_film_task_structure(tiny: dict[str, Any], tmp_path: Path):
    """The task structure is swapped by configuration too: a FiLM-conditioned Pomeranian
    under a Tn5 bias branch trains, and the stages after training read it like any model."""
    block = model_block("pomeranian_group", "profile_and_counts", "softmax_kl", "film")
    overlay = _write(
        tmp_path / "film.yaml",
        {
            "model_config": {key: block[key] for key in ("model_cls", "loss_cls")},
            "evaluate": {
                "metrics": {
                    "tool": "export_metrics",
                    "args": ["${run.dir}"],
                    "seed": "${seed}",
                    "device": "cpu",
                    "output": "${run.dir}/evaluate/test_metrics.json",
                }
            },
            "interpret": {
                "attributions": {
                    "tool": "export_tfmodisco_inputs",
                    "checkpoint-dir": "${run.dir}",
                    "fold": "${genome_config.fold_args.test_fold}",
                    "split": "test",
                    "n-examples": 2,
                    "batch-size": 2,
                    "num-workers": 0,
                    "device": "cpu",
                    "attribution-method": "ism",
                    "quantity": "log_counts",
                    "basis": "one_vs_rest",
                    "basis-row": "b_vs_rest",
                    "output-dir": "${run.dir}/interpret/b",
                }
            },
        },
    )
    out = _run(
        tiny,
        tmp_path / "run",
        str(overlay),
        "--set", f"model_config.model_args={yaml.safe_dump(block['model_args'], default_flow_style=True).strip()}",
        "--set", f"model_config.loss_args={yaml.safe_dump(block['loss_args'], default_flow_style=True).strip()}",
    )  # fmt: skip

    # The trunk keeps the parameter names of its class; the conditioning sits beside it,
    # and training moved it away from zero.
    trained = _weights(out)
    film = "accessibility_model."
    one_task = instantiate_model(
        ModelConfig.model_validate(
            {
                **block,
                "model_cls": TRUNKS["pomeranian_group"][0],
                "model_args": {
                    **TRUNKS["pomeranian_group"][1],
                    "output_channels": ["a"],
                },
            }
        ),
        _data_config(),
    )
    assert {
        key.removeprefix(f"{film}trunk.")
        for key in trained
        if key.startswith(f"{film}trunk.")
    } == set(one_task.state_dict())
    assert f"{film}embedding.weight" in trained
    # A weight and a bias at each of stem.0, stem.1, layers.0 and layers.1.
    generators = [key for key in trained if key.startswith(f"{film}generators.")]
    assert len(generators) == 2 * 4
    assert all(trained[key].abs().sum() > 0 for key in generators)

    scored = json.loads((out / "evaluate" / "test_metrics.json").read_text())
    metrics = scored["folds"]["0"]["metrics"]
    assert all(np.isfinite(metrics[name]) for name in ("loss", "pearson_log_counts"))

    # The readout of a model with a bias branch is its accessibility branch: here the
    # conditioned trunk, one task against the mean of the others.
    attribution = json.loads(
        (out / "interpret" / "b" / "attribution_meta.json").read_text()
    )
    assert attribution["readout"] == {
        "quantity": {"output": "log_counts", "branch": "accessibility"},
        "basis": {"kind": "one_vs_rest", "row": "b_vs_rest"},
    }
    scores = np.load(out / "interpret" / "b" / "shap.npz")["arr_0"]
    assert scores.shape == (2, 4, INPUT_LEN) and np.isfinite(scores).all()
    assert np.abs(scores).sum() > 0
