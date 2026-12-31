# cerberus

![Cerberus Logo](docs/cerberus_small.jpg)

Attentive multi-headed and highly trained companion to sequence-to-function deep-learning models.

Cerberus is a PyTorch-based framework for genomic sequence-to-function (S2F) model training. It implements efficient data loading infrastructure for handling genomic intervals, DNA sequences (FASTA), and functional signal tracks (BigWig/BigBed). The library provides composable sampling strategies—including sliding windows and weighted multi-source mixing—and on-the-fly data transformations such as jittering and reverse-complement augmentation. By abstracting these components into a unified pipeline, Cerberus facilitates the training of deep learning models with complex input/output architectures on large-scale genomic datasets.

For multitask chromatin accessibility models, Cerberus can test how a training
choice changes predicted differences between cell types on the same held-out
regions. Follow the [paired ablation example](docs/prediction.md#condition-specific-ablation)
to score a task against the others and interpret that contrast.

Start with the **[workflow map](docs/workflow_map.html)** to see where each
component fits. Open the HTML file in a browser and select **Config explorer**
to find YAML keys, defaults and CLI overrides. Check the [architecture plan](docs/experiment_components.md)
for compatibility rules and [Core Components](docs/components.md) for Python API examples.

## Installation

Cerberus requires Python 3.12 or later. It is recommended to install Cerberus in a virtual environment.

**1. Create and activate a virtual environment**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**2. Install Cerberus**

To install Cerberus and its dependencies, use `pip` from the root directory of the repository.

**Standard Installation**
```bash
pip install .
```

**Editable Installation** (recommended for development)
```bash
pip install -e .
```

## Running an experiment

Single-task and multitask runs share [five configuration files](docs/usage.md#shared-training-files).
Choose a backbone, task structure, bias, objective and metrics in
[`model.yaml`](examples/configs/model.yaml). Leave `objective` and `metrics`
on `auto` to match the output type.

Set the reference and dataset paths in [`inputs/`](examples/configs/inputs/).
This Bash example trains Pomeranian on multiple targets.

```bash
cfg=examples/configs
python tools/run_experiment.py "$cfg"/{data,sampler,model,train,run}.yaml \
    "$cfg/inputs/hg38.yaml" "$cfg/inputs/atac_multitask.yaml" \
    --set run.dir=runs/pomeranian_multi
```

For [one target](docs/usage.md#single-task-training), replace `atac_multitask.yaml`
with a single-track dataset such as `atac_k562.yaml`, add
`--set model_config.task_structure=single` and choose a new run directory.
See [training settings by model](docs/training_settings.md) for the former
training defaults, variants and commands.

Use `--set model_config.backbone=bpnet` and a fresh `run.dir` to switch backbones.
[Model configuration](docs/configuration.md#model-configuration) lists the options.
`--dry-run` prints the configuration and checks the flags of each Python step.

## Development

**Install Development Dependencies**

To run tests and contribute, install the development dependencies:

```bash
pip install -e .[dev]
```

**Running tests**

Run the default suite or select a [test tier](docs/developing.md#running-tests).

```bash
pytest -v tests/
pytest -m unit tests/
pytest -m integration tests/
```

The real-data tier can download several GB into `tests/data/`. Set
`CERBERUS_DATA_DIR` to reuse an existing cache.

```bash
RUN_SLOW_TESTS=1 pytest -m real_data tests/
```
