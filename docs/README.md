# Cerberus Documentation

<img src="cerberus_small.jpg" alt="Cerberus Logo" width="25%">

Cerberus is a PyTorch-based framework for genomic sequence-to-function (S2F) model training. It implements efficient data loading infrastructure for handling genomic intervals, DNA sequences (FASTA), and functional signal tracks (BigWig/BigBed).


## Start here

Open the [workflow map](workflow_map.html) to find a component, compare the five
model outputs and jump to the source, configuration or test for a specific choice.

Follow the [Quick Start](usage.md) to run an experiment with `tools/run_experiment.py`.
See [Training settings by model](training_settings.md) for the original training defaults and runnable examples.
The [data flow diagram](components.md#data-flow) shows how a sampled interval
becomes a training batch. See [From training to prediction](components.md#from-training-to-prediction)
to load a trained model and compare its predictions with observations.

Before extending Cerberus, read the [architecture plan](experiment_components.md)
for the stage boundaries, tool interface and model output contracts.

## User Guides

*   [**Configuration**](configuration.md): Detailed reference for all configuration schemas.
*   [**Core Components**](components.md): Dataset fields, transforms, model outputs, losses and metrics.
*   [**Samplers**](samplers.md): Detailed guide to sampler types, seeding, and resampling behavior.
*   [**Sequence Complexity**](complexity.md): Reference for GC, DUST, and CpG complexity metrics.
*   [**Models**](models.md): Overview of built-in model architectures.
*   [**Usage**](usage.md): Step-by-step guide to setting up a training pipeline.
*   [**Preprocessing**](preprocessing.md): Convert BAM/BED inputs into Cerberus-ready BigWig/BED files.
*   [**Prediction**](prediction.md): Detailed guide to inference, tiling, and BigWig generation.
*   [**Multi-GPU Training**](multi_gpu.md): Notes on distributed training with PyTorch Lightning.

!!! note "Development Notes"
    Internal implementation notes are maintained in `docs/internal/` in the repository and are not part of the public documentation.
