# Cerberus Documentation

<img src="cerberus_small.jpg" alt="Cerberus Logo" width="25%">

Cerberus is a PyTorch-based framework for genomic sequence-to-function (S2F) model training. It implements efficient data loading infrastructure for handling genomic intervals, DNA sequences (FASTA), and functional signal tracks (BigWig/BigBed).


## Start here

Open the [workflow map](workflow_map.html) to find a component, compare the five
model outputs and jump to the source, configuration or test for a specific choice.

An experiment is one configuration run by one entry, `tools/run_experiment.py`:

```bash
python tools/run_experiment.py protocol.yaml model.yaml recipe.yaml --set run.dir=runs/x
```

*   [**Experiment Components**](experiment_components.md): the architecture of an
    experiment — the stages, the part each component plays, what it can be swapped for, and
    what is built. Read this before changing anything.

## User Guides

*   [**Overview**](overview.md): Introduction to the Cerberus architecture and key concepts.
*   [**Configuration**](configuration.md): Detailed reference for all configuration schemas.
*   [**Core Components**](components.md): Deep dive into Samplers, Extractors, Transforms, Losses, and Metrics.
*   [**Samplers**](samplers.md): Detailed guide to sampler types, seeding, and resampling behavior.
*   [**Sequence Complexity**](complexity.md): Reference for GC, DUST, and CpG complexity metrics.
*   [**Models**](models.md): Overview of built-in model architectures.
*   [**Usage**](usage.md): Step-by-step guide to setting up a training pipeline.
*   [**Preprocessing**](preprocessing.md): Convert BAM/BED inputs into Cerberus-ready BigWig/BED files.
*   [**Prediction**](prediction.md): Detailed guide to inference, tiling, and BigWig generation.
*   [**Workflow Lifecycle**](workflow.md): High-level overview of Training, Prediction, and Model Exploration.
*   [**Codebase Structure**](structure.md): Guide to the file organization and module responsibilities.
*   [**Multi-GPU Training**](multi_gpu.md): Notes on distributed training with PyTorch Lightning.

!!! note "Development Notes"
    Internal implementation notes are maintained in `docs/internal/` in the repository and are not part of the public documentation.
