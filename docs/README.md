# Cerberus Documentation

<img src="cerberus_small.jpg" alt="Cerberus Logo" width="25%">

Cerberus is a PyTorch-based framework for genomic sequence-to-function (S2F) model training. It implements efficient data loading infrastructure for handling genomic intervals, DNA sequences (FASTA), and functional signal tracks (BigWig/BigBed).

## Start here

1. Open the **[workflow map](workflow_map.html)**. Choose a workflow or search
   for a component to see its inputs, outputs, consumers and source files.
   Open [Config explorer](workflow_map.html?config) to find a setting, see its
   default, inspect the example files or copy a paired ablation command.
   The [scoring guide](prediction.md#condition-specific-ablation) explains
   how to compare predictions across tasks.
2. Read the [architecture plan](experiment_components.md) to see how stages
   exchange files and which losses and metrics match each model output.
3. Follow one genomic interval through [Core Components](components.md#data-flow),
   from sampling and batching to [prediction](components.md#from-training-to-prediction).

To run an experiment with `tools/run_experiment.py`, follow the [Quick Start](usage.md).
See [Training settings by model](training_settings.md) for the original defaults and runnable examples.

## User Guides

*   [**Configuration**](configuration.md): Detailed reference for all configuration schemas.
*   [**Samplers**](samplers.md): Detailed guide to sampler types, seeding, and resampling behavior.
*   [**Sequence Complexity**](complexity.md): Reference for GC, DUST, and CpG complexity metrics.
*   [**Models**](models.md): Overview of built-in model architectures.
*   [**Preprocessing**](preprocessing.md): Convert BAM/BED inputs into Cerberus-ready BigWig/BED files.
*   [**Prediction**](prediction.md): Detailed guide to inference, tiling, and BigWig generation.
*   [**Multi-GPU Training**](multi_gpu.md): Notes on distributed training with PyTorch Lightning.

!!! note "Development Notes"
    Internal implementation notes are maintained in `docs/internal/` in the repository and are not part of the public documentation.
