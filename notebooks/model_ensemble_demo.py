# %% [markdown]
# # Model Ensemble & Prediction Demo
#
# This notebook demonstrates how to load a trained model using `ModelEnsemble` and run predictions.
# We use a multi-fold BPNet ensemble located in `tests/data/models`.

# %%
import os
from pathlib import Path

import torch

from cerberus.dataset import CerberusDataset
from cerberus.interval import Interval
from cerberus.model_ensemble import ModelEnsemble
from cerberus.samplers import IntervalSampler
from cerberus.utils import resolve_device

# %% [markdown]
# ## 1. Setup Configuration
#
# Use the run directory created by the Notebook checkpoint example in docs/usage.md.

# %%
# Define paths (relative to project root)
os.chdir(Path(__file__).parent.parent)
DATA_DIR = Path("tests/data")
MODEL_DIR = Path("tests/data/models/chip_ar_mdapca2b_bpnet/multi-fold")
if not MODEL_DIR.exists():
    print(f"Skipping: checkpoint directory not found: {MODEL_DIR}")
    print("See docs/usage.md under Notebook checkpoint to train the BPNet ensemble.")
    import sys

    sys.exit(0)

# %% [markdown]
# ## 2. Load Model Ensemble
#
# Each fold saves the data and model configuration used to fit its weights.

# %%
device = resolve_device()
ensemble = ModelEnsemble(MODEL_DIR, device=device)
genome_config = ensemble.cerberus_config.genome_config
data_config = ensemble.cerberus_config.data_config

print(f"Loaded models: {list(ensemble.keys())}")

# %% [markdown]
# ## 3. Prepare Dataset
#
# We create a `CerberusDataset` in inference mode (`is_train=False`).
# We also need a list of intervals to predict on. We'll load some from the test set peaks.

# %%
# Load some intervals from the narrowPeak file
peaks_path = DATA_DIR / "dataset/mdapca2b_ar/mdapca2b-ar.narrowPeak.gz"
sampler = IntervalSampler(
    file_path=peaks_path,
    chrom_sizes=genome_config.chrom_sizes,
    padded_size=data_config.input_len,
    exclude_intervals={},  # Don't filter for this demo
    folds=[],  # No fold logic for simple interval loading
)

dataset = CerberusDataset(
    genome_config=genome_config,
    data_config=data_config,
    sampler=sampler,
    is_train=False,
)

# Get first 5 intervals
test_intervals = []
for i, interval in enumerate(sampler):
    if i >= 5:
        break
    test_intervals.append(interval)

print(f"Predicting on {len(test_intervals)} intervals:")
# All intervals have been padded to input length centered around peak summit (narrowPeak input)
for iv in test_intervals:
    print(f"  {iv}")

# %% [markdown]

# ## 4. Single Interval Prediction

# %%
pred_iv0 = ensemble.predict_intervals(
    intervals=[test_intervals[0]],
    dataset=dataset,
    use_folds=["test"],
    aggregation="interval+model",
)

print(f"Predicted output for interval {test_intervals[0]}:")
print(f"pred_iv0.out_interval: {pred_iv0.out_interval}")
print(f"pred_iv0.logits.shape: {pred_iv0.logits.shape}")
# Slicing on the last dimension (length)
# print(f"Sample logits: {pred_iv0.logits[..., [100, 200, 300, 400, 500]]}")
print(f"pred_iv0.log_counts.mean().item(): {pred_iv0.log_counts.mean().item()}")

# %% [markdown]
# ## 5. Predict Over Large Output Region

# %%
iv_block = Interval(chrom="chr8", start=24_000_000, end=24_010_000)
pred_block = ensemble.predict_output_intervals(
    intervals=[iv_block],
    dataset=dataset,
    stride=100,
    use_folds=["test"],
    aggregation="interval+model",
)

# %% [markdown]
# ## 6. Visualize Predictions
#
# We plot the predicted profile over the large region.

# %%
import matplotlib.pyplot as plt

if pred_block:
    # Assuming pred_block is a list of results, and we want the first one
    prediction = pred_block[0]

    # Check if logits exists and is a tensor
    if hasattr(prediction, "logits") and isinstance(prediction.logits, torch.Tensor):
        logits = prediction.logits.squeeze().cpu().numpy()

        # If multi-channel, maybe plot first channel or sum
        if logits.ndim > 1:
            logits = logits[0]  # Take first channel

        plt.figure(figsize=(15, 4))
        plt.plot(logits)
        plt.title(f"Predicted Logits for {prediction.out_interval}")
        plt.xlabel("Position (bins)")
        plt.ylabel("Logits")

        # Save figure if running as script
        plots_dir = Path("notebooks/plots")
        plots_dir.mkdir(exist_ok=True, parents=True)
        plt.savefig(plots_dir / "prediction_plot.png")
        print(f"Plot saved to {plots_dir / 'prediction_plot.png'}")
    else:
        print("No logits found in prediction.")
else:
    print("No predictions generated.")

# %%
