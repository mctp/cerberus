# Multi-GPU Support

Cerberus fully supports multi-GPU training by leveraging PyTorch Lightning.

*   **Support**: Implicit via `pl.Trainer`. Any strategy supported by PyTorch Lightning (DDP, DeepSpeed, FSDP) works with Cerberus.
*   **Default Strategy**: **DDP (Distributed Data Parallel)** is typically used when multiple devices are provided.
*   **Usage**: Pass `accelerator="gpu"`, `devices=N`, and optionally `strategy="ddp"` as `**trainer_kwargs` to `cerberus.train.train_single()` or `cerberus.train.train_multi()`.

For detailed implementation notes and internal design, see `docs/internal/multi_gpu_support.md` in the repository.

## Minimal Working Example

### Experiment configuration

Set `run.train.accelerator: gpu` and `run.train.devices` in
[`run.yaml`](usage.md#shared-training-files) or on the command line:

```bash
python tools/run_experiment.py experiment.yaml \
    --set run.train.accelerator=gpu --set run.train.devices=4
```

Set `run.multi=true` to train all folds sequentially, with four GPUs per fold.

### Python API

```python
from cerberus import train_single

trainer = train_single(
    genome_config=genome_config,
    data_config=data_config,
    sampler_config=sampler_config,
    model_config=model_config,
    train_config=train_config,
    num_workers=8,
    # Multi-GPU arguments (passed through to pl.Trainer)
    accelerator="gpu",
    devices=4,
    strategy="ddp",
)
```

## Interaction with DataLoader Settings

### `num_workers`

Each DDP process spawns its own set of DataLoader workers. With `num_workers=8` and `devices=4`, the system runs **32 worker processes** total. Keep total workers within your CPU core count to avoid contention.

### `reload_dataloaders_every_n_epochs`

Setting `reload_dataloaders_every_n_epochs=1` in `TrainConfig` triggers `resample()` at the start of each epoch. In DDP, each rank receives a unique seed derived from `seed + (epoch * world_size) + rank`, ensuring that all GPUs see different data while remaining deterministic.

!!! note "Recommended settings for DDP"
    - Set `num_workers` to roughly `(total_cores / num_gpus)` to avoid over-subscribing CPU.
    - Use `reload_dataloaders_every_n_epochs=1` with randomized samplers (Peak, ComplexityMatched, Random) so that each epoch sees a fresh sample across all ranks.
    - The `prepare_data()` hook runs on rank 0 only. Complexity metrics are cached to disk and loaded by all ranks in `setup()`, avoiding redundant FASTA reads.

## Pre-Trainer GPU work under DDP

`pl.Trainer` calls `torch.cuda.set_device(LOCAL_RANK)` for you, but only
inside `trainer.fit()`. Any GPU work in user code *before* the Trainer
runs — calibration passes, statistics over a model, on-GPU warmups —
needs to pick the right card itself; otherwise every rank lands on
`cuda:0`.

`cerberus.utils.resolve_device("auto")` handles this: when CUDA is
available and `LOCAL_RANK` is set in the environment, it returns
`cuda:LOCAL_RANK` instead of bare `cuda`. Single-process callers (no
`LOCAL_RANK`) get `cuda` exactly as before.
