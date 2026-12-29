"""Exercise the same training loader with Lightning and both storage modes."""

from pathlib import Path
from unittest.mock import call, patch

import pyfaidx
import pytest
import pytorch_lightning as pl
import torch

from cerberus.config import DataConfig, SamplerConfig
from cerberus.datamodule import CerberusDataModule
from cerberus.genome import create_genome_config
from cerberus.sequence import InMemorySequenceExtractor, SequenceExtractor


@pytest.fixture
def datamodule(tmp_path: Path) -> CerberusDataModule:
    fasta = tmp_path / "genome.fa"
    fasta.write_text("".join(f">chr{i}\n{'ACGT' * 256}\n" for i in range(1, 6)))
    pyfaidx.Fasta(str(fasta)).close()
    return CerberusDataModule(
        create_genome_config(
            "test", fasta, "human", fold_args={"k": 5, "test_fold": 0, "val_fold": 1}
        ),
        DataConfig(
            inputs={},
            targets={},
            input_len=16,
            output_len=16,
            max_jitter=0,
            output_bin_size=1,
            encoding="ACGT",
            log_transform=False,
            reverse_complement=False,
            use_sequence=True,
            target_scale=1.0,
        ),
        SamplerConfig(
            sampler_type="random", padded_size=16, sampler_args={"num_intervals": 40}
        ),
        pin_memory=False,
        seed=17,
    )


@pytest.mark.parametrize("in_memory", [False, True])
def test_loader_storage_mode(datamodule: CerberusDataModule, in_memory: bool):
    datamodule.setup(batch_size=4, in_memory=in_memory)
    ds = datamodule.train_dataset
    assert ds is not None
    assert isinstance(
        ds.sequence_extractor,
        InMemorySequenceExtractor if in_memory else SequenceExtractor,
    )
    batch = next(iter(datamodule.train_dataloader()))
    assert batch["inputs"].shape == (4, 4, 16)
    # The fixture repeats ACGT. Decode the expected bases from the interval
    # coordinates independently of the storage and encoding implementations.
    for x, interval in zip(batch["inputs"], batch["intervals"], strict=True):
        start = int(interval.split(":")[1].split("-")[0])
        expected = torch.eye(4)[torch.arange(start, start + 16) % 4].T
        torch.testing.assert_close(x, expected)


class _TinyModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(16, 1)

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int):
        return self.layer(batch["inputs"]).square().mean()

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


@pytest.mark.filterwarnings("ignore:.*does not have many workers.*")
@pytest.mark.filterwarnings("ignore:.*GPU available but not used.*")
def test_reloading_dataloaders_integration(datamodule: CerberusDataModule):
    datamodule.setup(batch_size=4)
    ds = datamodule.train_dataset
    assert ds is not None
    trainer = pl.Trainer(
        max_epochs=2,
        limit_train_batches=1,
        limit_val_batches=0,
        enable_checkpointing=False,
        logger=False,
        accelerator="cpu",
        devices=1,
        reload_dataloaders_every_n_epochs=1,
    )
    with patch.object(ds, "resample", wraps=ds.resample) as resample:
        trainer.fit(_TinyModel(), datamodule=datamodule)
    assert trainer.global_step == 2
    assert resample.call_args_list == [call(seed=17), call(seed=18)]
