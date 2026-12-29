"""Measure training throughput by batch size using the cached hg38 and AR tracks."""

import argparse
import os
import time
from pathlib import Path

from cerberus import CerberusDataModule
from cerberus.config import DataConfig, SamplerConfig
from cerberus.genome import create_genome_config


def measure(root: Path, in_memory: bool) -> None:
    genome = root / "genome/hg38"
    tracks = root / "dataset/mdapca2b_ar"
    dm = CerberusDataModule(
        genome_config=create_genome_config(
            name="hg38",
            fasta_path=genome / "hg38.fa",
            species="human",
            exclude_intervals={"blacklist": genome / "blacklist.bed"},
            fold_args={"k": 5, "test_fold": 0, "val_fold": 1},
        ),
        data_config=DataConfig(
            inputs={"mappability": genome / "mappability.bw"},
            targets={"AR": tracks / "mdapca2b-ar.bigwig"},
            input_len=2048,
            output_len=1024,
            output_bin_size=4,
            encoding="ACGT",
            max_jitter=128,
            log_transform=True,
            reverse_complement=True,
            target_scale=1.0,
            use_sequence=True,
        ),
        sampler_config=SamplerConfig(
            sampler_type="interval",
            padded_size=2304,
            sampler_args={"intervals_path": tracks / "mdapca2b-ar.narrowPeak.gz"},
        ),
        pin_memory=False,
    )
    start = time.perf_counter()
    dm.setup(num_workers=0, in_memory=in_memory)
    print(f"in_memory={dm.in_memory}  setup={time.perf_counter() - start:.2f}s")
    for size in (8, 16, 32, 64, 128):
        dm.batch_size = size
        batches = iter(dm.train_dataloader())
        next(batches)  # warm up
        start = time.perf_counter()
        examples = sum(len(next(batches)["inputs"]) for _ in range(10))
        elapsed = time.perf_counter() - start
        print(
            f"batch_size={size:3d}  {elapsed / 10:.4f} s/batch  {examples / elapsed:.1f} examples/s"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Also preload the full genome and both tracks into RAM",
    )
    args = parser.parse_args()
    data_dir = Path(os.environ.get("CERBERUS_DATA_DIR", "tests/data"))
    measure(data_dir, in_memory=False)
    if args.in_memory:
        measure(data_dir, in_memory=True)
