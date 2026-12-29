"""A BED fold owns centres. Whether its windows are disjoint depends on the buffer."""

import random
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import pybigtools
import pyfaidx
import pytest
import torch

from cerberus.config import DataConfig, SamplerConfig
from cerberus.datamodule import CerberusDataModule
from cerberus.genome import create_genome_config
from cerberus.interval import load_intervals_bed


@pytest.mark.parametrize("gap", [0, 100], ids=["adjacent", "buffered"])
def test_bed_split_manifests_and_jittered_windows(tmp_path: Path, gap: int):
    """Read the extremes of a training crop alongside deterministic held-out crops."""
    fasta = tmp_path / "genome.fa"
    # A periodic sequence could make the two extreme jitter crops identical.
    bases = random.Random(19).choices(range(4), k=1600)
    dna = "".join("ACGT"[i] for i in bases)
    fasta.write_text(f">chr1\n{dna}\n")
    pyfaidx.Fasta(str(fasta)).close()
    # Each target value identifies its original zero-based coordinate.
    track = tmp_path / "position.bw"
    bw = pybigtools.open(str(track), "w")  # type: ignore[attr-defined]
    bw.write({"chr1": 1600}, (("chr1", i, i + 1, float(i)) for i in range(1600)))
    folds = tmp_path / "folds.bed"
    folds.write_text(
        f"chr1\t0\t500\t0\nchr1\t{500 + gap}\t1000\t1\nchr1\t{1000 + gap}\t1600\t2\n"
    )
    centres = {"train": [499], "val": [500 + gap, 999], "test": [1000 + gap]}
    peaks = tmp_path / "peaks.bed"
    peaks.write_text(
        "".join(
            f"chr1\t{c - 1}\t{c + 1}\n" for split in centres.values() for c in split
        )
    )
    dm = CerberusDataModule(
        create_genome_config(
            "tiny",
            fasta,
            "human",
            fold_type="bed_partition",
            fold_args={"k": 3, "test_fold": 2, "val_fold": 1, "path": str(folds)},
        ),
        DataConfig(
            inputs={},
            targets={"position": track},
            input_len=80,
            output_len=40,
            max_jitter=10,
            output_bin_size=1,
            encoding="ACGT",
            log_transform=False,
            reverse_complement=False,
            use_sequence=True,
            target_scale=1.0,
        ),
        SamplerConfig(
            sampler_type="interval",
            padded_size=100,
            sampler_args={"intervals_path": peaks},
        ),
    )
    dm.setup()
    dm.save_interval_manifests(tmp_path)
    padded: dict[str, set[int]] = {}
    inputs: dict[str, set[int]] = {}
    targets: dict[str, set[int]] = {}

    # Select both endpoints of the range the transform actually requests.
    def left(low: int, high: int, size: tuple[int]):
        return torch.full(size, low)

    def right(low: int, high: int, size: tuple[int]):
        return torch.full(size, high - 1)

    for split, dataset in (
        ("train", dm.train_dataset),
        ("val", dm.val_dataset),
        ("test", dm.test_dataset),
    ):
        assert dataset is not None
        intervals, _ = load_intervals_bed(tmp_path / f"intervals_{split}.bed")
        assert [(iv.chrom, iv.start, iv.end) for iv in intervals] == [
            ("chr1", c - 50, c + 50) for c in centres[split]
        ]
        padded[split] = {i for iv in intervals for i in range(iv.start, iv.end)}
        inputs[split], targets[split] = set(), set()
        for index, iv in enumerate(intervals):
            for draw, shift in [(left, -10), (right, 10)]:
                with patch("torch.randint", side_effect=draw):
                    sample = dataset[index]
                offset = 10 + shift if split == "train" else 10
                start = iv.start + offset
                assert sample["intervals"] == f"chr1:{start}-{start + 80}(+)"
                expected_input = torch.eye(4)[bases[start : start + 80]].T
                torch.testing.assert_close(sample["inputs"], expected_input)
                expected = torch.arange(start + 20, start + 60, dtype=torch.float32)
                torch.testing.assert_close(sample["targets"][0], expected)
                inputs[split].update(range(start, start + 80))
                targets[split].update(sample["targets"][0].tolist())

    for a, b in combinations(centres, 2):
        overlap = tuple(
            len(windows[a] & windows[b]) for windows in (padded, inputs, targets)
        )
        if gap or (a, b) == ("train", "test"):
            assert overlap == (0, 0, 0), (a, b, overlap)
        else:
            # Two distinct centres one base apart still share nearly every base.
            expected = (99, 80, 40) if a == "train" else (99, 79, 39)
            assert overlap == expected, (a, b, overlap)
