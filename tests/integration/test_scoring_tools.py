"""Round-trip a two-head checkpoint through both scoring tools on CPU."""

import csv
import gzip
import math
import sys
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from cerberus.genome import create_genome_config
from cerberus.output import ProfileCountOutput

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from tools import score_motif_insertions, score_variants  # noqa: E402


class CentralBaseCounts(nn.Module):
    """Log counts are two lookups in the checkpoint's A/C/G/T table."""

    n_output_channels = 2

    def __init__(self, input_len: int, output_len: int, output_bin_size: int):
        super().__init__()
        self.center = input_len // 2
        self.bins = output_len // output_bin_size
        self.weights = nn.Parameter(torch.zeros(2, 4))

    def forward(self, x: torch.Tensor) -> ProfileCountOutput:
        return ProfileCountOutput(
            logits=x.new_zeros((len(x), 2, self.bins)),
            log_counts=x[:, :, self.center] @ self.weights.T,
        )


@pytest.fixture
def scoring_run(tmp_path: Path) -> Path:
    fasta = ROOT / "tests/fixtures/test_variants.fa"
    genome = create_genome_config(
        "tiny", fasta, "human", fold_args={"k": 2, "test_fold": 0, "val_fold": 1}
    )
    config = yaml.safe_load((ROOT / "examples/configs/train.yaml").read_text())
    config.update(
        genome_config=genome.model_dump(mode="json"),
        data_config=dict(
            inputs={},
            targets={},
            input_len=20,
            output_len=10,
            output_bin_size=1,
            encoding="ACGT",
            max_jitter=0,
            log_transform=False,
            reverse_complement=False,
            use_sequence=True,
            target_scale=1.0,
        ),
        sampler_config=dict(sampler_type="interval", padded_size=20, sampler_args={}),
        model_config=dict(
            name="central_base",
            model_cls=f"{__name__}.CentralBaseCounts",
            model_args={},
            loss_cls="cerberus.loss.MSEMultinomialLoss",
            loss_args={},
            count_pseudocount=1.0,
            metrics_cls="cerberus.metrics.DefaultMetricCollection",
            metrics_args={},
        ),
    )
    fold = tmp_path / "fold_0"
    fold.mkdir()
    (tmp_path / "ensemble_metadata.yaml").write_text("folds: [0]\n")
    (fold / "hparams.yaml").write_text(yaml.safe_dump(config))
    torch.save(
        {"weights": torch.tensor([[1.0, 1.0, 2.0, 1.0], [3.0, 3.0, 1.0, 3.0]])},
        fold / "model.pt",
    )
    return tmp_path


def test_score_variants_writes_signed_channels(scoring_run: Path):
    variants = scoring_run / "input.tsv"
    variants.write_text(
        "chrom\tpos\tref\talt\tid\n"
        "chr1\t48\tA\tG\tgain\nchr1\t50\tG\tA\tloss\nchr1\t52\tA\tT\tneutral\n"
    )
    out = scoring_run / "results/effects.tsv.gz"
    score_variants.main(
        [
            "--run-dir",
            str(scoring_run),
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--variants",
            str(variants),
            "--zero-based",
            "--output",
            str(out),
        ]
    )
    with gzip.open(out, "rt") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [
        (r["id"], r["chrom"], r["pos_0based"], r["ref"], r["alt"]) for r in rows
    ] == [
        ("gain", "chr1", "48", "A", "G"),
        ("loss", "chr1", "50", "G", "A"),
        ("neutral", "chr1", "52", "A", "T"),
    ]
    assert [float(r["log_fc_ch0"]) for r in rows] == pytest.approx([1, -1, 0])
    assert [float(r["log_fc_ch1"]) for r in rows] == pytest.approx([-2, 2, 0])


def test_score_motif_insertions_writes_per_head_changes_and_summary(scoring_run: Path):
    bed = scoring_run / "windows.bed"
    # The centres at 48 and 50 are A and G. Inserting G changes only the first.
    bed.write_text("chr1\t38\t58\nchr1\t40\t60\n")
    out = scoring_run / "scores.tsv"
    score_motif_insertions.main(
        [
            "--run-dir",
            str(scoring_run),
            "--device",
            "cpu",
            "--batch-size",
            "1",
            "--intervals-path",
            str(bed),
            "--motif",
            "probe=G",
            "--background-mode",
            "original",
            "--output",
            str(out),
        ]
    )
    with out.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [(r["start"], r["end"], r["head_index"]) for r in rows] == [
        ("38", "58", "0"),
        ("38", "58", "1"),
        ("40", "60", "0"),
        ("40", "60", "1"),
    ]
    assert all(
        (r["motif"], r["insert_start"], r["insert_end"]) == ("probe", "10", "11")
        for r in rows
    )
    assert [float(r["delta_log_count"]) for r in rows] == pytest.approx([1, -2, 0, 0])
    assert float(rows[0]["motif_count_minus_pseudocount"]) == pytest.approx(
        math.exp(2) - 1
    )
    with out.with_suffix(".summary.tsv").open() as handle:
        summary = list(csv.DictReader(handle, delimiter="\t"))
    assert [(r["head"], r["n"]) for r in summary] == [
        ("channel_0", "2"),
        ("channel_1", "2"),
    ]
    assert [float(r["delta_log_count_mean"]) for r in summary] == pytest.approx(
        [0.5, -1]
    )
