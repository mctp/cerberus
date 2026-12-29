import pytest
from interlap import InterLap

from cerberus.config import SamplerConfig
from cerberus.genome import create_genome_folds
from cerberus.samplers import (
    IntervalSampler,
    MultiSampler,
    PeakSampler,
    RandomSampler,
    ScaledSampler,
    create_sampler,
)


@pytest.fixture
def chrom_sizes():
    return {"chr1": 10000, "chr2": 10000}


@pytest.fixture
def folds(chrom_sizes):
    return create_genome_folds(
        chrom_sizes, fold_type="chrom_partition", fold_args={"k": 5}
    )


@pytest.fixture
def mock_fasta(tmp_path):
    fasta_path = tmp_path / "genome.fa"
    with open(fasta_path, "w") as f:
        f.write(">chr1\n")
        f.write("GC" * 5000 + "\n")  # 10000 bp, 100% GC
        f.write(">chr2\n")
        f.write("AT" * 5000 + "\n")  # 10000 bp, 0% GC

    # Index it
    import pyfaidx

    pyfaidx.Faidx(str(fasta_path))
    return fasta_path


@pytest.fixture
def peaks_bed(tmp_path):
    p = tmp_path / "peaks.bed"
    # 5 peaks on chr1 (High GC)
    with open(p, "w") as f:
        for i in range(5):
            f.write(f"chr1\t{i * 1000}\t{i * 1000 + 100}\n")
    return p


@pytest.mark.integration
def test_peak_sampler_end_to_end(mock_fasta, peaks_bed, chrom_sizes, folds):
    """
    Test PeakSampler with real files.
    - Checks that positives are loaded.
    - Checks that negatives are generated and GC matched (should pick chr1).
    - Checks that negatives do NOT overlap peaks (exclusion).
    """
    # 1. Init PeakSampler
    # background_ratio = 2.0 -> 2 negatives per peak.
    sampler = PeakSampler(
        intervals_path=peaks_bed,
        fasta_path=mock_fasta,
        chrom_sizes=chrom_sizes,
        padded_size=100,
        exclude_intervals={},
        folds=folds,
        background_ratio=2.0,
        seed=42,
    )

    # 2. Check total length
    # Positives: 5
    # Negatives: 5 * 2.0 = 10
    # Total: 15
    assert len(sampler) == 15

    # 3. Check composition
    intervals = list(sampler)

    # Peaks are on chr1: 0-100, 1000-1100, ...
    [i for i in intervals if i.chrom == "chr1" and i.start % 1000 == 0]
    # Note: Negatives might also be on chr1 (since it matches GC), so we need to be careful identifying them.
    # But negatives should NOT overlap peaks.

    # Collect peak ranges
    peak_tree = InterLap()
    with open(peaks_bed) as f:
        for line in f:
            c, s, e = line.strip().split()
            peak_tree.add((int(s), int(e)))

    positives_found = 0
    negatives_found = 0

    for interval in intervals:
        # Check overlap with peaks
        if interval.chrom == "chr1" and (interval.start, interval.end) in peak_tree:
            positives_found += 1
        else:
            negatives_found += 1

            # 4. Check GC matching of negatives
            # Peaks are 100% GC (chr1). Negatives should also be from chr1 (100% GC)
            # Random background would pick from chr2 (0% GC) as well.
            # If GC matching works, negatives should be predominantly chr1.
            assert interval.chrom == "chr1", (
                f"Negative {interval} should be on chr1 to match GC"
            )

            # 5. Check Exclusion
            # Negative should not overlap any peak
            assert (interval.start, interval.end) not in peak_tree, (
                f"Negative {interval} overlaps peak"
            )

    assert positives_found == 5
    assert negatives_found == 10


def test_nested_multi_sampler(peaks_bed, chrom_sizes, folds):
    """
    Test MultiSampler containing another MultiSampler.
    """
    s1 = IntervalSampler(peaks_bed, chrom_sizes, 100, folds=folds)  # 5 items
    s2 = IntervalSampler(peaks_bed, chrom_sizes, 100, folds=folds)  # 5 items

    # Inner: 10 items
    inner = MultiSampler([s1, s2], chrom_sizes, folds=[], exclude_intervals={}, seed=1)

    s3 = IntervalSampler(peaks_bed, chrom_sizes, 100, folds=folds)  # 5 items

    # Outer: 15 items
    outer = MultiSampler(
        [inner, s3], chrom_sizes, folds=[], exclude_intervals={}, seed=2
    )

    assert len(outer) == 15

    # Check flattening/iteration
    items = list(outer)
    assert len(items) == 15

    # Check splitting
    train, val, test = outer.split_folds(test_fold=0, val_fold=1)

    # Just check structure is preserved
    assert isinstance(train, MultiSampler)
    assert len(train.samplers) == 2
    assert isinstance(train.samplers[0], MultiSampler)  # Inner

    # Check data volume
    # Due to fold partitioning (k=5) and clustered peaks (all on chr1 start),
    # distribution among splits is not uniform.
    # We verify that total items are conserved across splits.
    assert len(train) + len(val) + len(test) == 15


def test_random_sampler_replays_each_seed(chrom_sizes, folds):
    sampler = RandomSampler(chrom_sizes, 100, num_intervals=10, folds=folds, seed=42)
    initial = list(sampler)
    sampler.resample(seed=43)
    assert list(sampler) != initial
    sampler.resample(seed=42)
    assert list(sampler) == initial


def test_scaled_sampler_replays_each_seed(chrom_sizes, folds, peaks_bed):
    base = IntervalSampler(peaks_bed, chrom_sizes, 100, folds=folds)
    scaled = ScaledSampler(base, num_samples=2, seed=42)
    initial = list(scaled)
    # Different seeds can legitimately select the same pair.
    scaled.resample(seed=43)
    assert scaled.seed == 43
    assert list(scaled) == list(ScaledSampler(base, num_samples=2, seed=43))
    scaled.resample(seed=42)
    assert list(scaled) == initial


def test_multi_sampler_propagates_seed(chrom_sizes, folds):
    child = RandomSampler(chrom_sizes, 100, num_intervals=10, folds=folds)
    sampler = MultiSampler(
        [child], chrom_sizes, folds=[], exclude_intervals={}, seed=100
    )
    sampler.resample(seed=100)
    initial, child_seed = list(sampler), child.seed
    sampler.resample(seed=101)
    assert child.seed != child_seed
    assert list(sampler) != initial
    sampler.resample(seed=100)
    assert child.seed == child_seed
    assert list(sampler) == initial


def test_create_sampler_errors(chrom_sizes, folds):
    """
    Test error messages.
    """
    # Missing fasta for complexity_matched
    config = SamplerConfig.model_construct(
        sampler_type="complexity_matched",
        padded_size=100,
        sampler_args=SamplerConfig.model_construct(
            sampler_type="random",
            padded_size=100,
            sampler_args=None,
        ),
    )
    # Use a simpler approach: test with a properly formed config

    config = SamplerConfig.model_construct(
        sampler_type="complexity_matched",
        padded_size=100,
        sampler_args={
            "target_sampler": SamplerConfig.model_construct(
                sampler_type="random",
                padded_size=100,
                sampler_args={"num_intervals": 10},
            ),
            "candidate_sampler": SamplerConfig.model_construct(
                sampler_type="random",
                padded_size=100,
                sampler_args={"num_intervals": 10},
            ),
            "bins": 20,
            "candidate_ratio": 1.0,
            "metrics": ["gc"],
        },
    )
    with pytest.raises(
        ValueError, match="ComplexityMatchedSampler requires 'fasta_path'"
    ):
        create_sampler(config, chrom_sizes, folds, {}, fasta_path=None)

    # MultiSampler unsupported
    config_multi = SamplerConfig.model_construct(
        sampler_type="multi",
        padded_size=100,
        sampler_args=None,
    )
    with pytest.raises(ValueError, match="Unsupported sampler type: multi"):
        create_sampler(config_multi, chrom_sizes, folds, {})
