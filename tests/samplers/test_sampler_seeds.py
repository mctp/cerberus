from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from cerberus.config import (
    SamplerConfig,
)
from cerberus.interval import Interval
from cerberus.samplers import (
    ComplexityMatchedSampler,
    ListSampler,
    MultiSampler,
    RandomSampler,
    ScaledSampler,
    create_sampler,
    generate_sub_seeds,
)


class TestGenerateSubSeeds:
    """Comprehensive tests for generate_sub_seeds."""

    def test_zero_sub_seeds(self):
        """n=0 returns empty list."""
        assert generate_sub_seeds(42, 0) == []

    def test_single_sub_seed(self):
        """n=1 returns list of one int."""
        result = generate_sub_seeds(42, 1)
        assert len(result) == 1
        assert isinstance(result[0], int)

    def test_large_n(self):
        """n=1000 returns 1000 unique ints."""
        result = generate_sub_seeds(42, 1000)
        assert len(result) == 1000
        assert len(set(result)) == 1000

    def test_deterministic_across_calls(self):
        """Same seed + n always produces same list."""
        a = generate_sub_seeds(0, 10)
        b = generate_sub_seeds(0, 10)
        assert a == b

    def test_different_master_seeds_differ(self):
        """Different master seeds produce different sub-seeds."""
        a = generate_sub_seeds(1, 5)
        b = generate_sub_seeds(2, 5)
        assert a != b

    def test_all_ints(self):
        """Every element is int, not None."""
        result = generate_sub_seeds(99, 20)
        assert all(isinstance(s, int) for s in result)

    def test_output_never_none(self):
        """Output list never contains None values."""
        result = generate_sub_seeds(42, 10)
        assert None not in result


class TestSamplerSeedDefaults:
    """Verify all sampler __init__ signatures default seed to 42."""

    def test_random_sampler_default_seed(self):
        rs = RandomSampler(
            chrom_sizes={"chr1": 10000}, padded_size=100, num_intervals=5
        )
        assert rs.seed == 42

    def test_random_sampler_explicit_seed(self):
        rs = RandomSampler(
            chrom_sizes={"chr1": 10000}, padded_size=100, num_intervals=5, seed=99
        )
        assert rs.seed == 99

    def test_scaled_sampler_default_seed(self):
        intervals = [Interval("chr1", i * 100, i * 100 + 50, "+") for i in range(10)]
        base = ListSampler(intervals)
        ss = ScaledSampler(base, num_samples=5)
        assert ss.seed == 42

    def test_multi_sampler_default_seed(self):
        rs = RandomSampler(
            chrom_sizes={"chr1": 10000}, padded_size=100, num_intervals=5, seed=1
        )
        ms = MultiSampler([rs], chrom_sizes={"chr1": 10000}, exclude_intervals={})
        assert ms.seed == 42


class TestPeakSamplerSeedPropagation:
    """Verify PeakSampler passes its seed to child samplers."""

    @pytest.fixture
    def _mock_peak_children(self):
        """Mock child sampler constructors to capture seed arguments."""
        with (
            patch("cerberus.samplers.IntervalSampler") as mock_interval,
            patch("cerberus.samplers.RandomSampler") as mock_random,
            patch("cerberus.samplers.ComplexityMatchedSampler") as mock_cms,
        ):
            mock_interval_inst = MagicMock()
            mock_interval_inst.__len__.return_value = 50
            intervals = [
                Interval("chr1", i * 100, i * 100 + 50, "+") for i in range(50)
            ]
            mock_interval_inst.__iter__.return_value = iter(intervals)
            mock_interval_inst.__getitem__.side_effect = lambda i: intervals[i]
            mock_interval.return_value = mock_interval_inst

            mock_random.return_value = MagicMock()
            mock_cms.return_value = MagicMock()

            yield {
                "interval_sampler": mock_interval,
                "random_sampler": mock_random,
                "complexity_matched_sampler": mock_cms,
            }

    def test_seed_passed_to_candidates(self, _mock_peak_children):
        """RandomSampler (candidates) receives seed from PeakSampler."""
        from cerberus.samplers import PeakSampler

        PeakSampler(
            intervals_path="peaks.bed",
            fasta_path="genome.fa",
            chrom_sizes={"chr1": 10000},
            padded_size=50,
            seed=77,
        )

        mock_random = _mock_peak_children["random_sampler"]
        assert mock_random.call_args.kwargs["seed"] == 77

    def test_seed_passed_to_negatives(self, _mock_peak_children):
        """ComplexityMatchedSampler (negatives) receives seed from PeakSampler."""
        from cerberus.samplers import PeakSampler

        PeakSampler(
            intervals_path="peaks.bed",
            fasta_path="genome.fa",
            chrom_sizes={"chr1": 10000},
            padded_size=50,
            seed=77,
        )

        mock_cms = _mock_peak_children["complexity_matched_sampler"]
        assert mock_cms.call_args.kwargs["seed"] == 77

    def test_no_background_skips_children(self, _mock_peak_children):
        """With background_ratio=0, RandomSampler and CMS are never created."""
        from cerberus.samplers import PeakSampler

        PeakSampler(
            intervals_path="peaks.bed",
            fasta_path="genome.fa",
            chrom_sizes={"chr1": 10000},
            padded_size=50,
            background_ratio=0,
            seed=77,
        )

        _mock_peak_children["random_sampler"].assert_not_called()
        _mock_peak_children["complexity_matched_sampler"].assert_not_called()


class TestCreateSamplerSeedPropagation:
    """Verify create_sampler uses generate_sub_seeds for child samplers."""

    @pytest.fixture(autouse=True)
    def _mock_complexity(self):
        with patch("cerberus.samplers.compute_intervals_complexity") as m:
            m.side_effect = lambda intervals, fasta, metrics, center_size=None: (
                np.random.rand(len(intervals), len(metrics)).astype(np.float32)
            )
            yield m

    def test_complexity_matched_child_seeds_differ(self):
        """Target and candidate sub-samplers of complexity_matched get different seeds."""
        config = SamplerConfig.model_construct(
            sampler_type="complexity_matched",
            padded_size=100,
            sampler_args={
                "target_sampler": SamplerConfig.model_construct(
                    sampler_type="random",
                    padded_size=100,
                    sampler_args={"num_intervals": 5},
                ),
                "candidate_sampler": SamplerConfig.model_construct(
                    sampler_type="random",
                    padded_size=100,
                    sampler_args={"num_intervals": 10},
                ),
                "bins": 10,
                "candidate_ratio": 1.0,
                "metrics": ["gc"],
            },
        )
        chrom_sizes = {"chr1": 100_000}

        sampler = create_sampler(
            config,
            chrom_sizes=chrom_sizes,
            folds=[],
            exclude_intervals={},
            fasta_path="mock.fa",
            seed=42,
        )
        assert isinstance(sampler, ComplexityMatchedSampler)

        # The target and candidate samplers should have different derived seeds
        assert isinstance(sampler.target_sampler, RandomSampler)
        assert isinstance(sampler.candidate_sampler, RandomSampler)
        target_seed = sampler.target_sampler.seed
        candidate_seed = sampler.candidate_sampler.seed
        assert target_seed != candidate_seed

    def test_same_seed_reproduces_sampler(self):
        """create_sampler with same seed produces identical intervals."""
        config = SamplerConfig.model_construct(
            sampler_type="random",
            padded_size=100,
            sampler_args={"num_intervals": 20},
        )

        s1 = create_sampler(config, {"chr1": 100000}, [], {}, seed=42)
        s2 = create_sampler(config, {"chr1": 100000}, [], {}, seed=42)
        assert [str(i) for i in s1] == [str(i) for i in s2]

    def test_different_seed_produces_different_sampler(self):
        """create_sampler with different seed produces different intervals."""
        config = SamplerConfig.model_construct(
            sampler_type="random",
            padded_size=100,
            sampler_args={"num_intervals": 20},
        )

        s1 = create_sampler(config, {"chr1": 1_000_000}, [], {}, seed=42)
        s2 = create_sampler(config, {"chr1": 1_000_000}, [], {}, seed=99)
        assert [str(i) for i in s1] != [str(i) for i in s2]


class TestMultiSamplerDeCorrelation:
    """Verify MultiSampler assigns distinct derived seeds to sub-samplers."""

    def test_two_identical_sub_samplers_get_different_seeds(self):
        """Two identical RandomSamplers in a MultiSampler get different derived seeds."""
        chrom_sizes = {"chr1": 100_000}
        rs1 = RandomSampler(chrom_sizes, 100, 20, seed=42)
        rs2 = RandomSampler(chrom_sizes, 100, 20, seed=42)

        # Before MultiSampler, they're identical
        assert [str(i) for i in rs1] == [str(i) for i in rs2]

        MultiSampler([rs1, rs2], chrom_sizes, exclude_intervals={}, seed=99)

        # After MultiSampler resamples them with derived seeds, they differ
        assert [str(i) for i in rs1] != [str(i) for i in rs2]

    def test_three_sub_samplers_all_differ(self):
        """Three sub-samplers all get distinct seeds."""
        chrom_sizes = {"chr1": 100_000}
        samplers: list[RandomSampler] = [
            RandomSampler(chrom_sizes, 100, 20, seed=42) for _ in range(3)
        ]
        MultiSampler(list(samplers), chrom_sizes, exclude_intervals={}, seed=7)  # type: ignore[arg-type]

        interval_sets = [frozenset(str(i) for i in s) for s in samplers]
        # All three should be different
        assert len(set(interval_sets)) == 3
