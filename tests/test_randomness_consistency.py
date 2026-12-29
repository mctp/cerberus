import unittest

from interlap import InterLap

import cerberus.samplers
from cerberus.interval import Interval
from cerberus.samplers import (
    ComplexityMatchedSampler,
    ListSampler,
    RandomSampler,
    ScaledSampler,
)


class TestRandomnessConsistency(unittest.TestCase):
    def test_complexity_matched_sampler_idempotency(self):
        """
        Verify ComplexityMatchedSampler idempotency with an explicit seed.
        """
        chrom_sizes = {"chr1": 10000}
        padded_size = 100
        folds = [{"chr1": InterLap([(0, 5000)])}, {"chr1": InterLap([(5000, 10000)])}]

        # Intervals in test fold
        intervals = [Interval("chr1", i * 100, i * 100 + 100, "+") for i in range(10)]
        target = ListSampler(intervals, chrom_sizes, folds=folds)
        candidate = RandomSampler(
            chrom_sizes, padded_size, num_intervals=100, folds=folds, seed=123
        )

        import numpy as np

        original_compute = cerberus.samplers.compute_intervals_complexity
        try:
            cerberus.samplers.compute_intervals_complexity = (
                lambda sampler, fasta, metrics, center_size=None: np.full(
                    (len(sampler), len(metrics)), 0.5
                )
            )

            gc = ComplexityMatchedSampler(
                target,
                candidate,
                "dummy.fa",
                chrom_sizes,
                folds,
                {},
                seed=99,
                metrics=["gc"],
            )

            t1, v1, te1 = gc.split_folds(test_fold=0, val_fold=1)
            t2, v2, te2 = gc.split_folds(test_fold=0, val_fold=1)

            # Check seeds of children
            # If self-seeding works, these should be derived from the locked-in self.seed
            # and thus should be equal.
            self.assertEqual(
                te1.seed,
                te2.seed,
                "ComplexityMatchedSampler splits should have same seeds (idempotent)",
            )

            indices1 = te1._indices
            indices2 = te2._indices

            self.assertEqual(
                indices1,
                indices2,
                "ComplexityMatchedSampler splits should be idempotent",
            )

        finally:
            cerberus.samplers.compute_intervals_complexity = original_compute

    def test_scaled_sampler_seed_derivation(self):
        """
        Verify that ScaledSampler derives a new seed for its child.
        """
        chrom_sizes = {"chr1": 1000}
        padded_size = 100
        rs = RandomSampler(chrom_sizes, padded_size, num_intervals=10, seed=123)

        # Wrapped with different seed
        ss = ScaledSampler(rs, num_samples=5, seed=555)

        # Parent and child seeds should differ
        self.assertNotEqual(
            ss.seed, rs.seed, "ScaledSampler should derive a sub-seed for its child"
        )


if __name__ == "__main__":
    unittest.main()
