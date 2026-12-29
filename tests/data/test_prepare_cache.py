import numpy as np

from cerberus.cache import (
    load_prepare_cache,
    resolve_cache_dir,
    save_prepare_cache,
)
from cerberus.config import (
    SamplerConfig,
)


class TestCacheEdgeCases:
    """Edge-case tests for cache utilities."""

    def test_resolve_cache_dir_different_chrom_sizes(self, tmp_path):
        """Different chrom_sizes produce different cache dirs."""
        fasta = tmp_path / "genome.fa"
        fasta.write_text(">chr1\nACGT\n")
        config = SamplerConfig.model_construct(
            sampler_type="peak",
            sampler_args={"intervals_path": "peaks.bed"},
            padded_size=100,
        )

        dir_a = resolve_cache_dir(
            tmp_path, fasta, config, seed=42, chrom_sizes={"chr1": 1000}
        )
        dir_b = resolve_cache_dir(
            tmp_path, fasta, config, seed=42, chrom_sizes={"chr1": 2000}
        )
        assert dir_a != dir_b

    def test_resolve_cache_dir_different_padded_size(self, tmp_path):
        """Different padded_size in config produce different cache dirs."""
        fasta = tmp_path / "genome.fa"
        fasta.write_text(">chr1\nACGT\n")
        chrom_sizes = {"chr1": 10000}

        config_a = SamplerConfig.model_construct(
            sampler_type="peak",
            sampler_args={"intervals_path": "peaks.bed"},
            padded_size=100,
        )
        config_b = SamplerConfig.model_construct(
            sampler_type="peak",
            sampler_args={"intervals_path": "peaks.bed"},
            padded_size=200,
        )

        dir_a = resolve_cache_dir(
            tmp_path, fasta, config_a, seed=42, chrom_sizes=chrom_sizes
        )
        dir_b = resolve_cache_dir(
            tmp_path, fasta, config_b, seed=42, chrom_sizes=chrom_sizes
        )
        assert dir_a != dir_b

    def test_save_empty_cache(self, tmp_path):
        """Saving and loading an empty cache works."""
        save_prepare_cache(tmp_path / "empty", {})
        loaded = load_prepare_cache(tmp_path / "empty")
        assert loaded is not None
        assert len(loaded) == 0

    def test_save_large_cache(self, tmp_path):
        """Saving and loading a cache with many entries works."""
        cache = {
            f"chr1:{i * 100}-{i * 100 + 100}(+)": np.random.rand(3).astype(np.float32)
            for i in range(1000)
        }
        save_prepare_cache(tmp_path / "large", cache)
        loaded = load_prepare_cache(tmp_path / "large")
        assert loaded is not None
        assert len(loaded) == 1000
        for k in cache:
            np.testing.assert_array_almost_equal(loaded[k], cache[k])

    def test_save_overwrites_existing(self, tmp_path):
        """Saving twice overwrites the previous cache."""
        cache1 = {"chr1:0-100(+)": np.array([0.1], dtype=np.float32)}
        cache2 = {"chr1:0-100(+)": np.array([0.9], dtype=np.float32)}

        save_prepare_cache(tmp_path, cache1)
        save_prepare_cache(tmp_path, cache2)

        loaded = load_prepare_cache(tmp_path)
        assert loaded is not None
        np.testing.assert_array_almost_equal(loaded["chr1:0-100(+)"], [0.9])
