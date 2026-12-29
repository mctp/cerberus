import argparse
import os
import random
import time
from pathlib import Path

import pyfaidx

from cerberus.interval import Interval
from cerberus.sequence import compute_intervals_gc


def generate_random_intervals(chrom_sizes, num_intervals, width=2048, seed=42):
    rng = random.Random(seed)
    intervals = []
    chroms = list(chrom_sizes.keys())
    weights = [chrom_sizes[c] for c in chroms]

    # Pre-select chroms
    selected_chroms = rng.choices(chroms, weights=weights, k=num_intervals)

    for chrom in selected_chroms:
        size = chrom_sizes[chrom]
        start = rng.randint(0, size - width)
        end = start + width
        intervals.append(Interval(chrom, start, end))

    return intervals


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare sorted and shuffled interval reads"
    )
    parser.add_argument("--num-intervals", type=int, default=1_000_000)
    args = parser.parse_args()
    if args.num_intervals < 1:
        parser.error("--num-intervals must be positive")
    fasta_path = (
        Path(os.environ.get("CERBERUS_DATA_DIR", "tests/data")) / "genome/hg38/hg38.fa"
    )
    if not fasta_path.is_file():
        parser.error(f"Missing FASTA: {fasta_path}")

    with pyfaidx.Fasta(str(fasta_path)) as fasta:
        chrom_sizes = {
            k: len(fasta[k])
            for k in fasta.keys()
            if "chr" in k and "_" not in k and len(fasta[k]) >= 2048
        }
    if not chrom_sizes:
        parser.error("No chromosomes long enough for 2048 bp intervals")
    intervals_unsorted = generate_random_intervals(chrom_sizes, args.num_intervals)
    intervals_sorted = sorted(intervals_unsorted, key=lambda x: (x.chrom, x.start))

    iterations = 3
    print(f"Running {iterations} iterations to account for warmup...")

    for i in range(iterations):
        print(f"\n--- Iteration {i + 1}/{iterations} ---")

        # Unsorted
        print("Benchmarking Unsorted (Random Access)...")
        start_time = time.time()
        _ = compute_intervals_gc(intervals_unsorted, fasta_path)
        unsorted_time = time.time() - start_time
        print(f"Unsorted time: {unsorted_time:.2f} s")

        # Sorted
        print("Benchmarking Sorted (Sequential Access)...")
        start_time = time.time()
        _ = compute_intervals_gc(intervals_sorted, fasta_path)
        sorted_time = time.time() - start_time
        print(f"Sorted time: {sorted_time:.2f} s")

        improvement = unsorted_time / sorted_time if sorted_time > 0 else 0
        print(f"Speedup: {improvement:.2f}x")


if __name__ == "__main__":
    main()
