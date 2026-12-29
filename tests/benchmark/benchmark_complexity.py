"""Time the scalar GC and DUST functions on fixed and variable lengths."""

import random
import time

from cerberus.complexity import calculate_dust_score, calculate_gc_content


def benchmark() -> None:
    rng = random.Random(42)
    for label, lengths in (
        ("fixed", [1000] * 5000),
        ("variable", [rng.randint(900, 1100) for _ in range(5000)]),
    ):
        sequences = ["".join(rng.choices("ACGT", k=n)) for n in lengths]
        for metric in (calculate_gc_content, calculate_dust_score):
            start = time.perf_counter()
            for seq in sequences:
                metric(seq)
            print(
                f"{metric.__name__} ({label}, {len(sequences)} sequences): {time.perf_counter() - start:.4f}s"
            )


if __name__ == "__main__":
    benchmark()
