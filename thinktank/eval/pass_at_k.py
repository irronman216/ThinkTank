"""Unbiased pass@k estimator (Chen et al., 2021)."""

from __future__ import annotations

import math


def estimate_pass_at_k(num_samples: int, num_correct: int, k: int) -> float:
    """Compute unbiased pass@k for a single problem: 1 - C(n - c, k) / C(n, k)."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if num_samples < k:
        raise ValueError(f"num_samples ({num_samples}) must be >= k ({k})")
    if num_correct <= 0:
        return 0.0
    if num_samples - num_correct < k:
        return 1.0
    return 1.0 - math.comb(num_samples - num_correct, k) / math.comb(num_samples, k)


def mean_pass_at_k(results: list[tuple[int, int]], k: int) -> float:
    """Average pass@k across problems given [(num_samples, num_correct), ...]."""
    if not results:
        return 0.0
    scores = [estimate_pass_at_k(n, c, k) for n, c in results]
    return sum(scores) / len(scores)
