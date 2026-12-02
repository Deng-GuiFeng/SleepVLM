"""Recording-level bootstrap confidence intervals."""

from __future__ import annotations

from typing import Callable

import numpy as np


def bootstrap_ci(
    per_recording: dict[str, np.ndarray],
    statistic: Callable[[np.ndarray], dict[str, float]],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
    preserve_order: bool = False,
) -> dict[str, tuple[float, float]]:
    """Percentile confidence intervals from resampling whole recordings.

    Args:
        per_recording: Additive sufficient statistics of each recording, such as a
            confusion matrix or a vector of counts.
        statistic: Maps the statistics summed over a resample to named values.
        n_resamples: Number of bootstrap resamples drawn with replacement.
        confidence: Coverage of the interval.
        seed: Seed of the random number generator.
        preserve_order: Keep the insertion order of `per_recording` instead of
            sorting the recording identifiers.

    Returns:
        Mapping from statistic name to `(lower, upper)`.
    """
    names = list(per_recording) if preserve_order else sorted(per_recording)
    stacked = np.stack([np.asarray(per_recording[name]) for name in names])
    n_recordings = len(names)
    rng = np.random.RandomState(seed)
    draws: dict[str, list[float]] = {}
    for _ in range(n_resamples):
        indices = rng.randint(0, n_recordings, size=n_recordings)
        for key, value in statistic(stacked[indices].sum(axis=0)).items():
            draws.setdefault(key, []).append(value)
    tail = (1 - confidence) / 2 * 100
    return {
        key: (float(np.percentile(values, tail)), float(np.percentile(values, 100 - tail)))
        for key, values in draws.items()
    }
