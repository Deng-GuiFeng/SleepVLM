"""Statistical tests for paired recording-level comparisons and rater agreement."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import stats

MIN_PAIRED_RECORDINGS = 5


def cliffs_delta(target: Sequence[float], control: Sequence[float]) -> float:
    """Cliff's delta between two samples: P(target > control) - P(target < control)."""
    target = np.asarray(target, dtype=float)
    control = np.asarray(control, dtype=float)
    greater = (target[:, None] > control[None, :]).mean()
    less = (target[:, None] < control[None, :]).mean()
    return float(greater - less)


def holm_bonferroni(p_values: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values, in the order of the input."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, index in enumerate(np.argsort(p_values)):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def paired_comparison(target: Sequence[float], control: Sequence[float]) -> dict:
    """One-sided paired comparison of recording-level means (target > control).

    Returns the number of paired recordings, both means, their difference, the
    Wilcoxon signed-rank p-value, and Cliff's delta. With fewer than
    `MIN_PAIRED_RECORDINGS` pairs only the count is returned.
    """
    target = np.asarray(target, dtype=float)
    control = np.asarray(control, dtype=float)
    result = {"n_recordings": int(len(target))}
    if len(target) < MIN_PAIRED_RECORDINGS:
        return result
    difference = target - control
    p_value = stats.wilcoxon(difference, alternative="greater").pvalue if np.any(difference != 0) else 1.0
    result.update(
        target=float(target.mean()),
        control=float(control.mean()),
        difference=float(difference.mean()),
        p_value=float(p_value),
        cliffs_delta=cliffs_delta(target, control),
    )
    return result


def add_holm_correction(comparisons: dict[str, dict]) -> dict[str, dict]:
    """Add `p_holm` to every tested comparison of one test set."""
    tested = [name for name, result in comparisons.items() if "p_value" in result]
    adjusted = holm_bonferroni([comparisons[name]["p_value"] for name in tested])
    for name, value in zip(tested, adjusted):
        comparisons[name]["p_holm"] = float(value)
    return comparisons


def average_across_test_sets(
    estimates: Sequence[tuple[float, float, float]],
    bounds: tuple[float, float] | None = None,
) -> tuple[float, float, float]:
    """Unweighted mean of per-test-set estimates with a propagated confidence interval.

    Each estimate is `(point, lower, upper)`. The half-widths of the `k` intervals are
    treated as proportional to independent standard errors: the half-width of the mean
    is the root of the summed squared half-widths divided by `k`, computed separately
    for the lower and the upper side. With `bounds`, the interval is limited to that range.
    """
    points, lowers, uppers = (np.asarray(column, dtype=float) for column in zip(*estimates))
    k = len(points)
    point = float(points.mean())
    lower = point - float(np.sqrt(((points - lowers) ** 2).sum())) / k
    upper = point + float(np.sqrt(((uppers - points) ** 2).sum())) / k
    if bounds is not None:
        lower, upper = max(bounds[0], lower), min(bounds[1], upper)
    return point, lower, upper


def icc_2k(ratings: np.ndarray) -> float:
    """Two-way random-effects, absolute-agreement, average-measures ICC(2,k).

    Args:
        ratings: Array of shape `(n_targets, k_raters)`.
    """
    ratings = np.asarray(ratings, dtype=float)
    n, k = ratings.shape
    grand = ratings.mean()
    ss_rows = k * ((ratings.mean(axis=1) - grand) ** 2).sum()
    ss_columns = n * ((ratings.mean(axis=0) - grand) ** 2).sum()
    ss_error = ((ratings - grand) ** 2).sum() - ss_rows - ss_columns
    ms_rows = ss_rows / (n - 1)
    ms_columns = ss_columns / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))
    return float((ms_rows - ms_error) / (ms_rows + (ms_columns - ms_error) / n))


def within_one_agreement(first: Sequence[float], second: Sequence[float]) -> float:
    """Fraction of paired ratings that differ by at most one point."""
    return float((np.abs(np.asarray(first) - np.asarray(second)) <= 1).mean())
