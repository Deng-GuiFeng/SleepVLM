import numpy as np
import pytest

from sleepvlm.evaluation.stats import (
    add_holm_correction,
    average_across_test_sets,
    cliffs_delta,
    holm_bonferroni,
    icc_2k,
    paired_comparison,
    within_one_agreement,
)


def test_holm_bonferroni_step_down():
    adjusted = holm_bonferroni([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])
    assert holm_bonferroni([0.5, 0.9]).max() <= 1.0


def test_cliffs_delta_bounds():
    assert cliffs_delta([3, 4, 5], [0, 1, 2]) == 1.0
    assert cliffs_delta([0, 1, 2], [3, 4, 5]) == -1.0
    assert cliffs_delta([1, 2], [1, 2]) == 0.0


def test_paired_comparison_reports_one_sided_test():
    target = np.array([0.6, 0.7, 0.8, 0.65, 0.9, 0.75])
    control = target - 0.2
    result = paired_comparison(target, control)
    assert result["n_recordings"] == 6
    assert result["difference"] == pytest.approx(0.2)
    assert result["p_value"] == pytest.approx(1 / 2**6)
    assert result["cliffs_delta"] > 0


def test_paired_comparison_needs_five_recordings():
    assert paired_comparison([1, 2, 3, 4], [0, 1, 2, 3]) == {"n_recordings": 4}


def test_holm_correction_skips_untested_comparisons():
    comparisons = {"a": {"p_value": 0.01}, "b": {"n_recordings": 2}, "c": {"p_value": 0.02}}
    add_holm_correction(comparisons)
    assert comparisons["a"]["p_holm"] == pytest.approx(0.02)
    assert comparisons["c"]["p_holm"] == pytest.approx(0.02)
    assert "p_holm" not in comparisons["b"]


def test_average_across_test_sets_propagates_half_widths():
    point, lower, upper = average_across_test_sets([(0.8, 0.7, 0.9), (0.6, 0.5, 0.8)])
    assert point == pytest.approx(0.7)
    assert lower == pytest.approx(0.7 - np.sqrt(0.1**2 + 0.1**2) / 2)
    assert upper == pytest.approx(0.7 + np.sqrt(0.1**2 + 0.2**2) / 2)
    assert average_across_test_sets([(0.99, 0.9, 1.0)], bounds=(0, 1))[2] == 1.0


def test_icc_2k_and_agreement():
    ratings = np.array([[4, 4], [5, 5], [2, 2], [3, 3], [1, 1]])
    assert icc_2k(ratings) == pytest.approx(1.0)
    shifted = ratings + np.array([0, 1])
    assert 0 < icc_2k(shifted) < 1
    assert within_one_agreement([1, 2, 5], [2, 2, 3]) == pytest.approx(2 / 3)
