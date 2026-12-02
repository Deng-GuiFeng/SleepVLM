import numpy as np
import pytest

from sleepvlm.evaluation.bootstrap import bootstrap_ci
from sleepvlm.evaluation.metrics import (
    average_metrics,
    classification_metrics,
    confusion_matrix,
    recording_matrices,
)


def test_unparsed_outputs_count_as_errors():
    true = ["W", "N1", "N2", "N2", "R"]
    predicted = ["W", "N2", "N2", None, "R"]
    metrics = classification_metrics(confusion_matrix(true, predicted))

    assert metrics["accuracy"] == pytest.approx(3 / 5)
    # Chance agreement uses the predicted counts of the five stages only.
    chance = (1 * 1 + 1 * 0 + 2 * 2 + 0 * 0 + 1 * 1) / 25
    assert metrics["kappa"] == pytest.approx((0.6 - chance) / (1 - chance))
    assert metrics["f1_N2"] == pytest.approx(2 * 1 / (2 + 2))
    assert metrics["f1_N1"] == 0.0
    assert metrics["macro_f1"] == pytest.approx((1 + 0 + 0.5 + 0 + 1) / 5)


def test_perfect_agreement():
    stages = ["W", "N1", "N2", "N3", "R"] * 4
    metrics = classification_metrics(confusion_matrix(stages, stages))
    assert metrics["accuracy"] == metrics["macro_f1"] == metrics["kappa"] == 1.0


def test_recording_matrices_skip_unscored_epochs():
    records = [
        {"recording": "a", "stage": "W", "pred_stage": "W"},
        {"recording": "a", "stage": "U", "pred_stage": "N1"},
        {"recording": "b", "stage": "N2", "pred_stage": None},
    ]
    matrices = recording_matrices(records)
    assert set(matrices) == {"a", "b"}
    assert matrices["a"].sum() == 1
    assert matrices["b"][2, 5] == 1


def test_bootstrap_is_deterministic_and_recording_level():
    rng = np.random.default_rng(0)
    matrices = {}
    for index in range(12):
        true = rng.choice(["W", "N1", "N2", "N3", "R"], size=200)
        predicted = np.where(rng.random(200) < 0.7 + 0.02 * index, true, "N2")
        matrices[f"rec{index:02d}"] = confusion_matrix(true, predicted)

    first = bootstrap_ci(matrices, classification_metrics, n_resamples=200, seed=1)
    second = bootstrap_ci(dict(reversed(list(matrices.items()))), classification_metrics, n_resamples=200, seed=1)
    assert first == second

    point = classification_metrics(np.sum(list(matrices.values()), axis=0))
    low, high = first["accuracy"]
    assert low < point["accuracy"] < high

    merged = {"all": np.sum(list(matrices.values()), axis=0)}
    low, high = bootstrap_ci(merged, classification_metrics, n_resamples=50)["accuracy"]
    assert low == high == pytest.approx(point["accuracy"])


def test_average_is_unweighted():
    averaged = average_metrics({"a": {"kappa": 0.8}, "b": {"kappa": 0.6}})
    assert averaged["kappa"] == pytest.approx(0.7)
