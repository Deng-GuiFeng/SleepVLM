"""Classification metrics computed from the pooled confusion matrix of a test set."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from sleepvlm import STAGE_TO_INDEX, STAGES

N_STAGES = len(STAGES)
UNPARSED = N_STAGES


def confusion_matrix(true_stages: Iterable[str], predicted_stages: Iterable[str | None]) -> np.ndarray:
    """Count epochs by ground-truth stage (rows) and predicted stage (columns).

    Outputs without a valid stage are counted in an extra last column; they stay in
    the total and count as errors.
    """
    matrix = np.zeros((N_STAGES, N_STAGES + 1), dtype=np.int64)
    for true, predicted in zip(true_stages, predicted_stages):
        matrix[STAGE_TO_INDEX[true], STAGE_TO_INDEX.get(predicted, UNPARSED)] += 1
    return matrix


def classification_metrics(matrix: np.ndarray) -> dict[str, float]:
    """Return accuracy, macro-F1, Cohen's kappa, and per-stage F1 scores."""
    matrix = np.asarray(matrix, dtype=np.float64)
    total = matrix.sum()
    diagonal = np.diag(matrix[:, :N_STAGES])
    true_counts = matrix.sum(axis=1)
    predicted_counts = matrix[:, :N_STAGES].sum(axis=0)

    accuracy = diagonal.sum() / total
    denominator = true_counts + predicted_counts
    f1 = np.divide(2 * diagonal, denominator, out=np.zeros(N_STAGES), where=denominator > 0)
    chance = float((true_counts / total) @ (predicted_counts / total))
    kappa = (accuracy - chance) / (1 - chance) if chance < 1 else 0.0

    metrics = {"accuracy": float(accuracy), "macro_f1": float(f1.mean()), "kappa": float(kappa)}
    metrics.update({f"f1_{stage}": float(value) for stage, value in zip(STAGES, f1)})
    return metrics


def recording_matrices(records: Iterable[dict]) -> dict[str, np.ndarray]:
    """Group inference records by recording and return one confusion matrix each.

    Records whose ground-truth `stage` is not one of the five stages are skipped.
    """
    grouped: dict[str, tuple[list[str], list[str | None]]] = {}
    for record in records:
        if record.get("stage") not in STAGE_TO_INDEX:
            continue
        true, predicted = grouped.setdefault(record["recording"], ([], []))
        true.append(record["stage"])
        predicted.append(record.get("pred_stage"))
    return {recording: confusion_matrix(*pair) for recording, pair in grouped.items()}


def average_metrics(per_test_set: dict[str, dict[str, float]]) -> dict[str, float]:
    """Return the unweighted mean of every metric across test sets."""
    names = next(iter(per_test_set.values())).keys()
    return {name: float(np.mean([metrics[name] for metrics in per_test_set.values()])) for name in names}
