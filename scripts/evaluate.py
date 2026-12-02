#!/usr/bin/env python
"""Evaluate sleep staging predictions.

For every test set found in the prediction files, accuracy, macro-F1, Cohen's
kappa, and per-stage F1 are computed on the pooled epochs, with 95% confidence
intervals from a recording-level bootstrap. Outputs without a valid stage count
as errors. With several test sets, the unweighted mean of their point estimates
is reported as "Average".

Example:
    python scripts/evaluate.py --predictions outputs/predictions/*.jsonl --output outputs/metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sleepvlm.data.dataset import read_jsonl
from sleepvlm.evaluation.bootstrap import bootstrap_ci
from sleepvlm.evaluation.metrics import average_metrics, classification_metrics, recording_matrices


def evaluate_test_set(records: list[dict], n_resamples: int, seed: int) -> dict:
    """Return point estimates, confidence intervals, and counts for one test set."""
    matrices = recording_matrices(records)
    if not matrices:
        raise SystemExit("The prediction files hold no annotated epochs to evaluate.")
    pooled = np.sum(list(matrices.values()), axis=0)
    return {
        "metrics": classification_metrics(pooled),
        "ci95": bootstrap_ci(matrices, classification_metrics, n_resamples=n_resamples, seed=seed),
        "n_recordings": len(matrices),
        "n_epochs": int(pooled.sum()),
        "n_unparsed": int(pooled[:, -1].sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", nargs="+", required=True, help="prediction files from scripts/infer.py")
    parser.add_argument("--output", help="JSON file for the results")
    parser.add_argument("--n_resamples", type=int, default=1000, help="bootstrap resamples")
    parser.add_argument("--seed", type=int, default=42, help="random seed of the bootstrap")
    args = parser.parse_args()

    by_test_set: dict[str, list[dict]] = {}
    for path in args.predictions:
        for record in read_jsonl(path):
            by_test_set.setdefault(record["dataset"], []).append(record)

    results = {name: evaluate_test_set(records, args.n_resamples, args.seed) for name, records in by_test_set.items()}
    if len(results) > 1:
        results["Average"] = {"metrics": average_metrics({name: r["metrics"] for name, r in results.items()})}

    header = f"{'Test set':<12}{'Recordings':>11}{'Epochs':>9}{'Acc':>24}{'MF1':>24}{'Kappa':>24}"
    print(header)
    for name, result in results.items():
        cells = []
        for key in ("accuracy", "macro_f1", "kappa"):
            cell = f"{result['metrics'][key]:.3f}"
            if "ci95" in result:
                low, high = result["ci95"][key]
                cell += f" [{low:.3f}, {high:.3f}]"
            cells.append(f"{cell:>24}")
        counts = f"{result.get('n_recordings', ''):>11}{result.get('n_epochs', ''):>9}"
        print(f"{name:<12}{counts}{''.join(cells)}")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
