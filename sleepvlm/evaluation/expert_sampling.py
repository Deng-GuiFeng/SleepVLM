"""Stage-stratified random sampling of target epochs for expert rating."""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path
from typing import Iterable, Mapping

from sleepvlm import STAGES
from sleepvlm.data.dataset import read_jsonl

EPOCHS_PER_RECORDING = 10
SEED = 42
SAMPLE_COLUMNS = ("dataset", "recording", "epoch", "stage", "id")


def stage_quota(counts: Mapping[str, int], n_samples: int) -> dict[str, int]:
    """Allocate `n_samples` to the five stages in proportion to `counts` (largest-remainder method).

    Every stage first receives the integer part of its proportional share. The
    remaining samples go one each to the stages with the largest fractional parts,
    compared as floating-point numbers; stages whose values compare equal are ordered
    by their number of epochs, larger first, and then by stage order. No stage receives
    more samples than it has epochs.
    """
    counts = {stage: counts.get(stage, 0) for stage in STAGES}
    total = sum(counts.values())
    if total == 0:
        return dict.fromkeys(STAGES, 0)
    shares = {stage: counts[stage] * n_samples / total for stage in STAGES}
    quota = {stage: min(counts[stage], math.floor(shares[stage])) for stage in STAGES}
    remaining = n_samples - sum(quota.values())
    by_remainder = sorted(
        STAGES,
        key=lambda stage: (shares[stage] - math.floor(shares[stage]), counts[stage]),
        reverse=True,
    )
    while remaining > 0 and any(quota[stage] < counts[stage] for stage in STAGES):
        for stage in by_remainder:
            if remaining > 0 and quota[stage] < counts[stage]:
                quota[stage] += 1
                remaining -= 1
    return quota


def sample_epochs(
    records: Iterable[dict],
    epochs_per_recording: int = EPOCHS_PER_RECORDING,
    seed: int = SEED,
) -> list[dict]:
    """Draw a stage-stratified random sample of target epochs from every recording.

    The stage counts of each recording's sample follow `stage_quota`, so the sample
    preserves the ground-truth stage proportions of the recording. Recordings are
    visited in ascending order of `<dataset>/<recording>` and share one random
    stream; within a recording, the stages are drawn in the order W, N1, N2, N3, R
    from the epochs in input order. The sample is therefore reproducible for a given
    seed and input order.

    Args:
        records: Target epochs as inference records or windows (dicts with `dataset`,
            `recording`, and `stage`). Epochs whose stage is not one of the five
            stages are left out.
        epochs_per_recording: Number of epochs drawn from each recording.
        seed: Seed of the random stream.

    Returns:
        The sampled records, recording by recording, in input order within a recording.

    Raises:
        ValueError: A recording has fewer than `epochs_per_recording` scoreable epochs.
    """
    by_recording: dict[str, list[dict]] = {}
    for record in records:
        if record.get("stage") in STAGES:
            by_recording.setdefault(f"{record['dataset']}/{record['recording']}", []).append(record)

    rng = random.Random(seed)
    sample = []
    for name in sorted(by_recording):
        epochs = by_recording[name]
        if len(epochs) < epochs_per_recording:
            raise ValueError(
                f"Recording {name} has {len(epochs)} scoreable epochs; {epochs_per_recording} are required."
            )
        positions = {stage: [] for stage in STAGES}
        for position, epoch in enumerate(epochs):
            positions[epoch["stage"]].append(position)
        counts = {stage: len(members) for stage, members in positions.items()}
        quota = stage_quota(counts, epochs_per_recording)
        drawn = []
        for stage in STAGES:
            if quota[stage] > 0:
                drawn += rng.sample(positions[stage], quota[stage])
        sample += [epochs[position] for position in sorted(drawn)]
    return sample


def write_sample(path: str | Path, sample: Iterable[dict]) -> None:
    """Write the sampled epochs to a CSV file with the columns `SAMPLE_COLUMNS`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SAMPLE_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sample)


def _run(args: argparse.Namespace) -> None:
    records = [record for path in args.predictions for record in read_jsonl(path)]
    sample = sample_epochs(records, epochs_per_recording=args.epochs_per_recording, seed=args.seed)
    write_sample(args.output, sample)
    n_recordings = len({(record["dataset"], record["recording"]) for record in sample})
    print(f"Sampled {len(sample)} epochs from {n_recordings} recordings into {args.output}")


def register(subparsers, config: dict) -> None:
    """Add the `expert-sample` sub-command."""
    parser = subparsers.add_parser(
        "expert-sample", help="stage-stratified random sample of target epochs for expert rating"
    )
    parser.add_argument("--predictions", nargs="+", required=True,
                        help="prediction files from scripts/infer.py; their target epochs are sampled")
    parser.add_argument("--output", required=True, help="CSV file for the sampled epochs")
    parser.add_argument("--epochs_per_recording", type=int,
                        default=config.get("epochs_per_recording", EPOCHS_PER_RECORDING),
                        help="epochs drawn from each recording")
    parser.add_argument("--seed", type=int, default=config.get("seed", SEED), help="random seed")
    parser.set_defaults(run=_run)
