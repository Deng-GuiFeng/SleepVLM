"""Tests of the stage-stratified sampling of epochs for expert rating."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter

import pytest

from sleepvlm.evaluation.expert_sampling import (
    SAMPLE_COLUMNS,
    register,
    sample_epochs,
    stage_quota,
    write_sample,
)


def make_records(dataset: str, recording: str, stages: list[str]) -> list[dict]:
    return [
        {
            "id": f"{recording}#{epoch}",
            "dataset": dataset,
            "recording": recording,
            "epoch": epoch,
            "stage": stage,
        }
        for epoch, stage in enumerate(stages, start=1)
    ]


RECORDING_A = ["N2"] * 12 + ["R"] * 5 + ["N1"] * 3 + ["W"] * 5
RECORDING_B = ["W"] * 6 + ["N1"] * 4 + ["N2"] * 16 + ["U"] * 2 + ["N3"] * 6 + ["R"] * 8


def test_quota_with_integer_shares():
    counts = {"W": 20, "N1": 10, "N2": 40, "N3": 10, "R": 20}
    assert stage_quota(counts, 10) == {"W": 2, "N1": 1, "N2": 4, "N3": 1, "R": 2}


def test_quota_assigns_remaining_samples_by_largest_fraction():
    # Shares 1.875, 0.625, 2.5, 0, 5: the two remaining samples go to W and N1.
    counts = {"W": 3, "N1": 1, "N2": 4, "N3": 0, "R": 8}
    assert stage_quota(counts, 10) == {"W": 2, "N1": 1, "N2": 2, "N3": 0, "R": 5}


def test_quota_breaks_ties_by_stage_size():
    # Shares 0.5, 0.5, 5.5, 1.5, 2: the two remaining samples go to the larger stages N2 and N3.
    counts = {"W": 1, "N1": 1, "N2": 11, "N3": 3, "R": 4}
    assert stage_quota(counts, 10) == {"W": 0, "N1": 0, "N2": 6, "N3": 2, "R": 2}


def test_quota_keeps_stage_order_between_equal_stages():
    # Shares 0.5, 0.5, 1: W and N1 tie in fraction and size; the earlier stage receives the sample.
    assert stage_quota({"W": 1, "N1": 1, "N2": 2}, 2) == {"W": 1, "N1": 0, "N2": 1, "N3": 0, "R": 0}


def test_quota_is_capped_by_available_epochs():
    assert stage_quota({"W": 2, "N2": 3}, 10) == {"W": 2, "N1": 0, "N2": 3, "N3": 0, "R": 0}
    assert stage_quota({}, 10) == {"W": 0, "N1": 0, "N2": 0, "N3": 0, "R": 0}


def test_sample_follows_quota_and_skips_unscored_epochs():
    records = make_records("DS", "rec-b", RECORDING_B) + make_records("DS", "rec-a", RECORDING_A)
    sample = sample_epochs(records)

    by_recording = {name: [r for r in sample if r["recording"] == name] for name in ("rec-a", "rec-b")}
    assert Counter(r["stage"] for r in by_recording["rec-a"]) == {"W": 2, "N1": 1, "N2": 5, "R": 2}
    assert Counter(r["stage"] for r in by_recording["rec-b"]) == {"W": 2, "N1": 1, "N2": 4, "N3": 1, "R": 2}
    assert len({r["id"] for r in sample}) == 20


def test_epochs_without_a_stage_are_never_sampled():
    records = make_records("DS", "rec-a", ["N2"] * 12 + [None] * 30 + ["U"] * 30)
    sample = sample_epochs(records)
    assert len(sample) == 10
    assert {record["stage"] for record in sample} == {"N2"}


def test_sample_is_reproducible():
    records = make_records("DS", "rec-b", RECORDING_B) + make_records("DS", "rec-a", RECORDING_A)
    sample = sample_epochs(records)

    # Recordings in ascending order, epochs in input order within a recording.
    assert [r["id"] for r in sample] == [
        "rec-a#2", "rec-a#3", "rec-a#4", "rec-a#5", "rec-a#11",
        "rec-a#13", "rec-a#17", "rec-a#20", "rec-a#21", "rec-a#25",
        "rec-b#4", "rec-b#5", "rec-b#7", "rec-b#11", "rec-b#12",
        "rec-b#14", "rec-b#24", "rec-b#33", "rec-b#35", "rec-b#39",
    ]
    assert sample_epochs(records, seed=42) == sample
    assert sample_epochs(records, seed=7) != sample


def test_recordings_share_one_random_stream():
    stages = ["W"] * 30
    records = make_records("DS", "rec-2", stages) + make_records("DS", "rec-1", stages)

    rng = random.Random(42)
    expected = []
    for recording in ("rec-1", "rec-2"):
        expected += [f"{recording}#{position + 1}" for position in sorted(rng.sample(range(30), 10))]
    assert [r["id"] for r in sample_epochs(records)] == expected


def test_recordings_are_ordered_by_dataset_and_identifier():
    stages = ["N2"] * 12
    records = make_records("B", "rec-1", stages) + make_records("A", "rec-2", stages)
    sample = sample_epochs(records, epochs_per_recording=3)
    assert [(r["dataset"], r["recording"]) for r in sample] == [("A", "rec-2")] * 3 + [("B", "rec-1")] * 3


def test_too_few_scoreable_epochs():
    records = make_records("DS", "rec-a", ["N2"] * 9 + ["U"] * 5)
    with pytest.raises(ValueError, match="DS/rec-a has 9 scoreable epochs"):
        sample_epochs(records)


def test_write_sample(tmp_path):
    sample = sample_epochs(make_records("DS", "rec-a", RECORDING_A), epochs_per_recording=5)
    path = tmp_path / "out" / "sample.csv"
    write_sample(path, sample)

    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0]) == SAMPLE_COLUMNS
    assert [row["id"] for row in rows] == [record["id"] for record in sample]
    assert [int(row["epoch"]) for row in rows] == [record["epoch"] for record in sample]


def test_command_line(tmp_path):
    predictions = tmp_path / "predictions.jsonl"
    records = make_records("DS", "rec-a", RECORDING_A) + make_records("DS", "rec-b", RECORDING_B)
    predictions.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    output = tmp_path / "sample.csv"

    parser = argparse.ArgumentParser()
    register(parser.add_subparsers(dest="command"), {"epochs_per_recording": 4})
    args = parser.parse_args(["expert-sample", "--predictions", str(predictions), "--output", str(output)])
    assert (args.epochs_per_recording, args.seed) == (4, 42)
    args.run(args)

    with open(output, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert Counter(row["recording"] for row in rows) == {"rec-a": 4, "rec-b": 4}
