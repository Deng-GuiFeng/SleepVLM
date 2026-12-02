import argparse
import contextlib
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from sleepvlm.analysis import occlusion
from sleepvlm.data.dataset import read_jsonl, staging_target, write_jsonl
from sleepvlm.data.filters import CHANNELS, EPOCH_SAMPLES
from sleepvlm.data.renderer import IMAGE_HEIGHT, IMAGE_WIDTH, render_epoch
from sleepvlm.evaluation.stats import paired_comparison
from sleepvlm.inference.parser import staging_record
from sleepvlm.prompts import load_prompt

STAGES = ("W", "N1", "N2", "N3", "R")
PHRASES = {
    "alpha": "alpha rhythm",
    "k_complex": "K complexes",
    "spindle": "sleep spindles",
    "slow_wave": "slow waves",
    "blink": "eye blinks",
    "rem": "REMs",
    "sem": "SEMs",
}
EPOCHS_PER_STAGE = 10
N_RECORDINGS = 6
# Stages of the epochs in the stored signals of the rendering tests.
SIGNAL_STAGES = ("W", "N1", "N2", "N2")


def _output(stage: str, affirmed) -> str:
    """Staging output whose rationale affirms the given features and negates the other ones."""
    sentences = [
        f"The trace shows {phrase}." if key in affirmed else f"The trace shows no {phrase}."
        for key, phrase in PHRASES.items()
    ]
    return "```json\n" + staging_target(stage, [f"{stage}.1"], " ".join(sentences)) + "\n```"


def _record(dataset: str, recording: str, epoch: int, condition: str, output: str) -> dict:
    window = {"id": f"{recording}#{epoch}", "dataset": dataset, "recording": recording, "epoch": epoch,
              "stage": None, "images": [], "condition": condition}
    return staging_record(window, output)


def _changed_count(stage: str, condition: str, j: int) -> int:
    """Number of the ten epochs of a stage in recording j whose stage changes under a condition."""
    counts = {
        "W": {"EEG": 3, "EOG": 3, "Chin": 2, "both_adjacent": 0},
        "N1": {"EEG": 2, "EOG": 5, "Chin": 6, "both_adjacent": 4},
        "N2": {"EEG": 4 + j, "EOG": 0, "Chin": 1, "both_adjacent": 2 + j},
        "N3": {"EEG": 5 + j, "EOG": 1, "Chin": 0, "both_adjacent": 1},
        "R": {"EEG": 2, "EOG": 4 + j, "Chin": 0, "both_adjacent": 3},
    }
    return counts[stage][condition]


def _withdrawn_count(feature: str, group: str, j: int) -> int:
    """Number of the ten epochs of each stage in recording j that withdraw a feature under a channel group."""
    if group == occlusion.FEATURE_GROUPS[feature]:
        return 3 + j
    if (feature, group) == ("sem", "Chin"):
        return 9
    return {"EEG": 1, "EOG": 1, "Chin": 2}[group]


def _records() -> list[dict]:
    """Two test sets of six recordings with ten epochs per unoccluded stage and five outputs per epoch.

    Recording r5 of test set B has no N3 epochs, and the unoccluded rationales of its
    recording r4 do not affirm SEMs. One occluded output holds no stage, and one further
    epoch has an unoccluded output without a stage.
    """
    records = []
    for dataset in ("A", "B"):
        for j in range(N_RECORDINGS):
            recording = f"r{j}"
            stages = [stage for stage in STAGES if (dataset, j, stage) != ("B", 5, "N3")]
            affirmed = set(PHRASES) - ({"sem"} if (dataset, j) == ("B", 4) else set())
            for block, stage in enumerate(stages):
                for e in range(EPOCHS_PER_STAGE):
                    epoch = 1 + block * EPOCHS_PER_STAGE + e
                    records.append(_record(dataset, recording, epoch, "unoccluded", _output(stage, affirmed)))
                    for condition in occlusion.OCCLUDED_CONDITIONS:
                        changed = e < _changed_count(stage, condition, j)
                        occluded_stage = ("N1" if stage == "W" else "W") if changed else stage
                        kept = {
                            feature for feature in affirmed
                            if condition not in occlusion.CHANNEL_GROUPS
                            or e >= _withdrawn_count(feature, condition, j)
                        }
                        output = _output(occluded_stage, kept)
                        if (dataset, j, epoch, condition) == ("A", 0, 1, "EEG"):
                            output = output.replace('"sleep_stage": "N1"', '"sleep_stage": "N4"')
                        records.append(_record(dataset, recording, epoch, condition, output))
    for condition in occlusion.CONDITIONS:
        output = "No stage is given." if condition == "unoccluded" else _output("N2", PHRASES)
        records.append(_record("A", "r0", 0, condition, output))
    return records


@pytest.fixture(scope="module")
def records() -> list[dict]:
    return _records()


@pytest.fixture(scope="module")
def results(records) -> dict:
    return occlusion.occlusion_statistics(records)


def _rates(count, recordings=range(N_RECORDINGS), n_epochs=EPOCHS_PER_STAGE) -> np.ndarray:
    return np.array([count(j) / n_epochs for j in recordings])


def _assert_close(result, expected):
    """Compare nested results, numbers up to rounding."""
    if isinstance(expected, dict):
        assert list(result) == list(expected)
        for key in expected:
            _assert_close(result[key], expected[key])
    elif isinstance(expected, list):
        assert len(result) == len(expected)
        for value, reference in zip(result, expected):
            _assert_close(value, reference)
    elif isinstance(expected, float):
        assert result == pytest.approx(expected, rel=1e-9, abs=1e-12)
    else:
        assert result == expected


def _window(dataset: str, recording: str, epoch: int) -> dict:
    images = [
        f"data/{dataset}/images/{recording}/{index}_{SIGNAL_STAGES[index]}.png"
        for index in (epoch - 1, epoch, epoch + 1)
    ]
    return {"id": f"{recording}#{epoch}", "dataset": dataset, "recording": recording, "epoch": epoch,
            "stage": SIGNAL_STAGES[epoch], "images": images}


def _store_signals(data_root: Path, dataset: str = "A", recording: str = "r0") -> np.ndarray:
    signals = np.random.default_rng(0).normal(0, 15, (len(SIGNAL_STAGES), len(CHANNELS), EPOCH_SAMPLES))
    signals = signals.astype(np.float32)
    path = data_root / dataset / "signals" / f"{recording}.npz"
    path.parent.mkdir(parents=True)
    np.savez_compressed(path, signals=signals, channels=np.array(CHANNELS), stages=np.array(SIGNAL_STAGES))
    return signals


def _pixels(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


class _Client:
    """Client that answers every request with the same output."""

    def __init__(self):
        self.calls = []

    def stage_windows(self, windows, system_prompt, num_workers=64, **sampling):
        self.calls.append((len(windows), system_prompt, num_workers, sampling))
        return [staging_record(window, _output("N2", {"spindle"})) for window in windows]


def test_conditions_and_comparisons():
    assert occlusion.CONDITIONS == ("unoccluded", "EEG", "EOG", "Chin", "both_adjacent")
    assert occlusion.CHANNEL_GROUPS == {"EEG": ("F4", "C4", "O2"), "EOG": ("LOC", "ROC"), "Chin": ("Chin",)}
    assert list(occlusion.FEATURE_GROUPS) == list(PHRASES)
    labels = occlusion.comparison_labels()
    assert len(labels) == 21
    assert list(labels)[:3] == ["stage:N2|EEG>EOG", "stage:N2|EEG>Chin", "stage:N3|EEG>EOG"]
    assert labels["stage:R|EOG>EEG"] == ("Stage R", "EOG vs. EEG")
    assert labels["feature:k_complex|EEG>Chin"] == ("K complexes", "EEG vs. Chin")
    assert list(labels)[-1] == "adjacent:N2,R>W,N3"
    assert labels["adjacent:N2,R>W,N3"] == ("Both adjacent epochs", "N2, R vs. W, N3")


def test_occlude_sets_the_named_channels_to_zero():
    epoch = np.arange(1, 13, dtype=np.float32).reshape(3, 4)
    occluded = occlusion.occlude(epoch, ["F4", "LOC", "Chin"], ("LOC", "ROC"))
    assert occluded.dtype == np.float64
    assert occluded.tolist() == [[1, 2, 3, 4], [0, 0, 0, 0], [9, 10, 11, 12]]
    assert epoch[1].tolist() == [5, 6, 7, 8]
    assert np.array_equal(occlusion.occlude(epoch, ["F4", "LOC", "Chin"], ()), epoch)


def test_condition_images_follow_the_directory_layout():
    images = occlusion.condition_images(_window("A", "r0", 1), "occluded")
    directory = Path("occluded") / "A" / "r0"
    names = ("0_W.png", "1_N1.png", "2_N2.png")
    assert list(images) == list(occlusion.CONDITIONS)
    for condition in ("unoccluded", "EEG", "EOG", "Chin"):
        assert images[condition] == [str(directory / condition / name) for name in names]
    flat = str(directory / "flat.png")
    assert images["both_adjacent"] == [flat, str(directory / "unoccluded" / "1_N1.png"), flat]


def test_render_conditions_draws_every_image_once(tmp_path):
    signals = _store_signals(tmp_path / "data")
    image_dir = tmp_path / "images"
    directory = image_dir / "A" / "r0"
    existing = directory / "EEG" / "0_W.png"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"kept")
    count = occlusion.render_conditions([_window("A", "r0", 1)], tmp_path / "data", image_dir, num_processes=1)
    assert count == 3 * 4 + 1 - 1
    assert existing.read_bytes() == b"kept"
    entries = sorted(path.name for path in directory.iterdir())
    assert entries == ["Chin", "EEG", "EOG", "flat.png", "unoccluded"]
    assert sorted(path.name for path in (directory / "EOG").iterdir()) == ["0_W.png", "1_N1.png", "2_N2.png"]
    assert _pixels(directory / "EOG" / "2_N2.png").shape == (IMAGE_HEIGHT, IMAGE_WIDTH, 3)

    channels = list(CHANNELS)
    expected = {"unoccluded": signals[2].astype(np.float64), "flat": np.zeros((len(CHANNELS), EPOCH_SAMPLES))}
    for condition, rows in (("EEG", [0, 1, 2]), ("EOG", [3, 4]), ("Chin", [5])):
        expected[condition] = signals[2].astype(np.float64)
        expected[condition][rows] = 0.0
    for name, epoch in expected.items():
        render_epoch(epoch, channels, tmp_path / "expected" / f"{name}.png")
        rendered = directory / "flat.png" if name == "flat" else directory / name / "2_N2.png"
        assert np.array_equal(_pixels(rendered), _pixels(tmp_path / "expected" / f"{name}.png"))
    unoccluded = _pixels(directory / "unoccluded" / "2_N2.png")
    assert not np.array_equal(_pixels(directory / "EOG" / "2_N2.png"), unoccluded)
    assert not list(image_dir.rglob("*.part.png"))
    assert occlusion.render_conditions([], tmp_path / "data", image_dir) == 0


def test_generate_stages_every_window_under_every_condition(tmp_path):
    windows = [_window("A", "r0", 1), _window("A", "r0", 2), _window("B", "r1", 1)]
    client = _Client()
    count = occlusion.generate(client, windows, tmp_path / "images", tmp_path / "outputs", num_workers=4)
    assert count == 15
    sampling = {"temperature": 1e-6, "top_p": 0.8, "max_tokens": 1024}
    assert client.calls == [(15, load_prompt("sft_fine"), 4, sampling)]

    records = read_jsonl(occlusion.output_path(tmp_path / "outputs", "A", "r0"))
    expected = [(f"r0#{epoch}", condition) for epoch in (1, 2) for condition in occlusion.CONDITIONS]
    assert [(record["id"], record["condition"]) for record in records] == expected
    record = records[4]
    assert record["images"] == occlusion.condition_images(windows[0], tmp_path / "images")["both_adjacent"]
    assert (record["dataset"], record["recording"], record["epoch"], record["stage"]) == ("A", "r0", 1, "N1")
    assert (record["pred_stage"], record["applicable_rules"], record["parse_error"]) == ("N2", ["N2.1"], None)
    assert record["output"] == _output("N2", {"spindle"})
    assert len(read_jsonl(tmp_path / "outputs" / "B" / "r1.jsonl")) == 5


def test_generate_skips_answered_requests(tmp_path, monkeypatch):
    windows = [_window("A", "r0", 1), _window("A", "r0", 2), _window("B", "r1", 1)]
    arguments = (tmp_path / "images", tmp_path / "outputs")
    assert occlusion.generate(_Client(), windows[:1], *arguments) == 5
    path = occlusion.output_path(tmp_path / "outputs", "A", "r0")
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:3]) + "\n", encoding="utf-8")

    monkeypatch.setattr(occlusion, "CHUNK_SIZE", 5)
    client = _Client()
    assert occlusion.generate(client, windows, *arguments) == 2 + 5 + 5
    assert [call[0] for call in client.calls] == [5, 5, 2]
    answered = [(record["id"], record["condition"]) for record in read_jsonl(path)]
    assert len(answered) == 10 and len(set(answered)) == 10
    assert len(read_jsonl(occlusion.output_path(tmp_path / "outputs", "B", "r1"))) == 5
    assert occlusion.generate(client, windows, *arguments) == 0
    assert len(client.calls) == 3


def test_read_output_returns_the_stage_and_the_affirmed_features():
    output = _output("N2", {"spindle", "k_complex"})
    assert occlusion.read_output(output) == ("N2", {"spindle", "k_complex"})
    assert occlusion.read_output(_output("R", ())) == ("R", set())
    output = output.replace("The trace shows sleep spindles.", "LAMF activity and sleep spindles recur.")
    assert occlusion.read_output(output) == ("N2", {"lamf", "spindle", "k_complex"})


def test_read_output_without_stage_or_rationale_field():
    output = _output("N2", {"spindle"})
    invalid = output.replace('"sleep_stage": "N2"', '"sleep_stage": "N4"')
    assert occlusion.read_output(invalid) == (None, {"spindle"})
    truncated = output[: output.index('"applicable_rules"')]
    assert occlusion.read_output(truncated) == (None, {"spindle"})
    assert occlusion.read_output("Sleep spindles recur, but no K complexes.") == (None, {"spindle"})
    assert occlusion.read_output('{"applicable_rules": ["W.1"], "sleep_stage": "W"}') == ("W", set())
    renamed = output.replace('"reasoning_text"', '"rationale"') + " REMs follow."
    assert occlusion.read_output(renamed) == ("N2", {"spindle"})
    unquoted = 'Sleep spindles recur.", "applicable_rules": ["N2.1"], "sleep_stage": "N2". REMs follow.'
    assert occlusion.read_output(unquoted) == ("N2", {"spindle"})


def test_epoch_outcomes_compare_each_condition_with_the_unoccluded_output():
    unparsed = _output("N2", {"spindle", "rem"}).replace('"sleep_stage": "N2"', '"sleep_stage": ""')
    records = [
        _record("A", "r0", 3, "unoccluded", _output("N2", {"spindle", "rem"})),
        _record("A", "r0", 3, "EEG", _output("N1", {"rem"})),
        _record("A", "r0", 3, "EOG", _output("N2", {"spindle", "alpha"})),
        _record("A", "r0", 3, "Chin", unparsed),
        _record("A", "r0", 3, "both_adjacent", _output("R", ())),
    ]
    table = occlusion.epoch_outcomes(records)
    assert list(table.columns) == list(occlusion.OUTCOME_COLUMNS)
    assert len(table) == 1
    row = table.iloc[0]
    assert (row["dataset"], row["recording"], row["epoch"], row["unoccluded"]) == ("A", "r0", 3, "N2")
    assert (row["EEG"], row["EOG"], row["both_adjacent"]) == ("N1", "N2", "R")
    assert pd.isna(row["Chin"])
    assert (row["spindle:EEG"], row["spindle:EOG"], row["spindle:Chin"]) == (1.0, 0.0, 0.0)
    assert (row["rem:EEG"], row["rem:EOG"], row["rem:Chin"]) == (0.0, 1.0, 0.0)
    assert np.isnan(row[["alpha:EEG", "alpha:EOG", "alpha:Chin", "sem:EOG"]].to_numpy(dtype=float)).all()
    assert not any(column.endswith(":both_adjacent") for column in table.columns)


def test_epochs_without_an_unoccluded_stage_or_a_condition_are_left_out():
    records = [_record("A", "r0", 1, condition, _output("W", ())) for condition in occlusion.CONDITIONS]
    records += [_record("A", "r0", 2, condition, _output("W", ())) for condition in occlusion.CONDITIONS[:-1]]
    for condition in occlusion.CONDITIONS:
        output = "The stage is unclear." if condition == "unoccluded" else _output("W", ())
        records.append(_record("A", "r0", 3, condition, output))
    assert occlusion.epoch_outcomes(records)["epoch"].tolist() == [1]
    assert occlusion.epoch_outcomes(records[5:]).empty
    with pytest.raises(ValueError):
        occlusion.occlusion_statistics(records[5:])
    with pytest.raises(ValueError):
        occlusion.epoch_outcomes(records + records[:1])


def test_occluded_output_without_a_stage_counts_as_a_stage_change():
    records = []
    for epoch, eeg_stage in ((1, "W"), (2, "N4")):
        for condition in occlusion.CONDITIONS:
            output = _output("W", {"alpha"})
            if condition == "EEG":
                output = output.replace('"sleep_stage": "W"', f'"sleep_stage": "{eeg_stage}"')
            records.append(_record("A", "r0", epoch, condition, output))
    results = occlusion.occlusion_statistics(records)
    assert (results["n_epochs"], results["n_recordings"]) == (2, 1)
    assert results["unparsed_occluded_share"] == pytest.approx(1 / 8)
    assert results["stage_change_rate"]["W"] == {"EEG": 0.5, "EOG": 0.0, "Chin": 0.0, "both_adjacent": 0.0}
    assert results["stage_change_rate"]["N2"] == dict.fromkeys(occlusion.OCCLUDED_CONDITIONS)
    assert results["mention_withdrawal_rate"]["alpha"] == {"EEG": 0.0, "EOG": 0.0, "Chin": 0.0}
    assert results["mention_withdrawal_rate"]["sem"] == dict.fromkeys(occlusion.CHANNEL_GROUPS)
    assert results["overall"]["feature:alpha|EEG>EOG"] == {"n_recordings": 1}
    assert results["overall"]["stage:N2|EEG>EOG"] == {"n_recordings": 0}


def test_occlusion_statistics_cover_twenty_one_comparisons(results):
    assert list(results) == [
        "n_epochs", "n_recordings", "unparsed_occluded_share", "test_sets", "overall",
        "stage_change_rate", "mention_withdrawal_rate",
    ]
    assert (results["n_epochs"], results["n_recordings"]) == (590, 12)
    assert results["unparsed_occluded_share"] == pytest.approx(1 / (590 * 4))
    assert list(results["test_sets"]) == ["A", "B"]
    names = list(occlusion.comparison_labels())
    for comparisons in (*results["test_sets"].values(), results["overall"]):
        assert list(comparisons) == names

    first = results["test_sets"]["A"]
    expected = {
        "stage:N2|EEG>EOG": (0.65, 0.0),
        "stage:N2|EEG>Chin": (0.65, 0.1),
        "stage:N3|EEG>EOG": (0.75, 0.1),
        "stage:N3|EEG>Chin": (0.75, 0.0),
        "stage:R|EOG>EEG": (0.65, 0.2),
        "stage:R|EOG>Chin": (0.65, 0.0),
        "feature:alpha|EEG>EOG": (0.55, 0.1),
        "feature:slow_wave|EEG>Chin": (0.55, 0.2),
        "feature:blink|EOG>EEG": (0.55, 0.1),
        "feature:sem|EOG>EEG": (0.55, 0.1),
        "feature:sem|EOG>Chin": (0.55, 0.9),
        # N2 and R: (2 + j) + 3 of 20 epochs change; W and N3: 0 + 1 of 20.
        "adjacent:N2,R>W,N3": (0.375, 0.05),
    }
    for name, (target, control) in expected.items():
        entry = first[name]
        assert entry["n_recordings"] == N_RECORDINGS
        assert entry["target"] == pytest.approx(target)
        assert entry["control"] == pytest.approx(control)
        assert entry["difference"] == pytest.approx(target - control)
    for name, entry in first.items():
        reversed_order = name == "feature:sem|EOG>Chin"
        assert entry["p_value"] == pytest.approx(1.0 if reversed_order else 1 / 2**N_RECORDINGS)
        assert entry["p_holm"] == pytest.approx(1.0 if reversed_order else 21 / 2**N_RECORDINGS)
        assert entry["cliffs_delta"] == pytest.approx(-1.0 if reversed_order else 1.0)

    # Test set B: recording r5 has no N3 epochs, and recording r4 never affirms SEMs unoccluded.
    second = results["test_sets"]["B"]
    assert second["stage:N3|EEG>EOG"]["n_recordings"] == N_RECORDINGS - 1
    assert second["stage:N3|EEG>EOG"]["target"] == pytest.approx(0.7)
    assert second["stage:N3|EEG>EOG"]["p_value"] == pytest.approx(1 / 2**5)
    assert second["feature:sem|EOG>EEG"]["n_recordings"] == N_RECORDINGS - 1
    assert second["feature:sem|EOG>EEG"]["target"] == pytest.approx(0.52)
    assert second["feature:rem|EOG>EEG"]["n_recordings"] == N_RECORDINGS
    assert second["adjacent:N2,R>W,N3"]["n_recordings"] == N_RECORDINGS
    assert second["adjacent:N2,R>W,N3"]["control"] == pytest.approx(5 * 0.05 / 6)
    assert second["stage:N2|EEG>EOG"]["p_holm"] == pytest.approx(21 / 2**N_RECORDINGS)

    overall = results["overall"]
    both = np.concatenate
    for name, target, control in (
        ("stage:N2|EEG>Chin", _rates(lambda j: 4 + j), np.full(6, 0.1)),
        ("stage:R|EOG>EEG", _rates(lambda j: 4 + j), np.full(6, 0.2)),
        ("feature:spindle|EEG>EOG", _rates(lambda j: 3 + j), np.full(6, 0.1)),
    ):
        reference = paired_comparison(both([target, target]), both([control, control]))
        _assert_close(
            {key: overall[name][key] for key in reference},
            reference,
        )
    target = both([_rates(lambda j: 5 + j), _rates(lambda j: 5 + j, range(5))])
    reference = paired_comparison(target, np.full(11, 0.1))
    _assert_close({key: overall["stage:N3|EEG>EOG"][key] for key in reference}, reference)
    control = both([np.full(6, 0.05), np.full(5, 0.05), [0.0]])
    reference = paired_comparison(both([_rates(lambda j: 5 + j, n_epochs=20)] * 2), control)
    _assert_close({key: overall["adjacent:N2,R>W,N3"][key] for key in reference}, reference)
    assert overall["stage:N2|EEG>Chin"]["n_recordings"] == 2 * N_RECORDINGS
    assert overall["stage:N2|EEG>Chin"]["cliffs_delta_range"] == pytest.approx([1.0, 1.0])
    assert overall["stage:N2|EEG>Chin"]["max_p_holm"] == pytest.approx(21 / 2**N_RECORDINGS)
    assert overall["feature:sem|EOG>Chin"]["cliffs_delta_range"] == pytest.approx([-1.0, -1.0])
    assert overall["feature:sem|EOG>Chin"]["max_p_holm"] == pytest.approx(1.0)


def test_rates_are_averaged_within_and_then_across_recordings(results):
    stage_change = results["stage_change_rate"]
    assert list(stage_change) == list(STAGES)
    assert stage_change["W"] == pytest.approx({"EEG": 0.3, "EOG": 0.3, "Chin": 0.2, "both_adjacent": 0.0})
    assert stage_change["N1"] == pytest.approx({"EEG": 0.2, "EOG": 0.5, "Chin": 0.6, "both_adjacent": 0.4})
    assert stage_change["N2"] == pytest.approx({"EEG": 0.65, "EOG": 0.0, "Chin": 0.1, "both_adjacent": 0.45})
    # Eleven recordings hold N3 epochs: six with a mean of 0.75 and five with a mean of 0.7.
    assert stage_change["N3"]["EEG"] == pytest.approx((6 * 0.75 + 5 * 0.7) / 11)
    assert stage_change["R"] == pytest.approx({"EEG": 0.2, "EOG": 0.65, "Chin": 0.0, "both_adjacent": 0.3})

    withdrawal = results["mention_withdrawal_rate"]
    assert list(withdrawal) == list(PHRASES)
    assert withdrawal["alpha"] == pytest.approx({"EEG": 0.55, "EOG": 0.1, "Chin": 0.2})
    assert withdrawal["rem"] == pytest.approx({"EEG": 0.1, "EOG": 0.55, "Chin": 0.2})
    assert withdrawal["sem"] == pytest.approx({"EEG": 0.1, "EOG": (6 * 0.55 + 5 * 0.52) / 11, "Chin": 0.9})


def test_statistics_do_not_depend_on_the_record_order(records):
    subset = [record for record in records if record["recording"] in ("r0", "r3", "r5")]
    order = np.random.default_rng(0).permutation(len(subset))
    reference = occlusion.occlusion_statistics(subset)
    _assert_close(occlusion.occlusion_statistics([subset[index] for index in order]), reference)


def test_table_rows_and_csv(results, tmp_path):
    rows = occlusion.table_rows(results)
    assert len(rows) == 21
    row = rows[1]
    assert row["comparison"] == "stage:N2|EEG>Chin"
    assert (row["label"], row["contrast"]) == ("Stage N2", "EEG vs. Chin")
    assert (row["A_target"], row["A_control"]) == pytest.approx((65.0, 10.0))
    assert (row["overall_target"], row["overall_control"]) == pytest.approx((65.0, 10.0))
    assert (row["cliffs_delta"], row["cliffs_delta_min"], row["cliffs_delta_max"]) == pytest.approx((1, 1, 1))
    assert row["max_p_holm"] == pytest.approx(0.328125)
    assert rows[-1]["label"] == "Both adjacent epochs"

    path = tmp_path / "tables" / "occlusion.csv"
    occlusion.write_table(path, rows)
    with open(path, encoding="utf-8", newline="") as handle:
        table = list(csv.DictReader(handle))
    assert len(table) == 21
    assert (table[1]["A_target"], table[1]["B_control"], table[1]["cliffs_delta"]) == ("65.0", "10.0", "1.00")
    assert table[1]["max_p_holm"] == "0.328"


def test_untested_comparisons_leave_table_cells_empty(records):
    subset = [record for record in records if record["dataset"] == "A" and record["recording"] < "r3"]
    results = occlusion.occlusion_statistics(subset)
    assert results["overall"]["stage:N2|EEG>EOG"] == {"n_recordings": 3}
    row = occlusion.table_rows(results)[0]
    assert row["overall_target"] is None and row["cliffs_delta"] is None and row["max_p_holm"] is None
    assert results["stage_change_rate"]["N2"]["EEG"] == pytest.approx(0.5)


def test_holm_correction_covers_the_tested_comparisons(records):
    """Four recordings with N3 epochs leave the two N3 comparisons untested and nineteen corrected."""
    n3_epochs = range(1 + 3 * EPOCHS_PER_STAGE, 1 + 4 * EPOCHS_PER_STAGE)
    without_n3 = ("r0", "r1")
    subset = [
        record for record in records
        if record["dataset"] == "A"
        and not (record["recording"] in without_n3 and record["epoch"] in n3_epochs)
    ]
    comparisons = occlusion.occlusion_statistics(subset)["test_sets"]["A"]
    assert comparisons["stage:N3|EEG>EOG"] == {"n_recordings": 4}
    assert comparisons["stage:N3|EEG>Chin"] == {"n_recordings": 4}
    assert sum("p_holm" in entry for entry in comparisons.values()) == 19
    assert comparisons["stage:N2|EEG>EOG"]["p_value"] == pytest.approx(1 / 2**N_RECORDINGS)
    assert comparisons["stage:N2|EEG>EOG"]["p_holm"] == pytest.approx(19 / 2**N_RECORDINGS)
    assert comparisons["adjacent:N2,R>W,N3"]["n_recordings"] == N_RECORDINGS
    assert comparisons["adjacent:N2,R>W,N3"]["p_holm"] == pytest.approx(19 / 2**N_RECORDINGS)


def _save(output_dir: Path, records: list[dict]) -> None:
    groups: dict[tuple[str, str], list[dict]] = {}
    for record in records:
        groups.setdefault((record["dataset"], record["recording"]), []).append(record)
    for (dataset, recording), group in groups.items():
        write_jsonl(occlusion.output_path(output_dir, dataset, recording), group)


def test_load_outcomes_requires_output_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        occlusion.load_outcomes(tmp_path)


def _parse(config: dict, *arguments: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    occlusion.register(parser.add_subparsers(dest="analysis"), config)
    return parser.parse_args(["occlusion", *arguments])


def test_cli_defaults_come_from_the_configuration():
    config = {"model_path": "models/m", "num_processes": 2, "num_workers": 16}
    args = _parse(config, "generate", "--occlusion_dir", "out")
    assert (args.step, args.model_path) == ("generate", "models/m")
    assert (args.num_processes, args.num_workers) == (2, 16)
    assert (args.prompt, args.data_root, args.limit) == ("sft_fine", "data", None)
    with pytest.raises(SystemExit):
        _parse({}, "plot", "--occlusion_dir", "out")
    with pytest.raises(SystemExit):
        args.run(args)
    args = _parse({}, "generate", "--occlusion_dir", "out", "--predictions", "missing.jsonl", "--limit", "0")
    assert args.num_processes == 8 and args.model_path is None


def test_cli_render_and_generate(tmp_path, monkeypatch, capsys):
    predictions = tmp_path / "predictions" / "A.jsonl"
    output = _output("N2", ())
    write_jsonl(predictions, [staging_record(_window("A", "r0", epoch), output) for epoch in (1, 2)])
    windows = occlusion.load_windows([predictions], limit=1)
    assert windows == [_window("A", "r0", 1)]
    assert len(occlusion.load_windows([predictions])) == 2

    occlusion_dir = tmp_path / "occlusion"
    files = ("--occlusion_dir", str(occlusion_dir), "--predictions", str(predictions), "--limit", "1")
    rendered = []

    def render_conditions(*arguments, **options):
        rendered.append((arguments, options))
        return 13

    monkeypatch.setattr(occlusion, "render_conditions", render_conditions)
    args = _parse({"data_root": "datasets", "num_processes": 3}, "render", *files)
    args.run(args)
    assert rendered == [((windows, "datasets", occlusion_dir / "images"), {"num_processes": 3})]
    assert "Rendered 13 images" in capsys.readouterr().out

    opened = []

    @contextlib.contextmanager
    def open_client(model_path, **options):
        opened.append((model_path, options))
        yield _Client()

    monkeypatch.setattr(occlusion, "open_vllm_client", open_client)
    with pytest.raises(SystemExit):
        args = _parse({}, "generate", *files)
        args.run(args)
    args = _parse({"model_path": "models/m", "port": 8123}, "generate", *files)
    args.run(args)
    assert opened[0][0] == "models/m" and opened[0][1]["port"] == 8123
    assert "Wrote 5 records" in capsys.readouterr().out
    records = read_jsonl(occlusion_dir / "outputs" / "A" / "r0.jsonl")
    assert [record["condition"] for record in records] == list(occlusion.CONDITIONS)
    assert records[1]["images"] == occlusion.condition_images(windows[0], occlusion_dir / "images")["EEG"]


def test_cli_statistics_from_files(records, results, tmp_path, capsys):
    _save(tmp_path / "occlusion" / "outputs", records)
    assert len(list((tmp_path / "occlusion" / "outputs").glob("*/*.jsonl"))) == 2 * N_RECORDINGS
    output, table = tmp_path / "out" / "occlusion.json", tmp_path / "out" / "occlusion.csv"
    files = ("--occlusion_dir", str(tmp_path / "occlusion"), "--output", str(output), "--table", str(table))
    args = _parse({"num_processes": 1}, "stats", *files)
    args.run(args)
    _assert_close(json.loads(output.read_text(encoding="utf-8")), json.loads(json.dumps(results)))
    assert len(table.read_text(encoding="utf-8").splitlines()) == 22
    printed = capsys.readouterr().out
    assert "590 epochs of 12 recordings in 2 test set(s): A, B" in printed
    assert "Occluded outputs without a stage: 0.042%" in printed
    assert "feature:sem|EOG>Chin" in printed and "Stage N3" in printed and "K complexes" in printed
