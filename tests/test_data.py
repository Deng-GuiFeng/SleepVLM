import csv
import json

import numpy as np
import pytest

from sleepvlm.data.dataset import (
    build_sft_records,
    build_wpt_records,
    iter_windows,
    split_recordings,
    staging_target,
    wpt_recordings,
)
from sleepvlm.data.filters import EPOCH_SAMPLES, bandpass, filter_recording, resample
from sleepvlm.data.wpt_targets import epoch_targets, format_readout, recording_targets


def _raw(n_seconds=90, fs=256.0, channels=("F4", "C4", "O2", "LOC", "ROC", "Chin")):
    rng = np.random.default_rng(0)
    return {name: (fs, rng.normal(0, 20, int(fs * n_seconds))) for name in channels}


def test_filter_recording_shapes_and_channel_order():
    raw = _raw()
    raw = {name: raw[name] for name in ("Chin", "O2", "F4")}
    signals, channels = filter_recording(raw)
    assert channels == ["F4", "O2", "Chin"]
    assert signals.shape == (3, 3, EPOCH_SAMPLES)


def test_bandpass_removes_out_of_band_power():
    fs = 256.0
    t = np.arange(int(fs * 120)) / fs
    slow, fast = np.sin(2 * np.pi * 5 * t), np.sin(2 * np.pi * 80 * t)
    middle = slice(int(fs * 50), int(fs * 70))
    assert np.abs(bandpass(fast, fs, 0.3, 35.0))[middle].max() < 0.01
    assert np.abs(bandpass(slow, fs, 0.3, 35.0) - slow)[middle].max() < 0.01


def test_upper_edge_is_capped_below_nyquist():
    filtered = bandpass(np.random.default_rng(0).normal(size=4096), 128.0, 10.0, 100.0)
    assert np.isfinite(filtered).all()


def test_resample_length():
    assert len(resample(np.zeros(2560), 256.0)) == 1000
    assert len(resample(np.zeros(1000), 100.0)) == 1000


def test_epoch_targets_of_a_sine_wave():
    t = np.arange(EPOCH_SAMPLES) / 100.0
    epoch = np.stack([20 * np.sin(2 * np.pi * 10 * t), np.zeros(EPOCH_SAMPLES)])
    band_power, mav = epoch_targets(epoch, ["O2", "Chin"])
    alpha = band_power[2, :, 2]
    assert band_power.shape == (5, 30, 4) and mav.shape == (6, 30)
    assert (alpha > band_power[2, :, 0]).all() and (alpha > band_power[2, :, 3]).all()
    assert mav[2] == pytest.approx(np.full(30, np.abs(20 * np.sin(2 * np.pi * np.arange(10) / 10)).mean()), abs=0.01)
    assert (mav[5] == 0).all()
    assert np.isnan(mav[0]).all() and np.isnan(band_power[0]).all()


def test_readout_text_lists_available_channels_with_one_decimal():
    band_power, mav = recording_targets(filter_recording(_raw(30))[0], list(_raw(30)))
    text = format_readout(band_power[0], mav[0])
    parsed = json.loads(text)
    assert list(parsed) == ["F4-M1", "C4-M1", "O2-M1", "LOC", "ROC", "Chin"]
    assert len(parsed["F4-M1"]) == 30 and len(parsed["F4-M1"][0]) == 5 and len(parsed["Chin"][0]) == 1
    assert parsed["Chin"][0][0] == pytest.approx(mav[0, 5, 0], abs=0.05)

    mav[0, 3] = np.nan
    assert "LOC" not in json.loads(format_readout(band_power[0], mav[0]))


def _touch_images(directory, names):
    directory.mkdir(parents=True)
    for name in names:
        (directory / name).write_bytes(b"")


def test_windows_use_edge_unscored_and_detached_epochs_as_context_only(tmp_path):
    names = ["0_W.png", "1_N1.png", "2_U.png", "3_N2.png", "4_R.png", "5_R.png", "9_N2.png", "10_R.png"]
    _touch_images(tmp_path / "rec", names)
    windows = list(iter_windows(tmp_path, "D"))
    assert [w.epoch for w in windows] == [1, 3, 4]
    assert [w.stage for w in windows] == ["N1", "N2", "R"]
    middle = windows[1]
    assert middle.id == "rec#3" and middle.dataset == "D"
    assert [name.rsplit("/", 1)[-1].rsplit("\\", 1)[-1] for name in middle.images] == ["2_U.png", "3_N2.png", "4_R.png"]


def test_windows_of_unannotated_recordings(tmp_path):
    _touch_images(tmp_path / "rec", ["0.png", "1.png", "2.png"])
    (window,) = iter_windows(tmp_path, "D")
    assert window.stage is None and window.epoch == 1


def test_staging_target_field_order():
    full = json.loads(staging_target("N2", ["N2.1"], 'Spindle "burst" at 12 s.'))
    assert list(full) == ["reasoning_text", "applicable_rules", "sleep_stage"]
    assert list(json.loads(staging_target("N2", ["N2.1"]))) == ["applicable_rules", "sleep_stage"]
    assert json.loads(staging_target("N2")) == {"sleep_stage": "N2"}


def _write_annotations(root, track, subject, rows):
    path = root / "annotations" / track / f"{subject}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["custom_id", "Subject", "N", "Stage", "applicable_rules"] + (["reasoning_text"] if track == "fine" else [])
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for n, stage, rules, rationale in rows:
            row = {"custom_id": f"{subject}#{n}_{stage}", "Subject": subject, "N": n, "Stage": stage,
                   "applicable_rules": rules}
            if track == "fine":
                row["reasoning_text"] = rationale
            writer.writerow(row)


def test_sft_records(tmp_path):
    rows = [(0, "W", "W.1", "a"), (1, "W", "W.1", "alpha"), (2, "N1", "N1.1, N1.2", "theta"), (3, "N2", "", "x"),
            (4, "N2", "N2.1", "spindle")]
    _write_annotations(tmp_path, "fine", "s1", rows)
    _write_annotations(tmp_path, "coarse", "s2", rows)

    records = list(build_sft_records(tmp_path, {"fine": ["s1"], "coarse": ["s2"]}))
    assert [r["id"] for r in records] == ["s1#1", "s1#2", "s2#1", "s2#2"]
    fine, coarse = records[1], records[3]
    images = [p["image"] for p in fine["messages"][1]["content"] if p["type"] == "image"]
    assert images == ["MASS-SS3/images/s1/1_W.png", "MASS-SS3/images/s1/2_N1.png", "MASS-SS3/images/s1/3_N2.png"]
    target = json.loads(fine["messages"][2]["content"].removeprefix("```json\n").removesuffix("\n```"))
    assert target == {"reasoning_text": "theta", "applicable_rules": ["N1.1", "N1.2"], "sleep_stage": "N1"}
    assert '"reasoning_text"' not in coarse["messages"][2]["content"]
    assert '"reasoning_text"' not in coarse["messages"][0]["content"]

    no_rules = list(build_sft_records(tmp_path, {"fine": ["s1"], "coarse": ["s2"]}, with_rules=False))
    assert len(no_rules) == len(records)
    assert all('"applicable_rules"' not in r["messages"][2]["content"] for r in no_rules)
    assert all("Rule W.1" not in r["messages"][0]["content"] for r in no_rules)


def test_wpt_records(tmp_path):
    signals, channels = filter_recording(_raw(90))
    band_power, mav = recording_targets(signals, channels)
    mav[2, 2:] = np.nan
    (tmp_path / "D" / "wpt_targets").mkdir(parents=True)
    np.savez(tmp_path / "D" / "wpt_targets" / "rec.npz", band_power=band_power, mav=mav)
    _touch_images(tmp_path / "D" / "images" / "rec", ["0.png", "1.png", "2.png"])
    _touch_images(tmp_path / "D" / "images" / "no_targets", ["0.png"])

    assert wpt_recordings(tmp_path, ["D"]) == [("D", "rec")]
    records = list(build_wpt_records(tmp_path, "D", "rec"))
    assert [r["id"] for r in records] == ["D/rec#0", "D/rec#1"]
    assert records[0]["messages"][1]["content"][1]["image"] == "D/images/rec/0.png"
    assert records[0]["messages"][2]["content"].startswith('```json\n{\n  "F4-M1": [[')


def test_split_recordings_is_deterministic():
    recordings = [("D", f"r{i}") for i in range(10)]
    train, val = split_recordings(recordings, 0.2, seed=1)
    assert len(train) == 8 and len(val) == 2 and not set(train) & set(val)
    assert split_recordings(list(reversed(recordings)), 0.2, seed=1) == (train, val)
    assert split_recordings(recordings, 0.0, seed=1) == (sorted(recordings), [])


def test_completed_keys_drop_an_incomplete_last_line(tmp_path):
    from sleepvlm.data.dataset import completed_keys

    path = tmp_path / "records.jsonl"
    assert completed_keys(path) == set()
    complete = '{"id": "rec#1", "dataset": "A"}\n{"id": "rec#2", "dataset": "A"}\n'
    path.write_text(complete + '{"id": "rec#3", "data', encoding="utf-8")
    assert completed_keys(path, ("dataset", "id")) == {("A", "rec#1"), ("A", "rec#2")}
    assert path.read_text(encoding="utf-8") == complete
    assert completed_keys(path) == {("rec#1",), ("rec#2",)}
