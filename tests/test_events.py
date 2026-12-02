import ast
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from sleepvlm.analysis import events

STAND_IN_DETECTOR = """
import numpy as np


def score_KCs(C3, Fs, Stages, sleep_stages=[2, 3]):
    assert Fs == 128 and list(sleep_stages) == [2, 3]
    assert list(Stages.columns) == ["onset", "dur", "label"]
    scored = Stages[Stages["label"].isin(sleep_stages)]
    peaks = []
    for onset, duration in zip(scored["onset"], scored["dur"]):
        first, last = int(round(onset * Fs)), int(round((onset + duration) * Fs))
        peaks.append(first + int(np.argmax(C3[first:last])))
    probabilities = np.where(np.arange(len(peaks)) % 2 == 0, 0.9, 0.2)
    return np.array(peaks), scored["label"].to_numpy(), None, probabilities
"""

STAND_IN_MNE = """
import numpy as np


def set_log_level(level):
    pass


def create_info(ch_names, sfreq, ch_types):
    assert sfreq == 100 and list(ch_types) == ["eeg"]
    return {"sfreq": float(sfreq)}


class _Raw:
    def __init__(self, data, info, verbose=None):
        assert data.dtype == np.float64 and data.shape[0] == 1
        self._data = np.array(data, dtype=float)
        self._sfreq = info["sfreq"]

    def resample(self, sfreq):
        assert sfreq == 128
        n_in = self._data.shape[1]
        grid = np.arange(int(round(n_in * sfreq / self._sfreq))) * self._sfreq / sfreq
        self._data = np.stack([np.interp(grid, np.arange(n_in), row) for row in self._data])
        self._sfreq = float(sfreq)
        return self

    def filter(self, l_freq, h_freq):
        assert self._sfreq == 128 and (l_freq, h_freq) == (0.3, None)
        return self

    def get_data(self):
        return self._data


class io:
    RawArray = _Raw
"""

STAND_IN_TORCH = """
class Tensor:
    pass


def set_num_threads(n):
    assert n == 1
"""


def _candidates(rows):
    return pd.DataFrame(rows, columns=["Start", "End", "Duration", "Channel"])


def test_continuous_traces_concatenate_epochs():
    signals = np.arange(2 * 2 * 3000, dtype=np.float32).reshape(2, 2, 3000)
    traces = events.continuous_traces(signals, ["F4", "C4"])
    assert list(traces) == ["F4", "C4"]
    assert traces["F4"].dtype == np.float64
    assert np.array_equal(traces["F4"], np.concatenate([signals[0, 0], signals[1, 0]]))
    assert np.array_equal(traces["C4"], np.concatenate([signals[0, 1], signals[1, 1]]))


def test_assign_epochs_selects_the_epoch_of_the_anchor():
    recording_time = pd.DataFrame(
        {
            "type": "slow_wave",
            "channel": "F4",
            "start_s": [0.0, 29.5, 30.0, 61.5, 95.0],
            "end_s": [1.0, 30.5, 31.0, 62.5, 96.0],
            "amplitude_uv": [80.0, 90.0, 100.0, 110.0, 120.0],
            "peak_s": [0.25, 30.25, 30.5, 62.0, 95.5],
            "probability": np.nan,
        }
    )
    by_start = events.assign_epochs(recording_time, "start_s", n_epochs=3)
    assert tuple(by_start.columns) == events.EVENT_COLUMNS
    assert by_start["epoch"].tolist() == [0, 0, 1, 2, 2]
    assert by_start["start_s"].tolist() == [0.0, 29.5, 0.0, 1.5, 35.0]
    assert by_start["end_s"].tolist() == [1.0, 30.5, 1.0, 2.5, 36.0]

    by_peak = events.assign_epochs(recording_time, "peak_s", n_epochs=3)
    assert by_peak["epoch"].tolist() == [0, 1, 1, 2, 2]
    assert by_peak["start_s"].tolist() == [0.0, -0.5, 0.0, 1.5, 35.0]
    assert by_peak["peak_s"].tolist() == [0.25, 0.25, 0.5, 2.0, 35.5]


def test_moving_mean_square_of_a_step():
    step = np.array([0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0])
    assert events.moving_mean_square(step, size=4).tolist() == [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0]


def test_trough_to_peak_measures_the_rise_after_the_minimum():
    assert events.trough_to_peak(np.array([0.0, -40.0, -10.0, 50.0, 20.0])) == 90.0
    assert events.trough_to_peak(np.array([80.0, 0.0, -30.0, 10.0])) == 40.0
    assert events.trough_to_peak(np.array([10.0, 0.0, -30.0])) == 0.0


def test_select_slow_waves_applies_duration_amplitude_and_artifact_criteria():
    frontal = np.zeros(6000)
    central = np.zeros(6000)
    quiet = np.zeros(6000)
    noisy = np.zeros(6000)

    frontal[[125, 175]] = -40.0, 40.0  # 80 uV within 1 s
    frontal[[525, 575]] = -37.5, 37.5  # 75 uV
    frontal[[1010, 1030]] = -100.0, 100.0  # 0.4 s
    frontal[[1525, 1700]] = -100.0, 100.0  # 2.5 s
    frontal[[2525, 2650]] = -250.0, 250.0  # 500 uV within 2 s
    frontal[[2975, 3025]] = -60.0, 60.0  # across the epoch boundary
    frontal[[3525, 3575]] = -250.5, 250.5  # 501 uV
    frontal[5020:5030] = 100.0  # maximum ahead of the trough
    frontal[5075] = -50.0
    frontal[5076:5101] = -10.0
    central[[2010, 2040]] = -50.0, 50.0  # 0.5 s
    central[[4025, 4075]] = -50.0, 50.0
    central[[4525, 4575]] = -50.0, 50.0
    noisy[4000:4101] = 49.0  # root mean square of 7 uV
    noisy[4500:4601] = 36.0  # root mean square of 6 uV

    candidates = _candidates(
        [
            (1.0, 2.0, 1.0, "F4"),
            (5.0, 6.0, 1.0, "F4"),
            (10.0, 10.4, 0.4, "F4"),
            (15.0, 17.5, 2.5, "F4"),
            (20.0, 20.5, 0.5, "C4"),
            (25.0, 27.0, 2.0, "F4"),
            (29.5, 30.5, 1.0, "F4"),
            (35.0, 36.0, 1.0, "F4"),
            (40.0, 41.0, 1.0, "C4"),
            (45.0, 46.0, 1.0, "C4"),
            (50.0, 51.0, 1.0, "F4"),
        ]
    )
    selected = events.select_slow_waves(
        candidates, {"F4": frontal, "C4": central}, {"F4": quiet, "C4": noisy}
    )
    table = events.assign_epochs(selected, "start_s", n_epochs=2)

    assert table["type"].tolist() == ["slow_wave"] * 5
    assert table["channel"].tolist() == ["F4", "C4", "F4", "F4", "C4"]
    assert table["epoch"].tolist() == [0, 0, 0, 0, 1]
    assert table["start_s"].tolist() == [1.0, 20.0, 25.0, 29.5, 15.0]
    assert table["end_s"].tolist() == [2.0, 20.5, 27.0, 30.5, 16.0]
    assert table["amplitude_uv"].tolist() == [80.0, 100.0, 500.0, 120.0, 100.0]
    assert table["peak_s"].isna().all() and table["probability"].isna().all()


def test_select_slow_waves_amplitude_threshold_on_sines():
    time = np.arange(6000) / 100
    lowpassed = {"F4": 50.0 * np.sin(2 * np.pi * time), "C4": 30.0 * np.sin(2 * np.pi * time)}
    quiet = {"F4": np.zeros(6000), "C4": np.zeros(6000)}
    candidates = _candidates([(0.5, 1.5, 1.0, "F4"), (0.5, 1.5, 1.0, "C4"), (31.5, 32.5, 1.0, "F4")])
    selected = events.select_slow_waves(candidates, lowpassed, quiet)
    assert selected["channel"].tolist() == ["F4", "F4"]
    assert selected["amplitude_uv"].tolist() == pytest.approx([100.0, 100.0])


def test_select_slow_waves_without_candidates():
    selected = events.select_slow_waves(_candidates([]), {}, {})
    assert len(events.assign_epochs(selected, "start_s", n_epochs=2)) == 0


def test_select_rems_keeps_short_initial_deflections():
    loc_band = np.zeros(6000)
    roc_band = np.zeros(6000)
    loc_band[1020], roc_band[1020] = 60.0, -135.0
    loc_band[2050], roc_band[2050] = 100.0, -100.0
    loc_band[4025], roc_band[4025] = -80.0, 80.0
    candidates = pd.DataFrame(
        {"Start": [10.0, 20.0, 40.0], "Peak": [10.2, 20.5, 40.25], "End": [10.6, 21.0, 40.5]}
    )
    table = events.assign_epochs(events.select_rems(candidates, loc_band, roc_band), "start_s", n_epochs=2)

    assert table["type"].tolist() == ["rem", "rem"]
    assert table["channel"].tolist() == ["LOC/ROC", "LOC/ROC"]
    assert table["epoch"].tolist() == [0, 1]
    assert table["start_s"].tolist() == [10.0, 10.0]
    assert table["end_s"].tolist() == [10.6, 10.5]
    assert table["amplitude_uv"].tolist() == pytest.approx([90.0, 80.0])


def test_k_complex_inputs_hold_the_trace_in_volts_and_the_hypnogram():
    trace = np.arange(9000, dtype=np.float32)
    inputs = events.k_complex_inputs(trace, ["W", "N2", "U"])

    assert inputs["trace"].dtype == np.float64
    assert inputs["trace"][[0, 1, 8999]].tolist() == pytest.approx([0.0, 1e-6, 8999e-6])
    assert float(inputs["sample_rate"]) == 100.0
    assert int(inputs["detector_rate"]) == 128
    assert float(inputs["highpass_hz"]) == 0.3
    assert inputs["onset"].tolist() == [0.0, 30.0, 60.0]
    assert inputs["duration"].tolist() == [30.0, 30.0, 30.0]
    assert inputs["label"].tolist() == [0, 2, -1]
    assert inputs["scored_labels"].tolist() == [2, 3]

    with pytest.raises(ValueError):
        events.k_complex_inputs(trace, ["W", "N2"])


def test_k_complex_events_threshold_and_window():
    table = events.k_complex_events(
        samples=[1280, 5760, 7744, 3872, 12160],
        probabilities=[0.9, 0.5, 0.49, 0.75, 0.6],
        amplitudes_uv=[80.0, 60.0, 100.0, 55.0, 70.0],
        n_epochs=3,
    )
    assert tuple(table.columns) == events.EVENT_COLUMNS
    assert table["type"].tolist() == ["k_complex"] * 4
    assert table["channel"].tolist() == ["C4"] * 4
    assert table["epoch"].tolist() == [0, 1, 1, 2]
    assert table["peak_s"].tolist() == [10.0, 15.0, 0.25, 35.0]
    assert table["start_s"].tolist() == [9.5, 14.5, -0.25, 34.5]
    assert table["end_s"].tolist() == [10.5, 15.5, 0.75, 35.5]
    assert table["amplitude_uv"].tolist() == [80.0, 60.0, 55.0, 70.0]
    assert table["probability"].tolist() == [0.9, 0.5, 0.75, 0.6]


def test_detect_k_complexes_exchanges_data_with_the_detector(tmp_path):
    repository = tmp_path / "detector"
    (repository / "KC_algorithm").mkdir(parents=True)
    (repository / "KC_algorithm" / "__init__.py").write_text("", encoding="utf-8")
    (repository / "KC_algorithm" / "model.py").write_text(STAND_IN_DETECTOR, encoding="utf-8")
    (repository / "mne.py").write_text(STAND_IN_MNE, encoding="utf-8")
    (repository / "torch.py").write_text(STAND_IN_TORCH, encoding="utf-8")

    stages = ["W", "N2", "N2", "N3", "N1", "N2", "N3"]
    trace = np.zeros(len(stages) * 3000)
    trace[1200::3000] = -80.0
    table = events.detect_k_complexes({"C4": trace}, stages, sys.executable, repository)

    # The stand-in resampler spreads each deflection over three samples at 128 Hz
    # (-17.5, -80, -17.5 uV), which lowers the mean of the 3840-sample epoch.
    assert table["epoch"].tolist() == [1, 3, 6]
    assert table["type"].tolist() == ["k_complex"] * 3
    assert table["peak_s"].tolist() == [12.0, 12.0, 12.0]
    assert table["start_s"].tolist() == [11.5, 11.5, 11.5]
    assert table["end_s"].tolist() == [12.5, 12.5, 12.5]
    assert table["amplitude_uv"].tolist() == pytest.approx([80.0 - 115.0 / 3840] * 3)
    assert table["probability"].tolist() == [0.9, 0.9, 0.9]


def test_detector_program_is_valid_for_python_3_7():
    ast.parse(events._KC_RUNNER, feature_version=(3, 7))


def test_detect_k_complexes_reports_detector_failures(tmp_path):
    stages = ["N2"] * 5
    with pytest.raises(RuntimeError, match="K-complex detector exited"):
        events.detect_k_complexes({"C4": np.zeros(15000)}, stages, sys.executable, tmp_path / "missing")


def test_detect_k_complexes_needs_the_channel_and_scored_epochs():
    stages = ["N2", "N2", "N3", "N3", "W", "R"]
    trace = np.zeros(len(stages) * 3000)
    assert len(events.detect_k_complexes({"C4": trace}, stages, "unused", "unused")) == 0
    assert len(events.detect_k_complexes({"F4": trace}, ["N2"] * 6, "unused", "unused")) == 0


def _table(rows):
    return pd.DataFrame(rows, columns=list(events.EVENT_COLUMNS)).astype({"epoch": "int64"})


def test_detect_recording_orders_events_and_runs_the_configured_detector(monkeypatch):
    slow_waves = _table(
        [
            (1, "slow_wave", "F4", 3.0, 4.0, 90.0, np.nan, np.nan),
            (0, "slow_wave", "C4", 5.0, 6.0, 80.0, np.nan, np.nan),
        ]
    )
    rems = _table([(0, "rem", "LOC/ROC", 2.0, 2.5, 70.0, np.nan, np.nan)])
    k_complexes = _table([(0, "k_complex", "C4", 2.0, 3.0, 60.0, 2.5, 0.8)])
    monkeypatch.setattr(events, "detect_slow_waves", lambda traces: slow_waves)
    monkeypatch.setattr(events, "detect_rems", lambda traces: rems)
    monkeypatch.setattr(events, "detect_k_complexes", lambda traces, stages, python, repository: k_complexes)

    table = events.detect_recording({}, stages=["N2"])
    assert table["type"].tolist() == ["rem", "slow_wave", "slow_wave"]
    assert table["channel"].tolist() == ["LOC/ROC", "C4", "F4"]
    assert table["epoch"].tolist() == [0, 0, 1]

    table = events.detect_recording({}, ["N2"], detector_python="python", detector_repo="detector")
    assert table["type"].tolist() == ["k_complex", "rem", "slow_wave", "slow_wave"]
    assert table["probability"].tolist()[0] == 0.8

    table = events.detect_recording({}, None, detector_python="python", detector_repo="detector")
    assert "k_complex" not in set(table["type"])


def test_event_tables_round_trip_through_parquet(tmp_path):
    no_rems = events.select_rems(pd.DataFrame({"Start": [], "Peak": [], "End": []}), np.zeros(1), np.zeros(1))
    table = pd.concat(
        [
            events.k_complex_events([1280], [0.9], [80.0], n_epochs=2),
            events.assign_epochs(no_rems, "start_s", n_epochs=2),
        ],
        ignore_index=True,
    )
    path = events.events_path(tmp_path, "rec")
    events.save_events(table, path)
    assert path == tmp_path / "events" / "rec.parquet"

    stored = pd.read_parquet(path)
    assert tuple(stored.columns) == events.EVENT_COLUMNS
    assert stored["epoch"].dtype == np.int64
    assert stored.loc[0, ["epoch", "type", "channel"]].tolist() == [0, "k_complex", "C4"]
    assert stored.loc[0, ["start_s", "end_s", "amplitude_uv", "peak_s", "probability"]].tolist() == [
        9.5, 10.5, 80.0, 10.0, 0.9,
    ]


def test_recording_without_events_is_stored_as_an_empty_table(tmp_path, monkeypatch):
    no_slow_waves = events.assign_epochs(events.select_slow_waves(_candidates([]), {}, {}), "start_s", 2)
    no_rems = events.assign_epochs(
        events.select_rems(pd.DataFrame({"Start": [], "Peak": [], "End": []}), np.zeros(1), np.zeros(1)),
        "start_s",
        n_epochs=2,
    )
    monkeypatch.setattr(events, "detect_slow_waves", lambda traces: no_slow_waves)
    monkeypatch.setattr(events, "detect_rems", lambda traces: no_rems)

    path = events.events_path(tmp_path, "rec")
    events.save_events(events.detect_recording({}), path)
    stored = pq.read_table(path)
    assert stored.num_rows == 0
    assert stored.schema.names == events.EVENT_SCHEMA.names
    assert stored.schema.types == events.EVENT_SCHEMA.types


def test_load_signals_reads_traces_and_optional_stages(tmp_path):
    signals = np.ones((2, 2, 3000), dtype=np.float32)
    np.savez(tmp_path / "annotated.npz", signals=signals, channels=np.array(["C4", "LOC"]),
             stages=np.array(["N2", "U"]))
    np.savez(tmp_path / "unannotated.npz", signals=signals, channels=np.array(["C4", "LOC"]))

    traces, stages = events.load_signals(tmp_path / "annotated.npz")
    assert list(traces) == ["C4", "LOC"] and traces["C4"].shape == (6000,)
    assert stages == ["N2", "U"]
    assert events.load_signals(tmp_path / "unannotated.npz")[1] is None


def test_detect_events_validates_its_arguments(tmp_path):
    with pytest.raises(ValueError):
        events.detect_events(tmp_path, detector_python=sys.executable)
    with pytest.raises(FileNotFoundError):
        events.detect_events(tmp_path)


def test_detect_events_names_the_recording_that_fails(tmp_path):
    (tmp_path / "signals").mkdir()
    np.savez(tmp_path / "signals" / "rec.npz", channels=np.array(["C4"]))
    with pytest.raises(RuntimeError, match="'rec'"):
        events.detect_events(tmp_path, num_processes=1)


def test_detect_events_finds_slow_waves_in_a_synthetic_recording(tmp_path):
    pytest.importorskip("yasa")
    rng = np.random.default_rng(0)
    time = np.arange(4 * 3000) / 100
    signals = rng.normal(0.0, 2.0, size=(6, time.size))
    signals[:2] += 60.0 * np.sin(2 * np.pi * time)
    signals = signals.reshape(6, 4, 3000).transpose(1, 0, 2).astype(np.float32)
    (tmp_path / "signals").mkdir()
    np.savez(
        tmp_path / "signals" / "rec.npz",
        signals=signals,
        channels=np.array(["F4", "C4", "O2", "LOC", "ROC", "Chin"]),
        stages=np.array(["N3"] * 4),
    )

    (path,) = events.detect_events(tmp_path, num_processes=1)
    table = pd.read_parquet(path)
    slow_waves = table[table["type"] == "slow_wave"]

    assert tuple(table.columns) == events.EVENT_COLUMNS
    assert set(slow_waves["channel"]) == {"F4", "C4"}
    assert slow_waves["epoch"].between(0, 3).all()
    assert slow_waves["start_s"].between(0, 30, inclusive="left").all()
    assert slow_waves["amplitude_uv"].between(100, 140).all()
    assert (slow_waves["end_s"] - slow_waves["start_s"]).between(0.5, 2.0).all()
