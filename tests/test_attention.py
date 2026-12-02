import argparse
import csv
import json

import numpy as np
import pandas as pd
import pytest

from sleepvlm.analysis import attention
from sleepvlm.data.dataset import staging_target

STAGE_OF_EPOCH = {1: "W", 2: "N1", 3: "N2", 4: "N3", 5: "R"}
# Grid row that receives the attention of each phrase in the synthetic data.
FEATURE_ROW = {
    "alpha": 3, "vertex": 1, "spindle": 2, "k_complex": 0, "slow_wave": 0,
    "lamf": 2, "blink": 4, "rem": 5, "sem": 5, "chin": 7,
}
STAGE_ROW = {"W": 3, "N1": 2, "N2": 1, "N3": 0, "R": 5}
N_RECORDINGS = 6
EVENT_COLUMNS = [
    "dataset", "recording", "epoch", "type", "channel", "start_s", "end_s", "amplitude_uv", "peak_s",
]


def _map(row: int, column: int, share: float) -> np.ndarray:
    """Attention map with `share` of its mass in one grid cell and the rest in the last cell."""
    grid = np.zeros((attention.GRID_ROWS, attention.GRID_COLUMNS))
    grid[row, column] += share
    grid[-1, -1] += 1 - share
    return 0.01 * grid.reshape(-1)


def _synthetic():
    """Two test sets of six recordings with five epochs; every epoch holds every phrase.

    In recording j a phrase puts the share q of its attention on its own grid row and the
    rest on the last row; q rises with j and differs between the test sets. The attention
    lies in column 2 * epoch, where the largest events of the epoch are placed.
    """
    width = attention.COLUMN_SECONDS
    phrases, maps, image_mass, events = [], [], [], []
    for dataset, shift in (("A", 0.0), ("B", 0.02)):
        for j in range(N_RECORDINGS):
            recording, q = f"r{j}", 0.5 + shift + 0.05 * j
            for epoch, stage in STAGE_OF_EPOCH.items():
                column = 2 * epoch
                start = column * width
                preceding = 0.5 + shift / 2 + 0.02 * j
                located = [(f"feature:{key}", row, (0.2, 0.5, 0.3)) for key, row in FEATURE_ROW.items()]
                located.append((f"stage:{stage}", STAGE_ROW[stage], (0.2, 0.5, 0.3)))
                located.append(("adjacent:preceding", 6, (preceding, 0.3, 0.7 - preceding)))
                located.append(("adjacent:subsequent", 6, (0.1, 0.3, 0.6)))
                for phrase, row, mass in located:
                    phrases.append((dataset, recording, epoch, phrase))
                    maps.append(_map(row, column, q))
                    image_mass.append(mass)

                # The largest slow wave and REM cover the fraction q of the column, smaller ones all of it.
                epoch_events = [
                    ("slow_wave", "F4", start, start + q * width, 100.0, np.nan),
                    ("slow_wave", "C4", start, start + width, 80.0, np.nan),
                ]
                if not (dataset == "B" and j == 5 and epoch > 1):
                    epoch_events.append(("rem", "LOC/ROC", start, start + q * width, 90.0, np.nan))
                    epoch_events.append(("rem", "LOC/ROC", start, start + width, 60.0, np.nan))
                # The window of the largest K complex overlaps the column by 0.8 + shift / 2 + 0.03 j s.
                peak = start + 0.3 + shift / 2 + 0.03 * j
                epoch_events.append(("k_complex", "C4", peak - 0.5, peak + 0.5, 70.0, peak))
                epoch_events.append(("k_complex", "C4", start + 0.4, start + 1.4, 30.0, start + 0.9))
                events.extend((dataset, recording, epoch, *event) for event in epoch_events)
    return (
        pd.DataFrame(phrases, columns=["dataset", "recording", "epoch", "phrase"]),
        np.array(maps, dtype=np.float32),
        np.array(image_mass, dtype=np.float32),
        pd.DataFrame(events, columns=EVENT_COLUMNS),
    )


def _output(rationale: str, stage: str = "N2") -> str:
    return "```json\n" + staging_target(stage, ["N2.1"], rationale) + "\n```"


def _save(attention_dir, phrases, maps, image_mass):
    for (dataset, recording), group in phrases.groupby(["dataset", "recording"]):
        table = group.assign(id=group["recording"] + "#" + group["epoch"].astype(str), n_tokens=2)
        attention.save_attention(
            attention.attention_path(attention_dir, dataset, recording),
            table[list(attention.PHRASE_COLUMNS)].to_dict("records"),
            maps[group.index],
            image_mass[group.index],
            sorted(set(group["epoch"])),
        )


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


def test_features_and_relevant_channels():
    assert list(attention.FEATURES) == [
        "alpha", "vertex", "spindle", "k_complex", "slow_wave", "lamf", "blink", "rem", "sem", "chin",
    ]
    assert attention.FEATURES["lamf"].channels == ("F4", "C4", "O2")
    assert attention.FEATURES["k_complex"].name == "K complexes"
    assert attention.STAGE_CHANNELS["R"] == ("LOC", "ROC", "Chin")
    assert set(attention.TEMPORAL_CHANNELS) <= set(attention.FEATURES)


@pytest.mark.parametrize(
    "text, key",
    [
        ("A posterior dominant rhythm is seen.", "alpha"),
        ("Alpha rhythm fills the epoch.", "alpha"),
        ("A vertex wave occurs at 4 s.", "vertex"),
        ("Vertex sharp waves and V-waves recur.", "vertex"),
        ("One spindle follows.", "spindle"),
        ("Sleep spindles follow.", "spindle"),
        ("A K complex is visible.", "k_complex"),
        ("K-complexes are visible.", "k_complex"),
        ("Slow-wave activity dominates.", "slow_wave"),
        ("Slow waves dominate.", "slow_wave"),
        ("Low-amplitude, mixed-frequency (LAMF) activity persists.", "lamf"),
        ("Low amplitude mixed frequency EEG persists.", "lamf"),
        ("LAMF activity persists.", "lamf"),
        ("Theta waves persist.", "lamf"),
        ("Eye blinks recur.", "blink"),
        ("A blink occurs.", "blink"),
        ("Rapid eye movements (REMs) cluster.", "rem"),
        ("REMs cluster.", "rem"),
        ("A slow eye movement drifts.", "sem"),
        ("SEMs drift.", "sem"),
        ("Chin EMG tone is low.", "chin"),
        ("Muscle tone is low.", "chin"),
    ],
)
def test_feature_patterns_match_variants(text, key):
    spans = attention.affirmed_features(text)
    assert list(spans) == [key]
    start, end = spans[key]
    assert attention.FEATURES[key].pattern.fullmatch(text[start:end])


def test_first_affirmative_mention_is_returned():
    text = "No K complexes occur before 10 s. A K complex appears at 12 s, and another K complex at 20 s."
    start, end = attention.affirmed_features(text)["k_complex"]
    assert text[start:end] == "K complex"
    assert start == text.index("A K complex") + 2


def test_negation_cue_before_a_mention_applies_within_the_clause():
    assert attention.affirmed_features("There are no sleep spindles or K complexes.") == {}
    assert attention.affirmed_features("The absence of alpha rhythm rules out wakefulness.") == {}
    spans = attention.affirmed_features("There are no sleep spindles, but K complexes are present.")
    assert list(spans) == ["k_complex"]
    spans = attention.affirmed_features("No arousal is seen. Sleep spindles recur.")
    assert list(spans) == ["spindle"]


def test_negation_cue_after_a_mention_applies_up_to_the_next_punctuation():
    assert attention.affirmed_features("Sleep spindles are absent.") == {}
    assert attention.affirmed_features("Slow waves (>75 uV) are not present.") == {}
    assert list(attention.affirmed_features("Sleep spindles recur, not just once.")) == ["spindle"]
    distant = "Sleep spindles recur over the central derivation during the whole epoch and are not artifacts."
    assert list(attention.affirmed_features(distant)) == ["spindle"]


def test_adjacent_references():
    text = "The next epoch shows spindles, as did the previous epoch and epoch N-1."
    spans = attention.adjacent_references(text)
    assert text[slice(*spans["preceding"])] == "previous epoch"
    assert text[slice(*spans["subsequent"])] == "next epoch"
    for dash in ("-", chr(0x2011), chr(0x2013), chr(0x2212)):
        assert list(attention.adjacent_references(f"Epoch N{dash}1 is similar.")) == ["preceding"]
    assert list(attention.adjacent_references("N+1 continues the pattern.")) == ["subsequent"]
    assert attention.adjacent_references("The target epoch stands alone.") == {}


def test_locate_phrases_returns_spans_in_the_output():
    rationale = "The preceding epoch is N2. No K complexes occur, but sleep spindles recur at 4 s."
    output = _output(rationale, stage="N2")
    spans = attention.locate_phrases(output)
    assert {name: output[start:end] for name, (start, end) in spans.items()} == {
        "feature:spindle": "sleep spindles",
        "adjacent:preceding": "preceding epoch",
        "stage:N2": "N2",
    }
    assert output[spans["stage:N2"][0] - 16 : spans["stage:N2"][0]] == '"sleep_stage": "'
    start, end = attention.rationale_span(output)
    assert output[start:end] == rationale


def test_locate_phrases_without_rationale_or_stage():
    assert attention.rationale_span('{"sleep_stage": "W"}') is None
    reordered = '{"sleep_stage": "N2", "reasoning_text": "Sleep spindles recur."}'
    assert list(attention.locate_phrases(reordered)) == ["feature:spindle", "stage:N2"]
    assert list(attention.locate_phrases('{"applicable_rules": ["W.1"], "sleep_stage": "W"}')) == ["stage:W"]
    assert attention.locate_phrases("Sleep spindles recur.") == {}


def test_phrase_tokens_overlap_the_span():
    offsets = [(0, 3), (3, 4), (4, 9), (9, 10), (10, 14)]
    assert attention.phrase_tokens(offsets, (4, 9)) == [2]
    assert attention.phrase_tokens(offsets, (2, 5)) == [0, 1, 2]
    assert attention.phrase_tokens(offsets, (14, 20)) == []


def test_grid_rows_are_divided_among_channel_bands_by_overlap():
    weights = attention.ROW_TO_CHANNEL
    assert weights.shape == (8, 6)
    assert weights.sum(axis=1) == pytest.approx(np.ones(8))
    assert weights.sum(axis=0) == pytest.approx(np.full(6, 8 / 6))
    assert weights[0] == pytest.approx([1, 0, 0, 0, 0, 0])
    assert weights[1] == pytest.approx([1 / 3, 2 / 3, 0, 0, 0, 0])
    assert weights[6] == pytest.approx([0, 0, 0, 0, 2 / 3, 1 / 3])


def test_channel_and_column_shares():
    maps = np.stack([_map(1, 4, 1.0), _map(5, 0, 0.25)])
    shares = attention.channel_shares(maps)
    assert shares[0] == pytest.approx([1 / 3, 2 / 3, 0, 0, 0, 0])
    assert shares[1] == pytest.approx([0, 0, 0, 0.25 / 3, 0.5 / 3, 0.75])
    columns = attention.column_shares(maps, ("F4", "C4"))
    assert columns.shape == (2, 16)
    assert columns[0, 4] == pytest.approx(1.0)
    assert columns[1].sum() == 0.0
    assert attention.column_shares(maps[1:], ("LOC", "ROC"))[0, 0] == pytest.approx(1.0)


def test_shares_sum_to_one():
    maps = np.random.default_rng(0).random((7, attention.N_IMAGE_TOKENS)).astype(np.float32)
    assert attention.channel_shares(maps).sum(axis=1) == pytest.approx(np.ones(7))
    assert attention.column_shares(maps, ("LOC", "ROC")).sum(axis=1) == pytest.approx(np.ones(7))
    empty = np.zeros((1, attention.N_IMAGE_TOKENS), dtype=np.float32)
    assert attention.channel_shares(empty).sum() == 0.0


def test_window_weights_are_column_overlap_fractions():
    assert attention.COLUMN_SECONDS == 1.875
    weights = attention.window_weights(1.0, 3.0)
    assert weights[:3] == pytest.approx([0.875 / 1.875, 1.125 / 1.875, 0.0])
    assert weights.sum() * attention.COLUMN_SECONDS == pytest.approx(2.0)
    edge = attention.window_weights(np.array([-0.3, 29.5]), np.array([0.7, 30.5]))
    assert edge.shape == (2, 16)
    assert edge[0, 0] == pytest.approx(0.7 / 1.875)
    assert edge[1, 15] == pytest.approx(0.5 / 1.875)


def test_described_windows_take_the_largest_event():
    events = pd.DataFrame(
        [
            ("A", "r0", 3, "slow_wave", "F4", 2.0, 3.0, 90.0, np.nan),
            ("A", "r0", 3, "slow_wave", "C4", 29.2, 30.6, 120.0, np.nan),
            ("A", "r0", 3, "rem", "LOC/ROC", 5.0, 5.8, 60.0, np.nan),
            ("A", "r0", 3, "k_complex", "C4", 0.6, 1.6, 40.0, 1.1),
            ("A", "r0", 3, "k_complex", "C4", -0.3, 0.7, 75.0, 0.2),
            ("A", "r0", 4, "slow_wave", "F4", 7.0, 8.5, 80.0, np.nan),
        ],
        columns=EVENT_COLUMNS,
    )
    windows = attention.described_windows(events).set_index(["epoch", "type"])
    assert len(windows) == 4
    assert tuple(windows.loc[(3, "slow_wave"), ["start_s", "end_s"]]) == (29.2, 30.0)
    assert tuple(windows.loc[(3, "rem"), ["start_s", "end_s"]]) == (5.0, 5.8)
    assert tuple(windows.loc[(3, "k_complex"), ["start_s", "end_s"]]) == pytest.approx((-0.3, 0.7))
    assert tuple(windows.loc[(4, "slow_wave"), ["start_s", "end_s"]]) == (7.0, 8.5)


def test_described_windows_skip_events_without_amplitude():
    events = pd.DataFrame(
        [
            ("A", "r0", 3, "slow_wave", "F4", 2.0, 3.0, np.nan, np.nan),
            ("A", "r0", 3, "slow_wave", "C4", 4.0, 5.0, 80.0, np.nan),
            ("A", "r0", 4, "rem", "LOC/ROC", 6.0, 6.5, np.nan, np.nan),
        ],
        columns=EVENT_COLUMNS,
    )
    windows = attention.described_windows(events)
    assert windows[["epoch", "type", "start_s", "end_s"]].values.tolist() == [[3, "slow_wave", 4.0, 5.0]]
    assert len(attention.described_windows(events.iloc[:0])) == 0


def test_random_partners_form_a_cycle_within_each_recording():
    recordings = np.array([0, 0, 0, 1, 2, 2, 0])
    partners = attention.random_partners(recordings, np.random.default_rng(42))

    rng = np.random.default_rng(42)
    expected = np.full(len(recordings), -1)
    for members in (np.array([0, 1, 2, 6]), np.array([4, 5])):
        cycle = rng.permutation(members)
        expected[cycle] = np.roll(cycle, 1)
    assert partners.tolist() == expected.tolist()
    assert partners[3] == -1
    paired = partners >= 0
    assert (recordings[partners[paired]] == recordings[paired]).all()
    assert (partners[paired] != np.flatnonzero(paired)).all()
    assert sorted(partners[paired]) == np.flatnonzero(paired).tolist()


def test_window_contrast_reads_the_window_of_the_partner():
    # Two phrases of one recording divide their attention between columns 0 and 4. The first
    # window covers column 0, the second one half of column 4. A third phrase has no partner.
    width = attention.COLUMN_SECONDS
    columns = np.zeros((3, attention.GRID_COLUMNS))
    columns[0, [0, 4]] = (0.75, 0.25)
    columns[1, [0, 4]] = (0.4, 0.6)
    columns[2, 0] = 1.0
    described = attention.DescribedWaveforms(
        rows=np.array([5, 9, 11]),
        columns=columns,
        start_s=np.array([0.0, 4 * width, 0.0]),
        end_s=np.array([width, 4.5 * width, width]),
    )
    partners = attention.random_partners(np.array([0, 0, 1]), np.random.default_rng(0))
    assert partners.tolist() == [1, 0, -1]
    contrast = attention.window_contrast(described, partners)
    assert contrast.target_rows.tolist() == contrast.control_rows.tolist() == [5, 9]
    assert contrast.target == pytest.approx([0.75, 0.3])
    assert contrast.control == pytest.approx([0.125, 0.4])


def test_attention_statistics_cover_twenty_comparisons():
    results = attention.attention_statistics(*_synthetic())
    expected_names = (
        [f"feature:{key}" for key in attention.FEATURES]
        + [f"stage:{stage}" for stage in ("W", "N1", "N2", "N3", "R")]
        + ["temporal:k_complex", "temporal:slow_wave", "temporal:rem"]
        + ["adjacent:preceding", "adjacent:subsequent"]
    )
    assert list(results["test_sets"]) == ["A", "B"]
    for comparisons in (*results["test_sets"].values(), results["overall"]):
        assert list(comparisons) == expected_names

    first = results["test_sets"]["A"]
    mean_q = 0.625
    expected = {
        # K complexes are scored on F4; vertex waves, one of seven control features, leave a third there.
        "feature:k_complex": (mean_q, mean_q / 21),
        "feature:spindle": (2 * mean_q / 3, 0.0),
        "feature:chin": (1.0, 1 - mean_q),
        "stage:N3": (mean_q, 0.0),
        "stage:R": (1.0, 1 - mean_q),
        "temporal:slow_wave": (mean_q, 0.0),
        "temporal:rem": (mean_q, 0.0),
        "temporal:k_complex": (0.875 / attention.COLUMN_SECONDS, 0.0),
        "adjacent:preceding": (0.55, 0.1),
        "adjacent:subsequent": (0.6, 0.15),
    }
    for name, (target, control) in expected.items():
        entry = first[name]
        assert entry["n_recordings"] == N_RECORDINGS
        assert entry["target"] == pytest.approx(target, rel=1e-6)
        assert entry["control"] == pytest.approx(control, rel=1e-6, abs=1e-9)
        assert entry["difference"] == pytest.approx(target - control, rel=1e-6)
    for entry in first.values():
        assert entry["p_value"] == pytest.approx(1 / 2**N_RECORDINGS)
        assert entry["p_holm"] == pytest.approx(20 / 2**N_RECORDINGS)
        assert entry["cliffs_delta"] == pytest.approx(1.0)

    # One recording of the second test set has a single REM phrase with an event and drops out.
    assert results["test_sets"]["B"]["temporal:rem"]["n_recordings"] == N_RECORDINGS - 1
    assert results["test_sets"]["B"]["temporal:rem"]["p_value"] == pytest.approx(1 / 2**5)
    assert results["test_sets"]["B"]["temporal:slow_wave"]["n_recordings"] == N_RECORDINGS

    overall = results["overall"]["feature:k_complex"]
    assert overall["n_recordings"] == 2 * N_RECORDINGS
    assert overall["target"] == pytest.approx(mean_q + 0.01, rel=1e-6)
    assert overall["p_value"] == pytest.approx(1 / 2**12)
    assert overall["p_holm"] == pytest.approx(20 / 2**12)
    assert overall["cliffs_delta_range"] == pytest.approx([1.0, 1.0])
    assert overall["max_p_holm"] == pytest.approx(20 / 2**N_RECORDINGS)


def test_curves_are_aligned_to_the_window_midpoint():
    curves = attention.attention_statistics(*_synthetic(), n_resamples=50)["curves"]
    assert list(curves) == ["k_complex", "slow_wave", "rem"]
    for feature, n_phrases in (("k_complex", 60), ("slow_wave", 60), ("rem", 55)):
        curve = curves[feature]
        assert curve["bin_start_s"] == [float(start) for start in range(-15, 15)]
        assert (curve["n_phrases"], curve["n_recordings"]) == (n_phrases, n_phrases // 5)
        center = curve["bin_start_s"].index(0.0)
        # All attention on the channels of the feature lies in the column of the described window.
        assert curve["described"][center] == pytest.approx(16.0)
        assert curve["described_ci95"][center] == pytest.approx([16.0, 16.0])
        assert curve["control"][center] == pytest.approx(0.0)
        assert curve["described"][center - 2] == pytest.approx(0.0)


def test_control_curve_is_aligned_to_the_partner_midpoint():
    # One phrase attends to column 0 and one to column 8; each window is centered on that column.
    columns = np.zeros((2, attention.GRID_COLUMNS))
    columns[0, 0] = columns[1, 8] = 1.0
    centers = attention.COLUMN_CENTERS_S[[0, 8]]
    described = attention.DescribedWaveforms(
        rows=np.array([0, 1]), columns=columns, start_s=centers - 0.5, end_s=centers + 0.5
    )
    curve = attention.window_curves(described, np.array([1, 0]), np.array([0, 0]), n_resamples=20)
    first, center = curve["bin_start_s"].index(-15.0), curve["bin_start_s"].index(0.0)
    assert curve["described"][center] == pytest.approx(16.0)
    assert curve["described"][first] == pytest.approx(0.0)
    # Seen from the midpoint of the other window, column 0 lies 15 s earlier and column 8 15 s later.
    assert curve["control"][first] == pytest.approx(16.0)
    assert curve["control"][center] == pytest.approx(0.0)


def test_curve_bins_without_columns_are_empty():
    # Two phrases with uniform attention and a window centered on the first column: the column
    # centers lie 0, 1.875, 3.75, ... seconds after the midpoint.
    described = attention.DescribedWaveforms(
        rows=np.array([0, 1]),
        columns=np.full((2, 16), 1 / 16),
        start_s=np.array([0.4375, 0.4375]),
        end_s=np.array([1.4375, 1.4375]),
    )
    curve = attention.window_curves(described, np.array([1, 0]), np.array([0, 0]), n_resamples=20)
    filled = {0.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0}
    for start, value, interval in zip(curve["bin_start_s"], curve["described"], curve["described_ci95"]):
        if start in filled:
            assert value == pytest.approx(1.0) and interval == pytest.approx([1.0, 1.0])
        else:
            assert value is None and interval is None
    assert curve["control"] == curve["described"]
    assert (curve["n_phrases"], curve["n_recordings"]) == (2, 1)


def test_temporal_pairing_is_seeded_per_feature():
    phrases, maps, image_mass, events = _synthetic()
    reference = attention.attention_statistics(phrases, maps, image_mass, events, n_resamples=10)
    without_k_complexes = events[events["type"] != "k_complex"]
    other = attention.attention_statistics(phrases, maps, image_mass, without_k_complexes, n_resamples=10)
    assert other["overall"]["temporal:k_complex"] == {"n_recordings": 0}
    for feature in ("slow_wave", "rem"):
        assert other["curves"][feature] == reference["curves"][feature]


def test_statistics_do_not_depend_on_the_row_order():
    phrases, maps, image_mass, events = _synthetic()
    order = np.random.default_rng(0).permutation(len(phrases))
    shuffled = (phrases.iloc[order].reset_index(drop=True), maps[order], image_mass[order])
    reference = attention.attention_statistics(phrases, maps, image_mass, events, n_resamples=10)
    results = attention.attention_statistics(*shuffled, events.iloc[::-1], n_resamples=10)
    _assert_close(results, reference)


def test_table_rows_and_csv(tmp_path):
    results = attention.attention_statistics(*_synthetic(), n_resamples=10)
    rows = attention.table_rows(results)
    assert len(rows) == 20
    row = rows[3]
    assert (row["comparison"], row["phrase"], row["region"]) == ("feature:k_complex", "K complexes", "F4")
    assert row["A_target"] == pytest.approx(62.5, rel=1e-6)
    assert row["overall_control"] == pytest.approx(100 * 0.635 / 21, rel=1e-6)
    assert (row["cliffs_delta"], row["cliffs_delta_min"], row["cliffs_delta_max"]) == pytest.approx((1, 1, 1))
    assert row["max_p_holm"] == pytest.approx(0.3125)
    assert rows[15]["region"] == "F4, C4 (waveform window)"
    assert rows[18]["phrase"] == "Preceding epoch"

    path = tmp_path / "tables" / "attention.csv"
    attention.write_table(path, rows)
    with open(path, encoding="utf-8", newline="") as handle:
        table = list(csv.DictReader(handle))
    assert len(table) == 20
    assert table[3]["A_target"] == "62.5"
    assert table[3]["cliffs_delta"] == "1.00"
    assert table[3]["max_p_holm"] == "0.312"


def test_untested_comparisons_leave_table_cells_empty():
    phrases, maps, image_mass, events = _synthetic()
    keep = (phrases["dataset"] == "A") & (phrases["recording"].isin(["r0", "r1", "r2"]))
    subset = (phrases[keep], maps[keep], image_mass[keep])
    results = attention.attention_statistics(*subset, events, n_resamples=10)
    assert results["overall"]["feature:alpha"] == {"n_recordings": 3}
    row = attention.table_rows(results)[0]
    assert row["overall_target"] is None and row["max_p_holm"] is None


def test_save_and_load_attention(tmp_path):
    phrases, maps, image_mass, _ = _synthetic()
    _save(tmp_path, phrases, maps, image_mass)
    assert (tmp_path / "A" / "r0.npz").exists() and (tmp_path / "A" / "r0.jsonl").exists()
    assert not list(tmp_path.glob("*/*.part"))
    loaded, loaded_maps, loaded_mass = attention.load_attention(tmp_path)
    assert list(loaded.columns) == list(attention.PHRASE_COLUMNS)
    assert loaded[["dataset", "recording", "epoch", "phrase"]].equals(phrases)
    assert loaded_maps.dtype == np.float32 and np.array_equal(loaded_maps, maps)
    assert np.array_equal(loaded_mass, image_mass)
    with pytest.raises(FileNotFoundError):
        attention.load_attention(tmp_path / "missing")


class _StubExtractor(attention.AttentionExtractor):
    """Extractor whose tokens are single characters and whose attention grows along the output."""

    def __init__(self, *args, **kwargs):
        pass

    def token_attention(self, output, images):
        positions = np.arange(len(output), dtype=np.float32)
        maps = np.outer(positions, np.ones(attention.N_IMAGE_TOKENS, dtype=np.float32))
        image_mass = np.stack([positions, 2 * positions, 3 * positions], axis=1)
        return maps, image_mass, [(index, index + 1) for index in range(len(output))]


def test_extract_averages_over_phrase_tokens():
    output = _output("Sleep spindles recur in the next epoch.", stage="N2")
    phrases, maps, image_mass = _StubExtractor().extract({"output": output, "images": ["a", "b", "c"]})
    spans = attention.locate_phrases(output)
    assert phrases == [(name, end - start) for name, (start, end) in spans.items()]
    assert [name for name, _ in phrases] == ["feature:spindle", "adjacent:subsequent", "stage:N2"]
    centers = [(start + end - 1) / 2 for start, end in spans.values()]
    assert maps.shape == (3, 128) and maps[:, 0] == pytest.approx(centers)
    assert image_mass == pytest.approx(np.outer(centers, [1, 2, 3]))
    empty = _StubExtractor().extract({"output": "no fields", "images": ["a", "b", "c"]})
    assert empty[0] == [] and empty[1].shape == (0, 128) and empty[2].shape == (0, 3)


def test_extract_attention_writes_one_file_pair_per_recording(tmp_path, monkeypatch):
    monkeypatch.setattr(attention, "AttentionExtractor", _StubExtractor)
    output = _output("Sleep spindles recur.", stage="N2")
    epochs = (("r1", 2, "N2"), ("r0", 7, "N2"), ("r0", 3, "N2"), ("r0", 5, None))
    records = [
        {"id": f"{recording}#{epoch}", "dataset": "A", "recording": recording, "epoch": epoch, "stage": "N2",
         "images": ["a", "b", "c"], "output": output, "pred_stage": pred_stage}
        for recording, epoch, pred_stage in epochs
    ]
    assert attention.extract_attention(records, "model", tmp_path) == 3
    loaded, maps, image_mass = attention.load_attention(tmp_path)
    assert loaded["id"].tolist() == ["r0#3", "r0#3", "r0#7", "r0#7", "r1#2", "r1#2"]
    assert loaded["phrase"].tolist() == ["feature:spindle", "stage:N2"] * 3
    assert loaded["n_tokens"].tolist() == [14, 2] * 3
    assert maps.shape == (6, 128) and image_mass.shape == (6, 3)
    assert attention.extract_attention(records, "model", tmp_path) == 0


def test_extract_attention_completes_partly_extracted_recordings(tmp_path, monkeypatch):
    monkeypatch.setattr(attention, "AttentionExtractor", _StubExtractor)
    output = _output("Sleep spindles recur.", stage="N2")
    records = [
        {"id": f"r0#{epoch}", "dataset": "A", "recording": "r0", "epoch": epoch, "stage": "N2",
         "images": ["a", "b", "c"], "output": output, "pred_stage": "N2"}
        for epoch in (4, 5, 6)
    ]
    path = attention.attention_path(tmp_path, "A", "r0")
    assert attention.stored_epochs(path) == set()
    assert attention.extract_attention(records[:2], "model", tmp_path) == 2
    assert attention.stored_epochs(path) == {4, 5}
    assert attention.extract_attention(records[:1], "model", tmp_path) == 0
    assert attention.extract_attention(records, "model", tmp_path) == 3
    assert attention.stored_epochs(path) == {4, 5, 6}
    loaded, maps, _ = attention.load_attention(tmp_path)
    assert loaded["epoch"].tolist() == [4, 4, 5, 5, 6, 6] and len(maps) == 6


def _parse(config: dict, *arguments: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    attention.register(parser.add_subparsers(dest="analysis"), config)
    return parser.parse_args(["attention", *arguments])


def test_cli_defaults_come_from_the_configuration():
    args = _parse({"model_path": "models/m", "seed": 7}, "extract", "--attention_dir", "out")
    assert (args.step, args.model_path, args.seed, args.prompt) == ("extract", "models/m", 7, "sft_fine")
    assert args.n_resamples == attention.N_RESAMPLES and args.data_root == "data"
    with pytest.raises(SystemExit):
        _parse({}, "plot", "--attention_dir", "out")
    with pytest.raises(SystemExit):
        args.run(args)


def test_cli_statistics_from_files(tmp_path, capsys):
    phrases, maps, image_mass, events = _synthetic()
    attention_dir, data_root = tmp_path / "attention", tmp_path / "data"
    _save(attention_dir, phrases, maps, image_mass)
    for (dataset, recording), group in events.groupby(["dataset", "recording"]):
        path = data_root / dataset / "events" / f"{recording}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        group.drop(columns=["dataset", "recording"]).to_parquet(path, index=False)

    output, table = tmp_path / "out" / "attention.json", tmp_path / "out" / "attention.csv"
    config = {"data_root": str(data_root), "n_resamples": 10}
    files = ("--attention_dir", str(attention_dir), "--output", str(output), "--table", str(table))
    args = _parse(config, "stats", *files)
    args.run(args)
    results = json.loads(output.read_text(encoding="utf-8"))
    direct = attention.attention_statistics(phrases, maps, image_mass, events, n_resamples=10)
    assert results == json.loads(json.dumps(direct))
    assert len(table.read_text(encoding="utf-8").splitlines()) == 21
    printed = capsys.readouterr().out
    assert "Comparisons over 2 test set(s): A, B" in printed
    assert "temporal:k_complex" in printed


def test_phrase_channel_shares_average_within_then_across_recordings():
    names = np.array(["feature:alpha", "feature:alpha", "feature:alpha", "stage:W"], dtype=object)
    recordings = np.array([0, 0, 1, 1])
    shares = np.zeros((4, len(attention.CHANNELS)))
    f4, o2 = attention.CHANNELS.index("F4"), attention.CHANNELS.index("O2")
    shares[:, o2] = [1.0, 0.5, 0.0, 1.0]
    shares[:, f4] = 1.0 - shares[:, o2]

    matrix = attention.phrase_channel_shares(names, shares, recordings)
    assert list(matrix) == [
        *(f"feature:{key}" for key in attention.FEATURES),
        *(f"stage:{stage}" for stage in attention.STAGE_CHANNELS),
    ]
    assert matrix["feature:alpha"]["O2"] == pytest.approx((0.75 + 0.0) / 2)
    assert matrix["feature:alpha"]["F4"] == pytest.approx((0.25 + 1.0) / 2)
    assert matrix["stage:W"] == {channel: float(channel == "O2") for channel in attention.CHANNELS}
    assert matrix["feature:spindle"] is None and matrix["stage:N3"] is None


def test_statistics_hold_the_channel_shares_of_every_phrase():
    phrases, maps, image_mass, events = _synthetic()
    results = attention.attention_statistics(phrases, maps, image_mass, events, n_resamples=10)
    assert len(results["channel_shares"]) == 15
    for shares in results["channel_shares"].values():
        assert sum(shares.values()) == pytest.approx(1.0)


def test_cli_events_step_detects_every_dataset(tmp_path, monkeypatch):
    calls = []

    def detect(dataset_dir, detector_python=None, detector_repo=None, num_processes=8):
        calls.append((dataset_dir, detector_python, detector_repo, num_processes))
        return [dataset_dir / "events" / "r1.parquet"]

    monkeypatch.setattr(attention, "detect_events", detect)
    config = {"data_root": str(tmp_path), "kc_detector_python": "python3.7", "kc_detector_repo": "detector"}
    args = _parse(config, "events", "--datasets", "A", "B", "--num_processes", "2")
    args.run(args)
    assert calls == [(tmp_path / name, "python3.7", "detector", 2) for name in ("A", "B")]

    args = _parse({}, "events")
    with pytest.raises(SystemExit):
        args.run(args)
    args = _parse({}, "stats")
    with pytest.raises(SystemExit):
        args.run(args)
