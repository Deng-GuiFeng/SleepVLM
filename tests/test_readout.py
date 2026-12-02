import numpy as np
import pytest

from sleepvlm.analysis.readout import is_valid_readout, parse_readout, readable_seconds, readout_statistics
from sleepvlm.data.wpt_targets import format_readout


def _targets(n=4, seed=0):
    rng = np.random.default_rng(seed)
    band_power = np.round(rng.normal(10, 5, (n, 5, 30, 4)), 2)
    mav = np.round(np.abs(rng.normal(8, 3, (n, 6, 30))) + 0.5, 2)
    return band_power, mav


def test_round_trip_of_a_formatted_readout():
    band_power, mav = _targets(1)
    parsed_power, parsed_mav, complete = parse_readout(format_readout(band_power[0], mav[0]))
    assert complete and is_valid_readout(parsed_power, parsed_mav, complete)
    assert np.abs(parsed_power - band_power[0]).max() <= 0.05 + 1e-9
    assert np.abs(parsed_mav - mav[0]).max() <= 0.05 + 1e-9


def test_non_breaking_hyphen_keys_are_accepted():
    band_power, mav = _targets(1)
    text = format_readout(band_power[0], mav[0]).replace("-M1", "‑M1")
    assert parse_readout(text)[2]


def test_incomplete_and_constant_readouts_are_invalid():
    band_power, mav = _targets(1)
    text = format_readout(band_power[0], mav[0])
    truncated = text[: text.index('"ROC"')]
    assert not parse_readout(truncated)[2]

    constant = format_readout(np.zeros((5, 30, 4)), np.zeros((6, 30)))
    parsed = parse_readout(constant)
    assert parsed[2] and not is_valid_readout(*parsed)
    assert not is_valid_readout(*parse_readout("The image shows a waveform."))


def test_readable_seconds():
    band_power, mav = _targets(2)
    band_power[0, 0, 0, 1] = -120.0
    mav[0, 1, 0] = 60.0
    mav[1, 5, 3] = 0.0
    mav[1, 5, 4] = 45.0
    eeg_eog, chin = readable_seconds(band_power, mav)
    assert not eeg_eog[0, 0, 0] and not eeg_eog[0, 1, 0] and eeg_eog[0, 2, 0]
    assert not chin[1, 3] and not chin[1, 4] and chin[1, 5]


def test_statistics_use_valid_readouts_only():
    band_power, mav = _targets(4)
    outputs = [format_readout(band_power[i], mav[i]) for i in range(3)] + ["no readout"]
    statistics = readout_statistics(outputs, band_power, mav)
    assert statistics["valid_rate"] == pytest.approx(0.75)
    assert statistics["delta"]["n"] == 3 * 5 * 30
    assert statistics["chin_mav"]["n"] == 3 * 30
    assert statistics["delta"]["mae"] <= 0.05 and statistics["delta"]["pearson_r"] > 0.999
    assert statistics["delta"]["target_sd"] == pytest.approx(band_power[..., 0].std())
