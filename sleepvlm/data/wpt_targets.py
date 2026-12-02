"""Per-second band-power and amplitude targets for waveform-perceptual pre-training."""

from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import welch

from sleepvlm.data.filters import CHANNELS, EMG_CHANNELS, EPOCH_SECONDS, SAMPLE_RATE

BANDS = {
    "delta": (0.3, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}
EEG_EOG_CHANNELS = tuple(name for name in CHANNELS if name not in EMG_CHANNELS)

# Channel names as written in the pre-training prompt and target text.
DISPLAY_NAMES = {
    "F4": "F4-M1",
    "C4": "C4-M1",
    "O2": "O2-M1",
    "LOC": "LOC",
    "ROC": "ROC",
    "Chin": "Chin",
}

_POWER_FLOOR = 1e-12
_STORED_DECIMALS = 2


def _band_powers_db(window: np.ndarray) -> list[float]:
    """Welch band powers of a 1-s window, in dB."""
    n = len(window)
    freqs, psd = welch(window, fs=SAMPLE_RATE, nperseg=n, noverlap=n // 2, scaling="density")
    powers = []
    for low, high in BANDS.values():
        mask = (freqs >= low) & (freqs < high)
        power = float(trapezoid(psd[mask], freqs[mask])) if mask.any() else _POWER_FLOOR
        powers.append(10.0 * np.log10(power + _POWER_FLOOR))
    return powers


def epoch_targets(epoch: np.ndarray, channels: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Compute the per-second targets of one filtered epoch.

    Args:
        epoch: Signals of shape `(n_channels, 3000)` at 100 Hz, in microvolts.
        channels: Channel names in the row order of `epoch`.

    Returns:
        `(band_power, mav)`. `band_power` has shape `(5, 30, 4)`: EEG/EOG channel,
        second, and band (delta, theta, alpha, beta) in dB. `mav` has shape
        `(6, 30)`: the mean absolute value of every channel in microvolts. Rows of
        channels absent from `channels` are NaN.
    """
    band_power = np.full((len(EEG_EOG_CHANNELS), EPOCH_SECONDS, len(BANDS)), np.nan)
    mav = np.full((len(CHANNELS), EPOCH_SECONDS), np.nan)
    for row, name in enumerate(channels):
        windows = np.asarray(epoch[row], dtype=np.float64).reshape(EPOCH_SECONDS, SAMPLE_RATE)
        mav[CHANNELS.index(name)] = np.abs(windows).mean(axis=1)
        if name in EEG_EOG_CHANNELS:
            band_power[EEG_EOG_CHANNELS.index(name)] = [_band_powers_db(w) for w in windows]
    return np.round(band_power, _STORED_DECIMALS), np.round(mav, _STORED_DECIMALS)


def recording_targets(signals: np.ndarray, channels: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Stack `epoch_targets` over all epochs of a recording."""
    pairs = [epoch_targets(epoch, channels) for epoch in signals]
    return np.stack([pair[0] for pair in pairs]), np.stack([pair[1] for pair in pairs])


def format_readout(band_power: np.ndarray, mav: np.ndarray) -> str:
    """Format one epoch's targets as the JSON text the model is trained to generate."""
    lines = []
    for index, name in enumerate(CHANNELS):
        if np.isnan(mav[index]).any():
            continue
        if name in EEG_EOG_CHANNELS:
            rows = np.column_stack([band_power[EEG_EOG_CHANNELS.index(name)], mav[index]])
        else:
            rows = mav[index][:, None]
        cells = ", ".join("[" + ",".join(f"{value:.1f}" for value in row) + "]" for row in rows)
        lines.append(f'  "{DISPLAY_NAMES[name]}": [{cells}]')
    return "{\n" + ",\n".join(lines) + "\n}"
