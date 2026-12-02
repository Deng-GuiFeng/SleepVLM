"""Signal filtering, resampling, and epoch segmentation for the six PSG channels."""

from __future__ import annotations

import numpy as np
from scipy import signal

CHANNELS = ("F4", "C4", "O2", "LOC", "ROC", "Chin")
EMG_CHANNELS = ("Chin",)

SAMPLE_RATE = 100
EPOCH_SECONDS = 30
EPOCH_SAMPLES = SAMPLE_RATE * EPOCH_SECONDS

FILTER_ORDER = 4
EEG_EOG_BAND = (0.3, 35.0)
EMG_BAND = (10.0, 100.0)
NOTCH_HZ = 50.0
NOTCH_Q = 20.0


def bandpass(x: np.ndarray, fs: float, low: float, high: float) -> np.ndarray:
    """Zero-phase Butterworth band-pass; the upper edge is capped below Nyquist.

    The input is returned unchanged when the band lies above the Nyquist frequency.
    """
    nyquist = fs / 2.0
    lo = max(low / nyquist, 1e-3)
    hi = min(high / nyquist, 0.999)
    if lo >= hi:
        return x
    b, a = signal.butter(FILTER_ORDER, [lo, hi], btype="bandpass")
    return signal.filtfilt(b, a, x)


def notch(x: np.ndarray, fs: float) -> np.ndarray:
    """Zero-phase notch at `NOTCH_HZ`.

    The input is returned unchanged when `NOTCH_HZ` is not below the Nyquist frequency.
    """
    if NOTCH_HZ >= fs / 2.0:
        return x
    b, a = signal.iirnotch(NOTCH_HZ, NOTCH_Q, fs)
    return signal.filtfilt(b, a, x)


def resample(x: np.ndarray, fs: float, target_fs: float = SAMPLE_RATE) -> np.ndarray:
    """Resample by linear interpolation."""
    if abs(fs - target_fs) < 0.1:
        return x
    n_in = len(x)
    n_out = int(round(target_fs / fs * n_in))
    grid_in = np.linspace(0, n_in - 1, n_in)
    grid_out = np.linspace(0, n_in - 1, n_out)
    return np.interp(grid_out, grid_in, x)


def filter_channel(x: np.ndarray, fs: float, channel: str) -> np.ndarray:
    """Band-pass, notch, and resample one channel (microvolts) to 100 Hz."""
    if channel not in CHANNELS:
        raise ValueError(f"Unknown channel {channel!r}; expected one of {CHANNELS}.")
    low, high = EMG_BAND if channel in EMG_CHANNELS else EEG_EOG_BAND
    x = bandpass(np.asarray(x, dtype=np.float64), fs, low, high)
    x = notch(x, fs)
    return resample(x, fs)


def filter_recording(raw: dict[str, tuple[float, np.ndarray]]) -> tuple[np.ndarray, list[str]]:
    """Filter a recording and segment it into non-overlapping 30-s epochs.

    Args:
        raw: Mapping from channel name to `(sample_rate, samples_in_microvolts)`.

    Returns:
        `(signals, channels)` where `signals` has shape `(n_epochs, n_channels, 3000)`
        and `channels` lists the available channels in display order.
    """
    channels = [name for name in CHANNELS if name in raw]
    if not channels:
        raise ValueError("None of the expected channels is present.")
    filtered = [filter_channel(raw[name][1], raw[name][0], name) for name in channels]
    n_epochs = min(len(x) for x in filtered) // EPOCH_SAMPLES
    signals = np.stack(
        [x[: n_epochs * EPOCH_SAMPLES].reshape(n_epochs, EPOCH_SAMPLES) for x in filtered],
        axis=1,
    )
    return signals, channels
