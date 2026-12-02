"""Loader for the Danish Center for Sleep Medicine (DCSM) dataset.

Each recording is a directory holding `psg.edf` and `hypnogram.ids`, whose lines
read `onset,duration,stage` in seconds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sleepvlm import STAGES, UNKNOWN_STAGE
from sleepvlm.data.filters import EPOCH_SECONDS, filter_recording
from sleepvlm.data.loaders import ChannelMap, Recording, read_edf

CHANNEL_MAP: ChannelMap = {
    "F4": ("F4-M1",),
    "C4": ("C4-M1",),
    "O2": ("O2-M1",),
    "LOC": ("E1-M2",),
    "ROC": ("E2-M2",),
    "Chin": ("CHIN",),
}
STAGE_CODES = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "REM": 4}

# Wake runs longer than these limits (in epochs) are cut down to `WAKE_MARGIN_EPOCHS` on each side.
LEADING_OR_TRAILING_WAKE_LIMIT = 60
INTERIOR_WAKE_LIMIT = 120
WAKE_MARGIN_EPOCHS = 60

# Channels whose standard deviation exceeds this value carry no physical unit in the
# EDF header; their samples are divided by 1e6.
_UNITLESS_STD_THRESHOLD = 1e5


def list_recordings(input_dir: str | Path) -> list[str]:
    """Return the recording identifiers found under `input_dir`."""
    return sorted(path.parent.name for path in Path(input_dir).glob("*/psg.edf"))


def _read_stages(path: Path) -> np.ndarray:
    """Return one stage code per 30-s epoch; unscored epochs are -1."""
    codes = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            fields = line.strip().split(",")
            if len(fields) < 3:
                continue
            codes.extend([STAGE_CODES.get(fields[2], -1)] * (int(fields[1]) // EPOCH_SECONDS))
    return np.array(codes, dtype=np.int32)


def _sleep_sessions(codes: np.ndarray) -> list[tuple[int, int]]:
    """Return `(start, end)` epoch ranges that remain after cutting long wake runs."""
    n_epochs = len(codes)
    long_runs = []
    onset = None
    for index, code in enumerate(list(codes) + [-1]):
        if index < n_epochs and code == 0:
            onset = index if onset is None else onset
            continue
        if onset is not None:
            length = index - onset
            at_edge = onset == 0 or index == n_epochs
            if length > (LEADING_OR_TRAILING_WAKE_LIMIT if at_edge else INTERIOR_WAKE_LIMIT):
                long_runs.append((onset, index))
            onset = None

    starts, ends = [], []
    for onset, end in long_runs:
        if onset == 0:
            starts.append(end - WAKE_MARGIN_EPOCHS)
        elif end == n_epochs:
            ends.append(onset + WAKE_MARGIN_EPOCHS)
        else:
            ends.append(onset + WAKE_MARGIN_EPOCHS)
            starts.append(end - WAKE_MARGIN_EPOCHS)
    if not long_runs:
        return [(0, n_epochs)]
    if long_runs[0][0] != 0:
        starts.insert(0, 0)
    if len(starts) > len(ends):
        ends.append(n_epochs)
    return list(zip(starts, ends))


def load_recording(input_dir: str | Path, recording_id: str) -> Recording:
    """Load one DCSM recording with long wake periods removed.

    The remaining sessions are concatenated and their epochs numbered consecutively.
    """
    directory = Path(input_dir) / recording_id
    raw = read_edf(directory / "psg.edf", CHANNEL_MAP)
    if not raw:
        raise ValueError(f"No usable channel in recording {recording_id}.")
    raw = {
        name: (rate, samples / 1e6 if np.nanstd(samples) > _UNITLESS_STD_THRESHOLD else samples)
        for name, (rate, samples) in raw.items()
    }
    signals, channels = filter_recording(raw)
    codes = _read_stages(directory / "hypnogram.ids")
    n_epochs = min(len(signals), len(codes))
    signals, codes = signals[:n_epochs], codes[:n_epochs]

    sessions = _sleep_sessions(codes)
    signals = np.concatenate([signals[start:end] for start, end in sessions])
    codes = np.concatenate([codes[start:end] for start, end in sessions])
    stages = [STAGES[code] if code >= 0 else UNKNOWN_STAGE for code in codes]
    return Recording(recording_id, signals, channels, stages)
