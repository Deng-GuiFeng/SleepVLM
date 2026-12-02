"""Loader for the Apnea, Bariatric surgery, and CPAP (ABC) dataset from the NSRR.

Expects the NSRR layout: `polysomnography/edfs/<visit>/<id>.edf` and
`polysomnography/annotations-events-profusion/<visit>/<id>-profusion.xml`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from bs4 import BeautifulSoup

from sleepvlm import STAGES, UNKNOWN_STAGE
from sleepvlm.data.filters import EPOCH_SECONDS, filter_recording
from sleepvlm.data.loaders import ChannelMap, Recording, read_edf

CHANNEL_MAP: ChannelMap = {
    "F4": (("F4", "M1"),),
    "C4": (("C4", "M1"),),
    "O2": (("O2", "M1"),),
    "LOC": (("E1", "M2"),),
    "ROC": (("E2", "M1"),),
    "Chin": (("Chin1", "Chin2"),),
}

# Profusion stage codes; stage 4 is merged into N3.
STAGE_CODES = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 4}

# Wakefulness kept before the first and after the last non-wake epoch.
WAKE_MARGIN_EPOCHS = 30


def list_recordings(input_dir: str | Path) -> list[str]:
    """Return the recording identifiers found under `input_dir`."""
    return sorted(path.stem for path in Path(input_dir).glob("polysomnography/edfs/*/*.edf"))


def _read_stages(path: Path) -> np.ndarray:
    """Return one stage code per 30-s epoch; unscored epochs are -1."""
    with open(path, encoding="utf-8") as handle:
        elements = BeautifulSoup(handle, features="xml").find_all("SleepStage")
    return np.array([STAGE_CODES.get(int(float(e.get_text())), -1) for e in elements], dtype=np.int32)


def load_recording(input_dir: str | Path, recording_id: str) -> Recording:
    """Load one ABC recording, trimmed to the sleep period plus a wake margin."""
    root = Path(input_dir) / "polysomnography"
    edf_path = next(root.glob(f"edfs/*/{recording_id}.edf"), None)
    xml_path = next(root.glob(f"annotations-events-profusion/*/{recording_id}-profusion.xml"), None)
    if edf_path is None or xml_path is None:
        raise FileNotFoundError(f"EDF or annotation file of recording {recording_id} not found under {root}.")

    raw = read_edf(edf_path, CHANNEL_MAP)
    if not raw:
        raise ValueError(f"No usable channel in recording {recording_id}.")
    codes = _read_stages(xml_path)
    non_wake = np.flatnonzero(codes != 0)
    if non_wake.size == 0:
        raise ValueError(f"Recording {recording_id} contains no sleep.")
    first = max(0, int(non_wake[0]) - WAKE_MARGIN_EPOCHS)
    last = min(len(codes), int(non_wake[-1]) + WAKE_MARGIN_EPOCHS + 1)

    trimmed = {
        name: (rate, samples[round(first * EPOCH_SECONDS * rate) : round(last * EPOCH_SECONDS * rate)])
        for name, (rate, samples) in raw.items()
    }
    signals, channels = filter_recording(trimmed)
    codes = codes[first:last]
    n_epochs = min(len(signals), len(codes))
    stages = [STAGES[code] if code >= 0 else UNKNOWN_STAGE for code in codes[:n_epochs]]
    return Recording(recording_id, signals[:n_epochs], channels, stages)
