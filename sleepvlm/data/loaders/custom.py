"""Loader for user-provided recordings.

Expected layout:

    <input_dir>/<id>.edf        signals
    <input_dir>/<id>.csv        optional hypnogram, one stage label per 30-s epoch
    <input_dir>/channels.json   optional mapping from the six channels to EDF labels

A hypnogram line holds `W`, `N1`, `N2`, `N3`, or `R`; any other value marks an
unscored epoch. `channels.json` maps each of `F4`, `C4`, `O2`, `LOC`, `ROC`, and
`Chin` to a list of EDF labels tried in order, where a two-element list inside the
list denotes a derivation, e.g. `{"F4": [["F4", "M1"], "F4-M1"]}`.
"""

from __future__ import annotations

import json
from pathlib import Path

from sleepvlm import STAGES, UNKNOWN_STAGE
from sleepvlm.data.filters import filter_recording
from sleepvlm.data.loaders import ChannelMap, Recording, read_edf

DEFAULT_CHANNEL_MAP: ChannelMap = {
    "F4": ("F4-M1", ("F4", "M1")),
    "C4": ("C4-M1", ("C4", "M1")),
    "O2": ("O2-M1", ("O2", "M1")),
    "LOC": ("E1-M2", ("E1", "M2")),
    "ROC": ("E2-M2", ("E2", "M2"), "E2-M1", ("E2", "M1")),
    "Chin": ("Chin1-Chin2", ("Chin1", "Chin2"), "Chin"),
}


def list_recordings(input_dir: str | Path) -> list[str]:
    """Return the recording identifiers found under `input_dir`."""
    return sorted(path.stem for path in Path(input_dir).glob("*.edf"))


def _channel_map(input_dir: Path) -> ChannelMap:
    path = input_dir / "channels.json"
    if not path.exists():
        return DEFAULT_CHANNEL_MAP
    mapping = json.loads(path.read_text(encoding="utf-8"))
    return {
        target: tuple(tuple(option) if isinstance(option, list) else option for option in options)
        for target, options in mapping.items()
    }


def load_recording(input_dir: str | Path, recording_id: str) -> Recording:
    """Load one recording, with stage labels when a hypnogram file is present."""
    input_dir = Path(input_dir)
    raw = read_edf(input_dir / f"{recording_id}.edf", _channel_map(input_dir))
    if not raw:
        raise ValueError(f"No usable channel in recording {recording_id}.")
    signals, channels = filter_recording(raw)

    hypnogram = input_dir / f"{recording_id}.csv"
    if not hypnogram.exists():
        return Recording(recording_id, signals, channels, None)
    labels = [line.strip() for line in hypnogram.read_text(encoding="utf-8").splitlines() if line.strip()]
    n_epochs = min(len(signals), len(labels))
    stages = [label if label in STAGES else UNKNOWN_STAGE for label in labels[:n_epochs]]
    return Recording(recording_id, signals[:n_epochs], channels, stages)
