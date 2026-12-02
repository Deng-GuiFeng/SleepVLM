"""Dataset loaders that turn raw PSG files into filtered 30-s epochs.

Every loader module provides `list_recordings(input_dir)`, which returns the recording
identifiers found under a directory, and `load_recording(input_dir, recording_id)`,
which returns a `Recording`.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import numpy as np
from mne.io import read_raw_edf

LOADERS = ("mass", "abc", "dcsm", "custom")

# One entry per target channel: EDF labels tried in order. A pair `(a, b)` denotes
# the derivation `a - b`.
ChannelMap = dict[str, tuple[str | tuple[str, str], ...]]


@dataclass
class Recording:
    """Filtered epochs of one recording.

    Attributes:
        recording_id: Identifier used for output file names.
        signals: Array of shape `(n_epochs, n_channels, 3000)` at 100 Hz, in microvolts.
        channels: Channel names in the row order of `signals`.
        stages: One label per epoch (`W`, `N1`, `N2`, `N3`, `R`, or `U` for an
            unscored epoch), or `None` for an unannotated recording.
    """

    recording_id: str
    signals: np.ndarray
    channels: list[str]
    stages: list[str] | None


def get_loader(name: str):
    """Return the loader module registered under `name`."""
    if name not in LOADERS:
        raise ValueError(f"Unknown loader {name!r}; expected one of {LOADERS}.")
    return import_module(f"sleepvlm.data.loaders.{name}")


def read_edf(path: str | Path, channel_map: ChannelMap) -> dict[str, tuple[float, np.ndarray]]:
    """Read the mapped channels of an EDF file.

    Returns:
        Mapping from target channel to `(sample_rate, samples_in_microvolts)`.
        Target channels without a matching EDF label are omitted.
    """
    header = read_raw_edf(str(path), preload=False, verbose=False)
    available = set(header.ch_names)
    wanted = set()
    for options in channel_map.values():
        for option in options:
            labels = option if isinstance(option, tuple) else (option,)
            wanted.update(label for label in labels if label in available)
    if not wanted:
        return {}

    raw = read_raw_edf(str(path), include=sorted(wanted), verbose=False)
    frame = raw.to_data_frame().to_numpy()
    sample_rate = float(round(1.0 / (frame[1, 0] - frame[0, 0])))
    column = {label: index + 1 for index, label in enumerate(raw.ch_names)}

    channels = {}
    for target, options in channel_map.items():
        for option in options:
            if isinstance(option, tuple):
                if option[0] in column and option[1] in column:
                    channels[target] = (sample_rate, frame[:, column[option[0]]] - frame[:, column[option[1]]])
                    break
            elif option in column:
                channels[target] = (sample_rate, frame[:, column[option]])
                break
    return channels
