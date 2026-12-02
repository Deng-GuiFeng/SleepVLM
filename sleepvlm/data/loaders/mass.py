"""Loader for the Montreal Archive of Sleep Studies (MASS).

Each recording consists of `<id> PSG.edf` (signals) and `<id> Base.edf` (sleep-stage
annotations). Annotated loading keeps the scored segments of a recording and numbers
the resulting epochs consecutively; MASS-EX epoch indices follow this numbering.
"""

from __future__ import annotations

from pathlib import Path

import mne
import numpy as np

from sleepvlm import STAGES
from sleepvlm.data.filters import EPOCH_SECONDS, filter_recording
from sleepvlm.data.loaders import ChannelMap, Recording, read_edf

CHANNEL_MAP: ChannelMap = {
    "F4": ("EEG F4-CLE", "EEG F4-LER"),
    "C4": ("EEG C4-CLE", "EEG C4-LER"),
    "O2": ("EEG O2-CLE", "EEG O2-LER"),
    "LOC": ("EOG Left Horiz",),
    "ROC": ("EOG Right Horiz",),
    "Chin": (("EMG Chin1", "EMG Chin2"), "EMG Chin"),
}

# R&K stage 4 is merged into N3.
STAGE_CODES = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}


def list_recordings(input_dir: str | Path) -> list[str]:
    """Return the recording identifiers found under `input_dir`."""
    return sorted(path.name[: -len(" PSG.edf")] for path in Path(input_dir).rglob("* PSG.edf"))


def _find(input_dir: str | Path, name: str) -> Path:
    matches = sorted(Path(input_dir).rglob(name))
    if not matches:
        raise FileNotFoundError(f"{name} not found under {input_dir}")
    return matches[0]


def _scored_segments(annotation_path: Path, sample_rate: float, n_samples: int) -> list[tuple[int, int, int]]:
    """Return `(start_sample, n_epochs, stage_code)` for every scored annotation."""
    annotations = mne.read_annotations(str(annotation_path))
    epoch_samples = EPOCH_SECONDS * int(round(sample_rate))
    segments = []
    for description, onset, duration in zip(
        annotations.description, annotations.onset, annotations.duration
    ):
        code = STAGE_CODES.get(description)
        if code is None or duration <= 0:
            continue
        start = int(round(float(onset) * int(round(sample_rate))))
        n_epochs = int(np.floor(float(duration) / EPOCH_SECONDS + 1e-6))
        if start < n_samples:
            n_epochs = min(n_epochs, (n_samples - start) // epoch_samples)
        else:
            n_epochs = 0
        if n_epochs > 0:
            segments.append((start, n_epochs, code))
    return segments


def load_recording(input_dir: str | Path, recording_id: str, annotated: bool = True) -> Recording:
    """Load one MASS recording.

    Args:
        input_dir: Directory holding the EDF files of a MASS subset.
        recording_id: Identifier such as `01-03-0001`.
        annotated: Read the sleep-stage annotations. Set to `False` for the subsets
            used as unannotated data, which are segmented from the recording start.
    """
    raw = read_edf(_find(input_dir, f"{recording_id} PSG.edf"), CHANNEL_MAP)
    if not raw:
        raise ValueError(f"No usable channel in recording {recording_id}.")
    sample_rate = next(iter(raw.values()))[0]
    n_samples = min(len(samples) for _, samples in raw.values())
    epoch_samples = EPOCH_SECONDS * int(round(sample_rate))

    if not annotated:
        n_epochs = n_samples // epoch_samples
        trimmed = {name: (rate, samples[: n_epochs * epoch_samples]) for name, (rate, samples) in raw.items()}
        signals, channels = filter_recording(trimmed)
        return Recording(recording_id, signals, channels, None)

    segments = _scored_segments(_find(input_dir, f"{recording_id} Base.edf"), sample_rate, n_samples)
    if not segments:
        raise ValueError(f"No scored epoch in recording {recording_id}.")
    aligned = {
        name: (rate, np.concatenate([samples[start : start + n * epoch_samples] for start, n, _ in segments]))
        for name, (rate, samples) in raw.items()
    }
    stages = [STAGES[code] for _, n, code in segments for _ in range(n)]
    signals, channels = filter_recording(aligned)
    return Recording(recording_id, signals, channels, stages)
