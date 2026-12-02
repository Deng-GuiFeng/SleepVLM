"""Rendering of 30-s PSG epochs as 448 x 224 waveform images."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sleepvlm import STAGES, UNKNOWN_STAGE
from sleepvlm.data.filters import EPOCH_SECONDS

IMAGE_WIDTH = 448
IMAGE_HEIGHT = 224
DPI = 100

CHANNEL_COLORS = {
    "F4": "#FFFF00",
    "C4": "#00FF00",
    "O2": "#FF0000",
    "LOC": "#00FFFF",
    "ROC": "#FF00FF",
    "Chin": "#0000FF",
}

# Full-scale amplitude range of each channel band, in microvolts.
AMPLITUDE_RANGES = {
    "F4": (-50.0, 50.0),
    "C4": (-50.0, 50.0),
    "O2": (-50.0, 50.0),
    "LOC": (-50.0, 50.0),
    "ROC": (-50.0, 50.0),
    "Chin": (-40.0, 40.0),
}

GRID_COLOR = "#404040"
MINOR_GRID = {"alpha": 0.6, "linewidth": 0.5}
MAJOR_GRID = {"alpha": 0.8, "linewidth": 0.8}
TRACE_LINEWIDTH = 0.6


def render_epoch(epoch: np.ndarray, channels: list[str], path: str | Path) -> None:
    """Render one epoch to a PNG file.

    Args:
        epoch: Filtered signals of shape `(n_channels, n_samples)` in microvolts.
        channels: Channel names in the row order of `epoch` (top to bottom).
        path: Output file.
    """
    n_channels, n_samples = epoch.shape
    figure = plt.figure(figsize=(IMAGE_WIDTH / DPI, IMAGE_HEIGHT / DPI), dpi=DPI)
    figure.patch.set_facecolor("black")
    axis = figure.add_subplot(111)
    axis.set_facecolor("black")

    time = np.linspace(0, EPOCH_SECONDS, n_samples)
    band = 1.0 / n_channels
    for row, name in enumerate(channels):
        low, high = AMPLITUDE_RANGES[name]
        normalized = (epoch[row] - (low + high) / 2.0) / (high - low)
        center = (n_channels - row - 0.5) * band
        axis.plot(
            time,
            center + normalized * band,
            color=CHANNEL_COLORS[name],
            linewidth=TRACE_LINEWIDTH,
            antialiased=True,
        )

    for second in range(1, EPOCH_SECONDS):
        style = MAJOR_GRID if second % 5 == 0 else MINOR_GRID
        axis.axvline(x=second, color=GRID_COLOR, linestyle="-", **style)
    for row in range(1, n_channels):
        axis.axhline(y=row * band, color=GRID_COLOR, linestyle="-", **MAJOR_GRID)

    axis.set_xlim(0, EPOCH_SECONDS)
    axis.set_ylim(0, 1)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, facecolor="black", bbox_inches="tight", pad_inches=0, dpi=DPI)
    plt.close(figure)


def epoch_filename(index: int, stage: str | None) -> str:
    """Return `<index>_<stage>.png`, or `<index>.png` for unannotated recordings."""
    return f"{index}.png" if stage is None else f"{index}_{stage}.png"


def render_recording(
    signals: np.ndarray,
    channels: list[str],
    stages: list[str] | None,
    output_dir: str | Path,
) -> list[Path]:
    """Render every epoch of a recording into `output_dir`.

    Args:
        signals: Filtered signals of shape `(n_epochs, n_channels, n_samples)`.
        channels: Channel names in the row order of `signals`.
        stages: One label per epoch (`W`, `N1`, `N2`, `N3`, `R`, or `U` for an
            unscored epoch), or `None` for an unannotated recording.
        output_dir: Directory that receives one PNG per epoch.

    Returns:
        Paths of the rendered images in epoch order.
    """
    if stages is not None:
        unexpected = set(stages) - set(STAGES) - {UNKNOWN_STAGE}
        if unexpected:
            raise ValueError(f"Unexpected stage labels: {sorted(unexpected)}")
        if len(stages) != len(signals):
            raise ValueError(
                f"{len(stages)} stage labels for {len(signals)} epochs in {output_dir}."
            )
    paths = []
    for index, epoch in enumerate(signals):
        stage = None if stages is None else stages[index]
        path = Path(output_dir) / epoch_filename(index, stage)
        render_epoch(epoch, channels, path)
        paths.append(path)
    return paths
