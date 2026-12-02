"""Detection of slow waves, rapid eye movements, and K complexes on the stored filtered signals."""

from __future__ import annotations

import subprocess
import tempfile
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.ndimage import uniform_filter1d
from tqdm import tqdm

from sleepvlm import STAGE_TO_INDEX
from sleepvlm.data.filters import EPOCH_SAMPLES, EPOCH_SECONDS, SAMPLE_RATE

SLOW_WAVE = "slow_wave"
REM = "rem"
K_COMPLEX = "k_complex"

EVENT_SCHEMA = pa.schema(
    [
        ("epoch", pa.int64()),
        ("type", pa.string()),
        ("channel", pa.string()),
        ("start_s", pa.float64()),
        ("end_s", pa.float64()),
        ("amplitude_uv", pa.float64()),
        ("peak_s", pa.float64()),
        ("probability", pa.float64()),
    ]
)
EVENT_COLUMNS = tuple(EVENT_SCHEMA.names)

# Slow waves: settings of the candidate search, followed by the criteria applied to each candidate.
SLOW_WAVE_CHANNELS = ("F4", "C4")
SW_BAND_HZ = (0.5, 2.0)
SW_HALF_WAVE_S = (0.1, 1.5)
SW_NEGATIVE_PEAK_UV = (10.0, 400.0)
SW_POSITIVE_PEAK_UV = (10.0, 400.0)
SW_BAND_PTP_UV = (40.0, 500.0)
SW_DURATION_S = (0.5, 2.0)
SW_LOWPASS_HZ = 4.0
SW_PTP_UV = (75.0, 500.0)
ARTIFACT_HIGHPASS_HZ = 20.0
ARTIFACT_WINDOW_S = 0.5
ARTIFACT_MAX_RMS_UV = 6.0

# Rapid eye movements.
REM_CHANNELS = ("LOC", "ROC")
REM_CHANNEL_LABEL = "LOC/ROC"
REM_AMPLITUDE_UV = (50.0, 325.0)
REM_DURATION_S = (0.3, 1.2)
REM_RELATIVE_PROMINENCE = 0.8
REM_BAND_HZ = (0.5, 5.0)
REM_MAX_RISE_S = 0.5

# K complexes.
KC_CHANNEL = "C4"
KC_STAGES = ("N2", "N3")
# The detector is run on recordings with at least this many N2 or N3 epochs.
KC_MIN_SCORED_EPOCHS = 5
KC_SAMPLE_RATE = 128
KC_HIGHPASS_HZ = 0.3
KC_MIN_PROBABILITY = 0.5
KC_HALF_WINDOW_S = 0.5
UNSCORED_LABEL = -1
VOLTS_PER_MICROVOLT = 1e-6

# Program executed with the interpreter of the K-complex detector (Python 3.7). It resamples and
# high-pass filters the trace, inverts its polarity, scores the candidates, and stores the
# sample index, probability, and height above the epoch mean of every candidate.
_KC_RUNNER = """\
import os
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd

repository, input_path, output_path = sys.argv[1:4]
sys.path.insert(0, repository)

import mne

mne.set_log_level("ERROR")

import torch

torch.set_num_threads(1)

from KC_algorithm.model import score_KCs

inputs = np.load(input_path)
rate = int(inputs["detector_rate"])
info = mne.create_info(["EEG"], float(inputs["sample_rate"]), ["eeg"])
raw = mne.io.RawArray(inputs["trace"][None], info, verbose=False)
raw.resample(rate)
raw = raw.filter(float(inputs["highpass_hz"]), None)
trace = raw.get_data()[0] * -1.0

hypnogram = pd.DataFrame({"onset": inputs["onset"], "dur": inputs["duration"], "label": inputs["label"]})
scored = [int(label) for label in inputs["scored_labels"]]
peaks, _, _, probabilities = score_KCs(trace, rate, hypnogram, sleep_stages=scored)
peaks = np.asarray(peaks, dtype=int)

starts = np.round(inputs["onset"] * rate).astype(int)
length = int(np.round(inputs["duration"][0] * rate))
epochs = np.searchsorted(starts, peaks, side="right") - 1
heights = [trace[peak] - trace[starts[k]:starts[k] + length].mean() for peak, k in zip(peaks, epochs)]
np.savez(
    output_path,
    sample=peaks,
    probability=np.asarray(probabilities, dtype=float),
    amplitude_uv=np.asarray(heights, dtype=float) * 1e6,
)
"""


def events_path(dataset_dir: str | Path, recording: str) -> Path:
    """Return the event-table file of a recording."""
    return Path(dataset_dir) / "events" / f"{recording}.parquet"


def continuous_traces(signals: np.ndarray, channels: Sequence[str]) -> dict[str, np.ndarray]:
    """Concatenate the consecutive epochs of every channel into one trace.

    Args:
        signals: Filtered signals of shape `(n_epochs, n_channels, n_samples)` in microvolts.
        channels: Channel names in the row order of `signals`.
    """
    return {
        name: np.asarray(signals[:, index], dtype=np.float64).reshape(-1)
        for index, name in enumerate(channels)
    }


def load_signals(path: str | Path) -> tuple[dict[str, np.ndarray], list[str] | None]:
    """Read stored signals as continuous traces, with the stage labels when present."""
    with np.load(path) as data:
        traces = continuous_traces(data["signals"], [str(name) for name in data["channels"]])
        stages = [str(stage) for stage in data["stages"]] if "stages" in data else None
    return traces, stages


def _n_epochs(traces: dict[str, np.ndarray]) -> int:
    return len(next(iter(traces.values()))) // EPOCH_SAMPLES


def _no_events() -> pd.DataFrame:
    return EVENT_SCHEMA.empty_table().to_pandas()


def _event_frame(
    event_type: str,
    channel: str | Sequence[str],
    start_s: Sequence[float],
    end_s: Sequence[float],
    amplitude_uv: Sequence[float],
    peak_s: Sequence[float] | float = np.nan,
    probability: Sequence[float] | float = np.nan,
) -> pd.DataFrame:
    start_s = np.asarray(start_s, dtype=np.float64)
    return pd.DataFrame(
        {
            "type": event_type,
            "channel": np.broadcast_to(np.asarray(channel, dtype=object), start_s.shape),
            "start_s": start_s,
            "end_s": np.asarray(end_s, dtype=np.float64),
            "amplitude_uv": np.asarray(amplitude_uv, dtype=np.float64),
            "peak_s": np.broadcast_to(np.asarray(peak_s, dtype=np.float64), start_s.shape).copy(),
            "probability": np.broadcast_to(np.asarray(probability, dtype=np.float64), start_s.shape).copy(),
        }
    )


def assign_epochs(events: pd.DataFrame, anchor: str, n_epochs: int) -> pd.DataFrame:
    """Assign events to epochs and express their times in seconds from the epoch start.

    Args:
        events: Events with `start_s`, `end_s`, and `peak_s` in seconds from the start
            of the recording.
        anchor: Time column whose value selects the epoch of an event.
        n_epochs: Number of epochs in the recording.

    Returns:
        Table with the columns `EVENT_COLUMNS`. An event extending past the end of
        its epoch keeps an `end_s` above the epoch length.
    """
    times = events[anchor].to_numpy(dtype=np.float64)
    epoch = np.minimum((times // EPOCH_SECONDS).astype(np.int64), n_epochs - 1)
    table = events.assign(epoch=epoch)
    for column in ("start_s", "end_s", "peak_s"):
        table[column] = events[column].to_numpy(dtype=np.float64) - float(EPOCH_SECONDS) * epoch
    return table[list(EVENT_COLUMNS)]


def moving_mean_square(x: np.ndarray, size: int) -> np.ndarray:
    """Moving average of the squared signal over `size` samples."""
    return np.maximum(uniform_filter1d(np.asarray(x, dtype=np.float64) ** 2, size=size, mode="nearest"), 0.0)


def trough_to_peak(segment: np.ndarray) -> float:
    """Amplitude from the minimum of a segment to the maximum that follows it."""
    trough = int(np.argmin(segment))
    if trough >= len(segment) - 1:
        return 0.0
    return float(segment[trough:].max() - segment[trough])


def select_slow_waves(
    candidates: pd.DataFrame,
    lowpassed: dict[str, np.ndarray],
    fast_power: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Keep the candidates that meet the duration, amplitude, and artifact criteria.

    A slow wave lasts `SW_DURATION_S`, has a trough-to-peak amplitude above
    `SW_PTP_UV[0]` and up to `SW_PTP_UV[1]` on the low-passed trace, and its
    components above `ARTIFACT_HIGHPASS_HZ` have a root-mean-square amplitude of
    at most `ARTIFACT_MAX_RMS_UV`.

    Args:
        candidates: Candidate waves with `Start`, `End`, and `Duration` in seconds
            from the start of the recording, and `Channel`.
        lowpassed: Trace of each channel low-pass filtered at `SW_LOWPASS_HZ`.
        fast_power: Moving mean square of each trace high-pass filtered at
            `ARTIFACT_HIGHPASS_HZ`.

    Returns:
        Slow waves with times in seconds from the start of the recording.
    """
    kept = []
    for wave in candidates.itertuples():
        if not SW_DURATION_S[0] <= wave.Duration <= SW_DURATION_S[1]:
            continue
        first = int(round(wave.Start * SAMPLE_RATE))
        last = int(round(wave.End * SAMPLE_RATE)) + 1
        amplitude = trough_to_peak(lowpassed[wave.Channel][first:last])
        if amplitude <= SW_PTP_UV[0] or amplitude > SW_PTP_UV[1]:
            continue
        if not np.sqrt(fast_power[wave.Channel][first:last].mean()) <= ARTIFACT_MAX_RMS_UV:
            continue
        kept.append((wave.Channel, wave.Start, wave.End, amplitude))
    channel, start_s, end_s, amplitude_uv = zip(*kept) if kept else ((), (), (), ())
    return _event_frame(SLOW_WAVE, list(channel), start_s, end_s, amplitude_uv)


def detect_slow_waves(traces: dict[str, np.ndarray]) -> pd.DataFrame:
    """Detect slow waves on the F4 and C4 traces of a recording.

    Candidates are found with YASA and filtered by `select_slow_waves`. Each slow
    wave belongs to the epoch containing its start.

    Args:
        traces: Continuous filtered trace of each channel at 100 Hz, in microvolts.

    Returns:
        Table with the columns `EVENT_COLUMNS`.
    """
    import yasa
    from mne.filter import filter_data

    channels = [name for name in SLOW_WAVE_CHANNELS if name in traces]
    if not channels:
        return _no_events()
    detection = yasa.sw_detect(
        np.vstack([traces[name] for name in channels]),
        sf=SAMPLE_RATE,
        ch_names=channels,
        hypno=None,
        freq_sw=SW_BAND_HZ,
        dur_neg=SW_HALF_WAVE_S,
        dur_pos=SW_HALF_WAVE_S,
        amp_neg=SW_NEGATIVE_PEAK_UV,
        amp_pos=SW_POSITIVE_PEAK_UV,
        amp_ptp=SW_BAND_PTP_UV,
        coupling=False,
        remove_outliers=False,
    )
    if detection is None:
        return _no_events()

    window = int(ARTIFACT_WINDOW_S * SAMPLE_RATE)
    lowpassed, fast_power = {}, {}
    for name in channels:
        lowpassed[name] = filter_data(traces[name], SAMPLE_RATE, None, SW_LOWPASS_HZ, verbose="ERROR")
        fast = filter_data(traces[name], SAMPLE_RATE, ARTIFACT_HIGHPASS_HZ, None, verbose="ERROR")
        fast_power[name] = moving_mean_square(fast, window)
    slow_waves = select_slow_waves(detection.summary(), lowpassed, fast_power)
    return assign_epochs(slow_waves, "start_s", _n_epochs(traces))


def select_rems(candidates: pd.DataFrame, loc_band: np.ndarray, roc_band: np.ndarray) -> pd.DataFrame:
    """Keep the candidates whose initial deflection is shorter than `REM_MAX_RISE_S`.

    Args:
        candidates: Candidate eye movements with `Start`, `Peak`, and `End` in
            seconds from the start of the recording.
        loc_band: LOC trace band-pass filtered to `REM_BAND_HZ`.
        roc_band: ROC trace band-pass filtered to `REM_BAND_HZ`.

    Returns:
        Rapid eye movements with times in seconds from the start of the recording.
        The amplitude is the geometric mean of the absolute LOC and ROC deflections
        at the peak.
    """
    rise = candidates["Peak"] - candidates["Start"]
    kept = candidates[rise < REM_MAX_RISE_S]
    peak = np.round(kept["Peak"].to_numpy(dtype=np.float64) * SAMPLE_RATE).astype(np.int64)
    amplitude = np.sqrt(np.abs(loc_band[peak] * roc_band[peak]))
    return _event_frame(REM, REM_CHANNEL_LABEL, kept["Start"], kept["End"], amplitude)


def detect_rems(traces: dict[str, np.ndarray]) -> pd.DataFrame:
    """Detect rapid eye movements on the LOC and ROC traces of a recording.

    Candidates are found with YASA and filtered by `select_rems`. Each rapid eye
    movement belongs to the epoch containing its start.

    Args:
        traces: Continuous filtered trace of each channel at 100 Hz, in microvolts.

    Returns:
        Table with the columns `EVENT_COLUMNS`.
    """
    import yasa
    from mne.filter import filter_data

    if not all(name in traces for name in REM_CHANNELS):
        return _no_events()
    loc, roc = (traces[name] for name in REM_CHANNELS)
    detection = yasa.rem_detect(
        loc,
        roc,
        sf=SAMPLE_RATE,
        hypno=None,
        amplitude=REM_AMPLITUDE_UV,
        duration=REM_DURATION_S,
        relative_prominence=REM_RELATIVE_PROMINENCE,
        freq_rem=REM_BAND_HZ,
        remove_outliers=False,
    )
    if detection is None:
        return _no_events()

    loc_band = filter_data(loc, SAMPLE_RATE, REM_BAND_HZ[0], REM_BAND_HZ[1], verbose="ERROR")
    roc_band = filter_data(roc, SAMPLE_RATE, REM_BAND_HZ[0], REM_BAND_HZ[1], verbose="ERROR")
    rems = select_rems(detection.summary(), loc_band, roc_band)
    return assign_epochs(rems, "start_s", _n_epochs(traces))


def k_complex_inputs(trace: np.ndarray, stages: Sequence[str]) -> dict[str, np.ndarray]:
    """Arrange a trace and its hypnogram as the input of the K-complex detector.

    Args:
        trace: Continuous filtered trace at 100 Hz, in microvolts.
        stages: Stage label of every epoch.

    Returns:
        The trace in volts with its sampling rate, the sampling rate and high-pass
        edge applied before detection, the onset and duration of every epoch in
        seconds, the stage code of every epoch, and the codes of the stages in which
        K complexes are scored.
    """
    n_epochs = len(stages)
    if len(trace) != n_epochs * EPOCH_SAMPLES:
        raise ValueError(f"{len(trace)} samples for {n_epochs} stage labels.")
    return {
        "trace": np.asarray(trace, dtype=np.float64) * VOLTS_PER_MICROVOLT,
        "sample_rate": np.array(float(SAMPLE_RATE)),
        "detector_rate": np.array(KC_SAMPLE_RATE),
        "highpass_hz": np.array(KC_HIGHPASS_HZ),
        "onset": np.arange(n_epochs) * float(EPOCH_SECONDS),
        "duration": np.full(n_epochs, float(EPOCH_SECONDS)),
        "label": np.array([STAGE_TO_INDEX.get(stage, UNSCORED_LABEL) for stage in stages], dtype=np.int64),
        "scored_labels": np.array([STAGE_TO_INDEX[stage] for stage in KC_STAGES], dtype=np.int64),
    }


def k_complex_events(
    samples: Sequence[int],
    probabilities: Sequence[float],
    amplitudes_uv: Sequence[float],
    n_epochs: int,
) -> pd.DataFrame:
    """Convert the candidates of the K-complex detector into an event table.

    Candidates with a probability of at least `KC_MIN_PROBABILITY` are kept. A K
    complex belongs to the epoch containing its negative peak and spans
    `KC_HALF_WINDOW_S` on either side of the peak.

    Args:
        samples: Negative-peak positions in samples at `KC_SAMPLE_RATE`.
        probabilities: Detector probability of each candidate.
        amplitudes_uv: Depth of each negative peak below the mean of its epoch.
        n_epochs: Number of epochs in the recording.

    Returns:
        Table with the columns `EVENT_COLUMNS`.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    kept = probabilities >= KC_MIN_PROBABILITY
    peak_s = np.asarray(samples, dtype=np.int64)[kept] / KC_SAMPLE_RATE
    events = _event_frame(
        K_COMPLEX,
        KC_CHANNEL,
        peak_s - KC_HALF_WINDOW_S,
        peak_s + KC_HALF_WINDOW_S,
        np.asarray(amplitudes_uv, dtype=np.float64)[kept],
        peak_s,
        probabilities[kept],
    )
    return assign_epochs(events, "peak_s", n_epochs)


def detect_k_complexes(
    traces: dict[str, np.ndarray],
    stages: Sequence[str],
    detector_python: str | Path,
    detector_repo: str | Path,
) -> pd.DataFrame:
    """Detect K complexes on the C4 trace within N2 and N3 epochs.

    No events are returned when the channel is absent or fewer than
    `KC_MIN_SCORED_EPOCHS` epochs are scored N2 or N3.

    Runs the detector of Lechat et al.
    (https://github.com/Adelaide-Institute-for-Sleep-Health/K-complex_algorithm) in
    its own Python environment and converts its candidates with `k_complex_events`.

    Args:
        traces: Continuous filtered trace of each channel at 100 Hz, in microvolts.
        stages: Ground-truth stage label of every epoch.
        detector_python: Python interpreter of the environment with the detector's
            dependencies.
        detector_repo: Local clone of the detector repository.

    Returns:
        Table with the columns `EVENT_COLUMNS`.
    """
    n_scored = sum(stage in KC_STAGES for stage in stages)
    if KC_CHANNEL not in traces or n_scored < KC_MIN_SCORED_EPOCHS:
        return _no_events()

    with tempfile.TemporaryDirectory() as workdir:
        runner = Path(workdir) / "runner.py"
        inputs = Path(workdir) / "inputs.npz"
        outputs = Path(workdir) / "outputs.npz"
        runner.write_text(_KC_RUNNER, encoding="utf-8")
        np.savez(inputs, **k_complex_inputs(traces[KC_CHANNEL], stages))
        command = [str(detector_python), str(runner), str(detector_repo), str(inputs), str(outputs)]
        result = subprocess.run(command, capture_output=True, text=True, errors="replace")
        if result.returncode != 0:
            raise RuntimeError(
                f"K-complex detector exited with code {result.returncode}:\n{result.stderr[-2000:]}"
            )
        with np.load(outputs) as candidates:
            return k_complex_events(
                candidates["sample"], candidates["probability"], candidates["amplitude_uv"], len(stages)
            )


def detect_recording(
    traces: dict[str, np.ndarray],
    stages: Sequence[str] | None = None,
    detector_python: str | Path | None = None,
    detector_repo: str | Path | None = None,
) -> pd.DataFrame:
    """Detect the slow waves, rapid eye movements, and K complexes of one recording.

    K complexes are detected when the stage labels and the detector are given.

    Returns:
        Table with the columns `EVENT_COLUMNS`, ordered by epoch and start time.
        `peak_s` and `probability` are NaN for slow waves and rapid eye movements.
    """
    tables = [detect_slow_waves(traces), detect_rems(traces)]
    if stages is not None and detector_python is not None and detector_repo is not None:
        tables.append(detect_k_complexes(traces, stages, detector_python, detector_repo))
    events = pd.concat(tables, ignore_index=True)
    return events.sort_values(["epoch", "start_s", "type", "channel"], ignore_index=True)


def save_events(events: pd.DataFrame, path: str | Path) -> None:
    """Write an event table to a Parquet file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(events, schema=EVENT_SCHEMA, preserve_index=False), path)


def _process_recording(
    recording: str,
    dataset_dir: Path,
    detector_python: str | Path | None,
    detector_repo: str | Path | None,
) -> Path:
    path = events_path(dataset_dir, recording)
    try:
        traces, stages = load_signals(dataset_dir / "signals" / f"{recording}.npz")
        save_events(detect_recording(traces, stages, detector_python, detector_repo), path)
    except Exception as error:
        raise RuntimeError(f"Event detection failed for recording {recording!r}.") from error
    return path


def detect_events(
    dataset_dir: str | Path,
    recordings: Sequence[str] | None = None,
    detector_python: str | Path | None = None,
    detector_repo: str | Path | None = None,
    num_processes: int = 8,
) -> list[Path]:
    """Detect the waveform events of stored recordings and write one table per recording.

    Reads `<dataset_dir>/signals/<recording>.npz` and writes
    `<dataset_dir>/events/<recording>.parquet` with one row per event:

        epoch          index of the epoch the event belongs to
        type           `slow_wave`, `rem`, or `k_complex`
        channel        `F4` or `C4` (slow waves), `LOC/ROC` (rapid eye movements), `C4` (K complexes)
        start_s        start of the event in seconds from the epoch start
        end_s          end of the event in seconds from the epoch start
        amplitude_uv   amplitude in microvolts
        peak_s         time of the negative peak (K complexes)
        probability    detector probability (K complexes)

    Slow waves and rapid eye movements belong to the epoch containing their start,
    K complexes to the epoch containing their negative peak. A K complex spans 0.5 s
    on either side of that peak. An event that crosses an epoch boundary has a
    negative `start_s` or an `end_s` above the epoch length. The amplitude is the
    trough-to-peak amplitude of a slow wave, the geometric mean of the absolute LOC
    and ROC deflections at the peak of a rapid eye movement, and the depth of the
    negative peak of a K complex below the epoch mean.

    Args:
        dataset_dir: Dataset directory with the stored filtered signals.
        recordings: Recording identifiers (default: all stored recordings).
        detector_python: Python interpreter of the K-complex detector environment.
        detector_repo: Local clone of the K-complex detector repository. K complexes
            are detected on annotated recordings when both are given.
        num_processes: Parallel worker processes.

    Returns:
        Paths of the written tables in the order of `recordings`.
    """
    dataset_dir = Path(dataset_dir)
    if (detector_python is None) != (detector_repo is None):
        raise ValueError("`detector_python` and `detector_repo` must be given together.")
    if recordings is None:
        recordings = sorted(path.stem for path in (dataset_dir / "signals").glob("*.npz"))
    if not recordings:
        raise FileNotFoundError(f"No stored signals found under {dataset_dir / 'signals'}.")

    process = partial(
        _process_recording, dataset_dir=dataset_dir, detector_python=detector_python, detector_repo=detector_repo
    )
    with Pool(min(num_processes, len(recordings))) as pool:
        return list(tqdm(pool.imap(process, recordings), total=len(recordings), desc="Event detection"))
