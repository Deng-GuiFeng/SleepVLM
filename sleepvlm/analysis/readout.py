"""Evaluation of per-second waveform readouts against signal-derived targets."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from sleepvlm.data.dataset import completed_keys, list_epoch_images, read_jsonl
from sleepvlm.data.filters import EPOCH_SECONDS
from sleepvlm.data.wpt_targets import BANDS
from sleepvlm.inference.vllm_client import VLLMClient, add_vllm_arguments, open_vllm_client
from sleepvlm.prompts import load_prompt, wpt_messages

# JSON keys of the six channels; both hyphen variants of the EEG names are accepted.
_KEY_PATTERNS = (
    r'"F4[-‑]M1"\s*:',
    r'"C4[-‑]M1"\s*:',
    r'"O2[-‑]M1"\s*:',
    r'"LOC"\s*:',
    r'"ROC"\s*:',
    r'"Chin"\s*:',
)
_ROW = re.compile(r"\[([^\[\]]*)\]")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
N_EEG_EOG = 5
N_CHANNELS = 6

FLAT_POWER_DB = -100.0
EEG_EOG_MAX_MAV = 50.0
CHIN_MAX_MAV = 40.0
# Agreement is reported for quantities with at least this many compared seconds.
MIN_VALUES = 10
QUANTITIES = (*BANDS, "eeg_eog_mav", "chin_mav")


def parse_readout(text: str) -> tuple[np.ndarray, np.ndarray, bool]:
    """Parse a readout into `(band_power, mav, complete)`.

    `band_power` has shape `(5, 30, 4)` and `mav` shape `(6, 30)`; missing entries
    are NaN. `complete` is true when all six channels hold 30 per-second entries.
    """
    band_power = np.full((N_EEG_EOG, EPOCH_SECONDS, len(BANDS)), np.nan)
    mav = np.full((N_CHANNELS, EPOCH_SECONDS), np.nan)
    positions = []
    for channel, pattern in enumerate(_KEY_PATTERNS):
        match = re.search(pattern, text)
        if match:
            positions.append((match.end(), channel))
    complete = len(positions) == N_CHANNELS
    positions.sort()
    for order, (start, channel) in enumerate(positions):
        end = positions[order + 1][0] if order + 1 < len(positions) else len(text)
        rows = [[float(x) for x in _NUMBER.findall(row)] for row in _ROW.findall(text[start:end])]
        width = len(BANDS) + 1 if channel < N_EEG_EOG else 1
        rows = [row for row in rows if len(row) == width][:EPOCH_SECONDS]
        for second, row in enumerate(rows):
            if channel < N_EEG_EOG:
                band_power[channel, second] = row[:-1]
            mav[channel, second] = row[-1]
        complete = complete and len(rows) == EPOCH_SECONDS
    return band_power, mav, complete


def is_valid_readout(band_power: np.ndarray, mav: np.ndarray, complete: bool) -> bool:
    """A readout is valid when it is complete and does not repeat a single constant value."""
    values = np.concatenate([band_power.ravel(), mav.ravel()])
    values = values[~np.isnan(values)]
    return bool(complete and values.size > 0 and values.std() > 0)


def readable_seconds(band_power: np.ndarray, mav: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks of readable target seconds for EEG/EOG and chin EMG.

    Arrays carry a leading image axis: `band_power` `(n, 5, 30, 4)` and `mav` `(n, 6, 30)`.
    EEG/EOG seconds are readable when they are not flat and their mean absolute value
    stays within the display range; chin EMG seconds when theirs is positive and within range.
    """
    with np.errstate(invalid="ignore"):
        eeg_eog = (band_power.min(axis=-1) > FLAT_POWER_DB) & (mav[:, :N_EEG_EOG] <= EEG_EOG_MAX_MAV)
        chin = (mav[:, N_EEG_EOG] > 0) & (mav[:, N_EEG_EOG] <= CHIN_MAX_MAV)
    return eeg_eog, chin


def _agreement(predicted: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict:
    mask = ~np.isnan(predicted) & ~np.isnan(target) & mask
    result = {"n": int(mask.sum())}
    if result["n"] < MIN_VALUES:
        return result
    predicted, target = predicted[mask], target[mask]
    result["mae"] = float(np.abs(predicted - target).mean())
    result["pearson_r"] = float(np.corrcoef(predicted, target)[0, 1]) if predicted.std() > 0 else None
    return result


def readout_statistics(
    outputs: list[str],
    target_band_power: np.ndarray,
    target_mav: np.ndarray,
) -> dict:
    """Validity rate, readable-second shares, and agreement of valid readouts with the targets.

    Args:
        outputs: Generated readout texts, one per image.
        target_band_power: Targets of shape `(n, 5, 30, 4)`.
        target_mav: Targets of shape `(n, 6, 30)`.

    Returns:
        Counts, `valid_rate`, `readable_eeg_eog`, `readable_chin`, and for each of the
        six quantities the number of compared seconds, mean absolute error, and Pearson
        correlation over readable seconds of valid readouts, and the standard deviation
        of the targets over all readable seconds.
    """
    n = len(outputs)
    predicted_band_power = np.full(target_band_power.shape, np.nan)
    predicted_mav = np.full(target_mav.shape, np.nan)
    valid = np.zeros(n, dtype=bool)
    for index, text in enumerate(outputs):
        band_power, mav, complete = parse_readout(text)
        valid[index] = is_valid_readout(band_power, mav, complete)
        if valid[index]:
            predicted_band_power[index], predicted_mav[index] = band_power, mav

    eeg_eog, chin = readable_seconds(target_band_power, target_mav)
    statistics = {
        "n_images": n,
        "valid_rate": float(valid.mean()),
        "readable_eeg_eog": float(eeg_eog.mean()),
        "readable_chin": float(chin.mean()),
    }
    comparisons = {
        band: (predicted_band_power[..., index], target_band_power[..., index], eeg_eog)
        for index, band in enumerate(BANDS)
    }
    comparisons["eeg_eog_mav"] = (predicted_mav[:, :N_EEG_EOG], target_mav[:, :N_EEG_EOG], eeg_eog)
    comparisons["chin_mav"] = (predicted_mav[:, N_EEG_EOG], target_mav[:, N_EEG_EOG], chin)
    for quantity, (predicted, target, mask) in comparisons.items():
        statistics[quantity] = _agreement(predicted, target, mask)
        statistics[quantity]["target_sd"] = float(target[mask].std()) if mask.any() else None
    return statistics


def load_targets(data_root: str | Path, records: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Collect the stored targets of the images referenced by readout records."""
    cache: dict[tuple[str, str], np.lib.npyio.NpzFile] = {}
    band_power, mav = [], []
    for record in records:
        key = (record["dataset"], record["recording"])
        if key not in cache:
            cache[key] = np.load(Path(data_root) / key[0] / "wpt_targets" / f"{key[1]}.npz")
        band_power.append(cache[key]["band_power"][record["epoch"]])
        mav.append(cache[key]["mav"][record["epoch"]])
    return np.stack(band_power), np.stack(mav)


def collect_readout_jobs(data_root: str | Path, datasets: list[str]) -> list[dict]:
    """Return one job `{id, dataset, recording, epoch, image}` per epoch image of the datasets."""
    jobs = []
    for dataset in datasets:
        images_dir = Path(data_root) / dataset / "images"
        for recording_dir in sorted(path for path in images_dir.iterdir() if path.is_dir()):
            for epoch, _, path in list_epoch_images(recording_dir):
                jobs.append({"id": f"{dataset}/{recording_dir.name}#{epoch}", "dataset": dataset,
                             "recording": recording_dir.name, "epoch": epoch, "image": str(path)})
    return jobs


def generate_readouts(
    client: VLLMClient,
    jobs: list[dict],
    output: str | Path,
    max_tokens: int = 4096,
    num_workers: int = 64,
) -> int:
    """Request a readout for every job through a vLLM client.

    Records `{id, dataset, recording, epoch, output}` are appended to `output`; jobs
    already present in the file are skipped.
    """
    output = Path(output)
    done = completed_keys(output)
    jobs = [job for job in jobs if (job["id"],) not in done]
    system_prompt = load_prompt("wpt")
    output.parent.mkdir(parents=True, exist_ok=True)
    chunk = 2000
    with open(output, "a", encoding="utf-8") as handle:
        for start in range(0, len(jobs), chunk):
            batch = jobs[start : start + chunk]
            results = client.complete_many(
                [wpt_messages(system_prompt, job["image"]) for job in batch],
                num_workers=num_workers, max_tokens=max_tokens,
            )
            for job, result in zip(batch, results):
                record = {key: job[key] for key in ("id", "dataset", "recording", "epoch")}
                handle.write(json.dumps({**record, "output": result["outputs"][0]}, ensure_ascii=False) + "\n")
            handle.flush()
    return len(jobs)


def evaluate_readouts(data_root: str | Path, readouts: str | Path) -> dict:
    """Compute the readout statistics per test set and pooled over all of them."""
    records = read_jsonl(readouts)
    results = {}
    groups = {name: [r for r in records if r["dataset"] == name] for name in sorted({r["dataset"] for r in records})}
    if len(groups) > 1:
        groups["Pooled"] = records
    for name, group in groups.items():
        band_power, mav = load_targets(data_root, group)
        results[name] = readout_statistics([record["output"] for record in group], band_power, mav)
    return results


def _run(args: argparse.Namespace) -> None:
    if args.step == "generate":
        if not args.model_path or not args.datasets:
            raise SystemExit("The generate step requires --model_path and --datasets.")
        jobs = collect_readout_jobs(args.data_root, args.datasets)
        jobs = jobs[: args.limit] if args.limit else jobs
        with open_vllm_client(
            args.model_path, api_base=args.api_base, serve=args.serve, launcher=args.vllm_launcher, port=args.port
        ) as client:
            count = generate_readouts(client, jobs, args.readouts, args.max_tokens, args.num_workers)
        print(f"Wrote {count} readouts to {args.readouts}")
        return
    results = evaluate_readouts(args.data_root, args.readouts)
    for name, statistics in results.items():
        cells = "  ".join(
            f"{quantity} {statistics[quantity].get('mae', float('nan')):.2f}/"
            f"{statistics[quantity].get('pearson_r') or float('nan'):.3f}"
            for quantity in QUANTITIES
        )
        print(f"{name:<10} n={statistics['n_images']:<7} valid {statistics['valid_rate']:.1%}  MAE/r: {cells}")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def register(subparsers, config: dict) -> None:
    """Add the `wpt-readout` sub-command."""
    parser = subparsers.add_parser(
        "wpt-readout", help="per-second waveform readouts of a model compared with signal-derived targets"
    )
    parser.add_argument("step", choices=["generate", "stats"],
                        help="generate: request the readouts from a vLLM server; stats: compare them with the targets")
    parser.add_argument("--data_root", default=config.get("data_root", "data"),
                        help="root of the preprocessed datasets")
    parser.add_argument("--readouts", required=True, help="JSON Lines file with the generated readouts")
    parser.add_argument("--datasets", nargs="+", default=config.get("datasets"), help="datasets to read out (generate)")
    parser.add_argument("--model_path", help="model directory (generate)")
    parser.add_argument("--max_tokens", type=int, default=config.get("max_tokens", 4096),
                        help="maximum number of generated tokens")
    parser.add_argument("--limit", type=int, help="read out at most this many images")
    parser.add_argument("--output", help="JSON file for the statistics (stats)")
    add_vllm_arguments(parser, config)
    parser.set_defaults(run=_run)
