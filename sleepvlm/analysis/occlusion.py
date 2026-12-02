"""Occlusion analysis: stage changes and withdrawn feature mentions after channel groups or the
adjacent epochs are zeroed in the waveform images."""

from __future__ import annotations

import argparse
import itertools
import json
import os
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import pandas as pd
from tqdm import tqdm

from sleepvlm import STAGES
from sleepvlm.analysis.attention import (
    FEATURES,
    RATIONALE_END,
    Contrast,
    affirmed_features,
    compare_test_sets,
    locate_phrases,
    rationale_span,
    recording_codes,
    write_table,
)
from sleepvlm.data.dataset import completed_keys
from sleepvlm.data.renderer import render_epoch
from sleepvlm.inference.vllm_client import VLLMClient, add_vllm_arguments, open_vllm_client
from sleepvlm.prompts import load_prompt

UNOCCLUDED = "unoccluded"
BOTH_ADJACENT = "both_adjacent"
# Channels zeroed in the preceding, target, and subsequent epoch images.
CHANNEL_GROUPS = {"EEG": ("F4", "C4", "O2"), "EOG": ("LOC", "ROC"), "Chin": ("Chin",)}
CONDITIONS = (UNOCCLUDED, *CHANNEL_GROUPS, BOTH_ADJACENT)
OCCLUDED_CONDITIONS = CONDITIONS[1:]
RENDERED_CONDITIONS = CONDITIONS[:-1]
FLAT_IMAGE = "flat.png"

# Channel group on which the scoring rules define each stage and feature.
STAGE_GROUPS = {"N2": "EEG", "N3": "EEG", "R": "EOG"}
FEATURE_GROUPS = {
    "alpha": "EEG",
    "k_complex": "EEG",
    "spindle": "EEG",
    "slow_wave": "EEG",
    "blink": "EOG",
    "rem": "EOG",
    "sem": "EOG",
}
# Unoccluded stages compared under occlusion of both adjacent epochs.
ADJACENT_TARGET_STAGES = ("N2", "R")
ADJACENT_CONTROL_STAGES = ("W", "N3")
ADJACENT_COMPARISON = f"adjacent:{','.join(ADJACENT_TARGET_STAGES)}>{','.join(ADJACENT_CONTROL_STAGES)}"

SAMPLING = {"temperature": 1e-6, "top_p": 0.8, "max_tokens": 1024}
CHUNK_SIZE = 2000
WINDOW_FIELDS = ("id", "dataset", "recording", "epoch", "stage", "images")
EPOCH_COLUMNS = ("dataset", "recording", "epoch")
WITHDRAWAL_COLUMNS = tuple(f"{feature}:{group}" for feature in FEATURE_GROUPS for group in CHANNEL_GROUPS)
OUTCOME_COLUMNS = (*EPOCH_COLUMNS, *CONDITIONS, *WITHDRAWAL_COLUMNS)


def iter_records(paths: Iterable[str | Path]) -> Iterator[dict]:
    """Yield the records of JSON Lines files one at a time."""
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def load_windows(predictions: Iterable[str | Path], limit: int | None = None) -> list[dict]:
    """Read the target epochs of prediction files as windows.

    Args:
        predictions: Prediction files with one inference record per target epoch.
        limit: Read at most this many target epochs.

    Returns:
        Windows `{id, dataset, recording, epoch, stage, images}`.
    """
    windows = ({field: record[field] for field in WINDOW_FIELDS} for record in iter_records(predictions))
    return list(itertools.islice(windows, limit or None))


def _by_recording(entries: Iterable[dict]) -> dict[tuple[str, str], list[dict]]:
    """Group windows or records by `(dataset, recording)` in the order of first appearance."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for entry in entries:
        groups.setdefault((entry["dataset"], entry["recording"]), []).append(entry)
    return groups


def occlude(epoch: np.ndarray, channels: Sequence[str], zeroed: Sequence[str]) -> np.ndarray:
    """Return a copy of an epoch with the named channels set to zero.

    Args:
        epoch: Filtered signals of shape `(n_channels, n_samples)`.
        channels: Channel names in the row order of `epoch`.
        zeroed: Names of the channels to zero.
    """
    occluded = np.array(epoch, dtype=np.float64)
    occluded[[row for row, name in enumerate(channels) if name in zeroed]] = 0.0
    return occluded


def condition_images(window: dict, image_dir: str | Path) -> dict[str, list[str]]:
    """Return the preceding, target, and subsequent epoch images of a window under every condition.

    The images of a recording lie in `<image_dir>/<dataset>/<recording>/`:

        unoccluded/<name>   epoch rendered from the stored signals
        EEG/<name>          F4, C4, and O2 zeroed
        EOG/<name>          LOC and ROC zeroed
        Chin/<name>         chin EMG zeroed
        flat.png            all channels zeroed

    `<name>` is the file name of the epoch image in the window. The first four conditions
    take all three images from their own directory; `both_adjacent` takes the unoccluded
    target epoch between two copies of `flat.png`.
    """
    directory = Path(image_dir) / window["dataset"] / window["recording"]
    names = [Path(image).name for image in window["images"]]
    images = {condition: [str(directory / condition / name) for name in names] for condition in RENDERED_CONDITIONS}
    flat = str(directory / FLAT_IMAGE)
    images[BOTH_ADJACENT] = [flat, images[UNOCCLUDED][1], flat]
    return images


def _epoch_index(name: str) -> int:
    return int(Path(name).stem.split("_")[0])


def _render(epoch: np.ndarray, channels: list[str], path: Path) -> bool:
    """Render an image unless it exists; return whether it was written."""
    if path.exists():
        return False
    unfinished = path.with_name(f"{path.stem}.part{path.suffix}")
    render_epoch(epoch, channels, unfinished)
    os.replace(unfinished, path)
    return True


def _render_recording(job: tuple[str, str, list[str]], data_root: Path, image_dir: Path) -> int:
    dataset, recording, names = job
    with np.load(data_root / dataset / "signals" / f"{recording}.npz") as arrays:
        signals, channels = arrays["signals"], [str(name) for name in arrays["channels"]]
    directory = image_dir / dataset / recording
    count = 0
    for name in names:
        epoch = signals[_epoch_index(name)]
        for condition in RENDERED_CONDITIONS:
            zeroed = CHANNEL_GROUPS.get(condition, ())
            count += _render(occlude(epoch, channels, zeroed), channels, directory / condition / name)
    count += _render(np.zeros(signals.shape[1:]), channels, directory / FLAT_IMAGE)
    return count


def render_conditions(
    windows: Iterable[dict],
    data_root: str | Path,
    image_dir: str | Path,
    num_processes: int = 8,
) -> int:
    """Render the images that the conditions of the given windows need (layout in `condition_images`).

    Every epoch that appears in a window is drawn from the stored signals
    `<data_root>/<dataset>/signals/<recording>.npz` once unoccluded and once per channel
    group; each recording gets one image with all channels zeroed. Zeroed channels
    appear as flat traces. Existing images are kept.

    Args:
        windows: Windows `{dataset, recording, images, ...}` of the target epochs.
        data_root: Root of the preprocessed datasets.
        image_dir: Directory that receives the images.
        num_processes: Parallel worker processes.

    Returns:
        Number of images written.
    """
    jobs = [
        (*key, sorted({Path(image).name for window in group for image in window["images"]}, key=_epoch_index))
        for key, group in _by_recording(windows).items()
    ]
    if not jobs:
        return 0
    render = partial(_render_recording, data_root=Path(data_root), image_dir=Path(image_dir))
    with Pool(min(num_processes, len(jobs))) as pool:
        return sum(tqdm(pool.imap_unordered(render, jobs), total=len(jobs), desc="Recordings"))


def output_path(output_dir: str | Path, dataset: str, recording: str) -> Path:
    """Return the output file of a recording."""
    return Path(output_dir) / dataset / f"{recording}.jsonl"


def generate(
    client: VLLMClient,
    windows: Iterable[dict],
    image_dir: str | Path,
    output_dir: str | Path,
    prompt: str = "sft_fine",
    num_workers: int = 64,
) -> int:
    """Stage every window under every condition through a vLLM client.

    One inference record per window and condition is appended to
    `<output_dir>/<dataset>/<recording>.jsonl`; it holds the images of the condition and
    the added field `condition`. Requests already answered in these files are skipped.

    Args:
        client: Client of the vLLM server.
        windows: Windows `{id, dataset, recording, epoch, stage, images}` of the target epochs.
        image_dir: Directory with the images from `render_conditions`.
        output_dir: Directory that receives one output file per recording.
        prompt: Name of the staging prompt.
        num_workers: Number of concurrent requests.

    Returns:
        Number of records written.
    """
    jobs = []
    for key, group in _by_recording(windows).items():
        path = output_path(output_dir, *key)
        done = completed_keys(path, ("id", "condition"))
        jobs += [
            {**window, "images": images, "condition": condition}
            for window in group
            for condition, images in condition_images(window, image_dir).items()
            if (window["id"], condition) not in done
        ]
    system_prompt = load_prompt(prompt)
    for start in range(0, len(jobs), CHUNK_SIZE):
        records = client.stage_windows(
            jobs[start : start + CHUNK_SIZE], system_prompt, num_workers=num_workers, **SAMPLING
        )
        for key, group in _by_recording(records).items():
            path = output_path(output_dir, *key)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in group)
    return len(jobs)


def read_output(output: str) -> tuple[str | None, set[str]]:
    """Return the stage of a staging output and the features that its rationale affirms.

    The stage is the value of the `sleep_stage` field, or `None` when the field holds none
    of the five stages. Feature mentions are matched in the rationale field. In an output
    without that field, they are matched in the text that precedes the `applicable_rules`
    field, or in the whole output when that field is absent too.
    """
    phrases = locate_phrases(output)
    stage = next((name.removeprefix("stage:") for name in phrases if name.startswith("stage:")), None)
    if rationale_span(output) is not None:
        return stage, {name.removeprefix("feature:") for name in phrases if name.startswith("feature:")}
    rules_field = RATIONALE_END.search(output)
    return stage, set(affirmed_features(output[: rules_field.start()] if rules_field else output))


def epoch_outcomes(records: Iterable[dict]) -> pd.DataFrame:
    """Compare the occluded outputs of every epoch with its unoccluded output.

    Args:
        records: Inference records with the field `condition`, one per epoch and condition.

    Returns:
        One row per epoch whose unoccluded output holds a stage and that has an output
        under every condition, with the columns

            dataset, recording, epoch       the epoch
            unoccluded                      stage of the unoccluded output
            EEG, EOG, Chin, both_adjacent   stage of the occluded output, `None` without one
            <feature>:<channel group>       1.0 when the occluded rationale no longer affirms
                                            the feature, 0.0 when it still does, NaN when
                                            the unoccluded rationale does not affirm it
    """
    outputs: dict[tuple, dict[str, tuple[str | None, set[str]]]] = {}
    for record in records:
        key = tuple(record[column] for column in EPOCH_COLUMNS)
        conditions = outputs.setdefault(key, {})
        if record["condition"] in conditions:
            raise ValueError(f"Several outputs for condition {record['condition']!r} of epoch {key}.")
        conditions[record["condition"]] = read_output(record["output"])

    rows = []
    for key, conditions in outputs.items():
        if any(condition not in conditions for condition in CONDITIONS):
            continue
        stage, affirmed = conditions[UNOCCLUDED]
        if stage is None:
            continue
        row = [*key, stage, *(conditions[condition][0] for condition in OCCLUDED_CONDITIONS)]
        for feature in FEATURE_GROUPS:
            for group in CHANNEL_GROUPS:
                withdrawn = float(feature not in conditions[group][1])
                row.append(withdrawn if feature in affirmed else np.nan)
        rows.append(row)
    return pd.DataFrame(rows, columns=list(OUTCOME_COLUMNS))


def _file_outcomes(path: Path) -> pd.DataFrame:
    return epoch_outcomes(iter_records([path]))


def load_outcomes(output_dir: str | Path, num_processes: int = 8) -> pd.DataFrame:
    """Read the output files `<output_dir>/<dataset>/<recording>.jsonl` into one table of `epoch_outcomes`.

    Args:
        output_dir: Directory with the output files from `generate`.
        num_processes: Parallel worker processes.
    """
    paths = sorted(Path(output_dir).glob("*/*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No output files found under {output_dir}.")
    with Pool(min(num_processes, len(paths))) as pool:
        tables = list(tqdm(pool.imap(_file_outcomes, paths), total=len(paths), desc="Outputs"))
    tables = [table for table in tables if len(table)]
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=list(OUTCOME_COLUMNS))


def _channel_group_comparisons(kind: str, indicated: dict[str, str]) -> Iterator[tuple[str, str, str, str]]:
    """Yield `(name, key, group, other)`: each key under its channel group against each other group."""
    for key, group in indicated.items():
        for other in CHANNEL_GROUPS:
            if other != group:
                yield f"{kind}:{key}|{group}>{other}", key, group, other


def _recording_average(values: np.ndarray, recordings: np.ndarray) -> float | None:
    """Mean across recordings of the recording-level mean; NaN values are left out."""
    recordings = recordings[~np.isnan(values)]
    values = values[~np.isnan(values)]
    if not len(values):
        return None
    counts = np.bincount(recordings)
    sums = np.bincount(recordings, weights=values)
    return float((sums[counts > 0] / counts[counts > 0]).mean())


def outcome_statistics(outcomes: pd.DataFrame) -> dict:
    """Compute the occlusion statistics from the table of `epoch_outcomes`.

    A stage change is an occluded output whose stage differs from the unoccluded stage of
    the epoch or that holds no stage. Rates are averaged within recordings and then across
    recordings. Twenty-one comparisons are made between a target and a control rate:

    - `stage:N2|EEG>EOG`, `stage:N2|EEG>Chin`, and likewise for N3 (EEG) and R (EOG):
      stage change rate of the epochs with that unoccluded stage when the channel group
      of the stage is occluded, against the rate when another channel group is occluded;
    - `feature:alpha|EEG>EOG`, `feature:alpha|EEG>Chin`, and likewise for K complexes,
      sleep spindles, and slow waves (EEG) and eye blinks, REMs, and SEMs (EOG): mention
      withdrawal rate among the epochs whose unoccluded rationale affirms the feature,
      for the same pairs of channel groups;
    - `adjacent:N2,R>W,N3`: stage change rate when both adjacent epochs are occluded, of
      the epochs with unoccluded stage N2 or R against those with W or N3.

    Recordings with epochs in both conditions of a comparison are paired. Each test set
    and the set of all recordings get one-sided paired comparisons with a Holm correction
    across the comparisons.

    Returns:
        `n_epochs`, `n_recordings`, and `unparsed_occluded_share` (share of the occluded
        outputs without a stage); `test_sets` with the comparisons of each test set and
        `overall` with those over all recordings, where each entry also holds
        `cliffs_delta_range` and `max_p_holm` across the test sets; `stage_change_rate`
        by unoccluded stage and occluded condition and `mention_withdrawal_rate` by
        feature and channel group, both over all recordings. A rate without epochs is `None`.
    """
    if outcomes.empty:
        raise ValueError("No epoch has a stage in its unoccluded output and outputs under all conditions.")
    recordings = recording_codes(outcomes)
    stage = outcomes[UNOCCLUDED].to_numpy(dtype=object)
    changed = {
        condition: (outcomes[condition].to_numpy(dtype=object) != stage).astype(np.float64)
        for condition in OCCLUDED_CONDITIONS
    }
    withdrawn = {column: outcomes[column].to_numpy(dtype=np.float64) for column in WITHDRAWAL_COLUMNS}

    contrasts = {}
    for name, key, group, other in _channel_group_comparisons("stage", STAGE_GROUPS):
        rows = np.flatnonzero(stage == key)
        contrasts[name] = Contrast(rows, changed[group][rows], rows, changed[other][rows])
    for name, key, group, other in _channel_group_comparisons("feature", FEATURE_GROUPS):
        rows = np.flatnonzero(~np.isnan(withdrawn[f"{key}:{group}"]))
        contrasts[name] = Contrast(
            rows, withdrawn[f"{key}:{group}"][rows], rows, withdrawn[f"{key}:{other}"][rows]
        )
    target_rows = np.flatnonzero(np.isin(stage, ADJACENT_TARGET_STAGES))
    control_rows = np.flatnonzero(np.isin(stage, ADJACENT_CONTROL_STAGES))
    contrasts[ADJACENT_COMPARISON] = Contrast(
        target_rows, changed[BOTH_ADJACENT][target_rows], control_rows, changed[BOTH_ADJACENT][control_rows]
    )

    n_unparsed = int(sum(outcomes[condition].isna().sum() for condition in OCCLUDED_CONDITIONS))
    return {
        "n_epochs": len(outcomes),
        "n_recordings": int(recordings.max()) + 1,
        "unparsed_occluded_share": n_unparsed / (len(outcomes) * len(OCCLUDED_CONDITIONS)),
        **compare_test_sets(contrasts, recordings, outcomes["dataset"].to_numpy(dtype=object)),
        "stage_change_rate": {
            label: {
                condition: _recording_average(changed[condition][stage == label], recordings[stage == label])
                for condition in OCCLUDED_CONDITIONS
            }
            for label in STAGES
        },
        "mention_withdrawal_rate": {
            feature: {
                group: _recording_average(withdrawn[f"{feature}:{group}"], recordings)
                for group in CHANNEL_GROUPS
            }
            for feature in FEATURE_GROUPS
        },
    }


def occlusion_statistics(records: Iterable[dict]) -> dict:
    """Compute the occlusion statistics of inference records.

    Every occluded output is compared with the unoccluded output of the same epoch.
    Epochs whose unoccluded output holds no stage are left out; an occluded output
    without a stage counts as a stage change.

    Args:
        records: Inference records with the field `condition`, one per epoch and
            condition; `dataset` names the test set.

    Returns:
        The result of `outcome_statistics`.
    """
    return outcome_statistics(epoch_outcomes(records))


def comparison_labels() -> dict[str, tuple[str, str]]:
    """Return the stage or feature and the pair of compared conditions of each of the 21 comparisons.

    The comparison of the stages under occlusion of both adjacent epochs is labeled by that
    condition and the pair of compared stage groups.
    """
    labels = {}
    for name, key, group, other in _channel_group_comparisons("stage", STAGE_GROUPS):
        labels[name] = (f"Stage {key}", f"{group} vs. {other}")
    for name, key, group, other in _channel_group_comparisons("feature", FEATURE_GROUPS):
        labels[name] = (FEATURES[key].name, f"{group} vs. {other}")
    stages = f"{', '.join(ADJACENT_TARGET_STAGES)} vs. {', '.join(ADJACENT_CONTROL_STAGES)}"
    labels[ADJACENT_COMPARISON] = ("Both adjacent epochs", stages)
    return labels


def table_rows(results: dict) -> list[dict]:
    """Return one table row per comparison from the result of `occlusion_statistics`.

    Target and control rates are in percent, per test set and over all recordings
    (`overall`). `cliffs_delta` is the overall effect size with its range across test sets,
    and `max_p_holm` the largest Holm-corrected p-value among the test sets. Cells of
    comparisons with too few paired recordings are `None`.
    """
    groups = {**results["test_sets"], "overall": results["overall"]}
    rows = []
    for name, (label, contrast) in comparison_labels().items():
        row: dict[str, Any] = {"comparison": name, "label": label, "contrast": contrast}
        for group, comparisons in groups.items():
            for condition in ("target", "control"):
                value = comparisons[name].get(condition)
                row[f"{group}_{condition}"] = None if value is None else 100 * value
        overall = results["overall"][name]
        low, high = overall.get("cliffs_delta_range", (None, None))
        row.update(
            cliffs_delta=overall.get("cliffs_delta"),
            cliffs_delta_min=low,
            cliffs_delta_max=high,
            max_p_holm=overall.get("max_p_holm"),
        )
        rows.append(row)
    return rows


def _print_rates(title: str, rates: dict[str, dict[str, float | None]], labels: dict[str, str]) -> None:
    conditions = list(next(iter(rates.values())))
    print(f"{title:<24}" + "".join(f"{condition:>15}" for condition in conditions))
    for key, row in rates.items():
        cells = ("" if row[condition] is None else f"{100 * row[condition]:.1f}" for condition in conditions)
        print(f"{labels[key]:<24}" + "".join(f"{cell:>15}" for cell in cells))


def _print_table(rows: list[dict]) -> None:
    widths = (30, 22, 22, 20, 24, 0)
    header = ("Comparison", "Stage / feature", "Occluded vs. control", "Target/control (%)",
              "Cliff's delta (range)", "Max p")
    print("".join(f"{name:<{width}}" for name, width in zip(header, widths)))
    for row in rows:
        rates = delta = p_value = ""
        if row["overall_target"] is not None:
            rates = f"{row['overall_target']:.1f} / {row['overall_control']:.1f}"
            delta = f"{row['cliffs_delta']:.2f}"
        if row["max_p_holm"] is not None:
            delta += f" ({row['cliffs_delta_min']:.2f} to {row['cliffs_delta_max']:.2f})"
            p_value = f"{row['max_p_holm']:.3g}"
        values = (row["comparison"], row["label"], row["contrast"], rates, delta, p_value)
        print("".join(f"{value:<{width}}" for value, width in zip(values, widths)))


def _run(args: argparse.Namespace) -> None:
    image_dir = Path(args.occlusion_dir) / "images"
    output_dir = Path(args.occlusion_dir) / "outputs"
    if args.step == "stats":
        results = outcome_statistics(load_outcomes(output_dir, num_processes=args.num_processes))
        rows = table_rows(results)
        print(
            f"{results['n_epochs']} epochs of {results['n_recordings']} recordings in "
            f"{len(results['test_sets'])} test set(s): {', '.join(results['test_sets'])}"
        )
        print(f"Occluded outputs without a stage: {results['unparsed_occluded_share']:.3%}")
        stage_labels = {stage: f"Stage {stage}" for stage in STAGES}
        _print_rates("Stage change (%)", results["stage_change_rate"], stage_labels)
        feature_labels = {key: FEATURES[key].name for key in FEATURE_GROUPS}
        _print_rates("Mention withdrawal (%)", results["mention_withdrawal_rate"], feature_labels)
        _print_table(rows)
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        if args.table:
            write_table(args.table, rows)
        return

    if not args.predictions:
        raise SystemExit(f"The {args.step} step requires --predictions.")
    windows = load_windows(args.predictions, args.limit)
    if args.step == "render":
        count = render_conditions(windows, args.data_root, image_dir, num_processes=args.num_processes)
        print(f"Rendered {count} images into {image_dir}")
        return

    if not args.model_path:
        raise SystemExit("The generate step requires --model_path.")
    with open_vllm_client(
        args.model_path, api_base=args.api_base, serve=args.serve, launcher=args.vllm_launcher, port=args.port
    ) as client:
        count = generate(
            client, windows, image_dir, output_dir, prompt=args.prompt, num_workers=args.num_workers
        )
    print(f"Wrote {count} records to {output_dir}")


def register(subparsers, config: dict) -> None:
    """Add the `occlusion` sub-command."""
    parser = subparsers.add_parser(
        "occlusion", help="stage changes and withdrawn feature mentions under occlusion"
    )
    parser.add_argument("step", choices=["render", "generate", "stats"],
                        help="render: draw the images of all conditions; generate: stage every epoch under "
                             "every condition through a vLLM server; stats: compute the comparisons")
    parser.add_argument("--occlusion_dir", required=True,
                        help="directory with the images (images/) and outputs (outputs/) of all conditions")
    parser.add_argument("--predictions", nargs="+",
                        help="prediction files from scripts/infer.py with the target epochs "
                             "(render, generate)")
    parser.add_argument("--data_root", default=config.get("data_root", "data"),
                        help="root of the preprocessed datasets with the stored signals (render)")
    parser.add_argument("--model_path", default=config.get("model_path"), help="model directory (generate)")
    parser.add_argument("--prompt", default=config.get("prompt", "sft_fine"),
                        help="name of the staging prompt in sleepvlm/prompts (generate)")
    parser.add_argument("--limit", type=int, help="read at most this many target epochs (render, generate)")
    parser.add_argument("--num_processes", type=int, default=config.get("num_processes", 8),
                        help="parallel worker processes (render, stats)")
    parser.add_argument("--output", help="JSON file for the statistics (stats)")
    parser.add_argument("--table", help="CSV file for the table of comparisons (stats)")
    add_vllm_arguments(parser, config)
    parser.set_defaults(run=_run)
