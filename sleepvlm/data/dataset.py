"""Epoch windows and training-set construction.

Preprocessed data follow one layout per dataset:

    <data_root>/<dataset>/images/<recording>/<epoch>_<stage>.png   annotated recordings
    <data_root>/<dataset>/images/<recording>/<epoch>.png           unannotated recordings
    <data_root>/<dataset>/wpt_targets/<recording>.npz              per-second targets
    <data_root>/<dataset>/signals/<recording>.npz                  filtered signals
"""

from __future__ import annotations

import csv
import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

from sleepvlm import STAGES
from sleepvlm.data.wpt_targets import format_readout
from sleepvlm.prompts import load_prompt, staging_messages, staging_prompt_name, wpt_messages

_IMAGE_NAME = re.compile(r"^(\d+)(?:_([A-Za-z0-9]+))?\.png$")

# Epochs showing fewer channels than this are left out of pre-training.
MIN_WPT_CHANNELS = 4


@dataclass
class Window:
    """A target epoch with its preceding and subsequent epochs.

    Attributes:
        id: `<recording>#<epoch>`.
        dataset: Dataset name.
        recording: Recording identifier.
        epoch: Index of the target epoch within the recording.
        stage: Ground-truth stage of the target epoch, or `None` when unannotated.
        images: Paths of the preceding, target, and subsequent epoch images.
    """

    id: str
    dataset: str
    recording: str
    epoch: int
    stage: str | None
    images: list[str]


def read_jsonl(path: str | Path) -> list[dict]:
    """Read a JSON Lines file."""
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def completed_keys(path: str | Path, fields: Sequence[str] = ("id",)) -> set[tuple]:
    """Return the values of `fields` for every record of an append-only JSON Lines file.

    A final line without a line break, left by an interrupted writer, is removed from
    the file. A missing file yields an empty set.
    """
    path = Path(path)
    if not path.exists():
        return set()
    keys, n_bytes = set(), 0
    with open(path, "rb") as handle:
        for line in handle:
            if not line.endswith(b"\n"):
                break
            n_bytes += len(line)
            if line.strip():
                record = json.loads(line)
                keys.add(tuple(record[field] for field in fields))
    if n_bytes < path.stat().st_size:
        with open(path, "r+b") as handle:
            handle.truncate(n_bytes)
    return keys


def write_jsonl(path: str | Path, records: Iterable[dict]) -> int:
    """Write records to a JSON Lines file and return their number."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def list_epoch_images(recording_dir: str | Path) -> list[tuple[int, str | None, Path]]:
    """Return `(epoch, stage, path)` for the images of a recording, in epoch order."""
    epochs = []
    for path in Path(recording_dir).iterdir():
        match = _IMAGE_NAME.match(path.name)
        if match:
            epochs.append((int(match.group(1)), match.group(2), path))
    return sorted(epochs, key=lambda item: item[0])


def iter_windows(
    images_dir: str | Path,
    dataset: str,
    recordings: Iterable[str] | None = None,
) -> Iterator[Window]:
    """Yield a window for every scoreable target epoch under `images_dir`.

    A target epoch needs the images of the epochs directly before and after it, so the
    first and last epochs of a recording serve as context only. Epochs without a stage
    label (`U`) are used as context but not as targets.
    """
    images_dir = Path(images_dir)
    if recordings is None:
        recordings = sorted(path.name for path in images_dir.iterdir() if path.is_dir())
    for recording in recordings:
        epochs = list_epoch_images(images_dir / recording)
        for position in range(1, len(epochs) - 1):
            epoch, stage, _ = epochs[position]
            if stage is not None and stage not in STAGES:
                continue
            if epochs[position - 1][0] != epoch - 1 or epochs[position + 1][0] != epoch + 1:
                continue
            yield Window(
                id=f"{recording}#{epoch}",
                dataset=dataset,
                recording=recording,
                epoch=epoch,
                stage=stage,
                images=[str(epochs[position + offset][2]) for offset in (-1, 0, 1)],
            )


def window_record(window: Window) -> dict:
    """Return the JSON-serializable form of a window."""
    return asdict(window)


def _with_target(messages: list[dict], target: str) -> list[dict]:
    return messages + [{"role": "assistant", "content": f"```json\n{target}\n```"}]


def wpt_recordings(data_root: str | Path, datasets: Iterable[str]) -> list[tuple[str, str]]:
    """Return `(dataset, recording)` for every recording with images and pre-training targets."""
    data_root = Path(data_root)
    found = []
    for dataset in datasets:
        for recording_dir in sorted(path for path in (data_root / dataset / "images").iterdir() if path.is_dir()):
            if (data_root / dataset / "wpt_targets" / f"{recording_dir.name}.npz").exists():
                found.append((dataset, recording_dir.name))
    return found


def build_wpt_records(data_root: str | Path, dataset: str, recording: str) -> Iterator[dict]:
    """Yield the pre-training samples of one recording, one per epoch image.

    Image paths in the records are relative to `data_root`.
    """
    data_root = Path(data_root)
    system_prompt = load_prompt("wpt")
    targets = np.load(data_root / dataset / "wpt_targets" / f"{recording}.npz")
    band_power, mav = targets["band_power"], targets["mav"]
    for epoch, _, path in list_epoch_images(data_root / dataset / "images" / recording):
        if epoch >= len(mav):
            continue
        n_channels = int((~np.isnan(mav[epoch]).any(axis=1)).sum())
        if n_channels < MIN_WPT_CHANNELS:
            continue
        yield {
            "id": f"{dataset}/{recording}#{epoch}",
            "messages": _with_target(
                wpt_messages(system_prompt, path.relative_to(data_root).as_posix()),
                format_readout(band_power[epoch], mav[epoch]),
            ),
        }


def split_recordings(recordings: list, val_ratio: float, seed: int) -> tuple[list, list]:
    """Split recordings into training and validation lists."""
    recordings = sorted(recordings)
    random.Random(seed).shuffle(recordings)
    n_val = int(len(recordings) * val_ratio)
    return sorted(recordings[n_val:]), sorted(recordings[:n_val])


def _parse_rules(text: str) -> list[str]:
    return [rule.strip() for rule in (text or "").split(",") if rule.strip()]


def staging_target(
    stage: str,
    rules: list[str] | None = None,
    rationale: str | None = None,
) -> str:
    """Format the JSON object the model generates for one target epoch."""
    fields = []
    if rationale is not None:
        fields.append(f'  "reasoning_text": {json.dumps(rationale, ensure_ascii=False)}')
    if rules is not None:
        fields.append(f'  "applicable_rules": {json.dumps(rules, ensure_ascii=False)}')
    fields.append(f'  "sleep_stage": "{stage}"')
    return "{\n" + ",\n".join(fields) + "\n}"


def build_sft_records(
    massex_dir: str | Path,
    subjects: dict[str, list[str]],
    dataset: str = "MASS-SS3",
    with_rules: bool = True,
) -> Iterator[dict]:
    """Yield supervised fine-tuning samples from the MASS-EX annotations.

    Args:
        massex_dir: Root of the MASS-EX repository.
        subjects: Subject identifiers per annotation track, e.g.
            `{"fine": [...], "coarse": [...]}`. Fine samples supervise the rationale,
            rule identifiers, and stage; coarse samples the rule identifiers and stage.
        dataset: Dataset directory that holds the rendered MASS-SS3 images.
        with_rules: Set to `False` to drop the scoring rules from the prompt and the
            rule identifiers from the targets.
    """
    for track, subject_ids in subjects.items():
        with_rationale = track == "fine"
        system_prompt = load_prompt(staging_prompt_name(with_rationale, with_rules))
        for subject in subject_ids:
            csv_path = Path(massex_dir) / "annotations" / track / f"{subject}.csv"
            with open(csv_path, encoding="utf-8", newline="") as handle:
                rows = sorted(csv.DictReader(handle), key=lambda row: int(row["N"]))
            for position in range(1, len(rows) - 1):
                row = rows[position]
                rules = _parse_rules(row.get("applicable_rules", ""))
                rationale = (row.get("reasoning_text") or "").replace("\n", " ").strip()
                if not rules or (with_rationale and not rationale):
                    continue
                images = [
                    f"{dataset}/images/{subject}/{neighbor['N']}_{neighbor['Stage']}.png"
                    for neighbor in rows[position - 1 : position + 2]
                ]
                target = staging_target(
                    row["Stage"],
                    rules if with_rules else None,
                    rationale if with_rationale else None,
                )
                yield {
                    "id": f"{subject}#{row['N']}",
                    "track": track,
                    "messages": _with_target(staging_messages(system_prompt, images), target),
                }

