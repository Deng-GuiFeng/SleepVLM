#!/usr/bin/env python
"""Build the training files for waveform-perceptual pre-training (WPT) and
rule-grounded supervised fine-tuning (SFT).

Examples:
    python scripts/prepare_data.py --stage wpt --datasets MASS-SS2 MASS-SS4 MASS-SS5 --output_dir data/wpt
    python scripts/prepare_data.py --stage sft --output_dir data/sft
    python scripts/prepare_data.py --stage sft --tracks fine --output_dir data/sft_fine_only
    python scripts/prepare_data.py --stage sft --no-rules --output_dir data/sft_no_rules
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from sleepvlm.data.dataset import (
    build_sft_records,
    build_wpt_records,
    split_recordings,
    wpt_recordings,
    write_jsonl,
)


def prepare_wpt(args: argparse.Namespace) -> dict:
    """Write `train.jsonl` (and `val.jsonl` when a validation share is held out)."""
    recordings = wpt_recordings(args.data_root, args.datasets)
    if not recordings:
        raise SystemExit("No pre-training data found; run scripts/preprocess.py with --wpt_targets first.")
    summary = {}
    splits = dict(zip(("train", "val"), split_recordings(recordings, args.val_ratio, args.seed)))
    for name, subset in splits.items():
        if not subset:
            continue
        records = (
            record
            for dataset, recording in tqdm(subset, desc=name)
            for record in build_wpt_records(args.data_root, dataset, recording)
        )
        summary[f"{name}_samples"] = write_jsonl(Path(args.output_dir) / f"{name}.jsonl", records)
        summary[f"{name}_recordings"] = len(subset)
    return summary


def prepare_sft(args: argparse.Namespace) -> dict:
    """Write `train.jsonl` from the MASS-EX annotations of the training subjects."""
    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    subjects = {"fine": split["fine_train_subjects"]}
    if args.tracks == "fine+coarse":
        subjects["coarse"] = split["coarse_train_subjects"]
    records = list(build_sft_records(args.massex_dir, subjects, args.dataset, with_rules=not args.no_rules))
    random.Random(args.seed).shuffle(records)
    write_jsonl(Path(args.output_dir) / "train.jsonl", records)
    counts = Counter(record["track"] for record in records)
    return {"train_samples": len(records), **{f"{track}_samples": n for track, n in counts.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=["wpt", "sft"], help="training stage")
    parser.add_argument("--data_root", default="data", help="root of the preprocessed datasets")
    parser.add_argument("--output_dir", required=True, help="directory for the training files")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    wpt = parser.add_argument_group("WPT")
    wpt.add_argument("--datasets", nargs="+", default=["MASS-SS2", "MASS-SS4", "MASS-SS5"],
                     help="dataset directories under --data_root used as unannotated data")
    wpt.add_argument("--val_ratio", type=float, default=0.0, help="share of recordings held out for validation")
    sft = parser.add_argument_group("SFT")
    sft.add_argument("--massex_dir", default="MASS-EX", help="root of the MASS-EX annotations")
    sft.add_argument("--split", default="configs/splits/mass_ex.json", help="subject split file")
    sft.add_argument("--dataset", default="MASS-SS3", help="dataset directory holding the MASS-SS3 images")
    sft.add_argument("--tracks", default="fine+coarse", choices=["fine+coarse", "fine"],
                     help="annotation tracks to include")
    sft.add_argument("--no-rules", action="store_true",
                     help="omit the scoring rules from the prompt and the rule identifiers from the targets")
    args = parser.parse_args()

    summary = prepare_wpt(args) if args.stage == "wpt" else prepare_sft(args)
    output_dir = Path(args.output_dir)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
