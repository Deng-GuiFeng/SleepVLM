#!/usr/bin/env python
r"""Filter PSG recordings and render every 30-s epoch as a waveform image.

Outputs under `--output_dir`:

    images/<recording>/<epoch>_<stage>.png    one image per epoch (`<epoch>.png` when unannotated)
    signals/<recording>.npz                   filtered 100 Hz signals        (--save_signals)
    wpt_targets/<recording>.npz               per-second pre-training targets (--wpt_targets)

Examples:
    python scripts/preprocess.py --loader mass --input_dir data/raw/MASS/SS3 --output_dir data/MASS-SS3
    python scripts/preprocess.py --loader mass --input_dir data/raw/MASS/SS2 --output_dir data/MASS-SS2 \
        --unannotated --wpt_targets
"""

from __future__ import annotations

import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from tqdm import tqdm

from sleepvlm.data.loaders import LOADERS, get_loader
from sleepvlm.data.renderer import render_recording
from sleepvlm.data.wpt_targets import recording_targets


def process_recording(recording_id: str, args: argparse.Namespace) -> tuple[str, int | str]:
    """Process one recording; return its identifier and epoch count or an error message."""
    loader = get_loader(args.loader)
    options = {"annotated": not args.unannotated} if args.loader == "mass" else {}
    try:
        recording = loader.load_recording(args.input_dir, recording_id, **options)
    except Exception as error:
        return recording_id, f"{type(error).__name__}: {error}"

    output_dir = Path(args.output_dir)
    render_recording(
        recording.signals, recording.channels, recording.stages, output_dir / "images" / recording_id
    )
    if args.save_signals:
        path = output_dir / "signals" / f"{recording_id}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"signals": recording.signals.astype(np.float32), "channels": np.array(recording.channels)}
        if recording.stages is not None:
            arrays["stages"] = np.array(recording.stages)
        np.savez_compressed(path, **arrays)
    if args.wpt_targets:
        path = output_dir / "wpt_targets" / f"{recording_id}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        band_power, mav = recording_targets(recording.signals.astype(np.float32), recording.channels)
        np.savez_compressed(path, band_power=band_power, mav=mav)
    return recording_id, len(recording.signals)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--loader", required=True, choices=LOADERS, help="dataset loader")
    parser.add_argument("--input_dir", required=True, help="directory with the raw recordings")
    parser.add_argument("--output_dir", required=True, help="dataset directory for the outputs")
    parser.add_argument("--recordings", nargs="+", help="recording identifiers (default: all found)")
    parser.add_argument("--unannotated", action="store_true", help="MASS only: ignore sleep-stage annotations")
    parser.add_argument("--save_signals", action="store_true", help="store the filtered signals")
    parser.add_argument("--wpt_targets", action="store_true", help="store the per-second band-power and mean-absolute-value targets")
    parser.add_argument("--num_processes", type=int, default=8, help="parallel worker processes")
    args = parser.parse_args()

    recordings = args.recordings or get_loader(args.loader).list_recordings(args.input_dir)
    if not recordings:
        raise SystemExit(f"No recordings found under {args.input_dir}.")

    failures = []
    n_epochs = 0
    with Pool(min(args.num_processes, len(recordings))) as pool:
        results = pool.imap_unordered(partial(process_recording, args=args), recordings)
        for recording_id, outcome in tqdm(results, total=len(recordings), desc="Recordings"):
            if isinstance(outcome, str):
                failures.append((recording_id, outcome))
            else:
                n_epochs += outcome
    print(f"Rendered {n_epochs} epochs from {len(recordings) - len(failures)} recordings into {args.output_dir}")
    for recording_id, message in failures:
        print(f"Failed: {recording_id}: {message}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
