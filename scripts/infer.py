#!/usr/bin/env python
r"""Stage sleep epochs with a SleepVLM checkpoint.

Each target epoch is staged from its image together with the preceding and
subsequent epoch images. The output is a JSON Lines file with one record per
target epoch (stage, rule identifiers, rationale, and the raw model output).

Examples:
    # High-throughput inference against a running vLLM server
    python scripts/infer.py --backend vllm --model_path models/SleepVLM-3B \
        --images data/MASS-SS1/images --output outputs/predictions/MASS-SS1.jsonl

    # Start the vLLM server for the duration of the run
    python scripts/infer.py --backend vllm --serve --model_path models/SleepVLM-3B \
        --images data/MASS-SS1/images --output outputs/predictions/MASS-SS1.jsonl

    # Local inference with Transformers on three epoch images
    python scripts/infer.py --backend hf --model_path models/SleepVLM-3B \
        --epoch_images assets/quickstart/epoch_prev.png assets/quickstart/epoch_curr.png \
        assets/quickstart/epoch_next.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from sleepvlm.data.dataset import completed_keys, iter_windows, window_record
from sleepvlm.inference.vllm_client import add_vllm_arguments, open_vllm_client
from sleepvlm.prompts import load_prompt

CHUNK_SIZE = 2000


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/inference.yaml", help="YAML file with default settings")
    parser.add_argument("--backend", choices=["vllm", "hf"], help="inference backend")
    parser.add_argument("--model_path", help="model directory")
    parser.add_argument("--prompt", help="name of the staging prompt in sleepvlm/prompts")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", help="directory with one sub-directory of epoch images per recording")
    source.add_argument("--epoch_images", nargs=3, metavar=("PRECEDING", "TARGET", "SUBSEQUENT"),
                        help="stage a single epoch from three image files and print the result")
    parser.add_argument("--dataset", help="dataset name stored in the records (default: name of the directory that contains --images)")
    parser.add_argument("--recordings", nargs="+", help="recordings to process (default: all)")
    parser.add_argument("--split", help="subject split file; use with --subset")
    parser.add_argument("--subset", help="key of the split file listing the recordings to process")
    parser.add_argument("--limit", type=int, help="process at most this many target epochs")
    parser.add_argument("--output", help="output JSON Lines file; existing records are kept and skipped")
    parser.add_argument("--temperature", type=float, help="sampling temperature (vLLM backend)")
    parser.add_argument("--top_p", type=float, help="nucleus sampling threshold (vLLM backend)")
    parser.add_argument("--max_tokens", type=int, help="maximum number of generated tokens")
    parser.add_argument("--batch_size", type=int, help="batch size (Transformers backend)")
    add_vllm_arguments(parser, {"num_workers": None, "port": None, "vllm_launcher": None})
    return parser


def load_settings(args: argparse.Namespace) -> dict:
    """Merge the YAML defaults with the options given on the command line."""
    settings = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    settings.update({key: value for key, value in vars(args).items() if value is not None and value is not False})
    return settings


def collect_windows(settings: dict) -> list[dict]:
    """Return the windows to stage as JSON-serializable records."""
    if settings.get("epoch_images"):
        images = settings["epoch_images"]
        return [{"id": Path(images[1]).stem, "dataset": None, "recording": None, "epoch": None,
                 "stage": None, "images": images}]
    recordings = settings.get("recordings")
    if settings.get("split"):
        recordings = json.loads(Path(settings["split"]).read_text(encoding="utf-8"))[settings["subset"]]
    dataset = settings.get("dataset") or Path(settings["images"]).resolve().parent.name
    windows = [window_record(window) for window in iter_windows(settings["images"], dataset, recordings)]
    return windows[: settings["limit"]] if settings.get("limit") else windows


def write_records(records: list[dict], output: Path | None) -> None:
    """Append records to `output`, or print them when no file is given."""
    if output is None:
        for record in records:
            print(json.dumps(record, ensure_ascii=False, indent=2))
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "a", encoding="utf-8") as handle:
        handle.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in records)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if bool(args.split) != bool(args.subset):
        parser.error("--split and --subset must be given together")
    settings = load_settings(args)
    system_prompt = load_prompt(settings["prompt"])
    windows = collect_windows(settings)

    output = Path(settings["output"]) if settings.get("output") else None
    if output is not None:
        done = completed_keys(output, ("dataset", "id"))
        windows = [window for window in windows if (window["dataset"], window["id"]) not in done]
    if not windows:
        print("Nothing to do.")
        return

    chunks = [windows[start : start + CHUNK_SIZE] for start in range(0, len(windows), CHUNK_SIZE)]
    if settings["backend"] == "hf":
        from sleepvlm.inference.hf_infer import HFGenerator

        generator = HFGenerator(settings["model_path"])
        for chunk in chunks:
            records = generator.stage_windows(
                chunk, system_prompt, batch_size=settings["batch_size"], max_new_tokens=settings["max_tokens"]
            )
            write_records(records, output)
    else:
        with open_vllm_client(
            settings["model_path"],
            api_base=settings.get("api_base"),
            serve=settings.get("serve", False),
            launcher=settings.get("vllm_launcher") or "",
            port=settings.get("port") or 8000,
        ) as client:
            for chunk in chunks:
                records = client.stage_windows(
                    chunk, system_prompt, num_workers=settings["num_workers"],
                    temperature=settings["temperature"], top_p=settings["top_p"], max_tokens=settings["max_tokens"],
                )
                write_records(records, output)
    if output is not None:
        print(f"Wrote {len(windows)} records to {output}")


if __name__ == "__main__":
    main()
