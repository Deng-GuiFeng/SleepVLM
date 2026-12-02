#!/usr/bin/env python
r"""Measure sleep staging throughput with the vLLM offline engine.

Every request holds the images of a target epoch and of its preceding and subsequent
epochs. After a warm-up, the script times one batch of requests and reports completed
epochs per second at the given number of concurrent requests, together with the share of
outputs that state a valid sleep stage. Images are read and encoded before the timed
interval and outputs are parsed after it, so waveform rendering and output parsing are
not part of the measurement.

The script needs only the Python standard library and vLLM.

Example:
    python scripts/benchmark_speed.py --model_path models/SleepVLM-3B --images data/MASS-SS1/images \
        --concurrency 256 --output outputs/speed/SleepVLM-3B.json
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import time
from pathlib import Path

STAGES = ("W", "N1", "N2", "N3", "R")
USER_LABELS = ("Preceding epoch N-1: ", "**Target epoch N**: ", "Subsequent epoch N+1: ")
DEFAULT_SYSTEM_PROMPT = Path(__file__).resolve().parents[1] / "sleepvlm" / "prompts" / "sft_fine.md"

# Image-processor bounds and chat-template options per `model_type` in `config.json`.
MODEL_FAMILIES = {
    "qwen2_5_vl": {"min_pixels": 3136, "max_pixels": 12845056, "chat_template_kwargs": {}},
    "qwen3_5": {
        "min_pixels": 4096,
        "max_pixels": 1310720,
        "chat_template_kwargs": {"enable_thinking": False},
    },
}

MAX_MODEL_LEN = 4096
GPU_MEMORY_UTILIZATION = 0.92
WARMUP_REQUESTS = 8
TIMED_REQUESTS_PER_SLOT = 6
TEMPERATURE = 1e-6
TOP_P = 0.8
MAX_TOKENS = 1024

_IMAGE_NAME = re.compile(r"^(\d+)(?:_[A-Za-z0-9]+)?\.png$")
_FENCED = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_BRACED = re.compile(r"\{[\s\S]*\}")
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def list_windows(
    images_dir: str | Path,
    recordings: list[str] | None = None,
    limit: int | None = None,
) -> list[tuple[Path, Path, Path]]:
    """Return the image paths of windows of three consecutive epochs, recording by recording.

    Args:
        images_dir: Directory with one sub-directory of epoch images per recording.
        recordings: Recordings to use, in this order (default: all, sorted by name).
        limit: Stop after the recording with which this many windows are reached.
    """
    images_dir = Path(images_dir)
    if recordings is None:
        recordings = sorted(path.name for path in images_dir.iterdir() if path.is_dir())
    windows: list[tuple[Path, Path, Path]] = []
    for recording in recordings:
        epochs = sorted(
            (int(match.group(1)), path)
            for path in (images_dir / recording).iterdir()
            if (match := _IMAGE_NAME.match(path.name))
        )
        windows.extend(
            (first[1], second[1], third[1])
            for first, second, third in zip(epochs, epochs[1:], epochs[2:])
            if second[0] == first[0] + 1 and third[0] == second[0] + 1
        )
        if limit is not None and len(windows) >= limit:
            break
    return windows


def image_data_url(path: Path) -> str:
    """Encode a PNG file as a base64 data URL."""
    return f"data:image/png;base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def build_request(system_prompt: str, image_urls: list[str]) -> list[dict]:
    """Build the chat messages of one staging request."""
    content = []
    for label, url in zip(USER_LABELS, image_urls):
        content.append({"type": "text", "text": label})
        content.append({"type": "image_url", "image_url": {"url": url}})
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]


def engine_options(model_path: str | Path, concurrency: int) -> tuple[dict, dict]:
    """Return the engine arguments and the chat arguments for a model directory."""
    config = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
    family = MODEL_FAMILIES.get(config.get("model_type"))
    if family is None:
        raise SystemExit(
            f"Unsupported model_type {config.get('model_type')!r}; expected one of {sorted(MODEL_FAMILIES)}."
        )
    engine = {
        "model": str(model_path),
        "max_model_len": MAX_MODEL_LEN,
        "limit_mm_per_prompt": {"image": len(USER_LABELS)},
        "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
        "max_num_seqs": concurrency,
        "mm_processor_kwargs": {"min_pixels": family["min_pixels"], "max_pixels": family["max_pixels"]},
    }
    if "quantization_config" in config:
        engine["quantization"] = "gptq_marlin"
    chat = {}
    if family["chat_template_kwargs"]:
        chat["chat_template_kwargs"] = family["chat_template_kwargs"]
    return engine, chat


def has_valid_stage(text: str) -> bool:
    """Return whether an output holds a JSON object with a valid `sleep_stage`."""
    fenced = _FENCED.search(text)
    braced = _BRACED.search(fenced.group(1) if fenced else text)
    if braced is None:
        return False
    raw = braced.group(0)
    straight = raw.replace("\u201c", '"').replace("\u201d", '"')
    data = None
    for candidate in (raw, _TRAILING_COMMA.sub(r"\1", raw), straight, _TRAILING_COMMA.sub(r"\1", straight)):
        try:
            data = json.loads(candidate)
            break
        except json.JSONDecodeError:
            continue
    stage = data.get("sleep_stage") if isinstance(data, dict) else None
    return isinstance(stage, str) and stage.strip().upper() in STAGES


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model_path", required=True, help="model directory")
    parser.add_argument("--images", required=True,
                        help="directory with one sub-directory of epoch images per recording")
    parser.add_argument("--recordings", nargs="+", help="recordings to draw requests from (default: all)")
    parser.add_argument("--system_prompt", default=str(DEFAULT_SYSTEM_PROMPT),
                        help="text file with the system prompt (default: sleepvlm/prompts/sft_fine.md)")
    parser.add_argument("--concurrency", type=int, default=256, help="number of concurrent requests")
    parser.add_argument("--num_requests", type=int,
                        help=f"number of timed requests (default: {TIMED_REQUESTS_PER_SLOT} x concurrency)")
    parser.add_argument("--output", help="JSON file for the summary")
    args = parser.parse_args()

    engine, chat = engine_options(args.model_path, args.concurrency)
    num_requests = args.num_requests or TIMED_REQUESTS_PER_SLOT * args.concurrency
    windows = list_windows(args.images, args.recordings, limit=WARMUP_REQUESTS + num_requests)
    if not windows:
        raise SystemExit(f"No windows of three consecutive epoch images found under {args.images}.")
    selected = windows[:WARMUP_REQUESTS]
    num_warmup = len(selected)
    selected += [windows[(WARMUP_REQUESTS + index) % len(windows)] for index in range(num_requests)]

    system_prompt = Path(args.system_prompt).read_text(encoding="utf-8").strip()
    urls = {path: image_data_url(path) for path in {path for window in selected for path in window}}
    requests = [build_request(system_prompt, [urls[path] for path in window]) for window in selected]

    from vllm import LLM, SamplingParams

    llm = LLM(**engine)
    sampling = SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_TOKENS)

    llm.chat(requests[:num_warmup], sampling_params=sampling, **chat)
    start = time.perf_counter()
    outputs = llm.chat(requests[num_warmup:], sampling_params=sampling, **chat)
    seconds = time.perf_counter() - start

    valid = sum(has_valid_stage(output.outputs[0].text) for output in outputs)
    summary = {
        "model": str(args.model_path),
        "concurrency": args.concurrency,
        "num_requests": num_requests,
        "seconds": round(seconds, 2),
        "epochs_per_second": round(num_requests / seconds, 2),
        "valid_output_share": round(valid / num_requests, 4),
    }
    print(json.dumps(summary, indent=2))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
