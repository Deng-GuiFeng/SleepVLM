#!/usr/bin/env python
"""Build the training file for rejection sampling fine-tuning (RFT).

The three steps run in order and share `--output_dir`:

    sample    candidates.jsonl    responses sampled from a vLLM server for every target epoch of the
                                  coarse-annotated training subjects
    select    selected.jsonl      per epoch, the eligible response with the smallest perplexity gain
    mix       train.jsonl         selected responses and fine-annotated samples in shuffled order

A response is eligible when its stage, rule identifiers, and rationale parse, the stage and rule
identifiers equal the annotation, and the rationale is written in English. With `--num_shards N`
the selection of shard `i` is written to `selected-<i>-of-<N>.jsonl`; `mix` reads every
`selected*.jsonl` in the directory.

Examples:
    python scripts/run_rft.py sample --model_path outputs/sft/selected --serve
    python scripts/run_rft.py select --model_path outputs/sft/selected
    python scripts/run_rft.py mix
    accelerate launch scripts/train.py --config configs/rft.yaml

    # Selection on two GPUs: one process per GPU, e.g. under CUDA_VISIBLE_DEVICES=0 and 1
    python scripts/run_rft.py select --model_path outputs/sft/selected --num_shards 2 --shard_index 0
    python scripts/run_rft.py select --model_path outputs/sft/selected --num_shards 2 --shard_index 1
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from sleepvlm.data.dataset import build_sft_records, read_jsonl, write_jsonl
from sleepvlm.inference.vllm_client import add_vllm_arguments, open_vllm_client
from sleepvlm.training import rft

CANDIDATES_FILE = "candidates.jsonl"
SELECTED_FILE = "selected.jsonl"
TRAIN_FILE = "train.jsonl"


def load_split(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sample(args: argparse.Namespace) -> dict:
    """Sample responses for the target epochs of the coarse-annotated training subjects."""
    subjects = load_split(args.split)["coarse_train_subjects"]
    targets = rft.sampling_targets(args.data_root, args.massex_dir, subjects, args.dataset)
    with open_vllm_client(
        args.model_path, api_base=args.api_base, serve=args.serve, launcher=args.vllm_launcher, port=args.port
    ) as client:
        sampled = rft.sample_responses(
            client,
            targets,
            args.data_root,
            Path(args.output_dir) / CANDIDATES_FILE,
            num_samples=args.num_samples,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            num_workers=args.num_workers,
        )
    return {"target_epochs": len(targets), "sampled_epochs": sampled}


def select(args: argparse.Namespace) -> dict:
    """Select, per epoch, the eligible response with the smallest perplexity gain."""
    output_dir = Path(args.output_dir)
    name = SELECTED_FILE
    if args.num_shards > 1:
        name = f"selected-{args.shard_index}-of-{args.num_shards}.jsonl"
    scorer = rft.PerplexityGainScorer(args.model_path, batch_size=args.batch_size)
    candidates = rft.iter_candidates(output_dir / CANDIDATES_FILE, args.num_shards, args.shard_index)
    rft.select_responses(scorer, candidates, args.data_root, output_dir / name)
    selections = read_jsonl(output_dir / name)
    return {
        "epochs": len(selections),
        "selected_epochs": sum(selection["output"] is not None for selection in selections),
    }


def mix(args: argparse.Namespace) -> dict:
    """Write the training file from the selected responses and the fine-annotated samples."""
    output_dir = Path(args.output_dir)
    paths = sorted(output_dir.glob("selected*.jsonl"))
    if not paths:
        raise SystemExit(f"No selected responses found in {output_dir}; run the select step first.")
    selections = [selection for path in paths for selection in read_jsonl(path)]
    with open(output_dir / CANDIDATES_FILE, "rb") as handle:
        sampled = sum(1 for _ in handle)
    if len(selections) != sampled:
        raise SystemExit(
            f"Found {len(selections)} selection records for {sampled} sampled epochs; "
            "the select step must cover every sampled epoch once."
        )
    subjects = {"fine": load_split(args.split)["fine_train_subjects"]}
    fine_records = build_sft_records(args.massex_dir, subjects, args.dataset)
    records = rft.mix_records(selections, fine_records, args.seed)
    write_jsonl(output_dir / TRAIN_FILE, records)
    counts = Counter(record["track"] for record in records)
    return {"train_samples": len(records), **{f"{track}_samples": n for track, n in counts.items()}}


def build_parser() -> argparse.ArgumentParser:
    output = argparse.ArgumentParser(add_help=False)
    output.add_argument("--output_dir", default="data/rft", help="directory shared by the three steps")
    data = argparse.ArgumentParser(add_help=False)
    data.add_argument("--data_root", default="data", help="root of the preprocessed datasets")
    annotations = argparse.ArgumentParser(add_help=False)
    annotations.add_argument("--massex_dir", default="MASS-EX", help="root of the MASS-EX annotations")
    annotations.add_argument("--split", default="configs/splits/mass_ex.json", help="subject split file")
    annotations.add_argument("--dataset", default="MASS-SS3", help="dataset directory of the MASS-SS3 images")
    model = argparse.ArgumentParser(add_help=False)
    model.add_argument("--model_path", required=True, help="merged model of the selected SFT checkpoint")

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    steps = parser.add_subparsers(dest="step", required=True)

    step = steps.add_parser(
        "sample", parents=[output, data, annotations, model], help="sample responses from a vLLM server"
    )
    step.add_argument("--num_samples", type=int, default=rft.NUM_SAMPLES, help="responses per target epoch")
    step.add_argument("--temperature", type=float, default=rft.TEMPERATURE, help="sampling temperature")
    step.add_argument("--top_p", type=float, default=rft.TOP_P, help="nucleus sampling threshold")
    step.add_argument("--max_tokens", type=int, default=rft.MAX_TOKENS, help="maximum number of new tokens")
    add_vllm_arguments(step, {"num_workers": 8})

    step = steps.add_parser(
        "select", parents=[output, data, model], help="select one response per epoch by perplexity gain"
    )
    step.add_argument("--batch_size", type=int, default=8, help="sequences per forward pass")
    step.add_argument("--num_shards", type=int, default=1, help="number of parts the epochs are split into")
    step.add_argument("--shard_index", type=int, default=0, help="part processed by this run")

    step = steps.add_parser(
        "mix", parents=[output, annotations], help="mix the selected responses with the fine annotations"
    )
    step.add_argument("--seed", type=int, default=42, help="random seed of the shuffle")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.step == "select" and not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard_index must be smaller than --num_shards")
    summary = {"sample": sample, "select": select, "mix": mix}[args.step](args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
