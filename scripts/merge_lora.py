#!/usr/bin/env python
r"""Merge LoRA adapters into their base model.

`--base_model` is the model the adapters were trained on: the original base model
for WPT adapters, the merged WPT model for SFT adapters, and the merged SFT model
for RFT adapters.

Examples:
    python scripts/merge_lora.py --adapter outputs/wpt/checkpoint-12000 \
        --base_model models/Qwen2.5-VL-3B-Instruct --output_dir outputs/wpt/merged
    python scripts/merge_lora.py --run_dir outputs/sft --base_model outputs/wpt/merged \
        --output_dir outputs/sft/merged
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sleepvlm.training.merge_lora import list_checkpoints, merge_lora


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--adapter", help="adapter directory to merge")
    source.add_argument("--run_dir", help="training output directory; every checkpoint-<step> is merged")
    parser.add_argument("--base_model", required=True, help="model the adapters were trained on")
    parser.add_argument("--output_dir", required=True,
                        help="output directory (with --run_dir: parent of one directory per checkpoint)")
    args = parser.parse_args()

    if args.adapter:
        print(merge_lora(args.adapter, args.base_model, args.output_dir))
        return
    for checkpoint in list_checkpoints(args.run_dir):
        print(merge_lora(checkpoint, args.base_model, Path(args.output_dir) / checkpoint.name))


if __name__ == "__main__":
    main()
