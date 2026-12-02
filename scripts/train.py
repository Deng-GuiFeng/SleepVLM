#!/usr/bin/env python
r"""Train LoRA adapters for waveform-perceptual pre-training (WPT), rule-grounded
supervised fine-tuning (SFT), or rejection sampling fine-tuning (RFT).

Every option of the YAML config can be overridden on the command line.

Examples:
    accelerate launch scripts/train.py --config configs/wpt.yaml
    accelerate launch scripts/train.py --config configs/sft.yaml --model_path outputs/wpt/merged
    accelerate launch scripts/train.py --config configs/sft.yaml --model_family qwen3_5 \
        --model_path outputs/wpt_qwen3_5/merged --output_dir outputs/sft_qwen3_5
"""

from __future__ import annotations

import argparse
from dataclasses import fields

from sleepvlm import MODEL_FAMILIES
from sleepvlm.training.trainer import TrainingConfig, train

_TYPES = {"int": int, "float": float, "str": str, "int | None": int, "str | None": str}
_HELP = "overrides the setting of the same name in the config"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML file with the training settings")
    for field in fields(TrainingConfig):
        option = f"--{field.name}"
        if field.type == "bool":
            parser.add_argument(option, action=argparse.BooleanOptionalAction, default=None, help=_HELP)
        elif field.name == "adam_betas":
            parser.add_argument(option, type=float, nargs=2, default=None, help=_HELP)
        elif field.name == "model_family":
            parser.add_argument(option, choices=sorted(MODEL_FAMILIES), default=None, help=_HELP)
        else:
            parser.add_argument(option, type=_TYPES[field.type], default=None, help=_HELP)
    args = parser.parse_args()

    overrides = {key: value for key, value in vars(args).items() if key != "config"}
    train(TrainingConfig.from_yaml(args.config, overrides))


if __name__ == "__main__":
    main()
