#!/usr/bin/env python
"""Quantize a merged SleepVLM checkpoint to 4-bit weights (W4A16) with Intel AutoRound.

The linear layers of the language model are quantized. The vision encoder, the output
head, and the token-mixing modules of the linear-attention blocks of Qwen3.5 keep 16-bit
floating-point weights.
Calibration samples are drawn from the SFT training file in proportion to its sleep-stage
distribution; each contributes its staging prompt and three epoch images. The quantized
model and its processor are written to `--output_dir`.

Defaults are read from `configs/quantization.yaml`; every option can be overridden on
the command line. Quantization runs on the first visible GPU.

Examples:
    python scripts/quantize.py --model_path outputs/sft/selected --output_dir outputs/sft/selected-W4A16
    python scripts/quantize.py --model_path models/SleepVLM-0.8B --output_dir models/SleepVLM-0.8B-W4A16
"""

from __future__ import annotations

import argparse
import logging

from sleepvlm.quantization import QuantizationConfig, quantize


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/quantization.yaml",
                        help="YAML file with default settings")
    parser.add_argument("--model_path", help="merged checkpoint to quantize")
    parser.add_argument("--train_file", help="SFT training file from which calibration samples are drawn")
    parser.add_argument("--image_root",
                        help="directory that the image paths in the training file are relative to")
    parser.add_argument("--output_dir", help="directory for the quantized model (must be empty or absent)")
    parser.add_argument("--scheme", help="AutoRound quantization scheme")
    parser.add_argument("--bits", type=int, help="weight bit width")
    parser.add_argument("--group_size", type=int, help="number of weights that share quantization parameters")
    parser.add_argument("--iters", type=int, help="optimization iterations per block")
    parser.add_argument("--num_samples", type=int, help="number of calibration samples")
    parser.add_argument("--seqlen", type=int, help="calibration sequence length in tokens")
    parser.add_argument("--export_format", help="AutoRound export format")
    parser.add_argument("--dataloader_num_workers", type=int,
                        help="worker processes that prepare calibration samples")
    parser.add_argument("--seed", type=int, help="random seed")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    overrides = {key: value for key, value in vars(args).items() if key != "config"}
    print(quantize(QuantizationConfig.from_yaml(args.config, overrides)))


if __name__ == "__main__":
    main()
