#!/bin/bash
#SBATCH --job-name=sleepvlm-train
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --time=72:00:00
#SBATCH --output=%x-%j.out
#
# Train LoRA adapters on all GPUs of the allocation.
#
# Usage:
#   sbatch scripts/slurm/train.sbatch configs/wpt.yaml
#   sbatch scripts/slurm/train.sbatch configs/sft.yaml --model_path outputs/wpt/merged

set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate sleepvlm

CONFIG=$1; shift
accelerate launch --multi_gpu --num_processes "$SLURM_GPUS_ON_NODE" \
    scripts/train.py --config "$CONFIG" "$@"
