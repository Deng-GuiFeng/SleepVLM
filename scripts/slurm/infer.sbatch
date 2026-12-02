#!/bin/bash
#SBATCH --job-name=sleepvlm-infer
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
#
# Stage one dataset with a vLLM server that runs for the duration of the job.
# VLLM_LAUNCHER is the command prefix that makes `vllm` available.
#
# Usage:
#   sbatch scripts/slurm/infer.sbatch models/SleepVLM-3B data/MASS-SS1/images outputs/predictions/MASS-SS1.jsonl

set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate sleepvlm

MODEL=$1; IMAGES=$2; OUTPUT=$3; shift 3
VLLM_LAUNCHER=${VLLM_LAUNCHER:-"conda run --no-capture-output -n vllm"}
python scripts/infer.py --backend vllm --serve --vllm_launcher "$VLLM_LAUNCHER" \
    --model_path "$MODEL" --images "$IMAGES" --output "$OUTPUT" "$@"
