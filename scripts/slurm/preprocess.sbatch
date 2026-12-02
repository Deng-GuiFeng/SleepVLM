#!/bin/bash
#SBATCH --job-name=sleepvlm-preprocess
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
#
# Filter and render the recordings of one dataset.
#
# Usage:
#   sbatch scripts/slurm/preprocess.sbatch mass data/raw/MASS/SS3 data/MASS-SS3
#   sbatch scripts/slurm/preprocess.sbatch mass data/raw/MASS/SS2 data/MASS-SS2 --unannotated --wpt_targets

set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate sleepvlm

LOADER=$1; INPUT_DIR=$2; OUTPUT_DIR=$3; shift 3
python scripts/preprocess.py --loader "$LOADER" --input_dir "$INPUT_DIR" --output_dir "$OUTPUT_DIR" \
    --num_processes "$SLURM_CPUS_PER_TASK" "$@"
