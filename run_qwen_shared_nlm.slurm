#!/bin/bash
#SBATCH --job-name=qwen_nlm_shared
#SBATCH --cluster=chip-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=L40S
#SBATCH --mem=48000
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=1,3,5%2
#SBATCH --output=qwen_nlm_shared_%A_%a.out
#SBATCH --error=qwen_nlm_shared_%A_%a.err

set -euo pipefail

module purge
module load Python/3.12.3-GCCcore-13.3.0

cd /umbc/class/cmsc472fa26/users/yi35295/VLM-Robustness-Restoration
source .venv/bin/activate

export HF_HOME=/umbc/class/cmsc472fa26/users/yi35295/hf_cache
export PIP_CACHE_DIR=/umbc/class/cmsc472fa26/users/yi35295/pip_cache

mkdir -p "$HF_HOME" outputs results

SEVERITY="$SLURM_ARRAY_TASK_ID"

echo "STEP 1: Restoring shared Gaussian-noise images at severity $SEVERITY"

python -u scripts/restore_shared_gaussian.py \
  --severity "$SEVERITY" \
  --strength 25

IMAGE_DIR="data/restored_shared/gaussian_noise/s${SEVERITY}/opencv_nlm"
OUTPUT="outputs/qwen7b_shared_gaussian_noise_s${SEVERITY}_opencv_nlm_predictions.csv"

echo "STEP 2: Running Qwen on restored images"

python -u scripts/run_qwen_questions.py \
  --image-dir "$IMAGE_DIR" \
  --condition restored \
  --corruption gaussian_noise \
  --severity "$SEVERITY" \
  --restoration-method opencv_nlm \
  --output "$OUTPUT"

echo "COMPLETED: Severity $SEVERITY"
