#!/bin/bash
#SBATCH --job-name=qwen_shared
#SBATCH --cluster=chip-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=L40S
#SBATCH --mem=48000
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-11%3
#SBATCH --output=qwen_shared_%A_%a.out
#SBATCH --error=qwen_shared_%A_%a.err

set -euo pipefail

module purge
module load Python/3.12.3-GCCcore-13.3.0

cd /umbc/class/cmsc472fa26/users/yi35295/VLM-Robustness-Restoration
source .venv/bin/activate

export HF_HOME=/umbc/class/cmsc472fa26/users/yi35295/hf_cache
export PIP_CACHE_DIR=/umbc/class/cmsc472fa26/users/yi35295/pip_cache

mkdir -p "$HF_HOME" outputs results

PAIRS=(
  "gaussian_noise 1"
  "gaussian_noise 3"
  "gaussian_noise 5"
  "jpeg_compression 1"
  "jpeg_compression 3"
  "jpeg_compression 5"
  "low_light 1"
  "low_light 3"
  "low_light 5"
  "motion_blur 1"
  "motion_blur 3"
  "motion_blur 5"
)

read CORRUPTION SEVERITY <<< "${PAIRS[$SLURM_ARRAY_TASK_ID]}"

IMAGE_DIR="/umbc/class/cmsc472fa26/common/corrupted/${CORRUPTION}/s${SEVERITY}"
OUTPUT="outputs/qwen7b_shared_${CORRUPTION}_s${SEVERITY}_predictions.csv"

echo "Running: corruption=${CORRUPTION}, severity=${SEVERITY}"
echo "Image dir: ${IMAGE_DIR}"
echo "Output: ${OUTPUT}"

python -u scripts/run_qwen_questions.py \
  --image-dir "$IMAGE_DIR" \
  --condition corrupted \
  --corruption "$CORRUPTION" \
  --severity "$SEVERITY" \
  --output "$OUTPUT"
