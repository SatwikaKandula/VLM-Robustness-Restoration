#!/bin/bash
#SBATCH --job-name=qwen7b
#SBATCH --cluster=chip-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=L40S
#SBATCH --mem=48000
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=qwen_%j.out
#SBATCH --error=qwen_%j.err

set -euo pipefail

module purge
module load Python/3.12.3-GCCcore-13.3.0

cd /umbc/class/cmsc472fa26/users/yi35295/VLM-Robustness-Restoration
source .venv/bin/activate

export HF_HOME=/umbc/class/cmsc472fa26/users/yi35295/hf_cache
export PIP_CACHE_DIR=/umbc/class/cmsc472fa26/users/yi35295/pip_cache

mkdir -p "$HF_HOME" outputs

nvidia-smi

python -u scripts/run_qwen_questions.py "$@"