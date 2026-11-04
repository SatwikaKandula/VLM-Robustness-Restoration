#!/bin/bash
#SBATCH --job-name=llava-corr
#SBATCH --cluster=chip-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="L40S|H100"
#SBATCH --mem=48000
#SBATCH --cpus-per-task=4
#SBATCH --time=180
#SBATCH --output=llava_corr_%j.out
#SBATCH --error=llava_corr_%j.err

CORRUPTION=$1
if [ -z "$CORRUPTION" ]; then
    echo "Usage: sbatch run_llava_corrupted.slurm <corruption>"
    exit 1
fi

module purge
module load Python/3.12.3-GCCcore-13.3.0
cd /umbc/class/cmsc472fa26/users/skandul2/VLM-Robustness-Restoration
source .venv/bin/activate
export HF_HOME=/umbc/class/cmsc472fa26/users/skandul2/hf_cache
python -u scripts/run_llava_questions.py --condition corrupted --corruptions "$CORRUPTION"
