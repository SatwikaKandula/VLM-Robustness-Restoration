#!/bin/bash
#SBATCH --job-name=llava7b
#SBATCH --cluster=chip-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=L40S
#SBATCH --mem=48000
#SBATCH --cpus-per-task=4
#SBATCH --time=240
#SBATCH --output=llava_%j.out
#SBATCH --error=llava_%j.err

module purge
module load Python/3.12.3-GCCcore-13.3.0
cd /umbc/class/cmsc472fa26/users/skandul2/VLM-Robustness-Restoration
source .venv/bin/activate
export HF_HOME=/umbc/class/cmsc472fa26/users/skandul2/hf_cache
python -u scripts/run_llava_questions.py
