#!/bin/bash
#SBATCH --partition=k2-gpu-v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=0-00:30:00
#SBATCH --job-name=OSCC_Q1_Exp
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-user=nanaqwekuyeboah@gmail.com
#SBATCH --mail-type=END,FAIL

set -euo pipefail
REQUIRE_CUDA=1 source "${SLURM_SUBMIT_DIR:?}/scripts/slurm_kelvin2/common_kelvin2.sh"
python -u q1_explain.py
