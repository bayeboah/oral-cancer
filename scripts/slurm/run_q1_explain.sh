#!/bin/bash
#SBATCH --account=def-uanazodo-ab
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=0-00:30:00
#SBATCH --job-name=OSCC_Q1_Explain
#SBATCH --output=%x-%j.out
#SBATCH --mail-user=nanaqwekuyeboah@gmail.com
#SBATCH --mail-type=END,FAIL

# Generates Fig3_gradcam_stress.{png,pdf,eps} and explainability_audit.json
# directly from the frozen fold-1, seed-1 checkpoints in context_study_runs_v1.

set -euo pipefail
source "${SLURM_SUBMIT_DIR:?}/scripts/slurm/cv_common.sh"
python -u q1_explain.py
