#!/bin/bash
#SBATCH --account=def-uanazodo-ab
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-12:00:00
#SBATCH --job-name=OSCC_Context_Eval
#SBATCH --output=%x-%A_%a.out
#SBATCH --array=1-9
#SBATCH --mail-user=nanaqwekuyeboah@gmail.com
#SBATCH --mail-type=END,FAIL

set -euo pipefail
source "${SLURM_SUBMIT_DIR:?}/scripts/slurm/cv_common.sh"
python -u context_study.py evaluate --task "${SLURM_ARRAY_TASK_ID:?}" \
  --manifests "${CONTEXT_MANIFESTS:-cv_manifests_v1}" \
  --runs "${CONTEXT_RUNS:-context_study_runs_v1}" --workers 4
