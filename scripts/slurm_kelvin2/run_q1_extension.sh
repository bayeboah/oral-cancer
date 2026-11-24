#!/bin/bash
#SBATCH --partition=k2-gpu-v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-08:00:00
#SBATCH --job-name=OSCC_Q1_Ext
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=1-18
#SBATCH --mail-user=nanaqwekuyeboah@gmail.com
#SBATCH --mail-type=FAIL

set -euo pipefail
REQUIRE_CUDA=1 source "${SLURM_SUBMIT_DIR:?}/scripts/slurm_kelvin2/common_kelvin2.sh"

EXPERIMENT="${Q1_EXPERIMENT:?Set Q1_EXPERIMENT}"
python -u q1_extension.py train_eval \
  --experiment "${EXPERIMENT}" \
  --task "${SLURM_ARRAY_TASK_ID:?}" \
  --manifests "${CONTEXT_MANIFESTS:-cv_manifests_v1}" \
  --runs "${Q1_RUNS:-q1_extension_runs_v1}" \
  --workers 4
