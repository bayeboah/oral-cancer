#!/bin/bash
#SBATCH --account=def-uanazodo-ab
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-02:00:00
#SBATCH --job-name=OSCC_Q1_Report
#SBATCH --output=%x-%j.out
#SBATCH --mail-user=nanaqwekuyeboah@gmail.com
#SBATCH --mail-type=END,FAIL

# Usage (after array job completes):
#   sbatch --export=ALL,Q1_EXPERIMENT=mobilenetv3_small,Q1_DATASET=alexandria scripts/slurm/report_q1_extension.sh
#   sbatch --export=ALL,Q1_EXPERIMENT=mobilenetv3_small,Q1_DATASET=orchid scripts/slurm/report_q1_extension.sh
#   sbatch --export=ALL,Q1_EXPERIMENT=ablation_no_consistency,Q1_DATASET=alexandria scripts/slurm/report_q1_extension.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the project directory}"
module purge
module load StdEnv/2023 gcc/12.3 scipy-stack/2026a opencv/4.14.0
source ~/oscc_env/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OPENCV_FOR_THREADS_NUM=1 NO_ALBUMENTATIONS_UPDATE=1 PYTHONUNBUFFERED=1

EXPERIMENT="${Q1_EXPERIMENT:?Set Q1_EXPERIMENT}"
DATASET="${Q1_DATASET:?Set Q1_DATASET (alexandria | orchid)}"
RUNS="${Q1_RUNS:-q1_extension_runs_v1}"

python -u q1_extension.py report \
  --experiment "${EXPERIMENT}" \
  --dataset "${DATASET}" \
  --manifests "${CONTEXT_MANIFESTS:-cv_manifests_v1}" \
  --runs "${RUNS}" \
  --bootstraps 5000 \
  --allow-cpu

python -u q1_extension.py benchmark \
  --experiment "${EXPERIMENT}" \
  --dataset "${DATASET}" \
  --fold 1 --seed 1 \
  --manifests "${CONTEXT_MANIFESTS:-cv_manifests_v1}" \
  --runs "${RUNS}" \
  --benchmark-repeats 100 \
  --allow-cpu
