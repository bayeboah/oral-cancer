#!/bin/bash
#SBATCH --partition=k2-hipri
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-02:30:00
#SBATCH --job-name=OSCC_Q1_Rep
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-user=nanaqwekuyeboah@gmail.com
#SBATCH --mail-type=END,FAIL

set -euo pipefail
REQUIRE_CUDA=0 source "${SLURM_SUBMIT_DIR:?}/scripts/slurm_kelvin2/common_kelvin2.sh"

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
