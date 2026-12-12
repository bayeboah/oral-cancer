#!/bin/bash
#SBATCH --account=def-uanazodo-ab
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-06:00:00
#SBATCH --job-name=OSCC_Q1_Ext
#SBATCH --output=%x-%A_%a.out
#SBATCH --array=1-18
#SBATCH --mail-user=nanaqwekuyeboah@gmail.com
#SBATCH --mail-type=END,FAIL

# Usage examples:
#   # MobileNetV3-Small on BOTH Alexandria (1-9) and ORCHID (10-18):
#   sbatch --export=ALL,Q1_EXPERIMENT=mobilenetv3_small scripts/slurm/run_q1_extension.sh
#
#   # Consistency ablation (lambda=0) on Alexandria only (1-9):
#   sbatch --array=1-9 --export=ALL,Q1_EXPERIMENT=ablation_no_consistency scripts/slurm/run_q1_extension.sh
#
#   # Optional parameter-matched ShuffleNetV2-0.5x on both datasets (1-18):
#   sbatch --export=ALL,Q1_EXPERIMENT=shufflenetv2_x0_5 scripts/slurm/run_q1_extension.sh
#
#   # Deeper-context-branch ablation on Alexandria (1-9) or both (1-18):
#   sbatch --array=1-9 --export=ALL,Q1_EXPERIMENT=ablation_no_context scripts/slurm/run_q1_extension.sh
#
#   # Haar wavelet stream ablation on Alexandria (1-9) or both (1-18):
#   sbatch --array=1-9 --export=ALL,Q1_EXPERIMENT=ablation_no_wavelet scripts/slurm/run_q1_extension.sh

set -euo pipefail
source "${SLURM_SUBMIT_DIR:?}/scripts/slurm/cv_common.sh"

EXPERIMENT="${Q1_EXPERIMENT:?Set Q1_EXPERIMENT (mobilenetv3_small | shufflenetv2_x0_5 | efficientnet_b0 | resnet18 | ablation_no_consistency | ablation_no_context | ablation_no_wavelet)}"
python -u q1_extension.py train_eval \
  --experiment "${EXPERIMENT}" \
  --task "${SLURM_ARRAY_TASK_ID:?}" \
  --manifests "${CONTEXT_MANIFESTS:-cv_manifests_v1}" \
  --runs "${Q1_RUNS:-q1_extension_runs_v1}" \
  --workers 4
