#!/bin/bash
# Master Kelvin2 (NI-HPC) launcher for the full Q1 extension suite.
#
# Defaults:
#   - GPU_PARTITION = k2-gpu-v100,k2-gpu-a100,k2-gpu-h100 (uses whichever NVIDIA GPU node is free first!)
#   - ABLATION_SCOPE = orchid (10-18)
#   - MAIL_USER = nanaqwekuyeboah@gmail.com
#   - RUN_EXPLAIN = 0 (skip on cluster if context_study_runs_v1 is only on your local machine; set RUN_EXPLAIN=1 if uploaded)
#
# Usage (from ~/sharedscratch/oral-cancer on Kelvin2):
#   OSCC_CONDA_ENV=<your_env> bash scripts/slurm_kelvin2/submit_all_q1.sh
#   # or if using ~/oscc_env virtualenv:
#   bash scripts/slurm_kelvin2/submit_all_q1.sh

set -euo pipefail

MAIL_USER="${MAIL_USER:-nanaqwekuyeboah@gmail.com}"
GPU_PARTITION="${GPU_PARTITION:-k2-gpu-v100,k2-gpu-a100,k2-gpu-h100}"
CPU_PARTITION="${CPU_PARTITION:-k2-hipri}"
ABLATION_SCOPE="${ABLATION_SCOPE:-orchid}"
RUN_EXPLAIN="${RUN_EXPLAIN:-0}"

if [[ "${ABLATION_SCOPE}" == "orchid" ]]; then
  ABLATION_ARRAY="10-18"
  ABLATION_DATASETS=("orchid")
elif [[ "${ABLATION_SCOPE}" == "both" ]]; then
  ABLATION_ARRAY="1-18"
  ABLATION_DATASETS=("rahman" "orchid")
elif [[ "${ABLATION_SCOPE}" == "rahman" ]]; then
  ABLATION_ARRAY="1-9"
  ABLATION_DATASETS=("rahman")
else
  echo "Invalid ABLATION_SCOPE='${ABLATION_SCOPE}'. Use 'orchid', 'both', or 'rahman'." >&2
  exit 1
fi

mkdir -p logs
ALL_FINAL_IDS=()

submit_experiment() {
  local exp="$1"
  local array_range="$2"
  shift 2
  local datasets=("$@")

  local train_id
  train_id=$(sbatch --parsable \
    --partition="${GPU_PARTITION}" \
    --array="${array_range}" \
    --job-name="Q1_${exp}" \
    --mail-user="${MAIL_USER}" \
    --mail-type=FAIL \
    --export=ALL,Q1_EXPERIMENT="${exp}" \
    scripts/slurm_kelvin2/run_q1_extension.sh)
  echo "Submitted ${exp} train+eval array (${array_range}) on [${GPU_PARTITION}]: job ${train_id}"

  for ds in "${datasets[@]}"; do
    local rep_id
    rep_id=$(sbatch --parsable \
      --partition="${CPU_PARTITION}" \
      --dependency="afterok:${train_id}" \
      --job-name="Q1_Rep_${exp}_${ds}" \
      --mail-user="${MAIL_USER}" \
      --mail-type=END,FAIL \
      --export=ALL,Q1_EXPERIMENT="${exp}",Q1_DATASET="${ds}" \
      scripts/slurm_kelvin2/report_q1_extension.sh)
    echo "  -> Chained report+benchmark (${ds}) after ${train_id}: job ${rep_id}"
    ALL_FINAL_IDS+=("${rep_id}")
  done
}

# 1. Four matched baselines spanning 344k -> 11.2M params on BOTH Rahman (1-9) and ORCHID (10-18)
submit_experiment "shufflenetv2_x0_5" "1-18" "rahman" "orchid"
submit_experiment "mobilenetv3_small" "1-18" "rahman" "orchid"
submit_experiment "efficientnet_b0"   "1-18" "rahman" "orchid"
submit_experiment "resnet18"          "1-18" "rahman" "orchid"

# 2. Three surgical component ablations (ORCHID by default)
submit_experiment "ablation_no_consistency" "${ABLATION_ARRAY}" "${ABLATION_DATASETS[@]}"
submit_experiment "ablation_no_context"     "${ABLATION_ARRAY}" "${ABLATION_DATASETS[@]}"
submit_experiment "ablation_no_wavelet"     "${ABLATION_ARRAY}" "${ABLATION_DATASETS[@]}"

# 3. Optional Grad-CAM++ Fig. 3 (enable with RUN_EXPLAIN=1 if context_study_runs_v1 is on Kelvin2)
if [[ "${RUN_EXPLAIN}" == "1" ]]; then
  EXPLAIN_ID=$(sbatch --parsable \
    --partition="${GPU_PARTITION}" \
    --mail-user="${MAIL_USER}" \
    --mail-type=END,FAIL \
    scripts/slurm_kelvin2/run_q1_explain.sh)
  echo "Submitted Grad-CAM++ explainability job: ${EXPLAIN_ID}"
  ALL_FINAL_IDS+=("${EXPLAIN_ID}")
fi

# 4. Final completion email job
DEP_LIST=$(IFS=:; echo "${ALL_FINAL_IDS[*]}")
NOTIFY_ID=$(sbatch --parsable \
  --partition="${CPU_PARTITION}" \
  --cpus-per-task=1 \
  --mem=1G \
  --time=0-00:05:00 \
  --job-name=OSCC_Q1_ALL_DONE \
  --output=logs/%x-%j.out \
  --dependency="afterany:${DEP_LIST}" \
  --mail-user="${MAIL_USER}" \
  --mail-type=END,FAIL \
  --wrap="echo 'All Kelvin2 Q1 extension experiments, bootstrap reports, and CPU benchmarks have finished.'; ls -lh q1_extension_runs_v1/*/*/summary/statistics.json q1_extension_runs_v1/*/*/f1/s1/assessment/cpu_benchmark.json 2>/dev/null || true")

echo ""
echo "All Kelvin2 jobs submitted! Final email notification will go to ${MAIL_USER} when job ${NOTIFY_ID} finishes."
echo "Monitor with: squeue -u \$USER"
