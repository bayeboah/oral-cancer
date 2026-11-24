#!/bin/bash
# Master launcher for the full Q1 extension suite on the H100 Slurm cluster.
# Automatically chains training/evaluation arrays -> bootstrap reports + CPU benchmarks
# -> final completion email notification to nanaqwekuyeboah@gmail.com.
#
# Usage (from the project root on the cluster):
#   bash scripts/slurm/submit_all_q1.sh                        # Default: baselines on both; ablations on ORCHID (8,055 images)
#   ABLATION_SCOPE=both bash scripts/slurm/submit_all_q1.sh    # Baselines + ablations on BOTH Rahman & ORCHID
#   ABLATION_SCOPE=rahman bash scripts/slurm/submit_all_q1.sh  # Baselines on both; ablations on Rahman only

set -euo pipefail

MAIL_USER="${MAIL_USER:-nanaqwekuyeboah@gmail.com}"
ABLATION_SCOPE="${ABLATION_SCOPE:-orchid}"  # "orchid" (10-18), "both" (1-18), or "rahman" (1-9)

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
    --array="${array_range}" \
    --job-name="Q1_${exp}" \
    --mail-user="${MAIL_USER}" \
    --mail-type=FAIL \
    --export=ALL,Q1_EXPERIMENT="${exp}" \
    scripts/slurm/run_q1_extension.sh)
  echo "Submitted ${exp} train+eval array (${array_range}): job ${train_id}"

  for ds in "${datasets[@]}"; do
    local rep_id
    rep_id=$(sbatch --parsable \
      --dependency="afterok:${train_id}" \
      --job-name="Q1_Rep_${exp}_${ds}" \
      --mail-user="${MAIL_USER}" \
      --mail-type=END,FAIL \
      --export=ALL,Q1_EXPERIMENT="${exp}",Q1_DATASET="${ds}" \
      scripts/slurm/report_q1_extension.sh)
    echo "  -> Chained report+benchmark (${ds}) after ${train_id}: job ${rep_id}"
    ALL_FINAL_IDS+=("${rep_id}")
  done
}

# 1. Four matched baselines spanning the parameter spectrum on BOTH Rahman (1-9) and ORCHID (10-18)
submit_experiment "shufflenetv2_x0_5" "1-18" "rahman" "orchid"
submit_experiment "mobilenetv3_small" "1-18" "rahman" "orchid"
submit_experiment "efficientnet_b0"   "1-18" "rahman" "orchid"
submit_experiment "resnet18"          "1-18" "rahman" "orchid"

# 2. Three surgical component ablations
submit_experiment "ablation_no_consistency" "${ABLATION_ARRAY}" "${ABLATION_DATASETS[@]}"
submit_experiment "ablation_no_context"     "${ABLATION_ARRAY}" "${ABLATION_DATASETS[@]}"
submit_experiment "ablation_no_wavelet"     "${ABLATION_ARRAY}" "${ABLATION_DATASETS[@]}"

# 3. Final-checkpoint Grad-CAM++ Fig. 3 on frozen context_study_runs_v1 checkpoints
EXPLAIN_ID=$(sbatch --parsable \
  --mail-user="${MAIL_USER}" \
  --mail-type=END,FAIL \
  scripts/slurm/run_q1_explain.sh)
echo "Submitted Grad-CAM++ explainability job: ${EXPLAIN_ID}"
ALL_FINAL_IDS+=("${EXPLAIN_ID}")

# 4. Final summary notification job (fires once every report + explainability job has finished)
DEP_LIST=$(IFS=:; echo "${ALL_FINAL_IDS[*]}")
NOTIFY_ID=$(sbatch --parsable \
  --account=def-uanazodo-ab \
  --cpus-per-task=1 \
  --mem=1G \
  --time=0-00:05:00 \
  --job-name=OSCC_Q1_ALL_DONE \
  --output=%x-%j.out \
  --dependency="afterany:${DEP_LIST}" \
  --mail-user="${MAIL_USER}" \
  --mail-type=END,FAIL \
  --wrap="echo 'All Q1 extension experiments, bootstrap reports, CPU benchmarks, and Grad-CAM++ Fig. 3 have finished.'; ls -lh q1_extension_runs_v1/*/*/summary/statistics.json q1_extension_runs_v1/*/*/f1/s1/assessment/cpu_benchmark.json q1_extension_runs_v1/explainability/explainability_audit.json 2>/dev/null || true")

echo ""
echo "All jobs submitted! Final completion email will be sent to ${MAIL_USER} when job ${NOTIFY_ID} finishes."
echo "Monitor queue with: squeue -u \$USER"
