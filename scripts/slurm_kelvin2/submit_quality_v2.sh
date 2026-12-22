#!/bin/bash
# From the unpacked v2 root. Preview always prints commands without submission.
set -euo pipefail
mode=${1:-preview}
scope=${2:-all}
[[ "$mode" == preview || "$mode" == submit ]] || exit 2
export ALEX_ROOT="${ALEX_ROOT:-data/alexandria}"
export ORCHID_ROOT="${ORCHID_ROOT:-data/processed_train}"
export QUALITY_RUNS="${QUALITY_RUNS:-results_quality_v2}"
worker=scripts/slurm_kelvin2/quality_job_v2.sh
limit=${MAX_PARALLEL:-2}
[[ "$limit" =~ ^[1-9]$ ]] || { echo 'MAX_PARALLEL must be 1..9 per array' >&2; exit 2; }
gpu=${GPU_PARTITION:-k2-gpu-a100}
cpu=${CPU_PARTITION:-k2-hipri}
all=(proposed reference_only shufflenetv2_x0_5 mobilenetv3_small efficientnet_b0 resnet18
     ablation_no_consistency ablation_no_context ablation_no_wavelet)
case "$scope" in
  all) experiments=("${all[@]}") ;;
  pilot) experiments=(proposed reference_only) ;;
  check) experiments=() ;;
  *) [[ " ${all[*]} " == *" $scope "* && "$scope" =~ ^[a-z0-9_]+$ ]] || exit 2
     experiments=("$scope") ;;
esac
for path in "$worker" cv_manifests_v1/{alexandria,orchid}/fold{1,2,3}.json; do
  [[ -f "$path" ]] || { echo "Missing $path" >&2; exit 1; }
done
if [[ "$mode" == submit ]]; then
  for path in "$ALEX_ROOT/First set" "$ALEX_ROOT/Second set" "$ORCHID_ROOT/Normal" "$ORCHID_ROOT/OSCC"; do
    [[ -d "$path" ]] || { echo "Missing $path" >&2; exit 1; }
  done
  command -v sbatch >/dev/null
  mkdir -p logs
fi
queue() {
  local name=$1 id
  shift
  local flags=(--parsable --export=ALL --job-name="Q2_$name" --output='logs/%x-%A_%a.out')
  if [[ "$mode" == preview ]]; then
    printf '%q ' sbatch "${flags[@]}" "$@" >&2
    printf '\n' >&2
    echo "preview_$name"
  else
    id=$(sbatch "${flags[@]}" "$@")
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch output: $id" >&2; return 1; }
    echo "$name job $id" >&2
    echo "$id"
  fi
}
check=$(queue check --partition="$cpu" --time=02:00:00 "$worker" check)
for exp in "${experiments[@]}"; do
  tasks=1-18
  if [[ "$scope" == pilot ]]; then tasks=1,10; fi
  job=$(queue "$exp" --partition="$gpu" --gres=gpu:1 --time="${FIT_TIME:-12:00:00}" \
    --array="$tasks%$limit" --dependency="afterok:$check" --kill-on-invalid-dep=yes "$worker" fit "$exp")
  if [[ "$scope" != pilot ]]; then
    queue "report_$exp" --partition="$cpu" --time=04:00:00 --array=1,10 \
      --dependency="afterok:$job" --kill-on-invalid-dep=yes "$worker" report "$exp" >/dev/null
  fi
done
