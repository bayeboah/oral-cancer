#!/bin/bash
# Run from the project root. Preview is the default.
set -euo pipefail
mode=${1:-preview}
scope=${2:-all}
case "$mode" in preview|submit) ;; *) echo "Expected preview or submit" >&2; exit 2 ;; esac
baselines=(shufflenetv2_x0_5 mobilenetv3_small efficientnet_b0 resnet18)
ablations=(ablation_no_consistency ablation_no_context ablation_no_wavelet)
case "$scope" in
  all) experiments=(proposed "${baselines[@]}" "${ablations[@]}") ;;
  proposed) experiments=(proposed) ;;
  baselines) experiments=("${baselines[@]}") ;;
  ablations) experiments=("${ablations[@]}") ;;
  *) echo "Expected all, proposed, baselines or ablations" >&2; exit 2 ;;
esac
export ALEX_ROOT="${ALEX_ROOT:-data/alexandria}"
export ALEX_RESULTS="${ALEX_RESULTS:-results_alexandria_v1}"
gpu="${GPU_PARTITION:-k2-gpu-a100}"
cpu="${CPU_PARTITION:-k2-hipri}"
limit="${MAX_PARALLEL:-3}"
[[ "$limit" =~ ^[1-9]$ ]] || { echo "MAX_PARALLEL must be 1..9 per experiment" >&2; exit 2; }
worker=scripts/slurm_kelvin2/alexandria_job.sh
for path in "$worker" "$ALEX_ROOT/First set" "$ALEX_ROOT/Second set" cv_manifests_v1/alexandria/fold{1,2,3}.json; do
  [[ -e "$path" ]] || { echo "Missing $path. Run from the extracted package root." >&2; exit 1; }
done
if [[ "$mode" == submit ]]; then
  command -v sbatch >/dev/null
  mkdir -p logs
fi
queue() {
  local name=$1 id
  shift
  local flags=(--parsable --export=ALL --job-name="Alex_${name}" --output='logs/%x-%A_%a.out')
  if [[ "$mode" == preview ]]; then
    printf '%q ' sbatch "${flags[@]}" "$@" >&2
    printf '\n' >&2
    echo "preview_${name}"
  else
    id=$(sbatch "${flags[@]}" "$@")
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch output: $id" >&2; return 1; }
    echo "$name job $id" >&2
    echo "$id"
  fi
}
check=$(queue check --partition="$cpu" --time=00:30:00 "$worker" check)
for exp in "${experiments[@]}"; do
  job=$(queue "$exp" --partition="$gpu" --gres=gpu:1 --time=12:00:00 \
    --array="1-9%$limit" --dependency="afterok:$check" --kill-on-invalid-dep=yes "$worker" fit "$exp")
  queue "report_$exp" --partition="$cpu" --time=03:00:00 \
    --dependency="afterok:$job" --kill-on-invalid-dep=yes "$worker" report "$exp" >/dev/null
done
