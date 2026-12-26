#!/bin/bash
# Run at project root. Only the explicit submit mode invokes sbatch.
set -euo pipefail
mode=${1:-preview}
scope=${2:-all}
case "$mode" in preview|submit|status) ;; *) exit 2 ;; esac
case "$scope" in check|pilot|all|report) ;; *) exit 2 ;; esac
scratch=${OSCC_SCRATCH:-/mnt/scratch2/users/${USER:?}/oral-cancer}
export ALEX_ROOT="${ALEX_ROOT:-$HOME/oral-cancer/data/alexandria}"
export ORCHID_ROOT="${ORCHID_ROOT:-$scratch/data/processed_train}"
export QUALITY_RUNS="${QUALITY_RUNS:-$scratch/results_quality_v2}"
export STAGE2_OUT="${STAGE2_OUT:-$scratch/results_stage2_v1}"
export OSCC_CONDA_ENV="${OSCC_CONDA_ENV:-$HOME/conda_envs/oscc_q1}"
worker=scripts/slurm_kelvin2/stage2_job.sh
cpu=${CPU_PARTITION:-k2-hipri}
gpu=${GPU_PARTITION:-k2-gpu-a100}
cap=${MAX_PARALLEL:-2}
[[ $cap =~ ^[1-9]$ ]] || { echo 'Choose MAX_PARALLEL from 1 through 9' >&2; exit 2; }
echo "Checkpoints $QUALITY_RUNS"
echo "Output $STAGE2_OUT"
if [[ $mode == status ]]; then
  n=0
  for i in {01..54}; do
    if [[ -s "$STAGE2_OUT/task_$i/complete.json" ]]; then n=$((n+1)); fi
  done
  echo "$n/54 completion records"
  if [[ -s "$STAGE2_OUT/stage2_report.zip" ]]; then echo 'Report archive present'; fi
  squeue -u "$USER" -o "%.20i %.16j %.3t %.10M %R" | awk 'NR==1 || $2 ~ /^S2_/'
  exit 0
fi
for p in "$worker" stage2/{report.py,evaluate.py,inputs.json} cv_manifests_v1/{alexandria,orchid}/fold{1,2,3}.json; do
  [[ -f "$p" ]] || { echo "Missing $p. Run from project root." >&2; exit 1; }
done
if [[ $mode == submit ]]; then
  command -v sbatch >/dev/null
  for p in "$ALEX_ROOT/First set" "$ALEX_ROOT/Second set" "$ORCHID_ROOT/Normal" "$ORCHID_ROOT/OSCC" "$QUALITY_RUNS/context" "$QUALITY_RUNS/extension" "$OSCC_CONDA_ENV"; do
    [[ -d "$p" ]] || { echo "Missing $p" >&2; exit 1; }
  done
  mkdir -p "$STAGE2_OUT/logs"
fi
queue() {
  local name=$1 id
  shift
  local flags=(--parsable --export=ALL --job-name="S2_$name" --output="$STAGE2_OUT/logs/%x-%A_%a.out")
  if [[ $mode == preview ]]; then
    printf '%q ' sbatch "${flags[@]}" "$@" >&2
    printf '\n' >&2
    echo "preview_$name"
  else
    id=$(sbatch "${flags[@]}" "$@")
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch output $id" >&2; return 1; }
    echo "$name job $id" >&2
    echo "$id"
  fi
}
after=()
if [[ $scope != report ]]; then
  check=$(queue check --partition="$cpu" --time=02:00:00 "$worker" check)
  if [[ $scope == check ]]; then exit 0; fi
  resources=(--partition="$gpu" --gres=gpu:1 --time="${S2_TIME:-03:00:00}" --kill-on-invalid-dep=yes)
  pilot=$(queue pilot "${resources[@]}" --dependency="afterok:$check" \
      --array="1,10,19,28,37,46%$cap" "$worker" run)
  if [[ $scope == pilot ]]; then exit 0; fi
  other=$(queue eval "${resources[@]}" --dependency="afterok:$pilot" \
      --array="2-9,11-18,20-27,29-36,38-45,47-54%$cap" "$worker" run)
  after=(--dependency="afterok:$other" --kill-on-invalid-dep=yes)
fi
queue report --partition="$cpu" --time=04:00:00 "${after[@]}" "$worker" report >/dev/null
