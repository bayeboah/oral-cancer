#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
set -euo pipefail
action=${1:?}
REQUIRE_CUDA=0
if [[ "$action" == fit ]]; then REQUIRE_CUDA=1; fi
source "${SLURM_SUBMIT_DIR:?}/scripts/slurm_kelvin2/common_kelvin2.sh"
if [[ "$action" == check ]]; then
  python -u scripts/audit_quality_v2.py
  python -u alexandria.py check --root "$ALEX_ROOT"
  python -u scripts/check_alexandria.py --dataset alexandria --root "$ALEX_ROOT"
  python -u scripts/check_alexandria.py --dataset orchid --root "$ORCHID_ROOT"
  exit 0
fi
exp=${2:?}
task=${SLURM_ARRAY_TASK_ID:?}
[[ "$task" =~ ^([1-9]|1[0-8])$ ]] || exit 2
dataset=alexandria
root=$ALEX_ROOT
if ((task > 9)); then dataset=orchid; root=$ORCHID_ROOT; fi
common=(--dataset "$dataset" --data-root "$root" --manifests cv_manifests_v1 --workers 4)
if [[ "$exp" == proposed ]]; then
  entry=context_study.py
  common+=(--runs "$QUALITY_RUNS/context")
else
  entry=q1_extension.py
  common+=(--experiment "$exp" --runs "$QUALITY_RUNS/extension")
fi
case "$action" in
  fit)
    common+=(--fold "$(( (task-1)%9/3+1 ))" --seed "$(( (task-1)%3+1 ))")
    python -u "$entry" train "${common[@]}"
    python -u "$entry" evaluate "${common[@]}" ;;
  report)
    python -u "$entry" report "${common[@]}" --allow-cpu --bootstraps 5000
    python -u "$entry" benchmark "${common[@]}" --allow-cpu --fold 1 --seed 1 --benchmark-repeats 100 ;;
  *) exit 2 ;;
esac
