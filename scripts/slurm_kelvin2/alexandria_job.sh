#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
set -euo pipefail
action=${1:?}
REQUIRE_CUDA=0
if [[ "$action" == fit ]]; then REQUIRE_CUDA=1; fi
source "${SLURM_SUBMIT_DIR:?}/scripts/slurm_kelvin2/common_kelvin2.sh"
if [[ "$action" == check ]]; then
  python -u alexandria.py check --root "$ALEX_ROOT"
  python -u scripts/check_alexandria.py --root "$ALEX_ROOT"
  exit
fi
exp=${2:?}
common=(--dataset alexandria --data-root "$ALEX_ROOT" --manifests cv_manifests_v1 --workers 4)
if [[ "$exp" == proposed ]]; then
  entry=context_study.py
  common+=(--runs "$ALEX_RESULTS/context")
else
  entry=q1_extension.py
  common+=(--experiment "$exp" --runs "$ALEX_RESULTS/extension")
fi
if [[ "$action" == fit ]]; then
  task=${SLURM_ARRAY_TASK_ID:?}
  [[ "$task" =~ ^[1-9]$ ]] || exit 2
  common+=(--fold "$(( (task-1)/3+1 ))" --seed "$(( (task-1)%3+1 ))")
  python -u "$entry" train "${common[@]}"
  python -u "$entry" evaluate "${common[@]}"
elif [[ "$action" == report ]]; then
  python -u "$entry" report "${common[@]}" --allow-cpu --bootstraps 5000
  python -u "$entry" benchmark "${common[@]}" --allow-cpu --fold 1 --seed 1 --benchmark-repeats 100
else
  exit 2
fi
