#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -euo pipefail
action=${1:?}
REQUIRE_CUDA=0
if [[ $action == run ]]; then REQUIRE_CUDA=1; fi
source "${SLURM_SUBMIT_DIR:?}/scripts/slurm_kelvin2/common_kelvin2.sh"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/oscc-mpl-${USER}-${SLURM_JOB_ID}"
echo "Stage 2 $action inputs=$QUALITY_RUNS output=$STAGE2_OUT"
case "$action" in
  check) python -u stage2/evaluate.py check ;;
  run) python -u stage2/evaluate.py run "${SLURM_ARRAY_TASK_ID:?}" ;;
  report) python -u stage2/report.py ;;
  *) exit 2 ;;
esac
