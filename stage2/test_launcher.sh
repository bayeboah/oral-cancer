#!/bin/bash
# Self-contained mock of Slurm. No submission or cluster access.
set -euo pipefail
launcher=scripts/slurm_kelvin2/submit_stage2.sh
bash -n "$launcher"
bash -n scripts/slurm_kelvin2/stage2_job.sh
export USER=stage2_test
scratch=$(mktemp -d)
export OSCC_SCRATCH="$scratch" ALEX_ROOT="$scratch/alex" OSCC_CONDA_ENV="$scratch/env"
export QUALITY_RUNS="$scratch/results_quality_v2" ORCHID_ROOT="$scratch/orchid"
export STAGE2_OUT="$scratch/results_stage2_v1" MAX_PARALLEL=2
mkdir -p "$ALEX_ROOT"/{First,Second}" set" "$ORCHID_ROOT"/{Normal,OSCC} "$QUALITY_RUNS"/{context,extension} "$OSCC_CONDA_ENV"
# Run the launcher in the same Bash process with a mock sbatch function.
sbatch() {
    echo "$*" >> "$OSCC_SCRATCH/commands"
    echo "$((100+$(wc -l < "$OSCC_SCRATCH/commands")));kelvin2"
}
( source "$launcher" preview all ) >/dev/null 2>&1
[[ ! -e "$scratch/commands" ]]
( source "$launcher" submit all )
[[ $(wc -l < "$scratch/commands") -eq 4 ]]
grep -q 'afterok:101 .*--array=1,10,19,28,37,46%2' "$scratch/commands"
grep -q 'afterok:102 .*--array=2-9,11-18,20-27,29-36,38-45,47-54%2' "$scratch/commands"
grep -q 'afterok:103 .*stage2_job.sh report' "$scratch/commands"
if ( MAX_PARALLEL=0; source "$launcher" submit all ); then exit 1; fi
echo "PASS mock Slurm dependencies and concurrency checks"
