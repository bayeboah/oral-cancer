#!/bin/bash
# Inspects the 3 ORCHID ablations, cancels stale DependencyNeverSatisfied report jobs,
# and resubmits ONLY the specific tasks that hit the 8-hour V100 wall-time limit
# (automatically resuming from their saved last_state.pth epoch!).

set -euo pipefail

MAIL_USER="${MAIL_USER:-nanaqwekuyeboah@gmail.com}"
CPU_PARTITION="${CPU_PARTITION:-k2-hipri}"

# Ensure no ablation GPU task is still actively running before resuming
RUNNING=$(squeue -u "$USER" -h -t R -o "%j" | grep "^Q1_ablation" || true)
if [[ -n "${RUNNING}" ]]; then
  echo "Wait a moment — an ablation GPU task is still actively finishing:"
  squeue -u "$USER" -t R
  echo "Re-run this script in 2-3 minutes once that task finishes."
  exit 0
fi

# Cancel stale pending report / notification jobs so we replace them cleanly
STALE_IDS=$(squeue -u "$USER" -h -t PD -o "%i %j" | awk '$2 ~ /^(Q1_Rep_ablation|OSCC_Q1_ALL_DONE)/ {print $1}')
if [[ -n "${STALE_IDS}" ]]; then
  echo "Canceling stale pending report/notification jobs: ${STALE_IDS}"
  scancel ${STALE_IDS}
fi

PY="/users/byeboah/sharedscratch/conda_envs/oscc_q1/bin/python"
ALL_REP_IDS=()

for exp in ablation_no_consistency ablation_no_context ablation_no_wavelet; do
  echo ""
  echo "=== Checking ${exp} (ORCHID tasks 10..18) ==="
  INFO=$("${PY}" - "${exp}" <<'PYEOF'
import json, pathlib, sys
exp = sys.argv[1]
root = pathlib.Path("q1_extension_runs_v1") / exp / "orchid"
incomplete = []
part = "k2-gpu-v100"
for task in range(10, 19):
    i = task - 1
    fold = (i % 9) // 3 + 1
    seed = i % 3 + 1
    d = root / f"f{fold}" / f"s{seed}"
    ev = d / "assessment" / "evaluation.json"
    done = False
    if ev.exists():
        try:
            done = bool(json.loads(ev.read_text()).get("complete"))
        except Exception:
            done = False
    if not done:
        ep = 0
        gpu = "unknown"
        tr = d / "training_run.json"
        if tr.exists():
            gpu = json.loads(tr.read_text())["identity"]["environment"].get("gpu") or "unknown"
            if "A100" in gpu:
                part = "k2-gpu-a100"
            elif "H100" in gpu:
                part = "k2-gpu-h100"
        hist = d / "training_history.csv"
        if hist.exists():
            ep = max(0, len(hist.read_text().splitlines()) - 1)
        comp = (d / "completed.json").exists()
        sys.stderr.write(f"  task {task} (f{fold}/s{seed}): incomplete | epochs_saved={ep} | train_done={comp} | gpu={gpu}\n")
        incomplete.append(str(task))
    else:
        sys.stderr.write(f"  task {task} (f{fold}/s{seed}): COMPLETE\n")
print(part + "|" + ",".join(incomplete))
PYEOF
  )

  PART="${INFO%%|*}"
  MISSING="${INFO#*|}"
  STAT_FILE="q1_extension_runs_v1/${exp}/orchid/summary/statistics.json"

  if [[ -z "${MISSING}" ]]; then
    if [[ -f "${STAT_FILE}" ]]; then
      echo "All 9 tasks and summary report already complete for ${exp}!"
    else
      rep_id=$(sbatch --parsable \
        --partition="${CPU_PARTITION}" \
        --job-name="Q1_Rep_${exp}_orchid" \
        --mail-user="${MAIL_USER}" \
        --mail-type=END,FAIL \
        --export=ALL,Q1_EXPERIMENT="${exp}",Q1_DATASET="orchid" \
        scripts/slurm_kelvin2/report_q1_extension.sh)
      echo "All 9 tasks complete! Submitted report+benchmark job: ${rep_id}"
      ALL_REP_IDS+=("${rep_id}")
    fi
  else
    train_id=$(sbatch --parsable \
      --partition="${PART}" \
      --time=0-08:00:00 \
      --array="${MISSING}" \
      --job-name="Q1_${exp}" \
      --mail-user="${MAIL_USER}" \
      --mail-type=FAIL \
      --export=ALL,Q1_EXPERIMENT="${exp}" \
      scripts/slurm_kelvin2/run_q1_extension.sh)
    echo "Resubmitted incomplete tasks [${MISSING}] on ${PART} (will resume from last_state.pth): job ${train_id}"

    rep_id=$(sbatch --parsable \
      --partition="${CPU_PARTITION}" \
      --dependency="afterok:${train_id}" \
      --job-name="Q1_Rep_${exp}_orchid" \
      --mail-user="${MAIL_USER}" \
      --mail-type=END,FAIL \
      --export=ALL,Q1_EXPERIMENT="${exp}",Q1_DATASET="orchid" \
      scripts/slurm_kelvin2/report_q1_extension.sh)
    echo "  -> Chained report+benchmark (orchid) after ${train_id}: job ${rep_id}"
    ALL_REP_IDS+=("${rep_id}")
  fi
done

if [[ ${#ALL_REP_IDS[@]} -gt 0 ]]; then
  DEP_LIST=$(IFS=:; echo "${ALL_REP_IDS[*]}")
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
    --wrap="echo 'All Kelvin2 Q1 ablations and reports have finished!'; ls -lh q1_extension_runs_v1/*/*/summary/statistics.json")
  echo ""
  echo "Chained final completion email (${MAIL_USER}) on job ${NOTIFY_ID}."
else
  echo ""
  echo "Everything is already 100% complete!"
fi
