#!/bin/bash
# Inspects the 3 ORCHID ablations, reuses any already-queued/running GPU job,
# resubmits ONLY missing tasks on their exact original GPU partition (resuming
# from last_state.pth), and retries automatically if Slurm is momentarily busy.

set -euo pipefail

MAIL_USER="${MAIL_USER:-nanaqwekuyeboah@gmail.com}"
CPU_PARTITION="${CPU_PARTITION:-k2-hipri}"

safe_sbatch() {
  local out
  for attempt in {1..12}; do
    if out=$(sbatch "$@" 2>&1); then
      echo "${out}" | tail -n 1
      return 0
    fi
    echo "  [sbatch busy, attempt ${attempt}/12 — sleeping 10s and retrying...]" >&2
    sleep 10
  done
  echo "ERROR: sbatch failed after 12 attempts: ${out}" >&2
  return 1
}

# Cancel stale pending report / notification jobs so we replace them cleanly
STALE_IDS=$(squeue -u "$USER" -h -t PD -o "%i %j" | awk '$2 ~ /^(Q1_Rep_ablation|OSCC_Q1_ALL_DONE)/ {print $1}')
if [[ -n "${STALE_IDS}" ]]; then
  echo "Canceling stale pending report/notification jobs: ${STALE_IDS}"
  scancel ${STALE_IDS} || true
fi

PY="/users/byeboah/sharedscratch/conda_envs/oscc_q1/bin/python"
ALL_REP_IDS=()

for exp in ablation_no_consistency ablation_no_context ablation_no_wavelet; do
  echo ""
  echo "=== Checking ${exp} (ORCHID tasks 10..18) ==="

  # Check if a GPU job for this experiment is ALREADY queued or running!
  EXISTING_GPU_ID=$(squeue -u "$USER" -h -o "%F %j" | awk -v j="Q1_${exp}" '$2 == j {print $1; exit}')
  if [[ -n "${EXISTING_GPU_ID}" ]]; then
    echo "GPU job Q1_${exp} is ALREADY in queue/running (job ${EXISTING_GPU_ID}) — reusing it (no duplicate submit)."
    rep_id=$(safe_sbatch --parsable \
      --partition="${CPU_PARTITION}" \
      --dependency="afterok:${EXISTING_GPU_ID}" \
      --job-name="Q1_Rep_${exp}_orchid" \
      --mail-user="${MAIL_USER}" \
      --mail-type=END,FAIL \
      --export=ALL,Q1_EXPERIMENT="${exp}",Q1_DATASET="orchid" \
      scripts/slurm_kelvin2/report_q1_extension.sh)
    echo "  -> Chained report+benchmark (orchid) after ${EXISTING_GPU_ID}: job ${rep_id}"
    ALL_REP_IDS+=("${rep_id}")
    continue
  fi

  LINES=$("${PY}" - "${exp}" <<'PYEOF'
from collections import defaultdict
import json, pathlib, sys
exp = sys.argv[1]
root = pathlib.Path("q1_extension_runs_v1") / exp / "orchid"
by_part = defaultdict(list)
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
        part = "k2-gpu-v100"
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
        sys.stderr.write(f"  task {task} (f{fold}/s{seed}): INCOMPLETE | epochs_saved={ep} | train_done={comp} | gpu={gpu} -> {part}\n")
        by_part[part].append(str(task))
    else:
        sys.stderr.write(f"  task {task} (f{fold}/s{seed}): COMPLETE\n")
for part, tasks in sorted(by_part.items()):
    print(f"{part}|" + ",".join(tasks))
PYEOF
  )

  STAT_FILE="q1_extension_runs_v1/${exp}/orchid/summary/statistics.json"
  if [[ -z "${LINES}" ]]; then
    if [[ -f "${STAT_FILE}" ]]; then
      echo "All 9 tasks and summary report already complete for ${exp}!"
    else
      rep_id=$(safe_sbatch --parsable \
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
    TRAIN_IDS=()
    while IFS='|' read -r part tasks; do
      [[ -z "${part}" ]] && continue
      tid=$(safe_sbatch --parsable \
        --partition="${part}" \
        --time=0-12:00:00 \
        --array="${tasks}" \
        --job-name="Q1_${exp}" \
        --mail-user="${MAIL_USER}" \
        --mail-type=FAIL \
        --export=ALL,Q1_EXPERIMENT="${exp}" \
        scripts/slurm_kelvin2/run_q1_extension.sh)
      echo "Resubmitted incomplete tasks [${tasks}] on ${part} (12h limit, resumes from last_state.pth): job ${tid}"
      TRAIN_IDS+=("${tid}")
    done <<< "${LINES}"

    TDEP=$(IFS=:; echo "${TRAIN_IDS[*]}")
    rep_id=$(safe_sbatch --parsable \
      --partition="${CPU_PARTITION}" \
      --dependency="afterok:${TDEP}" \
      --job-name="Q1_Rep_${exp}_orchid" \
      --mail-user="${MAIL_USER}" \
      --mail-type=END,FAIL \
      --export=ALL,Q1_EXPERIMENT="${exp}",Q1_DATASET="orchid" \
      scripts/slurm_kelvin2/report_q1_extension.sh)
    echo "  -> Chained report+benchmark (orchid) after [${TDEP}]: job ${rep_id}"
    ALL_REP_IDS+=("${rep_id}")
  fi
done

if [[ ${#ALL_REP_IDS[@]} -gt 0 ]]; then
  DEP_LIST=$(IFS=:; echo "${ALL_REP_IDS[*]}")
  NOTIFY_ID=$(safe_sbatch --parsable \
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
