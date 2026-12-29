# Checkpoint-based perturbation evaluation

Start in the repository root. The published reports are in [results/lighting](../../results/lighting). Full replay requires all 54 original checkpoints or a newly trained set with a separate provenance record. Only two illustration checkpoints are distributed.

```bash
cd training
bash scripts/slurm_kelvin2/submit_stage2.sh preview all
bash scripts/slurm_kelvin2/submit_stage2.sh submit all
bash scripts/slurm_kelvin2/submit_stage2.sh status
```

Defaults use ~/oral-cancer/data/alexandria, ~/conda_envs/oscc_q1 and /mnt/scratch2/users/$USER/oral-cancer for data/processed_train, results_quality_v2 and results_stage2_v1. Override ALEX_ROOT, ORCHID_ROOT, OSCC_CONDA_ENV, QUALITY_RUNS and STAGE2_OUT with absolute paths if needed. MAX_PARALLEL defaults to 2 GPU tasks across the entire workflow. CPU_PARTITION defaults to k2-hipri and GPU_PARTITION to k2-gpu-a100. S2_TIME defaults to three hours per GPU task.

## Execution

- The CPU check reads the six manifests, all 9,829 test fields, 54 checkpoints and 270 historical CSVs. inputs.json pins SHA-256 digests from a815bde. Each checkpoint is loaded strictly with weights_only enabled. The setup uses the original quality-v2 environment with Albumentations 2.0.8.
- Six pilot tasks run fold 1 seed 1 for each dataset and strategy. The remaining 48 tasks depend on all six passing. Each GPU task evaluates an entire held-out fold. IDs 1–18 are proposed, 19–36 reference only and 37–54 paired without consistency. Within each block Alexandria precedes ORCHID, then folds 1–3 with seeds 1–3 inside each fold.
- Every task replays reference, main draw 0 and three original low-light draws. Engineering gates require mean absolute probability differences below 0.001, maximum below 0.025 and decision differences no greater than the larger of one field or 0.5% per view. Investigate a failure using the logs before interpreting results.
- The CPU report verifies each task again, including output hashes. Download results_stage2_v1/stage2_report.zip after the report job succeeds. Logs are in results_stage2_v1/logs. Predictions and completion records stay in task_01 through task_54. For a stopped run, fix the cause and repeat submit all after jobs finish. It revalidates and reuses completed tasks. Interrupted tasks restart from their first field. If outputs are stale or corrupt, use a fresh STAGE2_OUT. Use submit report to rebuild just the report. For manual checkpoints use submit check or submit pilot instead of submit all. Do not run overlapping submissions.

## Analysis

Each image has 26 predictions. Reference and main mixed draw 0 each have seven variants. Direct area resize to 256 square is compared with intermediate 1280 × 960, 512 square and 384 × 288 grids. Three 44 × 20 corner masks use the patch mean before degradation. The bottom right is the candidate scale region in Alexandria. Bottom left and top right are controls. ORCHID masks are regional controls only. The Alexandria marked subset uses a native dark-line screen. It cannot separate effects of underlying tissue from annotations.

Three matched draws each cover original combined lighting, offset alone, scaling around black alone and scaling around each channel mean. The last preserves mean intensity to rounding. Main draw 0 is a matched perturbation diagnostic. The original three-draw main evaluation remains the study estimate.

summary.csv shows equal-weight means over draws, seeds and folds with eligible run counts. Single-class strata have undefined AUC. runs.csv and draws.csv retain individual results. group_counts.csv reports conditional counts by proxy group and original width or magnification. replication.csv records replay agreement. lighting.png and lighting.pdf show threshold results at 0.5.

bootstrap.csv uses 5,000 matched within-fold proxy-group bootstrap draws stratified by class presence, seed 2026. It covers all fields and the Alexandria marked subset. Intervals are conditional on fitted models and available groups. For change, main variants use main_ref and all others use ref. For retention_did, all views use ref as the common baseline within each arm. A positive AUC contrast favors the first strategy. mask_minus_controls subtracts the average of the other two corners. joint_minus_additive equals combined minus offset minus scaling plus reference. Interpret these exploratory contrasts with attention to metric direction, clipping and limited groups. abs_shift measures mean absolute probability movement relative to the matched baseline.

## Tests

From training/, set `export QUALITY_RUNS="$PWD/../results/quality"` and point ALEX_ROOT and ORCHID_ROOT to the external image directories for smoke testing. Run bash stage2/test_launcher.sh to simulate Slurm. Run python stage2/test_stage2.py in the project environment with historical prediction files. This uses a temporary report fixture and stand-ins for new views. python stage2/smoke.py additionally requires images and at least one available checkpoint and samples fields for each checkpoint it finds. Only the Kelvin2 check requires all 54 weights.
