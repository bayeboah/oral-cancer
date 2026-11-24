# Shared Rahman and ORCHID quality-robustness protocol

The current **single-recipe** AdamW workflow is documented in
`QUALITY_STUDY_PROTOCOL.md` and runs through `quality_study.py`. It uses paired
consistency training, early stopping, full held-out evaluation and one training
recipe per dataset. The two-arm CV-v1 instructions below are historical.

For the new two-run validation pilot with prediction consistency, early stopping
and epoch-level resume, use `quality_pilot.py` and `QUALITY_CONSISTENCY_PILOT.md`.
The CV-v1 protocol below remains unchanged for historical reproducibility.

Use `cv_run.py`, `train_cv.sh` and `eval_cv.sh` for this experiment. Historical
`train.sh`, `eval.sh`, ablation, spatial and detail scripts retain their old roles.
No training or cluster submission is performed by preparing this code.

Local preparation on 2026-11-01 is complete for Rahman:
`cv_manifests_v1/rahman/` contains three source-audited folds covering 1,194
retained sources (275 Normal / 919 OSCC) from 1,224 original files. Copy these
manifests to the cluster; do not rerun preparation into the same directory.
`cv_preparation/orchid_candidate_groups.csv` contains 8,133 eligible ORCHID files
(1,045 Normal / 7,088 OSCC), with all reviewed group IDs still blank. ORCHID folds
have not been created.

Verification: 63 checks passed across the shared-CV, quality, ablation, spatial,
detail-input and detail-selection suites. Checks included a real 256 x 256 model
forward/backward pass, synthetic training/checkpoint selection, resumable inference,
paired statistics, plots and benchmark output. All three shell scripts passed
Bash syntax checks. Local verification used CPU PyTorch; cluster GPU execution
and full research training have not been run.

## Scope and frozen settings

Two independent within-dataset studies use the same settings. Models are trained
and assessed separately on Rahman and ORCHID; the datasets are not pooled.

| Component | Shared setting |
|---|---|
| Task | Normal vs OSCC; ORCHID OSMF is excluded, not relabelled as Normal |
| Input | Original RGB source, whole-image AREA resize to 256 x 256 |
| Normalization | RGB mean and standard deviation both (0.5, 0.5, 0.5) |
| Model | Existing MultiStreamWaveletNet, embed_dim 128, dropout 0.2 |
| Outer assessment | Three fixed, stratified group folds; every retained source is tested once per seed/arm |
| Inner validation | One fixed group partition, about 20% of each outer development set |
| Seeds | Initialization/sampling seeds 1, 2, 3 on the SAME folds |
| Arms | Reference-only control; mixed reference/simulated-low-quality training |
| Training budget | 150 epochs, batch 16, no early stopping; 2 x training-source count draws/epoch |
| Sampling | Equal class, then group within class, then source and quality pool, in expectation |
| Loss | Plain cross-entropy; no class loss weights or label smoothing |
| Optimization | AdamW, LR 3e-4, weight decay 1e-4; cosine to 3e-6 |
| Geometry | Horizontal/vertical flips and random right-angle rotations during training |
| Checkpoint | Largest mean of reference and fixed-low-quality validation AUC; earliest epoch wins a tie |
| Decision threshold | Fixed 0.50 for every test condition; no test-based tuning |

There are 18 training runs per dataset and 36 overall. The control provides a
matched comparison for whether mixed-quality training improves robustness.
Both arms have identical source draws for the same fold/seed and equal training
budgets. Control has two reference view pools; mixed has one reference and one
low-quality pool. Pool/class balance is in expectation, not exact per batch.
Replacement sampling can repeat or omit individual sources within an epoch.

"Reference" means the source resized without added degradation. It is not a
verified high-quality scanner measurement, and still loses detail during resize.
The low-quality training pool uses the existing scanner_simulation_v1 profile:

| Artifact | Range | Probability within low-quality pool |
|---|---|---:|
| JPEG | Quality 45-85 | 1.0 |
| Gaussian blur | 3 x 3 kernel | 0.5 |
| Gaussian noise | Standard deviation 0.01-0.04 of full intensity range | 0.5 |
| Brightness/contrast | Limits +/-0.12 | 0.5 |
| Hue/saturation/value | Limits +/-5/8/5 | 0.5 |

These probabilities are conditional on selecting the low-quality pool. There is
no Macenko normalization, grayscale, SAM, OneCycleLR or scale augmentation.
Effects are sampled afresh during training. Validation uses fixed per-source
degradations; each source has one reference and one low-quality view per epoch.
Validation AUCs are averaged as metrics, not calculated from pooled duplicate
observations. Both arms use this same selection rule.

## Source integrity and grouping

Preparation hashes the complete source inventory and decoded image content.
Conflicting exact duplicates are excluded pending adjudication; same-label exact
duplicates link their groups before one copy is retained. Near-duplicates and
unrecorded patient relationships are not automatically resolved.

Rahman uses the existing five-file acquisition-block proxy, with content links.
This is NOT verified patient-level independence. Its earlier audited inventory
contains 1,224 files and 1,194 retained sources; new preparation checks the actual
files and records counts rather than assuming these numbers.

ORCHID requires a reviewed `file,group_id` CSV covering all eligible Normal/OSCC
files, plus a text note documenting the source of grouping information. Reconcile
the same patient across diagnoses, grades, slides and acquisition fields before
assigning IDs. A filename candidate is not sufficient evidence by itself. If only
slide/source grouping is defensible, state this limitation explicitly; the code
cannot authenticate clinical identities. Original image files remain untouched.

Outer splitting uses StratifiedGroupKFold(3), seed 2026. Each outer development
set uses StratifiedGroupKFold(5), seed 2026 + fold. The first inner candidate with
at least two groups per class in both training and validation is used. No model
performance is consulted. Every partition must contain at least two groups per
class. This feasibility minimum does not establish adequate statistical power.
The saved folds remain fixed across arms and initialization seeds.

For a fresh checkout, prepare once, then copy these manifests unchanged to the cluster:

```powershell
python cv_data.py --dataset rahman
python cv_data.py --dataset orchid --candidate-template cv_preparation/orchid_candidate_groups.csv
```

The second command writes a review template with BLANK `group_id` cells and does
not generate ORCHID folds. After identities have been checked against source
records, save the completed mapping and evidence note, then run:

```powershell
python cv_data.py --dataset orchid --group-map cv_preparation/orchid_reviewed_groups.csv --grouping-evidence cv_preparation/orchid_grouping_evidence.txt
```

Outputs are `cv_manifests_v1/<dataset>/fold1.json` through `fold3.json`, plus a
summary. Existing manifest directories are not overwritten. Use `--out` with a
new version if sources or grouping change. Training rejects changed content or
mismatched fold/dataset identities. Caches are disabled in this protocol.

## Run and submit

Inspect a configuration without training or needing a prepared manifest:

```powershell
python cv_run.py show --dataset rahman --arm mixed --fold 1 --seed 1 --workers 0
```

A single full run and its evaluation:

```powershell
python cv_run.py train --dataset rahman --arm mixed --fold 1 --seed 1 --workers 0
python cv_run.py evaluate --dataset rahman --arm mixed --fold 1 --seed 1 --workers 0
```

`--workers 0` is suitable for local debugging. The scientific runner intentionally
does not allow shorter epochs or changed hyperparameters. Synthetic integration
tests provide a short check without producing research checkpoints:

```powershell
python -m unittest test_shared_cv -v
```

To complete all Rahman runs locally in one sequential invocation, activate the
intended Python environment in the PyCharm PowerShell terminal and run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_rahman_local.ps1
```

The launcher uses `cv_runs_local_rahman_v1`, matching the single-run local example
given in chat. It runs both arms, three folds and three seeds (18 training runs,
150 epochs each), evaluates every run, produces the 5,000-replicate statistical
report and benchmarks the predetermined mixed/fold1/seed1 checkpoint on CPU.
Training/evaluation jobs run one at a time. Keep the terminal open and prevent
the computer from sleeping. CUDA is checked before starting; `-AllowCPU` permits
CPU training explicitly. The execution-policy override applies only to this
PowerShell process; it does not change the machine policy.

Use `-PlanOnly` to print the sequence without running Python, or `-Runs` and
`-Manifests` to select alternative roots. Completed training is skipped;
evaluation validates/reuses completed conditions. The launcher stops on failure
and checks for unfinished training before starting. Do not launch it alongside
an active single-run training command. Interrupted training has no optimizer
resume; use a new run root for recovery. This launcher does not submit cluster
jobs or configure local email notifications.

Use the project environment with its requirements installed, including
Albumentations 2.x. Record and retain the same package versions for all runs.
GPU training requests bfloat16 autocast where supported and otherwise uses FP32;
held-out inference and the CPU benchmark use FP32. Source-code hashes are saved
in checkpoint provenance; retain the exact implementation for evaluation.

Upload these new files: `cv_protocol.py`, `cv_data.py`, `cv_run.py`,
`cv_evaluate.py`, `cv_report.py`, `cv_common.sh`, `train_cv.sh`, `eval_cv.sh`,
`test_shared_cv.py`, and this document. Also upload the changed `config.py`,
`data_loader.py`, `data_integrity.py`, `train.py`, and prepared manifests.
The existing model, metrics, spatial/detail helper modules and dependencies
must remain available from the project. Image contents must match the manifests.
Transfer shell scripts with LF line endings.

Cluster scripts reuse `~/oscc_env`, the existing module setup and account,
request one H100, four CPUs, 32 GB and 12 hours per array task. Time is a resource
request, not a measured guarantee. END/FAIL notifications use
`nanaqwekuyeboah@gmail.com`. No email is sent during local preparation.

| Array tasks | Dataset / training arm |
|---|---|
| 1-9 | Rahman / reference |
| 10-18 | Rahman / mixed |
| 19-27 | ORCHID / reference |
| 28-36 | ORCHID / mixed |

Within each nine-task range, folds are ordered 1,2,3, with seeds 1,2,3 inside
each fold. Submit from the project directory. Rahman alone can run while ORCHID
grouping is being reviewed:

```bash
train_job=$(sbatch --parsable --array=1-18 train_cv.sh)
sbatch --array=1-18 --dependency=aftercorr:${train_job} eval_cv.sh
```

Once BOTH datasets' manifests are ready, the corresponding all-run command is:

```bash
train_job=$(sbatch --parsable train_cv.sh)
sbatch --dependency=aftercorr:${train_job} eval_cv.sh
```

Choose the appropriate submission, not both. `aftercorr` releases each evaluation
task only after its matching training task succeeds. `CV_MANIFESTS` and `CV_RUNS`
environment variables override the default roots for Slurm; use matching
`--manifests`/`--runs` flags for local commands and reports.

Training refuses existing checkpoint/history paths. It does not resume optimizer
state after interruption; rerun affected tasks under a new versioned run root.
Evaluation requires training's `.done` marker and resumes completed corruption
conditions after validating their hashes. It can repeat an interrupted condition.

## Held-out conditions and outputs

Every outer-test source receives one reference view and three deterministic
realizations of EACH nonreference condition: low (training-distribution profile),
mild, moderate, severe, isolated blur, noise, JPEG, low light and colour shift.
This is 28 prediction views per original source. They are repeated measurements,
not 28 independent images or an inference ensemble. All arms/seeds use identical
corruptions for a given source/condition/realization. No test-time spatial crops
or stochastic geometry are used.

Combined stress ranges are in `cv_evaluate.py`: mild uses JPEG75-95, blur3,
noise0.005-0.015 and brightness/contrast0.06; moderate uses JPEG45-75, blur3-5,
noise0.015-0.04 and brightness/contrast0.12; severe adds downscaling0.4-0.6,
JPEG20-45, blur5-9, noise0.04-0.08 and brightness/contrast0.25. All combined stress
effects apply with probability1. These are predefined synthetic challenges, not
validated physical scanner severity categories or guaranteed ordering of damage.

Each run writes under `cv_runs_v1/<dataset>/<arm>/f<fold>/s<seed>/`:

- `best_model.pth`, completion marker and `training_history.csv`.
- `results/training_run.json`, including configuration, provenance and budget.
- `results/cv_evaluation/evaluation.json` and hashed per-source prediction CSVs.
- ROC, precision-recall and reliability plots for realization0, plus confusion
  matrices. All realizations' metrics remain in JSON/CSV.
- Rahman magnification metrics; ORCHID OSCC-grade sensitivity where available.

Training history includes loss, AUC, balanced accuracy and Brier score. Validation
stores separate reference/low metrics and their means. Test metrics include AUC,
average precision (the reported AUPRC), accuracy, balanced accuracy, sensitivity,
specificity, F1, MCC, Brier score, NLL, ECE and confident-error rate. Training
metrics are measured on augmented, resampled data and are not estimates of cohort
performance. Test metrics retain the held-out class prevalence.

## Statistical reporting

After all 18 evaluations for a dataset are complete:

```bash
python cv_report.py --dataset rahman --bootstraps 5000
python cv_report.py --dataset orchid --bootstraps 5000
```

Reports are saved to `cv_runs_v1/<dataset>/summary/statistics.json` and `report.md`.
The loader rejects missing/partial runs, different implementations or group maps,
overlapping test folds, altered predictions and incomplete source coverage.

Metrics are averaged across realizations, then seeds, then equally across folds.
The primary contrast is mixed-minus-reference training AUC on the low condition.
Its conditional 97.5% interval adjusts for the two dataset contrasts using
Bonferroni; secondary contrasts have descriptive 95% intervals. Brier, AUC,
average precision, balanced accuracy, sensitivity and specificity receive paired
group bootstrap intervals (5,000 draws). Groups are resampled within outer fold
and class-presence stratum; mixed-class groups stay intact. The SAME draw is used
for all arms, seeds and image conditions. Repeated degradation views never enter
the bootstrap as additional independent sources.

Fold/seed SDs are descriptive. These intervals condition on fitted predictions;
they do not capture full retraining uncertainty or dependence from overlapping
CV training sets. No independent-fold t-test, seed-as-patient analysis, clinical
equivalence claim or unqualified patient-independent claim is made. Small source
group counts and proxy grouping must be reported with the results. Historical
experiments informed this protocol, so these folds are not an untouched external
validation cohort.

## Device benchmark

Run on the actual intended device, using a completed checkpoint and matching
manifests/source files. This uses validation sources, not test-based model selection:

```bash
python cv_run.py benchmark --dataset rahman --arm mixed --fold 1 --seed 1 --workers 0
```

It measures CPU batch-one FP32 inference and decode/preprocess/inference median
and p95 latency after warm-up, parameters, tensor/checkpoint sizes, and process
peak RSS where the OS supports it. Results go to `results/cpu_benchmark.json`.
Filesystem caching can affect latency; peak memory includes the source audit
and imports, not just the model. A cluster CPU benchmark is not evidence of phone
or low-cost-device performance. Synthetic corruption robustness must eventually
be checked on genuinely acquired low-quality images before a deployment claim.
