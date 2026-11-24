# Single-model quality robustness study

This is the current workflow for the agreed objective: one lightweight model
handles reference and degraded histology images. The same AdamW training recipe
is assessed separately on Rahman and ORCHID. No separate quality-specific models,
baseline training arm, SAM or deployment ensemble are used.

The previous CV-v1 and validation-only pilot remain reproducible and unchanged.
Do not use `run_rahman_local.ps1`, `train_cv.sh`, `eval_cv.sh` or the pilot's default
two-variant command for this new study. Outputs go to `quality_study_runs_v1`.

## Run Rahman locally

Activate the CUDA-enabled `torch_env` in the project terminal. Preview the recipe:

```powershell
python quality_study.py show --dataset rahman
```

Run all nine training/evaluation jobs sequentially, then statistical reporting
and a CPU benchmark of the predetermined fold1/seed1 checkpoint:

```powershell
python quality_study.py all --dataset rahman --workers 0
```

This is a full experiment, not a short smoke test. Keep the computer awake and
the terminal open. Training uses CUDA by default; `--allow-cpu` explicitly allows
CPU training/inference. The benchmark always uses CPU. No local email is sent.
There are three outer folds and three initialization seeds per fold: nine fitted
models per dataset to assess variability, not nine models required at deployment.
Each fitted model accepts either quality with one image and one forward pass.

Rerun the same command after interruption. Training resumes after the last atomic
epoch commit; an unfinished epoch repeats. Completed training is hash-verified
and skipped. Evaluation resumes by complete corruption condition. The sequence
stops at the first failure and never silently excludes failed runs from reporting.
Training resume requires the same code, data, package versions, workers, device
identity and settings. Use a new `--runs` root if these change. Old pilot/CV-v1
checkpoints are not silently adopted as study runs.

For a single job or report:

```powershell
python quality_study.py train --dataset rahman --fold 1 --seed 1 --workers 0
python quality_study.py evaluate --dataset rahman --fold 1 --seed 1 --workers 0
python quality_study.py report --dataset rahman --bootstraps 5000
python quality_study.py benchmark --dataset rahman --fold 1 --seed 1
```

Report requires all nine completed evaluations. Benchmark and evaluation can use
a different device/worker count than training, while retaining verified code,
data and checkpoint provenance. Benchmark uses validation images, not test-based
checkpoint selection. The `all` command launches separate processes to release
training memory and isolate the benchmark's process-memory measurement.

## ORCHID prerequisite and command

ORCHID uses Normal versus OSCC, excluding OSMF. Its candidate grouping CSV is not
verified patient information. First reconcile the same patient/slide/source
across diagnoses, grades and image fields using available source records, then:

```powershell
python cv_data.py --dataset orchid --group-map cv_preparation/orchid_reviewed_groups.csv --grouping-evidence cv_preparation/orchid_grouping_evidence.txt
python quality_study.py all --dataset orchid --workers 0
```

The reviewed CSV must contain `file,group_id` for every eligible source. The note
must document the grouping evidence and its limitations. Existing preparation
code rejects blank groups; filename stems alone do not verify patient identity.
The study stops before any training if its three valid manifests are absent.
Never create placeholder reviewed identities to get past this requirement.

Rahman has three prepared source-audited manifests (1,194 retained originals).
Its acquisition-block proxy is not verified patient grouping. The same grouping
limitations and historical use of these data must appear in manuscript reporting.
Separate within-dataset assessments are not external validation and do not prove
that one dataset's fitted weights generalize to the other dataset.

## Shared frozen recipe

| Component | Setting |
|---|---|
| Input | Whole-image AREA resize to 256 x 256, RGB |
| Normalization | Divide by 255, mean/std both 0.5 per RGB channel |
| Geometry | Shared horizontal/vertical flips and right-angle rotation |
| Paired views | One reference view and one stochastic degraded view of the same source |
| Model | MultiStreamWaveletNet, embed_dim128, dropout0.2 |
| Loss | Mean CE over the pair + 0.1 x two-view Jensen-Shannon divergence |
| Optimizer | AdamW, learning rate3e-4, weight decay1e-4 |
| Scheduler | Cosine horizon150 epochs, minimum LR3e-6 |
| Batch | Eight source pairs =16 image views; last batch may be smaller |
| Sampling | Equal class, then group within class, then source, with replacement |
| Epoch | N source-pair draws =2N image views |
| Checkpoint | Highest arithmetic mean of reference and fixed-low validation AUC |
| Early stopping | 20 consecutive epochs without strictly higher mean AUC; max150 |
| Threshold | 0.50 for every test condition; no test tuning |

Both views supervise the same network; the consistency term encourages stable
predictions. There is no teacher network or extra inference module. Lambda0.1 is
a prespecified value, not a demonstrated optimum. No Macenko, class loss weights,
label smoothing, grayscale, SAM or OneCycleLR. Balanced sampling can affect
probability calibration, which is assessed at natural held-out prevalence.

The existing `scanner_simulation_v1` profile uses JPEG45-85 on every degraded
view, plus blur3, Gaussian noise std0.01-0.04, brightness/contrast limits0.12,
and HSV limits5/8/5, each at probability0.5. Severity is not increased here.
Review synthetic examples for retained tissue interpretability. Reference means
no additional degradation after resize, not a verified high-quality scanner.

Three fixed grouped outer folds assess generalization. Each outer-development
partition has an inner grouped validation partition of about20%. Source
augmentation follows splitting, so all views of a source stay in its partition.
Every epoch evaluates one reference and one fixed-low view per validation source.
Monitor both component AUCs: a high mean alone does not establish acceptable
performance in both conditions. Training CE and JSD are logged separately because
total regularized training loss is not directly comparable with validation CE.

## Held-out evaluation and statistical analysis

Each outer-test source has one reference view and three fixed realizations of
each of nine degradation conditions: training-profile low, mild, moderate,
severe, isolated blur, noise, JPEG, low light and colour shift. There are28
predictions/source, but the original source and its group remain the sampling
units. Views and models are never ensembled. Inputs have no random test geometry
or multiple spatial crops. Stress definitions are reused unchanged from
`cv_evaluate.py`; synthetic severity labels are not calibrated scanner grades.

Per-condition metrics: AUC, average precision (AUPRC), accuracy, balanced accuracy,
sensitivity, specificity, F1, MCC, Brier, NLL, ECE15 and confident-error rate.
ROC/PR/reliability curves and confusion matrices describe realization0; metrics
for all realizations are retained. Rahman magnification metrics and ORCHID
grade-specific OSCC sensitivity are retained per run where labels support them.

The report averages realization metrics, then seed metrics, then equally across
folds. It gives both absolute performance and paired degraded-minus-reference
differences. The six bootstrap metrics are AUC, average precision, balanced
accuracy, sensitivity, specificity and Brier. Default5,000 resamples preserve
whole source groups within fold and class-presence stratum, keeping mixed-class
groups intact and using identical draws across every condition, seed and view.

Intervals are descriptive pointwise95%, conditional on the fitted predictions.
They do not represent full retraining uncertainty or account for all dependence
from overlapping CV training sets. Fold/seed SDs are descriptive; there are no
independent-fold t-tests, multiplicity-adjusted discoveries, clinical equivalence
claims or causal attribution to consistency without a control. Prior experiments
informed this protocol; these data are not an untouched prospective cohort.

## Outputs and deployment benchmark

```text
quality_study_runs_v1/<dataset>/
    _protocol/f1_s1/study.json
    f1/s1/
        best_model.pth
        last_state.pth
        completed.json
        training_run.json
        training_history.csv
        best_validation.json
        validation_high.csv
        validation_low.csv
        assessment/
            evaluation.json
            predictions_<condition>_r<realization>.csv
            training_curves.png
            evaluation_curves.png
            confusion_<condition>_r0.json
            cpu_benchmark.json        # benchmarked run only
            inference_model.pth       # benchmarked run only
    summary/statistics.json
    summary/report.md
```

The benchmark measures single-image FP32 inference, decode/preprocess/inference
median and p95 time, parameter count, tensor bytes, inference artifact size and
process peak RSS where supported. It performs10 warmups and100 measured repeats
on one CPU thread. Peak RSS includes imports/source audit; it is not model-only
memory. Missing OS memory support is reported as null. Warm disk cache can affect
timing. Run on intended hardware; a cluster CPU is not a low-cost-device proxy.

`inference_model.pth` contains the selected model's weights, input specification,
class order and threshold, without optimizer state. Its fold1/seed1 default is
prespecified for benchmarking, not selected as the best test performer. A final
production fit and real low-cost image/device validation remain separate from
this cross-validation assessment. Attribution methods and clinical explanation
validation are not automated by this runner; they remain a separate manuscript
analysis on correctly classified and misclassified examples at both qualities.

## Cluster

Upload the new `quality_study.py`, `quality_assessment.py`,
`quality_statistics.py`, `train_quality_study.sh`, `eval_quality_study.sh`,
`test_quality_study.py` and this guide, together with `quality_pilot.py`,
`quality_pairing.py` and the existing shared source/model dependencies and frozen
manifests. Do not edit source files once a versioned run has started.

Scripts reuse `cv_common.sh`, the existing environment/account, one H100, four
CPUs,32GB and12 hours per task. They request END/FAIL notifications at
`nanaqwekuyeboah@gmail.com`. Arrays default to Rahman only (tasks1-9); ORCHID is
tasks10-18. Use LF line endings. From the project directory:

```bash
train_job=$(sbatch --parsable --array=1-9 train_quality_study.sh)
sbatch --array=1-9 --dependency=aftercorr:${train_job} eval_quality_study.sh
```

For ORCHID after reviewed preparation, replace BOTH array ranges with10-18.
For both prepared datasets, replace BOTH with1-18. Do not submit overlapping
arrays. `QUALITY_RUNS` and `QUALITY_MANIFESTS` override the default roots; use the
same values for training, evaluation and subsequent reports. Reports and the
CPU benchmark are explicit post-evaluation commands shown above; no GPU is
needed for them. Run CPU benchmarking on the intended deployment hardware.

## Verification

```powershell
python -m unittest test_quality_study test_quality_pilot test_shared_cv -v
```

Tests use temporary synthetic sources and small models for integration, with a
separate actual MultiStreamWaveletNet paired-loss backward test in the pilot
suite. No research training or cluster submission is part of code verification.

Verified on 2026-11-02: all26 checks passed (7study,8pilot,11shared-CV) in84s
on CPU. This included both synthetic dataset paths, evaluation interruption and
resume, source/test separation, full-report completeness, paired group statistics,
tamper rejection, single-image export and launcher failure handling. Both new
Slurm scripts and `cv_common.sh` passed Bash syntax checks. The real Rahman
manifests passed read-only coverage validation (test counts399/396/399). GPU
research training and real ORCHID grouping verification have not been performed.
