# Mixed-quality / consistency pilot

For the current **single-recipe full study**, use `quality_study.py` and
`QUALITY_STUDY_PROTOCOL.md`. The two-variant validation pilot below is retained
for reproducibility; it is not the current full-study launcher.

This is a new **validation-only pilot**, not a continuation of the interrupted
reference-only run or a completed cross-validation study. It keeps the existing
MultiStreamWaveletNet architecture, embed_dim128 and 256 x 256 input. The previous
CV code, source manifests, checkpoints and results are not modified.

## Run locally

Activate your CUDA-enabled `torch_env` in the PyCharm terminal, open the project
folder, and run:

```powershell
python quality_pilot.py run --dataset rahman --workers 0
```

This sequentially trains **two models**, using Rahman fold1 / seed1 by default:

1. `baseline`: mixed reference/degraded image pairs, plain cross-entropy.
2. `consistency`: exactly the same pairs and recipe, with an added consistency penalty.

The comparison is printed and saved after both finish. The script checks CUDA
before starting. `--allow-cpu` explicitly permits a CPU fallback. No cluster jobs
or email messages are sent. There is no outer-test evaluation command in this runner.

Preview without source loading or training:

```powershell
python quality_pilot.py show --dataset rahman
```

To run a single variant, append `--variant baseline` or `--variant consistency`.
The runner also accepts `--fold`, `--seed`, `--runs`, `--manifests` and `--data-root`.
Use `--dataset orchid` only after reviewed ORCHID grouping and manifests exist.
Both datasets use the same pilot settings.

## Objective and data flow

Each draw selects a training source using equal class, then equal group within
class, then equal source exposure. One source is decoded, resized using AREA to
256 x 256, and receives one shared horizontal/vertical flip and right-angle
rotation draw. Two aligned views are derived from that same geometric image:

- Reference: normalize RGB with mean/std0.5, without scanner degradation.
- Low: existing scanner_simulation_v1, followed by the same normalization.

The low profile uses JPEG45-85 on every low view; blur3, noise standard
deviation0.01-0.04, brightness/contrast limits0.12, and HSV limits5/8/5 each have
probability0.5. Severity is not increased for this experiment. There is no Macenko
normalization, grayscale conversion, label smoothing or class loss weighting.

For predictions p_reference and p_low and the source label y:

```text
CE_pair = (CE(p_reference, y) + CE(p_low, y)) / 2
JSD = [KL(p_reference || m) + KL(p_low || m)] / 2
m = (p_reference + p_low) / 2
loss = CE_pair + lambda * JSD
```

Lambda is **0 for baseline**, **0.1 for consistency**. JSD uses natural logarithms
and FP32 arithmetic; neither view is detached. Labels supervise both predictions.
Lambda0.1 is a prespecified pilot value, not a demonstrated optimal value. This
borrows the consistency principle from [AugMix](https://arxiv.org/html/1912.02781v2)
but is not the full AugMix algorithm or an established histopathology result.
Only label-preserving degradation is appropriate; visually review synthetic
images before interpreting this as a physical scanner simulation.

Each epoch draws N source pairs with replacement: 2N image views. Batches contain
eight pairs (16 images), except the final smaller batch. Source draws, geometry
and corruptions match across variants for a given seed and epoch. Both variants
use the paired layout, so this comparison isolates the loss term. It does not
isolate every difference from the earlier unpaired-pool CV experiment.

## Optimization, validation and stopping

- AdamW, LR3e-4, weight decay1e-4; model dropout remains0.2.
- Cosine LR over a maximum150 epochs, minimum3e-6; bfloat16 where supported.
- Validate every source in the fixed inner validation partition at reference
  quality and one fixed low-quality realization. Threshold remains0.50.
- Select the largest arithmetic mean of the two validation AUCs. Ties retain
  the earlier checkpoint. This is a mean of metrics, not pooled duplicate images.
- Stop after20 consecutive epochs without a strictly higher mean AUC, counting
  from the start; no minimum-epoch gate or minimum-improvement margin is used.
- Both variants use the same maximum budget and stopping rule. Realized epoch
  and optimizer-step counts can differ and are reported.

Early stopping can finish before the cosine schedule reaches its minimum.
The training objective includes JSD; validation loss is cross-entropy only.
Use the separately logged `train_ce` to interpret loss curves rather than
comparing the total regularized objective directly with validation CE.

## Outputs and cancellation recovery

Outputs are separate from previous training:

```text
quality_pilot_runs_v1/rahman/f1/s1/
    baseline/
        training_run.json
        training_history.csv
        best_model.pth
        last_state.pth
        best_validation.json
        validation_high.csv
        validation_low.csv
        completed.json
    consistency/
        ...
    pilot_comparison.json
    pilot_comparison.md
```

The history includes CE, JSD, total training loss, AUC, balanced accuracy,
sensitivity, specificity, Brier, NLL, ECE and other metrics, with separate
reference/low validation values and their means. Brier is a probability error
score; lower is better. It does not measure calibration in isolation.

`last_state.pth` atomically commits each finished epoch, including optimizer,
scheduler, best weights, patience and history. If cancelled, **rerun the same
command**: completed variants are verified/skipped and interrupted variants
resume after their last committed epoch. An interrupted partial epoch is repeated.
Data/augmentation/dropout streams reset deterministically per epoch. Resume
requires unchanged settings, code, data, package versions, workers and runtime
device identity. Bitwise GPU equivalence has not been established by CPU tests.

If a crash occurs after committing an epoch but before writing its companion
history/best files, resume repairs those files from the committed state. The
OS-held run lock prevents two processes from writing the same variant; it releases
on exit. A residual `.run.lock` file is harmless. These new resume files cannot
resume the earlier CV-v1 checkpoint, which did not save complete optimizer state.

Recreate a completed comparison without training:

```powershell
python quality_pilot.py report --dataset rahman
```

## Interpretation and next decision

Compare low-quality AUC and Brier while inspecting reference performance,
sensitivity and specificity. The report gives per-quality differences and both
selected epochs; it does not declare an automatic winner. Models were selected
using these validation data, so differences are exploratory and receive no
significance or unbiased test-performance claim. A single fold/seed is a pilot.

Freeze any subsequent training rule using development data before a full outer
assessment. If tuning becomes extensive, use a properly nested selection design
or a new held-out cohort. Repeatedly consulting outer-test scores to improve the
recipe would bias the reported performance. Earlier research runs have already
informed this project and should be disclosed.

Verification command (temporary synthetic images, no research training):

```powershell
python -m unittest test_quality_pilot -v
```

Local verification on 2026-11-02: all eight pilot checks and eleven shared-CV
regression checks passed (19 total). This included the actual model's paired-loss
backward pass at256, one-worker reproducibility, mean-AUC selection, early
stopping, completion reuse, tamper detection, active-run locking and identical
resumed/uninterrupted synthetic histories and final weights. These were CPU
checks; research training and GPU-resume equivalence have not been run.
