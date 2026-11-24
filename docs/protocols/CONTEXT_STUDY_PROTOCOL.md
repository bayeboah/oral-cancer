# Full study with the deeper context model

This is the full training/evaluation workflow for one model architecture, not
another validation-only pilot. All layers, including the original streams and
the new branch, train together from random initialization. No old checkpoint is
loaded, no layer is frozen, and no baseline arm or quality-specific model is trained.

## Run locally

In the CUDA-enabled `torch_env`, from the project directory:

```powershell
python context_study.py all --dataset rahman --workers 0
```

This runs the established three grouped folds and three seeds per fold, then
statistical reporting and a CPU benchmark. Nine fits estimate variability; each
fit is one complete model accepting either image quality, and inference uses no
ensemble. Keep the machine awake. Repeating the command resumes committed epochs
and completed assessment conditions. Do not launch it twice concurrently.

Outputs: `context_study_runs_v1/rahman/`. Previous results and model code remain
unchanged. Default training/evaluation requires CUDA; there is no silent CPU fallback.

Commands for individual stages:

```powershell
python context_study.py show --dataset rahman
python context_study.py train --dataset rahman --fold 1 --seed 1 --workers 0
python context_study.py evaluate --dataset rahman --fold 1 --seed 1 --workers 0
python context_study.py report --dataset rahman
python context_study.py benchmark --dataset rahman --fold 1 --seed 1
```

## Architecture

`model/context_net.py` defines `MultiStreamWaveletNetContext`. After the existing
three-stream fusion, a depthwise 3x3 stride-2 convolution, pointwise projection,
batch normalization and ReLU reduce spatial resolution. A residual depthwise
context block uses a 3x3 kernel with dilation 8 and dropout 0.1. Its output is
bilinearly resized to the exact fused-feature size and added back through a
learnable scalar initialized to 0.1. Attention pooling and the classifier follow.

At embed_dim 128 there are **377,383 trainable parameters**, versus 341,670 in the
original model (35,713 additional parameters, approximately 10.5%). At input
256x256, fused features are 128x128 and the branch operates at 64x64. This adds
spatial processing before pooling; it does not recover detail removed by resizing.

Checkpoint identity records the architecture, branch settings, source code,
data, environment and training recipe. Loading uses strict state dictionaries.
Exports identify `model.context_net.MultiStreamWaveletNetContext` explicitly;
the original model loader cannot load these new weights.

## Training and assessment

The recipe is the established full-study recipe in `QUALITY_STUDY_PROTOCOL.md`:

- Whole-image AREA resize to 256x256; no native tiling or stain normalization.
- Shared geometry for a reference view and a degraded view of each source.
- Original `scanner_simulation_v1` degradation; no focused exposure/blur mixture.
- Equal-class, then group, then source sampling; no class-weighted loss.
- Mean cross-entropy across both views plus 0.1 Jensen-Shannon consistency loss.
- AdamW: learning rate 3e-4, weight decay 1e-4; eight source pairs per batch.
- Cosine schedule over at most 150 epochs; minimum learning rate 3e-6.
- Checkpoint selection: mean reference and fixed-low validation AUC; patience 20.
- Test evaluation: reference and nine degradation conditions, with three fixed
  realizations per degraded condition; one view per forward pass, no ensemble.
- AUC, AUPRC, balanced accuracy, sensitivity/specificity, F1, MCC, Brier, NLL,
  ECE15, curves, group-bootstrap summaries and single-image CPU benchmarking.
- Fixed threshold 0.5; no calibration mapping or test-based threshold tuning.

All outer-test groups remain excluded from gradient updates and checkpoint
selection. Earlier test findings informed this architecture change, so the new
results remain development-informed internal assessments, not untouched
prospective validation or a controlled architecture ablation.

The trainer and assessment entry points are versioned separately to preserve
historical run hashes. They retain the established training mechanics; pairing,
sampling, input transforms and bootstrap calculations reuse shared code. No
research source should be edited after a new run begins.

## ORCHID

The same model and recipe support ORCHID, but reviewed grouping and three valid
manifests are required before training. They are not currently prepared. Once
prepared using the existing grouping workflow:

```powershell
python context_study.py all --dataset orchid --workers 0
```

Rahman uses acquisition-block proxies, not verified patient IDs. ORCHID grouping
must not be fabricated from unverified filename stems. Separate dataset fits
are within-dataset assessments, not external validation.

## Cluster

Upload the four `context_*.py` modules, `model/context_net.py`, the two
`*_context_study.sh` scripts, and the existing source/data/manifest dependencies.
The scripts retain the account, H100 request, 12-hour limit and END/FAIL email to
`nanaqwekuyeboah@gmail.com`.

```bash
train_job=$(sbatch --parsable --array=1-9 train_context_study.sh)
sbatch --array=1-9 --dependency=aftercorr:${train_job} eval_context_study.sh
```

Tasks 1-9 are Rahman; 10-18 are ORCHID after preparation. `CONTEXT_RUNS` and
`CONTEXT_MANIFESTS` override roots. Use identical values in both scripts. Run
reporting and benchmarking explicitly after cluster evaluation completes.

## Code verification

```powershell
python -m unittest test_context_model test_context_study -v
```

These are implementation checks using synthetic inputs, not research pilots.

Verified on 2026-11-05: 11 checks passed, including real-model gradients,
checkpoint round trips, training resume, evaluation resume, report completeness,
and synthetic Rahman/ORCHID paths. A separate full batch of eight source pairs
passed forward/backward and AdamW on the RTX 2060 in the actual `torch_env`
(torch 2.11.0+cu130, bf16 autocast, 3,774,477,824 bytes peak allocated and
4,722,786,304 bytes peak reserved). Both Slurm scripts passed Bash syntax checks.
Historical full-study checkpoint/artifact and training-code hashes were verified.
