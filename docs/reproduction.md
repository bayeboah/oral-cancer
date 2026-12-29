# Reproduction guide

Start at the repository root in a clean checkout. Analysis programs rewrite their derived outputs. Keep the published predictions separate from new runs. Use Python with assertions enabled. A shallow clone is sufficient.

## 1. Inspect saved predictions without a GPU

```bash
python analysis/check_release.py
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6 pandas==2.3.3 "scipy>=1.13,<1.16" matplotlib==3.10.9
python analysis/robustness/verify.py
python analysis/retention/retention.py
python analysis/robustness/analyse.py
python analysis/robustness/fixed.py
python analysis/summarize.py
python analysis/comparisons/plots.py
```

The verifier checks prediction hashes, labels, ordering and group membership and regenerates draw metrics. The bootstrap uses 5,000 paired resamples of intact groups within folds and class-composition strata, seed 2026. Its intervals condition on fitted models and available groups. Analyses use the archived field metadata, comparator estimates and lighting reports. Plots regenerate Figures 2–4. Figure 1 is a diagram. Font substitution may affect rendering.

## 2. Training and full data checks

The recorded Kelvin2 runs used Python 3.10, PyTorch 2.6.0 with CUDA 12.4, Albumentations 2.0.8 and bfloat16 autocasting. Use a compatible PyTorch build for your hardware. In the same Python environment, from the repository root:

```bash
python -m pip install -r requirements.txt
export NO_ALBUMENTATIONS_UPDATE=1
python analysis/comparisons/subgroups.py
python analysis/comparisons/comparisons.py
```

The last command recomputes paired comparator bootstrap estimates from the saved predictions. It can take substantially longer than the integrity check.

Download [Alexandria](https://doi.org/10.17632/7m9zkcx539.1) and the [ORCHID training archive](https://doi.org/10.5281/zenodo.12636426) separately. Place the original files at these locations, preserving the relative names in the [manifests](../training/cv_manifests_v1).

```text
data/
  alexandria/
    First set/
    Second set/
  processed_train/
    Normal/
    OSCC/
```

To rebuild image metadata, subgroup and calibration diagnostics, and the two illustrative Grad-CAM++ panels:

```bash
python analysis/diagnostics/verify.py
python analysis/diagnostics/metrics_stage1.py
python analysis/diagnostics/contrasts.py
python analysis/diagnostics/confidence.py
python analysis/diagnostics/extra.py
python analysis/comparisons/attribution.py
```

The attribution script checks the two distributed checkpoints and compares regenerated probabilities with the archived examples. Only use verified checkpoints. The illustrations do not supply performance estimates.

## 3. Train on Kelvin2

Run these commands in Bash. Replace the environment and data paths with actual paths. Choose a fresh output directory on scratch. The launcher expects its working directory to be `training/`.

```bash
export ALEX_ROOT="$PWD/data/alexandria"
export ORCHID_ROOT="$PWD/data/processed_train"
export OSCC_CONDA_ENV="$HOME/conda_envs/oscc_q1"
export QUALITY_RUNS="/mnt/scratch2/users/$USER/oral-cancer/new_quality_runs"
cd training
python -m unittest discover -s tests -v
QUALITY_RUNS="$PWD/../results/quality" python -m unittest discover -s stage2 -v
bash stage2/test_launcher.sh
bash scripts/slurm_kelvin2/submit_quality_v2.sh preview all
bash scripts/slurm_kelvin2/submit_quality_v2.sh submit check
```

Confirm the preflight job succeeds. Run the pilot and inspect its logs before launching the full grid. Avoid overlapping jobs. The default limit is two concurrent tasks **per training array**.

```bash
bash scripts/slurm_kelvin2/submit_quality_v2.sh submit pilot
# After all four pilots succeed
bash scripts/slurm_kelvin2/submit_quality_v2.sh submit all
```

The command grid under quality_v2_audit documents the original preflight, including historical benchmark calls. The publication launcher omits those benchmarks. Training draws, model code, splits and evaluation conditions are preserved.

## 4. Replay the extended evaluation

The [extended evaluation guide](../training/stage2/README.md) describes the matched perturbations. The original 54-checkpoint report is available in [results/lighting](../results/lighting). Only the two paired + JS fold 1, seed 1 checkpoints used for the supplementary illustrations are included. The original full replay requires all 54 matching weights on scratch and their prediction records. Newly trained weights have different hashes and cannot pass the historical lock. Keep any replication and its provenance separate from the frozen study.

No raw image download, model training or cluster submission is required for the checks in section 1.
