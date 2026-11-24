# Kelvin2 Environment & Dependency Requirements (`oscc_q1`)

This document specifies how to build a **fully isolated Conda environment** for the OSCC Q1 extension experiments on **Kelvin2 (NI-HPC)** so it never interferes with existing project environments (such as `UDMI`).

## Isolation Guarantees

1. **Dedicated prefix in `sharedscratch`**: The environment is created at `~/sharedscratch/conda_envs/oscc_q1` rather than modifying `base`, `UDMI`, or filling `$HOME` quota.
2. **User-site packages disabled (`PYTHONNOUSERSITE=1`)**: Both the installer and `scripts/slurm_kelvin2/common_kelvin2.sh` export `PYTHONNOUSERSITE=1`, preventing packages in `~/.local/lib/python*` from bleeding between `UDMI` and `oscc_q1`.
3. **No global module or `.bashrc` mutations**: Nothing is added to `~/.bashrc` or any other Conda environment.

---

## Pinned Core Dependencies

| Package | Version / Spec | Purpose |
| :--- | :--- | :--- |
| Python | `3.10` | Matches completed `context_study_runs_v1` (`3.10.20`) |
| `torch` | CUDA 12.x build (`>=2.4` or `2.11.0+cu130` / `cu124`) | GPU training (V100 / A100 / H100) & CPU benchmarking |
| `torchvision` | Matching `torch` CUDA build | `shufflenet_v2_x0_5`, `mobilenet_v3_small`, `efficientnet_b0`, `resnet18` |
| `numpy` | `2.2.6` | Numerical arrays & bootstrap resampling |
| `albumentations` | `2.0.8` | Paired quality & 10-condition stress transforms (2.x required) |
| `albucore` | `0.0.24` | Albumentations 2.x backend |
| `opencv-python-headless` | `4.13.0.92` | Headless image I/O & resizing (no X11 `libGL.so.1` needed) |
| `Pillow` | `12.1.1` | Source image decoding |
| `scikit-learn` | `1.7.2` | StratifiedGroupKFold & ROC/PR metrics |
| `matplotlib` | `3.10.9` | Assessment curves & Grad-CAM++ figures |
| `seaborn` | `0.13.2` | Diagnostic plots |
| `pandas` | `2.3.3` | Tabular summaries |
| `scikit-image` | `0.25.2` | Image processing utilities |
| `PyWavelets` | `1.8.0` | Wavelet utilities |
| `captum` | `0.9.0` | Attribution support |
| `psutil` | `>=6.0` | Peak process RSS memory measurement in CPU benchmark |

---

## One-Command Setup on Kelvin2

Run from inside `~/sharedscratch/oral-cancer` on a Kelvin2 login node (or interactive session):

```bash
bash scripts/slurm_kelvin2/setup_oscc_conda_env.sh
```

What this does:
1. Creates an isolated Python 3.10 Conda environment at `~/sharedscratch/conda_envs/oscc_q1` (without touching `UDMI` or any other env).
2. Installs CUDA-enabled PyTorch + `torchvision` (defaults to `cu124`, compatible with Kelvin2 V100/A100/H100 drivers; override via `TORCH_INDEX_URL=...` if needed).
3. Installs all pinned dependencies from `requirements/base.txt` (using `opencv-python-headless` for headless compute nodes) plus `psutil`.
4. Verifies all imports cleanly.

---

## Launching the Q1 Suite on Kelvin2

Because `scripts/slurm_kelvin2/common_kelvin2.sh` automatically detects `~/sharedscratch/conda_envs/oscc_q1`, once setup finishes and your `data/` folders are in place, simply run:

```bash
cd ~/sharedscratch/oral-cancer
bash scripts/slurm_kelvin2/submit_all_q1.sh
```

To verify the environment manually at any time without affecting `UDMI`:

```bash
conda activate ~/sharedscratch/conda_envs/oscc_q1
PYTHONNOUSERSITE=1 python -c "import torch, torchvision, albumentations, cv2, sklearn, psutil; print('OK:', torch.__version__, albumentations.__version__)"
conda deactivate
```
