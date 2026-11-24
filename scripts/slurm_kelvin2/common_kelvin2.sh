#!/bin/bash
# Common environment setup for Kelvin2 (NI-HPC) Slurm jobs.
# Supports either a virtualenv (OSCC_VENV, default ~/oscc_env) or a conda env (OSCC_CONDA_ENV).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the project directory}"

if [[ -n "${OSCC_CONDA_ENV:-}" ]]; then
  if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
  elif [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
    source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  elif [[ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]]; then
    source "${HOME}/anaconda3/etc/profile.d/conda.sh"
  else
    module load apps/anaconda3 2>/dev/null || true
    eval "$(conda shell.bash hook)"
  fi
  conda activate "${OSCC_CONDA_ENV}"
elif [[ -f "${OSCC_VENV:-${HOME}/oscc_env}/bin/activate" ]]; then
  source "${OSCC_VENV:-${HOME}/oscc_env}/bin/activate"
else
  echo "ERROR: No Python environment found. Create ~/oscc_env or export OSCC_CONDA_ENV=<name>." >&2
  exit 1
fi

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OPENCV_FOR_THREADS_NUM=1 NO_ALBUMENTATIONS_UPDATE=1 PYTHONUNBUFFERED=1

if [[ "${REQUIRE_CUDA:-1}" == "1" ]]; then
  python - <<'PY'
import albumentations as A
import torch
import torchvision
if not torch.cuda.is_available():
    raise RuntimeError('CUDA unavailable in the allocated Kelvin2 GPU job.')
if int(A.__version__.split('.')[0]) != 2:
    raise RuntimeError(f'Albumentations 2.x is required, found {A.__version__}')
print(f'PyTorch {torch.__version__}; torchvision {torchvision.__version__}; '
      f'Albumentations {A.__version__}; GPU {torch.cuda.get_device_name(0)}')
PY
fi
