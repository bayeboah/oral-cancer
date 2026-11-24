#!/bin/bash
# Source from a Slurm job submitted in the project directory.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the project directory}"
module purge
module load StdEnv/2023 gcc/12.3 scipy-stack/2026a opencv/4.14.0
source ~/oscc_env/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OPENCV_FOR_THREADS_NUM=1 NO_ALBUMENTATIONS_UPDATE=1 PYTHONUNBUFFERED=1
python - <<'PY'
import albumentations as A
import torch
if not torch.cuda.is_available():
    raise RuntimeError('CUDA unavailable in the allocated job.')
if int(A.__version__.split('.')[0]) != 2:
    raise RuntimeError('Albumentations 2.x is required.')
print(f'PyTorch {torch.__version__}; Albumentations {A.__version__}; GPU {torch.cuda.get_device_name(0)}')
PY
