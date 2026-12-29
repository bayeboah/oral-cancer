#!/bin/bash
# Builds an isolated Python 3.10 Conda environment for the OSCC Q1 suite on Kelvin2.
# Lives in ~/sharedscratch/conda_envs/oscc_q1 so it never touches UDMI or fills $HOME quota.
#
# Usage:
#   bash scripts/slurm_kelvin2/setup_oscc_conda_env.sh
#   # Optional overrides:
#   OSCC_ENV_PATH=~/sharedscratch/conda_envs/oscc_q1 TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 bash scripts/slurm_kelvin2/setup_oscc_conda_env.sh

set -euo pipefail

ENV_PATH="${OSCC_ENV_PATH:-${HOME}/sharedscratch/conda_envs/oscc_q1}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"

# Locate conda without modifying ~/.bashrc or other environments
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

mkdir -p "$(dirname "${ENV_PATH}")"

if [[ -d "${ENV_PATH}" ]]; then
  echo "Isolated environment already exists at ${ENV_PATH}; updating packages inside it only."
else
  echo "Creating isolated Python 3.10 Conda environment at ${ENV_PATH}..."
  conda create -y -p "${ENV_PATH}" python=3.10 pip
fi

conda activate "${ENV_PATH}"
export PYTHONNOUSERSITE=1

echo "Installing PyTorch + torchvision from ${TORCH_INDEX_URL}..."
python -m pip install --no-cache-dir --upgrade pip
python -m pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 --index-url "${TORCH_INDEX_URL}"

echo "Installing pinned scientific & imaging dependencies (headless OpenCV)..."
python -m pip install --no-cache-dir \
  numpy==2.2.6 \
  albumentations==2.0.8 \
  albucore==0.0.24 \
  scikit-learn==1.7.2 \
  captum==0.9.0 \
  PyWavelets==1.8.0 \
  matplotlib==3.10.9 \
  seaborn==0.13.2 \
  pandas==2.3.3 \
  opencv-python-headless==4.13.0.92 \
  scikit-image==0.25.2 \
  Pillow==12.1.1 \
  psutil

echo "Verifying isolated environment imports..."
python - <<'PY'
import sys, torch, torchvision, albumentations, cv2, sklearn, matplotlib, PIL, psutil
print("Python:        ", sys.executable)
print("PyTorch:       ", torch.__version__, "| CUDA build:", torch.version.cuda)
print("torchvision:   ", torchvision.__version__)
print("Albumentations:", albumentations.__version__)
print("OpenCV:        ", cv2.__version__)
print("scikit-learn:  ", sklearn.__version__)
assert int(albumentations.__version__.split('.')[0]) == 2
print("SUCCESS: Isolated oscc_q1 environment is ready!")
PY
