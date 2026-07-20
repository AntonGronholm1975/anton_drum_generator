#!/usr/bin/env bash
# One-time setup of the `drumgen` conda environment for this project.
# Usage: ./setup.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="drumgen"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found on PATH. Please install Miniconda/Anaconda first." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | grep -qE "^\s*${ENV_NAME}\s"; then
  echo "Conda env '${ENV_NAME}' already exists. Updating it from environment.yml..."
  conda env update -n "${ENV_NAME}" -f "${REPO_DIR}/environment.yml" --prune
else
  echo "Creating conda env '${ENV_NAME}' from environment.yml..."
  conda env create -f "${REPO_DIR}/environment.yml"
fi

conda activate "${ENV_NAME}"

# madmom (automatic drum transcription) needs a manual two-step install — see the
# comment at the bottom of environment.yml for why.
if ! python -c "import madmom" >/dev/null 2>&1; then
  echo "Installing madmom (from GitHub master, with Python 3.10+ fixes)..."
  pip install "setuptools<81"
  pip install --no-build-isolation "git+https://github.com/CPJKU/madmom.git"
fi

echo "Installing drum_generator package in editable mode..."
pip install -e "${REPO_DIR}"

echo
echo "Done. Activate the environment with: conda activate ${ENV_NAME}"
python -c "import torch; print(f'torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"
