#!/usr/bin/env bash
# Install patched cuRobo at the commit Isaac Lab tests against.
# Needs CUDA toolkit 12.8 (nvcc on PATH) and a clean shell without Isaac Sim's Python variables.
# Set TORCH_CUDA_ARCH_LIST to your GPU's compute capability if the default does not suit it.
#
# Usage: scripts/install_curobo.sh [checkout_dir]
set -euo pipefail

COMMIT=ebb71702f3f70e767f40fd8e050674af0288abe8
CHECKOUT=${1:-third_party/curobo}
PATCH=$(cd "$(dirname "${BASH_SOURCE[0]}")/../patches" && pwd)/curobo_fixes.patch
PYTHON=${PYTHON:-python}

if ! command -v nvcc >/dev/null; then
  echo "nvcc not found. Install CUDA toolkit 12.8 first, for example:" >&2
  echo "  conda install -c nvidia cuda-toolkit=12.8 -y" >&2
  exit 1
fi

git clone https://github.com/NVlabs/curobo.git "$CHECKOUT"
git -C "$CHECKOUT" checkout "$COMMIT"
git -C "$CHECKOUT" apply "$PATCH"

export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.0+PTX}
# Isaac Sim pins packaging==23.0, and cuRobo's dependencies would otherwise upgrade it.
# Without the scikit-image floor, pip backtracks to a version that cannot build on Python 3.11.
CONSTRAINTS=$(mktemp)
trap 'rm -f "$CONSTRAINTS"' EXIT
printf 'packaging<24\nscikit-image>=0.24\n' > "$CONSTRAINTS"
env -u PYTHONPATH -u PYTHONHOME "$PYTHON" -m pip install -e "$CHECKOUT" --no-build-isolation --constraint "$CONSTRAINTS"
