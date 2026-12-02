#!/usr/bin/env bash
# Pre-install the CPU-only builds of torch and torchvision before
#   pip install -e ".[rb]"
# on CPU-only nodes.  This can't be specified in pyproject.toml: PyPI's Linux
# torch wheel is the CUDA build (several GB of nvidia-* packages), and the
# CPU builds live on a separate package index.
set -euo pipefail
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
