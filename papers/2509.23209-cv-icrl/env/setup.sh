#!/usr/bin/env bash
# Build the pinned Python 3.9.15 environment for the CV-ICRL MiniGrid experiments.
# Usage: env/setup.sh [venv_dir]   (default: .venv in the paper folder)
# Needs the author checkout in external/CV-ICRL (run.sh stage "setup" clones it).
#
# torch: the authors' environment is torch 2.6.0. That is what x86 machines get
# (default index: CUDA 12.4 build). On aarch64 there is no CUDA build of torch 2.6.0 and the
# local GPU (GB10, compute capability 12.1) needs CUDA >= 12.8, so aarch64 gets torch 2.7.1
# (CUDA 12.8), the closest release with a Python 3.9 aarch64 CUDA wheel (README, Deviations).
# TORCH_INDEX / TORCH_VERSION override both.
# System libraries: opencv-python (author pin) needs libGL and glib. A desktop has them; a minimal image
# (e.g. debian-slim) needs `apt-get install libgl1 libglib2.0-0`, or `pytest -q tests` and
# scripts/eval_frozen_at.py fail with "libGL.so.1: cannot open shared object file" (README, Environment).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PAPER="$(dirname "$HERE")"
EXT="$PAPER/external/CV-ICRL"
VENV="${1:-$PAPER/.venv}"
case "$(uname -m)" in
  aarch64|arm64) DEFAULT_INDEX="https://download.pytorch.org/whl/cu128"; DEFAULT_TORCH=2.7.1 ;;
  *)             DEFAULT_INDEX="https://download.pytorch.org/whl/cu124"; DEFAULT_TORCH=2.6.0 ;;
esac
TORCH_INDEX="${TORCH_INDEX:-$DEFAULT_INDEX}"
TORCH_VERSION="${TORCH_VERSION:-$DEFAULT_TORCH}"
uv venv --python 3.9.15 "$VENV"
uv pip install --python "$VENV/bin/python" --index-url "$TORCH_INDEX" "torch==$TORCH_VERSION"
uv pip install --python "$VENV/bin/python" -r "$HERE/requirements.txt"
uv pip install --python "$VENV/bin/python" --no-deps \
  -e "$EXT/Minigrid" -e "$EXT/stable-baselines3" -e "$EXT/stable-baselines3-contrib"
uv pip freeze --python "$VENV/bin/python" | sed "s|^-e file://.*/external/CV-ICRL/|-e ./external/CV-ICRL/|" \
  > "$HERE/freeze-$(uname -m).txt"
