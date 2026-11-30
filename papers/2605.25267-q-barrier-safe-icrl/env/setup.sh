#!/usr/bin/env bash
# Build the pinned Python 3.10 environment for the DarkRoom experiments.
# Usage: env/setup.sh [venv_dir]   (default: .venv next to this folder)
# TORCH_INDEX overrides the PyTorch wheel index (default: CUDA 12.8 build on x86,
# CUDA 13.0 build on aarch64).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PAPER="$(dirname "$HERE")"
VENV="${1:-$PAPER/.venv}"
case "$(uname -m)" in
  aarch64|arm64) DEFAULT_INDEX="https://download.pytorch.org/whl/cu130" ;;
  *)             DEFAULT_INDEX="https://download.pytorch.org/whl/cu128" ;;
esac
TORCH_INDEX="${TORCH_INDEX:-$DEFAULT_INDEX}"
uv venv --python 3.10 "$VENV"
uv pip install --python "$VENV/bin/python" --index-url "$TORCH_INDEX" torch==2.10.0
uv pip install --python "$VENV/bin/python" -r "$HERE/requirements.txt"
uv pip install --python "$VENV/bin/python" --no-deps -e "$PAPER/external/q-barrier/amago"
uv pip freeze --python "$VENV/bin/python" | sed "s|^-e file://.*/external/q-barrier/amago|-e ./external/q-barrier/amago|" > "$HERE/freeze-$(uname -m).txt"
