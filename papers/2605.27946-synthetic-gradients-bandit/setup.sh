#!/bin/bash
# One-time environment setup: clone author code at the pinned commit, install
# the exact versions recorded from the earlier sweep (push_extra/environment.txt),
# and pre-download MNIST into the repo data/ dir (avoids the concurrent-download
# race that killed 3 runs in the first sweep attempt).
set -uo pipefail

git clone https://github.com/jackyzyb/sgprop /work/sgprop \
  && cd /work/sgprop \
  && git checkout fb5c6e6dd6909bb61529f6e5f830e03a9f16f91c \
  && git rev-parse HEAD

pip install --no-cache-dir \
  torch==2.5.1+cu121 torchvision==0.20.1+cu121 \
  --index-url https://download.pytorch.org/whl/cu121

pip install --no-cache-dir \
  "pandas==3.1.2" "numpy==2.5.4" "matplotlib==3.11.2" "tqdm==4.70.1" \
  "certifi==2026.11.20" "huggingface_hub==2.5.0"

mkdir -p /work/scripts /work/sgprop/exp-mnist-bandit/data

python - <<'EOF'
import torchvision
torchvision.datasets.MNIST("/work/sgprop/exp-mnist-bandit/data", train=True, download=True)
torchvision.datasets.MNIST("/work/sgprop/exp-mnist-bandit/data", train=False, download=True)
print("MNIST_READY")
EOF

python -c "import torch, torchvision; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'cuda', torch.cuda.is_available())"
echo SETUP_DONE
