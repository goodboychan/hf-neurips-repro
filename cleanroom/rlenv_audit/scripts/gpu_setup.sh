set -euxo pipefail
date -u
cd /root && git clone -q https://github.com/goodboychan/hf-neurips-repro && cd hf-neurips-repro && git rev-parse HEAD
cd papers/2605.05755-icrl-transformer-theory
uv venv -q local/rlenv-train-venv --python 3.12
time uv pip install -q -p local/rlenv-train-venv -r "rl_env/env/requirements-train-$(uname -m).txt" --torch-backend cu130
date -u
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1
time local/rlenv-train-venv/bin/python - <<'PY'
import sys
sys.path.insert(0, "rl_env/train")
from huggingface_hub import snapshot_download
from models import HF_CACHE, MODELS
m = MODELS["qwen3-4b-instruct-2507"]
print(snapshot_download(m["repo"], revision=m["revision"], cache_dir=HF_CACHE))
print(snapshot_download("Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507",
      revision="10517071", local_dir="/root/adapter-10517071"))
PY
ls -la /root/adapter-10517071
local/rlenv-train-venv/bin/python -c "import torch,vllm,peft,transformers;print(torch.__version__,torch.version.cuda,torch.cuda.is_available(),torch.cuda.get_device_name(0),vllm.__version__,peft.__version__,transformers.__version__)"
date -u
echo SETUP-DONE
