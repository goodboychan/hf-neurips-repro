cd /root/hf-neurips-repro/papers/2605.05755-icrl-transformer-theory
{ echo "## GPU VM"; uname -a; lscpu | grep -E "Model name|^CPU\(s\)|Vendor"; nproc; free -g | head -2; cat /etc/os-release | head -1; nvidia-smi; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; local/rlenv-train-venv/bin/python -V; local/rlenv-train-venv/bin/python -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,torch.cuda.get_device_name(0),torch.cuda.get_arch_list())"; echo "pip freeze:"; uv pip freeze -p local/rlenv-train-venv; } > /root/p2/env_gpu.txt 2>&1
diff <(uv pip freeze -p local/rlenv-train-venv 2>/dev/null | sort) <(grep -E "^[A-Za-z0-9_.-]+==" rl_env/env/requirements-train-x86_64.txt | sort) > /root/p2/freeze_vs_pinned.diff && echo "FREEZE == pinned (exact)" || { echo "DIFF:"; head -20 /root/p2/freeze_vs_pinned.diff; }
grep -c "==" rl_env/env/requirements-train-x86_64.txt
grep -E "Model name|CPU\(s\)|torch |Python" /root/p2/env_gpu.txt
