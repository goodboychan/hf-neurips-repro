# Environment of the local runs

| Item | Value |
|---|---|
| Author code | `erfi/spectral_alignment` @ `79454f73f02bb0f16bb21a563cc0e93ec8170462` |
| Submodule `third_party/ogbench` | `Erfi/ogbench` @ `e87266e842f219d762065356447aa79f6f4b601f` |
| Install | `uv sync --frozen --python 3.10` from the authors' `uv.lock` (copied here as `uv.lock`) |
| uv | 0.11.11 |
| Python | 3.10.20 |
| torch | 2.14.1+cu130 (CUDA 13.0) |
| mujoco / gymnasium / numpy | 3.17.0 / 1.4.0 / 2.2.6 |
| GPU | NVIDIA GB10, driver 580.178.04, compute capability 12.1; CPU and GPU share one ~120 GiB memory pool |
| CPU | 20 cores, aarch64 |
| OS | Linux 7.0.0 |

Full package list: `requirements-freeze.txt` (`uv pip freeze`; editable paths shortened to `<repo>`).
The lock resolves torch 2.14.1 for Python 3.10 and torch 2.15.0 for Python 3.11; we use 3.10.
The lock has both aarch64 and x86_64 wheels, so the same `uv sync` works on x86 GPU nodes.
