"""Modal app for the SafeDarkRoom experiments of arXiv 2605.25267 (Q-Barrier).

The image mirrors env/setup.sh on x86: Python 3.10, torch 2.10.0 (CUDA 12.8 wheel),
env/requirements.txt, and the author repo at the pinned commit with its AMAGO copy installed
editable. Author scripts run unmodified through scripts/train_darkroom.py, which applies
scripts/amago_compat.py (float32 KV cache when flash_attn is not installed; see README).

Probe M1 (timing on a data-center GPU; author config otherwise):
    modal run modal_app.py::m1 --gpu H100
runs, for each method, one collection epoch with all 250 actors followed by `--batches`
updates at batch 32, and writes the log, a GPU/host memory trace and the x86 package freeze
to local/modal/ (gitignored; scrub with scripts/scrub_log.sh before committing).

Only `modal` and the standard library are imported at top level (`modal run` imports this
file in the Modal CLI's own environment).
"""
import json
import pathlib

import modal

PAPER = pathlib.Path(__file__).resolve().parent
COMMIT = "622d9b9c6c7a0731f7ee44d6b72873eb38404930"
AUTHOR = "/opt/q-barrier"
SCRIPTS = "/opt/paper/scripts"

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libglib2.0-0")
    .uv_pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
    .uv_pip_install(requirements=[str(PAPER / "env" / "requirements.txt")])
    .run_commands(
        f"git clone https://github.com/kmj1122/q-barrier {AUTHOR}",
        f"git -C {AUTHOR} checkout --quiet {COMMIT}",
        f"python -m pip install --no-deps -e {AUTHOR}/amago",
    )
    .env({"PYTHONPATH": AUTHOR, "PYTHONUNBUFFERED": "1", "WANDB_MODE": "disabled"})
    .add_local_dir(PAPER / "scripts", SCRIPTS)
)

app = modal.App("qbarrier-2605-25267", image=image)


def _sample_memory(stop, rows, interval=5.0):
    """Every `interval` s: GPU memory used / utilization (nvidia-smi) and container RAM (cgroup)."""
    import subprocess
    import time

    t0 = time.time()
    while not stop.is_set():
        try:
            gpu = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10,
            ).stdout.strip().splitlines()[0].replace(" ", "")
        except Exception:
            gpu = ","
        try:
            host = int(pathlib.Path("/sys/fs/cgroup/memory.current").read_text()) / 2**30
        except Exception:
            host = float("nan")
        rows.append(f"{time.time() - t0:.0f},{gpu},{host:.2f}")
        stop.wait(interval)


def _machine_info():
    import os
    import platform
    import subprocess

    import torch

    cpu = "unknown"
    for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            cpu = line.split(":", 1)[1].strip()
            break
    try:
        import flash_attn  # noqa: F401
        flash = True
    except ImportError:
        flash = False
    return {
        "gpu": torch.cuda.get_device_name(0),
        "driver": subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True,
        ).stdout.strip(),
        "cpu_model": cpu,
        "cpus_available": len(os.sched_getaffinity(0)),
        "python": platform.python_version(),
        "torch": str(torch.__version__),  # TorchVersion would need torch to unpickle locally
        "flash_attn": flash,
    }


def _run_logged(cmd, cwd):
    """Run cmd, echo its output live (Modal logs) and return (returncode, output, seconds)."""
    import subprocess
    import sys
    import time

    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    chunks = []
    for chunk in iter(lambda: proc.stdout.read1(65536), b""):
        sys.stdout.buffer.write(chunk)
        sys.stdout.flush()
        chunks.append(chunk)
    rc = proc.wait()
    return rc, b"".join(chunks).decode("utf-8", "replace"), time.time() - t0


@app.function(gpu="H100", cpu=8.0, memory=32768, timeout=1800)
def probe(method: str, batches: int = 200, batch_size: int = 32) -> dict:
    """One collection epoch (250 actors x 1,500 steps) then `batches` updates; author config."""
    import subprocess
    import sys
    import threading
    import time

    shield = {"scared": "false", "shield": "true"}[method]
    cmd = [
        sys.executable, f"{SCRIPTS}/train_darkroom.py",
        f"use_shield={shield}", "epochs=1", "start_learning_at_epoch=1",
        f"train_batches_per_epoch={batches}", f"batch_size={batch_size}",
        "val_interval=1000", "ckpt_interval=1000",
        "ckpt_base_dir=/tmp/qb", f"run_name=m1-{method}",
    ]
    info = _machine_info()
    print(json.dumps(info), flush=True)
    stop, rows = threading.Event(), []
    sampler = threading.Thread(target=_sample_memory, args=(stop, rows), daemon=True)
    sampler.start()
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rc, out, seconds = _run_logged(cmd, AUTHOR)
    stop.set()
    sampler.join(timeout=15)
    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True
    ).stdout
    header = f"### start {started} {' '.join(cmd[1:])}\n"
    footer = f"\n### exit {rc} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} wall {seconds:.0f}s\n"
    return {
        "method": method,
        "rc": rc,
        "wall_s": seconds,
        "info": info,
        "log": header + out + footer,
        "mem_csv": "t_s,gpu_mem_mib,gpu_util_pct,host_mem_gib\n" + "\n".join(rows) + "\n",
        "freeze": freeze,
    }


@app.local_entrypoint()
def m1(gpu: str = "H100", methods: str = "scared,shield", batches: int = 200):
    out = PAPER / "local" / "modal"
    out.mkdir(parents=True, exist_ok=True)
    fn = probe.with_options(gpu=gpu)
    calls = {m: fn.spawn(m, batches) for m in methods.split(",")}
    tag = gpu.lower().replace(":", "x")
    for method, call in calls.items():
        try:
            r = call.get()
        except Exception as exc:  # keep waiting for the other probes
            print(f"{method}: FAILED to return: {exc!r}")
            continue
        stem = out / f"m1_{tag}_{method}"
        stem.with_suffix(".log").write_text(r["log"])
        stem.with_suffix(".mem.csv").write_text(r["mem_csv"])
        stem.with_suffix(".json").write_text(
            json.dumps({k: r[k] for k in ("method", "rc", "wall_s", "info")}, indent=2)
        )
        (out / "freeze-x86_64-modal.txt").write_text(r["freeze"])
        print(f"{method}: rc={r['rc']} wall={r['wall_s']:.0f}s -> {stem}.log")
