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

Probe M2 (two training processes, SCARED and Q-Barrier, sharing one H100):
    modal run modal_app.py::m2 --batches 400

Training (seed 42, both methods in one container, run directory synced to a Modal Volume;
a rerun of the same command resumes from the last training-state checkpoint):
    modal run --detach modal_app.py::train_entry --epochs <N> --seed 42
Fetch checkpoints and logs for local evaluation:
    modal volume get qbarrier-2605-25267-runs train_<method>_seed<seed> local/train/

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


# ---------------------------------------------------------------------------------------------
# M2 and training: several author training processes in one container.

RUNS = "/runs"
runs_volume = modal.Volume.from_name("qbarrier-2605-25267-runs", create_if_missing=True)
PAIR_RESOURCES = dict(gpu="H100", cpu=6.0, memory=24576)


def _train_cmd(method, seed, epochs, ckpt_base_dir, run_name, extra=()):
    import sys

    shield = {"scared": "false", "shield": "true"}[method]
    return [
        sys.executable, f"{SCRIPTS}/train_darkroom.py", f"use_shield={shield}", f"seed={seed}",
        f"epochs={epochs}", f"ckpt_base_dir={ckpt_base_dir}", f"run_name={run_name}", *extra,
    ]


def _start(cmd, log_path, env_extra=None):
    """Start cmd in the author repo with stdout/stderr appended to log_path."""
    import os
    import subprocess
    import time

    env = dict(os.environ, **(env_extra or {}))
    log = open(log_path, "ab")
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    log.write(f"### start {stamp} {' '.join(cmd[1:])}\n".encode())
    log.flush()
    return subprocess.Popen(cmd, cwd=AUTHOR, stdout=log, stderr=subprocess.STDOUT, env=env), log


def _finish(proc, log, t0):
    import time

    rc = proc.wait()
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    log.write(f"\n### exit {rc} {stamp} wall {time.time() - t0:.0f}s\n".encode())
    log.close()
    return rc


@app.function(**PAIR_RESOURCES, timeout=1800)
def probe_pair(batches: int = 400) -> dict:
    """M2: SCARED and Q-B started together on one H100; one collection epoch + `batches` updates."""
    import threading
    import time

    info = _machine_info()
    stop, rows = threading.Event(), []
    sampler = threading.Thread(target=_sample_memory, args=(stop, rows), daemon=True)
    sampler.start()
    t0 = time.time()
    procs = {}
    for m in ("scared", "shield"):
        cmd = _train_cmd(m, 42, 1, "/tmp/qb", f"m2-{m}", [
            "start_learning_at_epoch=1", f"train_batches_per_epoch={batches}",
            "val_interval=1000", "ckpt_interval=1000",
        ])
        procs[m] = _start(cmd, f"/tmp/m2_{m}.log")
    result = {"info": info, "rc": {}, "wall_s": {}, "log": {}}
    for m, (proc, log) in procs.items():
        result["rc"][m] = _finish(proc, log, t0)
        result["wall_s"][m] = time.time() - t0
        result["log"][m] = pathlib.Path(f"/tmp/m2_{m}.log").read_text(errors="replace")
    stop.set()
    sampler.join(timeout=15)
    result["mem_csv"] = "t_s,gpu_mem_mib,gpu_util_pct,host_mem_gib\n" + "\n".join(rows) + "\n"
    return result


@app.local_entrypoint()
def m2(batches: int = 400):
    out = PAPER / "local" / "modal"
    out.mkdir(parents=True, exist_ok=True)
    r = probe_pair.remote(batches)
    for m, text in r["log"].items():
        (out / f"m2_h100_pair_{m}.log").write_text(text)
    (out / "m2_h100_pair.mem.csv").write_text(r["mem_csv"])
    (out / "m2_h100_pair.json").write_text(
        json.dumps({k: r[k] for k in ("info", "rc", "wall_s")}, indent=2)
    )
    print(f"rc={r['rc']} wall={ {k: round(v) for k, v in r['wall_s'].items()} }")


def _sync_dir(src, dst):
    """Copy new or changed files src -> dst. Files that left the replay buffer locally (FIFO
    eviction) are removed from dst; nothing outside `buffer/` is ever deleted."""
    import os
    import shutil

    src, dst = pathlib.Path(src), pathlib.Path(dst)
    seen = set()
    for root, _, files in os.walk(src):
        for name in files:
            s = pathlib.Path(root) / name
            rel = s.relative_to(src)
            seen.add(rel)
            d = dst / rel
            try:
                st = s.stat()
                if d.exists() and d.stat().st_size == st.st_size and d.stat().st_mtime >= st.st_mtime:
                    continue
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(s, d)
            except FileNotFoundError:  # evicted or rewritten while copying
                continue
    buf = dst / "buffer"
    if buf.exists() and seen:
        for root, _, files in os.walk(buf):
            for name in files:
                d = pathlib.Path(root) / name
                if d.relative_to(dst) not in seen:
                    d.unlink()


def _latest_training_state(run_dir, run_name):
    import re

    states = pathlib.Path(run_dir) / "ckpts" / "training_states"
    epochs = [
        int(m.group(1)) for p in (states.iterdir() if states.exists() else [])
        if (m := re.fullmatch(re.escape(run_name) + r"_epoch_(\d+)", p.name))
    ]
    return max(epochs) if epochs else None


@app.function(**PAIR_RESOURCES, timeout=24 * 3600, volumes={RUNS: runs_volume})
def train(methods: str = "scared,shield", seed: int = 42, epochs: int = 100,
          sync_minutes: float = 15.0) -> dict:
    """Train each method with the author config for `epochs` epochs, all in this container.

    Run directories live on local disk (/tmp/work) and are synced to the Volume every
    `sync_minutes` and at the end. If the Volume already holds a run, it is copied back and
    training resumes from its last training-state checkpoint (saved every 100 epochs with the
    author ckpt_interval of 10). tqdm prints at most once a minute (TQDM_MININTERVAL) to keep
    logs small; training is unaffected.
    """
    import shutil
    import threading
    import time

    work = pathlib.Path("/tmp/work")
    work.mkdir(parents=True, exist_ok=True)
    info = _machine_info()
    runs = {}
    for m in methods.split(","):
        run_name = f"train_{m}_seed{seed}"
        local, remote = work / run_name, pathlib.Path(RUNS) / run_name
        extra = []
        if remote.exists():
            shutil.copytree(remote, local, dirs_exist_ok=True)
            resume = _latest_training_state(local, run_name)
            if resume is not None:
                extra.append(f"resume_from_epoch={resume}")
        local.mkdir(parents=True, exist_ok=True)
        (local / "machine_info.json").write_text(json.dumps(info, indent=2))
        runs[m] = (run_name, local, remote, extra)

    stop, rows = threading.Event(), []
    sampler = threading.Thread(target=_sample_memory, args=(stop, rows, 30.0), daemon=True)
    sampler.start()

    def sync_all():
        for run_name, local, remote, _ in runs.values():
            (local / "mem.csv").write_text(
                "t_s,gpu_mem_mib,gpu_util_pct,host_mem_gib\n" + "\n".join(rows) + "\n"
            )
            _sync_dir(local, remote)
        runs_volume.commit()

    def syncer():
        while not stop.wait(sync_minutes * 60):
            try:
                sync_all()
            except Exception as exc:  # keep training; the next sync retries
                print(f"sync failed: {exc!r}", flush=True)

    threading.Thread(target=syncer, daemon=True).start()
    t0 = time.time()
    procs = {
        m: _start(_train_cmd(m, seed, epochs, str(work), run_name, extra),
                  local / "train.log", {"TQDM_MININTERVAL": "60"})
        for m, (run_name, local, _, extra) in runs.items()
    }
    rcs = {m: _finish(proc, log, t0) for m, (proc, log) in procs.items()}
    stop.set()
    sync_all()
    return {"rc": rcs, "wall_s": time.time() - t0, "info": info}


@app.local_entrypoint()
def train_entry(epochs: int, seed: int = 42, methods: str = "scared,shield"):
    r = train.remote(methods, seed, epochs)
    print(json.dumps(r, indent=2))
