"""Modal app: evaluate our published CV-ICRL checkpoints on x86 in the judges' environment (README, x86 check).

The image follows the public instructions on an x86 machine and adds nothing to the experiment's environment:
our repository at REPO_COMMIT (from GitHub), then `STAGES=setup ./run.sh` in the paper folder, which clones the
author code at its pinned commit and runs env/setup.sh (uv, Python 3.9.15, torch 2.6.0 from the CUDA 12.4
index, the author pins). The container's own Python (3.11) runs only this file; every experiment command runs
in the 3.9.15 venv that env/setup.sh builds. The checkpoints come from the model repo through run.sh's
`fetch` stage (public download, no token). The only system packages added to debian-slim are git and the
libGL / glib libraries that opencv-python needs (README, Environment).

    modal run modal_app.py::probe        # author tests, timing of the normal arm, 200-step chain smoke test
    modal run modal_app.py::full         # 2 tasks x 6 arms, 20 streams x 8,000 steps, epoch 15, then aggregate

`full` runs `STAGES="setup fetch eval" TASKS=<task> ./run.sh` for each task in its own GPU container (the
default 8,000 steps), then `STAGES="fetch aggregate" ./run.sh` in a CPU container on both tasks' outputs.
Everything returned goes to local/x86/<probe|full>/ (gitignored): the published evaluator JSON (results/),
the traces (eval/), the scrubbed run logs (logs/), the driver output, env/freeze-x86_64.txt as written by
env/setup.sh, nvidia-smi and lscpu. Container host names are replaced by <host> before anything is returned.

Only `modal` and the standard library are imported at top level (`modal run` imports this file in the
Modal CLI's own environment).
"""
import io
import json
import pathlib
import tarfile
import time

import modal

HERE = pathlib.Path(__file__).resolve().parent
REPO_URL = "https://github.com/goodboychan/hf-neurips-repro.git"
REPO_COMMIT = "07e31819f302cc9d8dee7f763510d64ee3f217eb"  # run.sh with the fetch stage (07e3181)
REPO = "/opt/hf-neurips-repro"
PAPER = f"{REPO}/papers/2509.23209-cv-icrl"
TASKS = ["MiniGrid-SimpleCrossingS9N3-v0", "MiniGrid-BlockedUnlockPickup-v0"]
GPU = "T4"  # Turing: supported by the CUDA 12.4 build, and no TF32, so float32 maths throughout
RESOURCES = dict(cpu=2.0, memory=8192)
# $/h from `modal billing rates`, as in ../2605.25267-q-barrier-safe-icrl/modal_app.py; CPU billed at
# about 2x the requested cores in earlier runs of this repo.
GPU_RATE = {"T4": 0.59, "L4": 0.80, "A10G": 1.10}
CPU_RATE, MEM_RATE, CPU_FACTOR = 0.0473, 0.008, 2.0

image = (
    modal.Image.debian_slim(python_version="3.11")
    # libGL and glib: opencv-python (author pin) needs them; without them `pytest -q tests` and
    # scripts/eval_frozen_at.py fail with "libGL.so.1: cannot open shared object file" (first probe, 4 Dec)
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("uv==0.11.11")
    .run_commands(
        f"git init -q {REPO}",
        f"git -C {REPO} fetch -q --depth 1 {REPO_URL} {REPO_COMMIT}",
        f"git -C {REPO} checkout -q FETCH_HEAD",
        f"cd {PAPER} && STAGES=setup ./run.sh",
    )
    .env({"HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONUNBUFFERED": "1"})
)
app = modal.App("cvicrl-2509-23209-x86", image=image)


def _sh(cmd, env=None, cwd=PAPER):
    """Run a shell command; echo and return (rc, output, seconds)."""
    import os
    import subprocess
    import sys

    t0 = time.time()
    p = subprocess.run(["bash", "-c", cmd], cwd=cwd, env=dict(os.environ, **(env or {})),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = p.stdout.decode("utf-8", "replace")
    sys.stdout.write(f"$ {cmd}\n{out}\n### exit {p.returncode} after {time.time() - t0:.0f}s\n")
    sys.stdout.flush()
    return p.returncode, out, time.time() - t0


def _machine():
    venv = f"{PAPER}/.venv/bin/python"
    info = {k: _sh(c)[1] for k, c in {
        "nvidia_smi": "nvidia-smi || true", "lscpu": "lscpu", "uname_m": "uname -m",
        "venv": f"{venv} -c 'import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda, "
                f"torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "
                f"torch.backends.cudnn.version())'",
        "repo_commit": f"git -C {REPO} rev-parse HEAD", "author_commit": "git -C external/CV-ICRL rev-parse HEAD",
    }.items()}
    return info


def _scrub_host(root):
    """Replace the container's host name in every text file under root (CLAUDE.md: no host names)."""
    import socket

    host = socket.gethostname()
    for f in pathlib.Path(root).rglob("*"):
        if f.is_file() and f.suffix not in (".npz", ".png", ".pt"):
            text = f.read_text(errors="replace")
            if host and host in text:
                f.write_text(text.replace(host, "<host>"))


def _tar(root):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(root, arcname=".")
    return buf.getvalue()


def _collect(work, info, driver):
    """Copy machine info, freeze and driver output into work/ and return it as a tar."""
    import shutil

    w = pathlib.Path(work)
    (w / "machine").mkdir(parents=True, exist_ok=True)
    for k, v in info.items():
        (w / "machine" / f"{k}.txt").write_text(v)
    freeze = pathlib.Path(PAPER, "env", f"freeze-{info['uname_m'].strip()}.txt")
    if freeze.exists():
        shutil.copy2(freeze, w / "machine" / freeze.name)
    (w / "driver.log").write_text(driver)
    _scrub_host(w)
    return _tar(w)


@app.function(gpu=GPU, **RESOURCES, timeout=3600)
def probe_remote(timing_steps: str = "400,1200", smoke_steps: int = 200) -> dict:
    """Author tests, timing of the normal arm on both tasks, and the fetch/eval/aggregate chain at smoke scale."""
    work = "/tmp/x86"
    info = _machine()
    log = []
    rc, out, s = _sh(f"cd external/CV-ICRL && PYTHONPATH=. {PAPER}/.venv/bin/python -m pytest -q tests")
    pathlib.Path(work, "logs").mkdir(parents=True, exist_ok=True)
    pathlib.Path(work, "logs", "pytest.log").write_text(out + f"\n### exit {rc} after {s:.0f}s\n")
    log.append(f"pytest rc={rc} {s:.0f}s")
    rc, out, s = _sh("STAGES='setup fetch' ./run.sh")
    log.append(f"fetch rc={rc} {s:.0f}s\n{out}")
    timing = {}
    for t in TASKS:
        for n in map(int, timing_steps.split(",")):
            o = f"{work}/timing/{t}_{n}"
            cmd = (f"cd external/CV-ICRL && PYTHONPATH=. {PAPER}/.venv/bin/python eval_cv_minigrid.py "
                   f"--checkpoint {PAPER}/local/train/seed0/{t}/epoch_15.pt --eval-env {t} --condition normal "
                   f"--output-json {o}.json --trace-npz {o}.npz --num-envs 20 --num-steps {n} --seed-start 0 "
                   f"--H 400 --embd 256 --layer 4 --head 4 --torch-seed 0")
            rc, out, s = _sh(cmd)
            pathlib.Path(f"{o}.log").write_text(out + f"\n### exit {rc} after {s:.1f}s\n")
            timing[f"{t}:{n}"] = {"rc": rc, "seconds": s}
    smoke = f"{work}/smoke"
    rc, out, s = _sh(f"STAGES='fetch eval aggregate' NUM_STEPS={smoke_steps} OUT={smoke}/out "
                     f"RESULTS={smoke}/results LOGS={smoke}/logs ./run.sh")
    log.append(f"smoke rc={rc} {s:.0f}s\n{out}")
    import shutil
    shutil.rmtree(f"{smoke}/out/model-repo", ignore_errors=True)
    shutil.rmtree(f"{smoke}/out/train", ignore_errors=True)
    return {"info": info, "timing": timing, "smoke_rc": rc, "tar": _collect(work, info, "\n".join(log))}


@app.function(gpu=GPU, **RESOURCES, timeout=8 * 3600)
def eval_task(task: str, num_steps: int = 8000) -> dict:
    """`STAGES="setup fetch eval" TASKS=<task> ./run.sh` with the reported settings (20 streams, epoch 15)."""
    import shutil

    work = "/tmp/x86"
    info = _machine()
    t0 = time.time()
    rc, out, s = _sh(f"STAGES='setup fetch eval' TASKS={task} NUM_STEPS={num_steps} "
                     f"RESULTS={work}/results LOGS={work}/logs ./run.sh")
    shutil.copytree(f"{PAPER}/local/eval", f"{work}/eval")  # traces (.npz) and raw evaluator JSON
    return {"task": task, "rc": rc, "wall_s": time.time() - t0, "info": info,
            "tar": _collect(work, info, out)}


@app.function(**RESOURCES, timeout=1800)
def aggregate_remote(eval_tars: list) -> dict:
    """`STAGES="fetch aggregate" ./run.sh` on the traces and JSON of both tasks (CPU only)."""
    work = "/tmp/x86"
    for blob in eval_tars:
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
            members = [m for m in tar.getmembers() if m.name.startswith("./eval/")]
            tar.extractall(f"{PAPER}/local", members=members)
    info = _machine()
    rc, out, s = _sh(f"STAGES='fetch aggregate' RESULTS={work}/results LOGS={work}/logs ./run.sh")
    return {"rc": rc, "wall_s": s, "tar": _collect(work, info, out)}


def _extract(blob, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        tar.extractall(dest)


def _cost(seconds, gpu):
    rate = GPU_RATE.get(gpu, 0.0) + RESOURCES["cpu"] * CPU_FACTOR * CPU_RATE + RESOURCES["memory"] / 1024 * MEM_RATE
    return seconds / 3600 * rate


@app.local_entrypoint()
def probe(timing_steps: str = "400,1200", smoke_steps: int = 200):
    out = HERE / "local" / "x86" / "probe"
    r = probe_remote.remote(timing_steps, smoke_steps)
    _extract(r["tar"], out)
    (out / "timing.json").write_text(json.dumps(r["timing"], indent=2) + "\n")
    print(json.dumps(r["timing"], indent=2))
    print(f"smoke rc={r['smoke_rc']}; files in {out}")


@app.local_entrypoint()
def full(num_steps: int = 8000, tasks: str = ",".join(TASKS)):
    out = HERE / "local" / "x86" / ("full" if num_steps == 8000 else f"steps{num_steps}")
    calls = [(t, eval_task.spawn(t, num_steps)) for t in tasks.split(",")]
    results = []
    for t, call in calls:
        r = call.get()
        _extract(r["tar"], out / "tasks" / t)
        print(f"{t}: rc={r['rc']} wall={r['wall_s'] / 60:.1f} min ~${_cost(r['wall_s'], GPU):.2f}", flush=True)
        results.append(r)
    if any(r["rc"] for r in results):
        raise SystemExit("an evaluation failed; see the driver logs under " + str(out))
    a = aggregate_remote.remote([r["tar"] for r in results])
    _extract(a["tar"], out / "aggregate")
    (out / "runs.json").write_text(json.dumps(
        {"tasks": {r["task"]: {"rc": r["rc"], "wall_s": r["wall_s"],
                               "estimated_cost_usd": round(_cost(r["wall_s"], GPU), 3)} for r in results},
         "aggregate": {"rc": a["rc"], "wall_s": a["wall_s"],
                       "estimated_cost_usd": round(_cost(a["wall_s"], None), 3)},
         "gpu": GPU, "repo_commit": REPO_COMMIT}, indent=2) + "\n")
    summary = out / "aggregate" / "results" / "seed0" / "summary.md"
    print(summary.read_text() if summary.exists() else f"aggregate rc={a['rc']}, no summary")
