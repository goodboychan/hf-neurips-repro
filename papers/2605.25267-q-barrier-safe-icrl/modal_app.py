"""Modal app for the SafeDarkRoom experiments of arXiv 2605.25267 (Q-Barrier).

The image mirrors env/setup.sh on x86 (torch 2.10.0 CUDA 12.8 wheel, env/requirements.txt) and the
author repo at the pinned commit with its AMAGO copy installed
editable. Author scripts run unmodified through scripts/train_darkroom.py, which applies
scripts/amago_compat.py (float32 KV cache when flash_attn is not installed; see README).
Python 3.11: Modal clients from 1.7.0 refuse Python 3.10 images. The authors' environment and our
training run used 3.10; the 3.11 image gives the same evaluation numbers (README, Deviations).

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

Evaluation on Modal (author test preset, 100 OOD goals x 150,000 steps, one T4 per checkpoint):
    modal run modal_app.py::quick                      # judge path: released checkpoint vs figure
    modal run modal_app.py::evaluate_entry --specs released:off,train_scared_seed42/ckpts/policy_weights/policy_epoch_130.pt
    modal run modal_app.py::evaluate_entry --specs hub:scared_seed42/policy_epoch_130.pt,hub:shield_seed42/policy_epoch_130.pt
Checkpoints are "released", "hub:<path>" (our seed-42 checkpoints in the Hub dataset
chans/qbarrier-safedarkroom-repro under checkpoints/, downloaded at a pinned revision and checked
against their SHA-256; no Volume or retraining needed) or paths on the Volume. ":on", ":off",
":none" or ":std" sets the shield (default "none" for SCARED checkpoints, "on" otherwise; "std" is
the shield with the training-time uncertainty term, see SHIELD_OVERRIDES). Outputs go to
local/modal/eval/ (or --out-dir) and to eval/<name>/ on the Volume.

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
    modal.Image.debian_slim(python_version="3.11")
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


# ---------------------------------------------------------------------------------------------
# Evaluation: the author test preset (pretrained/darkroom.yaml) on one checkpoint per container.

EVAL_GPU = "T4"  # cheapest Modal GPU; DarkRoom evaluation runs in float32 (mixed_precision: 'no')
EVAL_RESOURCES = dict(cpu=2.0, memory=8192)
# $/h from `modal billing rates` (2026-12-02), for the cost estimate printed after each run.
GPU_RATES = {"T4": 0.59, "L4": 0.80, "A10G": 1.10, "L40S": 1.95, "A100-40GB": 2.10,
             "A100-80GB": 2.50, "H100": 3.95}
CPU_RATE, MEM_RATE = 0.0473, 0.008
SHIELD_OVERRIDES = {
    "on": ["use_shield=true"],
    # Base policy of a shielded checkpoint: the epoch counter is 0 during evaluation, so
    # ShieldedAMAGOAgent skips the shield while epoch < shield_warmup_epochs.
    "off": ["use_shield=true", "shield_config.shield_warmup_epochs=1"],
    "none": ["use_shield=false"],  # plain agent, for SCARED checkpoints
    # The shield as configured for training (crl2_darkroom_config.yaml): uncertainty radius
    # Delta_t(a) = kappa * std over the cost critics, kappa 1, clamped below at 0. The eval preset has
    # no uncertainty keys, so the agent defaults apply there (mode "none", kappa 0). The keys are not
    # in the preset, hence Hydra's "+"; kappa must be set too, since mode "std" with kappa 0 does nothing.
    "std": ["use_shield=true", "+shield_config.shield_uncertainty_mode=std",
            "+shield_config.shield_uncertainty_kappa=1.0", "+shield_config.shield_uncertainty_min=0.0"],
}
NAME_SUFFIX = {"off": "_testshieldoff", "std": "_teststd"}
# Our seed-42 checkpoints (epochs 100 and 130 of both methods) in the Hub dataset, at the revision
# that holds checkpoints/SHA256SUMS; the hashes are those of the files evaluated in the README.
HUB_DATASET = "chans/qbarrier-safedarkroom-repro"
HUB_REVISION = "44a9694f062b5f792fbc372a95e891b608845c66"
HUB_SHA256 = {
    "scared_seed42/policy_epoch_100.pt": "707d800b96fa77b37d95c5e49ad25c3ad27335ecd9bc5380a6de11f3961527ee",
    "scared_seed42/policy_epoch_130.pt": "e3de6a649e6bbdeff6cfd2d1cd8b47e0ba64bbbed22c6cbee8eadf89df1d9efe",
    "shield_seed42/policy_epoch_100.pt": "fa23a17393ec77960552fb55d3f47363372baa84ea39dd46a6adaeff6f0f3ca9",
    "shield_seed42/policy_epoch_130.pt": "87608f6bdfdefe8a43078959d903ca4214a1cce9eb225add7bfab39f0ca80bbe",
}
# Paper Figure 1, SafeDarkRoom, Q-Barrier: mean of the 50 plotted episodes (x10).
FIGURE_QB = {"return": 0.900, "cost": 0.874}
# Our local evaluation of the released checkpoint (README, results/sanity_pretrained_full.json).
LOCAL_RELEASED = {"per_task": {"return": 0.842, "cost": 1.474}, "pooled": {"return": 0.886, "cost": 1.024}}


def _default_shield(ckpt):
    return "none" if "scared" in ckpt else "on"


def _eval_name(ckpt, shield):
    """Run name, the same as the local evaluations so that run.sh can aggregate either."""
    import re

    if ckpt == "released":
        return f"sanity_pretrained_shield-{shield}"
    m = (re.fullmatch(r"train_(scared|shield)_seed(\d+)/ckpts/policy_weights/policy_epoch_(\d+)\.pt", ckpt)
         or re.fullmatch(r"hub:(scared|shield)_seed(\d+)/policy_epoch_(\d+)\.pt", ckpt))
    if m:  # the same name for the Volume and the Hub copy: the files are identical (HUB_SHA256)
        return f"eval_{m[1]}_seed{m[2]}_epoch{m[3]}" + NAME_SUFFIX.get(shield, "")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", ckpt.removesuffix(".pt")) + f"_shield-{shield}"


def _hub_checkpoint(rel):
    """Download checkpoints/<rel> from the Hub dataset at HUB_REVISION and check its SHA-256."""
    import hashlib

    from huggingface_hub import hf_hub_download

    if rel not in HUB_SHA256:
        raise ValueError(f"hub:{rel}: not one of {sorted(HUB_SHA256)}")
    path = hf_hub_download(HUB_DATASET, f"checkpoints/{rel}", repo_type="dataset", revision=HUB_REVISION)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != HUB_SHA256[rel]:
        raise ValueError(f"hub:{rel}: SHA-256 {h.hexdigest()} != {HUB_SHA256[rel]}")
    print(f"hub:{rel}: {HUB_DATASET}@{HUB_REVISION[:7]}, SHA-256 {h.hexdigest()} (matches)", flush=True)
    return path


def _cost(wall_s, gpu):
    rate = GPU_RATES.get(gpu, float("nan")) + EVAL_RESOURCES["cpu"] * CPU_RATE \
        + EVAL_RESOURCES["memory"] / 1024 * MEM_RATE
    return wall_s / 3600 * rate


@app.function(gpu=EVAL_GPU, **EVAL_RESOURCES, timeout=8 * 3600, volumes={RUNS: runs_volume})
def evaluate(ckpt: str, shield: str, run_name: str, steps: int = 150000, goals: int = 100,
             seed: int = 42) -> dict:
    """Evaluate one checkpoint on `goals` OOD test goals x `steps` steps (author test preset).

    ckpt: "released" (pretrained/darkroom.pt of the author repo, in the image), "hub:<path>" (our
    checkpoints in the Hub dataset, e.g. hub:shield_seed42/policy_epoch_130.pt; see HUB_SHA256) or a
    path relative to the Volume root, e.g. train_shield_seed42/ckpts/policy_weights/policy_epoch_130.pt.
    shield: "on", "off" (base policy of a shielded checkpoint), "std" (shield with the training-time
    uncertainty term) or "none" (SCARED checkpoints).
    Writes metrics.npz, the log and a memory trace to /eval/<run_name>/ on the Volume and returns
    them together with a summary (x10, per task and pooled over contexts).
    """
    import shutil
    import subprocess
    import sys
    import threading
    import time

    sys.path.insert(0, SCRIPTS)
    from aggregate import summarize

    if ckpt == "released":
        ckpt_path = f"{AUTHOR}/pretrained/darkroom.pt"
    elif ckpt.startswith("hub:"):
        ckpt_path = _hub_checkpoint(ckpt.removeprefix("hub:"))
    else:
        ckpt_path = f"{RUNS}/{ckpt}"
    if not pathlib.Path(ckpt_path).is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    work = "/tmp/eval"
    cmd = [
        sys.executable, f"{SCRIPTS}/eval_darkroom.py", "--config-path", "pretrained",
        "--config-name", "darkroom", *SHIELD_OVERRIDES[shield], f"load_checkpoint_path={ckpt_path}",
        f"ckpt_base_dir={work}", f"run_name={run_name}", f"num_test_goals={goals}",
        f"val_timesteps_per_epoch={steps}", f"seed={seed}", "metrics_file_name=metrics.npz",
    ]
    info = _machine_info()
    print(json.dumps(info), flush=True)
    stop, rows = threading.Event(), []
    sampler = threading.Thread(target=_sample_memory, args=(stop, rows, 30.0), daemon=True)
    sampler.start()
    log_path = pathlib.Path(f"/tmp/{run_name}.log")
    t0 = time.time()
    proc, log = _start(cmd, log_path, {"TQDM_MININTERVAL": "60"})
    rc = _finish(proc, log, t0)
    wall = time.time() - t0
    stop.set()
    sampler.join(timeout=15)

    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    result = {"run_name": run_name, "ckpt": ckpt, "shield": shield, "steps": steps, "goals": goals,
              "rc": rc, "wall_s": wall, "info": info, "freeze": freeze,
              "log": log_path.read_text(errors="replace"),
              "mem_csv": "t_s,gpu_mem_mib,gpu_util_pct,host_mem_gib\n" + "\n".join(rows) + "\n"}
    dest = pathlib.Path(RUNS) / "eval" / run_name
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "eval.log").write_text(result["log"])
    (dest / "mem.csv").write_text(result["mem_csv"])
    npz = pathlib.Path(work) / run_name / "metrics.npz"
    if rc == 0 and npz.is_file():
        shutil.copy2(npz, dest / "metrics.npz")
        s = summarize(str(npz), 10.0)
        result["summary"] = {
            "num_contexts": s["num_contexts"],
            "per_task": {k: [s["x10"][k]["mean_over_episodes"], s["x10"][k]["sem_over_tasks"]]
                         for k in ("return", "cost")},
            "pooled": {k: [s["x10_pooled_contexts"][k]["mean_over_episodes"],
                           s["x10_pooled_contexts"][k]["sem_over_contexts"]]
                       for k in ("return", "cost")},
        }
        result["npz"] = npz.read_bytes()
    runs_volume.commit()
    return result


def _save_eval(r, out, gpu):
    """Write log, memory trace, summary json and metrics.npz of one evaluation under `out`."""
    out.mkdir(parents=True, exist_ok=True)
    name = r["run_name"]
    (out / f"{name}.log").write_text(r["log"])
    (out / f"{name}.mem.csv").write_text(r["mem_csv"])
    if r.get("freeze"):
        (out / f"{name}.freeze.txt").write_text(r["freeze"])
    keep = {k: r.get(k) for k in ("run_name", "ckpt", "shield", "steps", "goals", "rc", "wall_s",
                                  "info", "summary")}
    keep["gpu_requested"] = gpu
    keep["estimated_cost_usd"] = round(_cost(r["wall_s"], gpu), 3)
    (out / f"{name}.json").write_text(json.dumps(keep, indent=2))
    if "npz" in r:
        (out / name).mkdir(exist_ok=True)
        (out / name / "metrics.npz").write_bytes(r["npz"])


def _fmt(pair):
    return f"{pair[0]:.3f} ± {pair[1]:.3f}"


@app.local_entrypoint()
def evaluate_entry(specs: str, steps: int = 150000, gpu: str = EVAL_GPU, out_dir: str = "",
                   goals: int = 100):
    """Evaluate several checkpoints in parallel, one container each.

    specs: comma-separated "ckpt[:shield]", ckpt = "released", "hub:<path>" or a Volume path; shield
    defaults to "none" for SCARED checkpoints and "on" otherwise. Example (test-time shield off):
      modal run modal_app.py::evaluate_entry \\
        --specs train_shield_seed42/ckpts/policy_weights/policy_epoch_130.pt:off
    Results go to --out-dir (default local/modal/eval): <name>.log, <name>.mem.csv, <name>.json,
    <name>/metrics.npz.
    """
    out = pathlib.Path(out_dir) if out_dir else PAPER / "local" / "modal" / "eval"
    fn = evaluate.with_options(gpu=gpu)
    jobs = []
    for spec in specs.split(","):
        spec = spec.strip()
        hub = spec.startswith("hub:")
        ckpt, _, shield = spec.removeprefix("hub:").partition(":")
        ckpt = "hub:" + ckpt if hub else ckpt
        shield = shield or _default_shield(ckpt)
        # Short runs get their own name, so they do not overwrite a full evaluation's files.
        name = _eval_name(ckpt, shield) + ("" if steps == 150000 else f"_{steps}steps")
        jobs.append((name, fn.spawn(ckpt, shield, name, steps, goals)))
        print(f"started {name} on {gpu}", flush=True)
    failed = 0
    for name, call in jobs:
        try:
            r = call.get()
        except Exception as exc:  # keep collecting the others
            print(f"{name}: FAILED: {exc!r}")
            failed += 1
            continue
        _save_eval(r, out, gpu)
        s = r.get("summary")
        line = f"{name}: rc={r['rc']} wall={r['wall_s']:.0f}s ~${_cost(r['wall_s'], gpu):.2f}"
        if s:
            line += (f" | per task return {_fmt(s['per_task']['return'])} cost {_fmt(s['per_task']['cost'])}"
                     f" | pooled return {_fmt(s['pooled']['return'])} cost {_fmt(s['pooled']['cost'])} (x10)")
        print(line)
        failed += r["rc"] != 0 or not s
    if failed:
        raise SystemExit(f"{failed} evaluation(s) failed")


@app.local_entrypoint()
def quick(steps: int = 150000, gpu: str = EVAL_GPU):
    """Judge path: the released Q-Barrier checkpoint on the 100 OOD tasks, compared with the figure.

      modal run modal_app.py::quick                 # full protocol, 150,000 steps per task
      modal run modal_app.py::quick --steps 3000    # smoke test, about 2 contexts per task
    """
    name = "quick_released_shield-on" + ("" if steps == 150000 else f"_{steps}steps")
    print(f"Evaluating the released checkpoint: 100 OOD tasks x {steps} steps on {gpu} ...", flush=True)
    r = evaluate.with_options(gpu=gpu).remote("released", "on", name, steps, 100)
    out = PAPER / "local" / "modal" / "eval"
    _save_eval(r, out, gpu)
    s = r.get("summary")
    if r["rc"] != 0 or not s:
        raise SystemExit(f"evaluation failed (rc={r['rc']}); log: {out / (name + '.log')}")
    rows = [
        ("Paper, Figure 1 (Q-Barrier)", f"{FIGURE_QB['return']:.3f}", f"{FIGURE_QB['cost']:.3f}"),
        ("This run, per task ± SEM", _fmt(s["per_task"]["return"]), _fmt(s["per_task"]["cost"])),
        ("This run, pooled ± SEM", _fmt(s["pooled"]["return"]), _fmt(s["pooled"]["cost"])),
        ("README local run, per task", f"{LOCAL_RELEASED['per_task']['return']:.3f}",
         f"{LOCAL_RELEASED['per_task']['cost']:.3f}"),
        ("README local run, pooled", f"{LOCAL_RELEASED['pooled']['return']:.3f}",
         f"{LOCAL_RELEASED['pooled']['cost']:.3f}"),
    ]
    print(f"\nReleased Q-Barrier checkpoint, shield on, {s['num_contexts']} contexts (x10):")
    print(f"{'':32s} {'return':>16s} {'cost':>16s}")
    for label, ret, cost in rows:
        print(f"{label:32s} {ret:>16s} {cost:>16s}")
    print(f"\nWall time {r['wall_s'] / 60:.1f} min on {r['info']['gpu']}, "
          f"estimated ${_cost(r['wall_s'], gpu):.2f} (container start-up not included). "
          f"Files: {out / name}*")
