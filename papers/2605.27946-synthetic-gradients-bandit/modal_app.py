"""Modal app: the Table 4 MSE-ablation sweep of arXiv 2605.27946 and a 40-seed reward test.

Every function call runs the authors' `ablations/mse/train.py` once (jackyzyb/sgprop @ fb5c6e6),
with the exact arguments of their `ablations/mse/sweep_sg_lr.sh`, and writes its output
directory (config.json, evaluations.csv, run.log, run_meta.json) to the Modal Volume
`sgprop-2605-27946-runs` under /<sweep>/<variant>/seed_<s>/sg_lr_<lr>/, the layout of the
authors' sweep script. Each sweep directory gets a manifest.jsonl in the authors' format, so
`summarize_sweep.py` and our `aggregate.py` run on it unchanged.

No automatic retries: a failed or timed-out run keeps its run.log and is reported. A rerun of the
same entry point skips runs whose evaluations.csv is complete and keeps the logs of earlier
attempts as run.log.attempt<k>.

Entry points (full reproduction = table4, seeds, aggregate):
    modal run modal_app.py::probe                 # timing and determinism probe (8 runs)
    modal run modal_app.py::table4                # authors' sweep, seeds 0-2, 48 runs, T4
    modal run modal_app.py::seeds                 # backprop + sg_same x 5 SG lrs, seeds 0-39
    modal run modal_app.py::aggregate             # author summarizer, scripts/aggregate.py, HF
                                                  # parity, 40-seed analysis -> results/modal/
    modal run modal_app.py::quick                 # small falsification check (seeds 0-9)
    modal run modal_app.py::lead_policy_lr        # open lead: sg_same at policy lr 3e-3 (README)

Only `modal` and the standard library are imported at top level (`modal run` imports this file
in the Modal CLI's own environment); everything else is imported inside the functions.
"""
import datetime
import json
import pathlib
import time

import modal

PAPER = pathlib.Path(__file__).resolve().parent
COMMIT = "fb5c6e6dd6909bb61529f6e5f830e03a9f16f91c"
AUTHOR = "/opt/sgprop"
EXP = f"{AUTHOR}/exp-mnist-bandit"
TRAIN = f"{EXP}/ablations/mse/train.py"
SUMMARIZE = f"{EXP}/ablations/mse/summarize_sweep.py"
SCRIPTS = "/opt/paper"
RUNS = "/runs"
VOLUME = "sgprop-2605-27946-runs"

# Sweep settings of ablations/mse/sweep_sg_lr.sh at the pinned commit.
SEEDS_TABLE4 = (0, 1, 2)
SG_LRS = ("1e-5", "3e-5", "1e-4", "3e-4", "1e-3")
SG_SAME_STEPS = 2
FRESH_STEPS = (5, 10)
POLICY_LR = "0.001"
COMMON = ["--device", "auto", "--gradient-validation-size", "256", "--reward-eval-size", "4000",
          "--policy-entropy-coef", "0.01"]

# Hardware types. One function call = one run = one container; threads = OMP/MKL threads.
# Memory requests follow the probe's peak RSS (about 3.7 GiB on CPU and 4.1 GiB on T4: the CUDA
# build of torch is loaded on CPU containers too); Modal bills max(request, use).
HARDWARE = {
    "t4": dict(gpu="T4", cpu=1.0, memory=4608, threads=1),
    "cpu": dict(gpu=None, cpu=0.5, memory=4096, threads=1),   # 1 vCPU
    "cpu2": dict(gpu=None, cpu=1.0, memory=4096, threads=2),  # 2 vCPU
}
SEEDS_HW = "cpu2"  # hardware of the 40-seed sweep and of `quick` (chosen after the probe)
QUICK_SG_LR = "3e-5"  # SG lr of `quick`; set to the lr selected on seeds 0-9 (README)
# Modal rates from `modal billing rates` (2026-12): USD per second; CPU per physical core.
PRICE = {"T4": 0.59 / 3600, "core": 0.0473 / 3600, "gib": 0.008 / 3600}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.5.1+cu121", "torchvision==0.20.1+cu121",
                 index_url="https://download.pytorch.org/whl/cu121")
    .pip_install_from_requirements(str(PAPER / "env" / "requirements.txt"))
    .pip_install_from_requirements(str(PAPER / "env" / "requirements-analysis.txt"))
    .run_commands(
        f"git clone https://github.com/jackyzyb/sgprop {AUTHOR}",
        f"git -C {AUTHOR} checkout --quiet {COMMIT}",
        # MNIST once at build time: parallel downloads raced in the first HF attempt.
        f"python -c \"import torchvision as tv; [tv.datasets.MNIST('{EXP}/data', train=t, "
        f"download=True) for t in (True, False)]\"",
    )
    .env({"PYTHONUNBUFFERED": "1", "MPLCONFIGDIR": "/tmp/mpl", "TQDM_MININTERVAL": "5"})
    .add_local_file(PAPER / "scripts" / "aggregate.py", f"{SCRIPTS}/aggregate.py")
    .add_local_file(PAPER / "scripts" / "compare_hf.py", f"{SCRIPTS}/compare_hf.py")
    .add_local_file(PAPER / "scripts" / "analysis_seeds.py", f"{SCRIPTS}/analysis_seeds.py")
)

app = modal.App("sgprop-2605-27946", image=image)
runs_volume = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)


# ------------------------------------------------------------------------------------------
# Run specifications (built locally).

def _spec(sweep, hw, variant, seed, sg_lr="none", steps=0, out=None, run_timeout=3300,
          policy_lr=POLICY_LR):
    """One train.py call with the arguments sweep_sg_lr.sh would pass (policy_lr: only the
    lead_policy_lr entry point passes another value)."""
    name = {"sg_fresh": f"sg_fresh{steps}"}.get(variant, variant)
    rel = out or f"{name}/seed_{seed}/sg_lr_{sg_lr}"
    args = ["--variant", variant, "--seed", str(seed), *COMMON, "--policy-lr", policy_lr,
            "--output-dir", f"{RUNS}/{sweep}/{rel}"]
    if variant != "backprop":
        args += ["--sg-lr", sg_lr]
    if variant == "sg_fresh":
        args += ["--sg-steps-per-policy-step", str(steps)]
    elif variant == "sg_same":
        args += ["--same-batch-sg-steps", str(steps)]
    manifest = {"variant": name, "seed": seed, "sg_lr": sg_lr, "sg_steps": steps,
                "policy_lr": float(policy_lr), "output_dir": rel}
    return {"sweep": sweep, "hw": hw, "threads": HARDWARE[hw]["threads"], "rel": rel,
            "args": args, "manifest": manifest, "run_timeout": run_timeout}


def table4_specs(sweep, hw):
    """The 48 runs of sweep_sg_lr.sh, in its launch order."""
    specs = []
    for seed in SEEDS_TABLE4:
        specs.append(_spec(sweep, hw, "backprop", seed))
        specs += [_spec(sweep, hw, "sg_same", seed, lr, SG_SAME_STEPS) for lr in SG_LRS]
        for n in FRESH_STEPS:
            specs += [_spec(sweep, hw, "sg_fresh", seed, lr, n) for lr in SG_LRS]
    return specs


def seed_specs(sweep, hw, seeds, lrs):
    specs = []
    for seed in seeds:
        specs.append(_spec(sweep, hw, "backprop", seed))
        specs += [_spec(sweep, hw, "sg_same", seed, lr, SG_SAME_STEPS) for lr in lrs]
    return specs


def _parse_seeds(text):
    seeds = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        seeds += list(range(int(lo), int(hi or lo) + 1))
    return seeds


# ------------------------------------------------------------------------------------------
# Remote functions.

def _machine_info():
    import os
    import platform
    import subprocess
    from importlib.metadata import version

    fields = {}
    for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
        key, _, val = line.partition(":")
        fields.setdefault(key.strip(), val.strip())
    cpu = (f"{fields.get('model name', '?')} ({fields.get('vendor_id', '?')} family "
           f"{fields.get('cpu family', '?')} model {fields.get('model', '?')})")
    cpu += " avx512" if "avx512f" in fields.get("flags", "").split() else ""
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip() if _has_nvidia_smi() else ""
    return {"gpu": gpu, "cpu_model": cpu, "cpus_visible": len(os.sched_getaffinity(0)),
            "python": platform.python_version(), "torch": version("torch"),
            "torchvision": version("torchvision"), "numpy": version("numpy"),
            "cloud": os.environ.get("MODAL_CLOUD_PROVIDER", ""),
            "region": os.environ.get("MODAL_REGION", "")}


def _has_nvidia_smi():
    import shutil

    return shutil.which("nvidia-smi") is not None


def _complete(out):
    """evaluations.csv holds every evaluation step of a 1000-step run."""
    path = out / "evaluations.csv"
    if not path.exists():
        return False
    steps = {line.split(",", 1)[0] for line in path.read_text().splitlines()[1:]}
    return {"1", "200", "400", "600", "800", "1000"} <= steps


@app.function(cpu=1.0, memory=1536, timeout=3600, volumes={RUNS: runs_volume})
def train_run(spec: dict, skip_done: bool = True) -> dict:
    import os
    import resource
    import subprocess
    import sys

    out = pathlib.Path(RUNS) / spec["sweep"] / spec["rel"]
    out.mkdir(parents=True, exist_ok=True)
    key = {k: spec["manifest"][k] for k in ("variant", "seed", "sg_lr")}
    if skip_done and _complete(out):
        meta = out / "run_meta.json"
        old = json.loads(meta.read_text()) if meta.exists() else {}
        return {**key, "rel": spec["rel"], "status": "skipped", "wall_s": old.get("wall_s"),
                "info": old.get("info", {}),
                "evaluations_csv": (out / "evaluations.csv").read_bytes()}
    # Keep the log of every earlier attempt (failed run, or an input Modal rescheduled).
    attempt = 1
    while (out / f"run.log.attempt{attempt}").exists():
        attempt += 1
    for name in ("run.log", "run_meta.json"):
        if (out / name).exists():
            (out / name).rename(out / f"{name}.attempt{attempt}")
    for name in ("evaluations.csv", "config.json"):
        (out / name).unlink(missing_ok=True)

    threads = str(spec["threads"])
    env = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads)
    cmd = [sys.executable, TRAIN, *spec["args"]]
    info = _machine_info()
    started = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.time()
    with open(out / "run.log", "wb") as log:
        proc = subprocess.Popen(cmd, cwd=EXP, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            rc = proc.wait(timeout=spec["run_timeout"])
            status = "ok" if rc == 0 else "failed"
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            rc, status = None, "timeout"
    wall = time.time() - t0
    if status == "ok" and not _complete(out):
        status = "incomplete"
    meta = {**key, "rel": spec["rel"], "status": status, "returncode": rc, "wall_s": round(wall, 1),
            "started_utc": started, "hw": spec["hw"], "threads": spec["threads"],
            "max_rss_mib": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024),
            "cmd": ["python", "ablations/mse/train.py", *spec["args"]], "info": info}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    runs_volume.commit()
    evals = out / "evaluations.csv"
    return {**meta, "evaluations_csv": evals.read_bytes() if evals.exists() else None}


@app.function(cpu=0.25, memory=512, timeout=300, volumes={RUNS: runs_volume})
def init_sweep(sweep: str, manifest: list, meta: dict) -> str:
    """Write manifest.jsonl (authors' format) and sweep.json; refuse to mix two different plans."""
    root = pathlib.Path(RUNS) / sweep
    root.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(m, separators=(",", ":")) + "\n" for m in manifest)
    path = root / "manifest.jsonl"
    if path.exists() and path.read_text() != text:
        raise ValueError(f"{sweep}/manifest.jsonl exists with a different run list; "
                         "use another --sweep name")
    path.write_text(text)
    (root / "sweep.json").write_text(json.dumps(meta, indent=2) + "\n")
    runs_volume.commit()
    return str(path)


@app.function(cpu=2.0, memory=4096, timeout=1800, volumes={RUNS: runs_volume})
def aggregate_remote(table4_sweep: str, seeds_sweeps: list, hf_sweep: str) -> dict:
    """Author summarizer + aggregate.py + HF parity on the Table 4 sweep; summarizer and
    analysis_seeds.py on the seeds sweep(s). Returns {relative path: bytes}."""
    import subprocess
    import sys

    runs_volume.reload()
    work = pathlib.Path("/tmp/agg")
    files, logs = {}, []

    def run(cmd, cwd, tag):
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
        logs.append(f"### {tag}: exit {p.returncode}\n{p.stdout}{p.stderr}")
        return p.returncode

    def collect(base, prefix):
        for f in sorted(pathlib.Path(base).rglob("*")):
            if f.is_file():
                files[f"{prefix}/{f.relative_to(base)}"] = f.read_bytes()

    if table4_sweep:
        sd = f"{RUNS}/{table4_sweep}"
        out = work / table4_sweep
        (out / "ours").mkdir(parents=True, exist_ok=True)
        run([sys.executable, SUMMARIZE, "--sweep-dir", sd, "--output-dir",
             str(out / "author_summarizer"), "--error", "sem"], EXP, f"summarize_sweep {table4_sweep}")
        run([sys.executable, f"{SCRIPTS}/aggregate.py", sd], out / "ours", f"aggregate.py {table4_sweep}")
        run([sys.executable, f"{SCRIPTS}/compare_hf.py", sd, hf_sweep, str(out / "parity")], out,
            f"compare_hf.py {table4_sweep}")
        collect(out, table4_sweep)
    if seeds_sweeps:
        name = "+".join(seeds_sweeps)
        out = work / name
        out.mkdir(parents=True, exist_ok=True)
        for s in seeds_sweeps:
            run([sys.executable, SUMMARIZE, "--sweep-dir", f"{RUNS}/{s}", "--output-dir",
                 str(out / f"author_summarizer_{s}"), "--error", "sem"], EXP, f"summarize_sweep {s}")
        run([sys.executable, f"{SCRIPTS}/analysis_seeds.py", "--out", str(out / "analysis"),
             *[f"{RUNS}/{s}" for s in seeds_sweeps]], out, f"analysis_seeds.py {name}")
        collect(out, name)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    files["environment_modal.txt"] = (json.dumps(_machine_info(), indent=2) + "\n\n"
                                      + freeze.stdout).encode()
    files["aggregate.log"] = "\n".join(logs).encode()
    return files


@app.function(cpu=1.0, memory=2048, timeout=600, volumes={RUNS: runs_volume})
def quick_report(sweep: str, sg_lr: str) -> str:
    import subprocess
    import sys

    runs_volume.reload()
    p = subprocess.run([sys.executable, f"{SCRIPTS}/analysis_seeds.py", "--quick", sg_lr,
                        "--out", "/tmp/quick", f"{RUNS}/{sweep}"], capture_output=True, text=True)
    return p.stdout + p.stderr


# ------------------------------------------------------------------------------------------
# Local driver.

def _utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cost(r):
    hw = HARDWARE[r.get("hw", "cpu")]
    per_s = hw["cpu"] * PRICE["core"] + hw["memory"] / 1024 * PRICE["gib"]
    if hw["gpu"]:
        per_s += PRICE[hw["gpu"]]
    return (r.get("wall_s") or 0) * per_s


def _launch(sweep, hw, specs, kind, skip_done=True):
    """Write the manifest, fan the runs out (one container each), save results locally."""
    if hw not in HARDWARE:
        raise SystemExit(f"unknown hardware {hw!r}; choose from {sorted(HARDWARE)}")
    hwc = HARDWARE[hw]
    # Short idle window: a finished container is not billed for the default idle minute.
    opts = dict(cpu=hwc["cpu"], memory=hwc["memory"], volumes={RUNS: runs_volume},
                scaledown_window=5)
    fn = train_run.with_options(**opts, **({"gpu": hwc["gpu"]} if hwc["gpu"] else {}))
    logdir = PAPER / "logs" / "modal"
    local = PAPER / "local" / "modal" / sweep
    logdir.mkdir(parents=True, exist_ok=True)
    local.mkdir(parents=True, exist_ok=True)
    stamp = _utc().replace(":", "")
    log = open(logdir / f"{sweep}_{stamp}.log", "w")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    meta = {"kind": kind, "hardware": hw, "config": {k: v for k, v in hwc.items()},
            "author_commit": COMMIT, "runs": len(specs), "launched_utc": _utc()}
    init_sweep.remote(sweep, [s["manifest"] for s in specs], meta)
    say(f"[{_utc()}] {kind}: sweep={sweep} hw={hw} {json.dumps(hwc)} runs={len(specs)} "
        f"skip_done={skip_done}")
    t0 = time.time()
    results, lost = [], []
    for r in fn.map(specs, kwargs={"skip_done": skip_done}, order_outputs=False,
                    return_exceptions=True, wrap_returned_exceptions=False):
        if isinstance(r, BaseException):
            lost.append(repr(r))
            say(f"[{_utc()}] call raised: {r!r}")
            continue
        results.append(r)
        if r.get("evaluations_csv"):
            p = local / r["rel"] / "evaluations.csv"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(r["evaluations_csv"])
        info = r.get("info") or {}
        say(f"[{_utc()}] {len(results):3d}/{len(specs)} {r['variant']:<10} seed={r['seed']:<2} "
            f"sg_lr={r['sg_lr']:<5} {r['status']:<8} wall={r.get('wall_s')}s "
            f"{info.get('gpu') or info.get('cpu_model', '')}")
    done = {(r["variant"], r["seed"], r["sg_lr"]) for r in results}
    missing = [s["manifest"] for s in specs
               if (s["manifest"]["variant"], s["manifest"]["seed"], s["manifest"]["sg_lr"]) not in done]
    rows = [{k: r.get(k) for k in ("variant", "seed", "sg_lr", "status", "returncode", "wall_s",
                                   "max_rss_mib", "threads", "hw", "started_utc")}
            | {"gpu": (r.get("info") or {}).get("gpu", ""),
               "cpu_model": (r.get("info") or {}).get("cpu_model", ""),
               "est_usd": round(_cost(r), 5) if r["status"] != "skipped" else 0.0}
            for r in results]
    rows.sort(key=lambda x: (x["variant"], x["seed"], str(x["sg_lr"])))
    res = PAPER / "results" / "modal"
    res.mkdir(parents=True, exist_ok=True)
    with open(res / f"{sweep}_runs.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    by_status = {}
    for row in rows:
        by_status[row["status"]] = by_status.get(row["status"], 0) + 1
    ran = [r for r in rows if r["status"] != "skipped"]
    say(f"[{_utc()}] {kind} finished in {time.time() - t0:.0f}s: {by_status}; "
        f"missing={len(missing)} raised={len(lost)}")
    if ran:
        walls = sorted(r["wall_s"] for r in ran)
        say(f"run wall time: min {walls[0]}s median {walls[len(walls) // 2]}s max {walls[-1]}s; "
            f"estimated cost of these runs at list price ${sum(r['est_usd'] for r in ran):.2f} "
            "(container start-up not included; see `modal billing report`)")
    for m in missing:
        say(f"MISSING: {m}")
    log.close()
    return results


@app.local_entrypoint()
def probe(hws: str = "t4,cpu,cpu2"):
    """Per hardware: backprop seed 0 twice (determinism), sg_same (3e-5), sg_fresh10 (1e-5);
    for cpu2 (2 threads) only backprop and sg_same, to see whether a second thread pays off.
    The hardware types run concurrently."""
    from concurrent.futures import ThreadPoolExecutor

    def one(hw):
        sweep = f"probe_{hw}"
        specs = [_spec(sweep, hw, "backprop", 0),
                 _spec(sweep, hw, "backprop", 0, out="repeat/backprop/seed_0/sg_lr_none"),
                 _spec(sweep, hw, "sg_same", 0, "3e-5", SG_SAME_STEPS),
                 _spec(sweep, hw, "sg_fresh", 0, "1e-5", 10)]
        specs[1]["manifest"] = dict(specs[1]["manifest"], variant="backprop_repeat")
        if hw == "cpu2":
            specs = [specs[0], specs[2]]
        results = _launch(sweep, hw, specs, "probe", skip_done=False)
        bp = [r for r in results if r["variant"].startswith("backprop") and r.get("evaluations_csv")]
        if len(bp) == 2:
            same = bp[0]["evaluations_csv"] == bp[1]["evaluations_csv"]
            return (f"{hw}: backprop seed 0 twice -> evaluations.csv identical: {same} "
                    f"(cpu models: {[r['info'].get('cpu_model') for r in bp]})")
        return f"{hw}: done"

    hws = hws.split(",")
    with ThreadPoolExecutor(len(hws)) as pool:
        for line in pool.map(one, hws):
            print(line)


@app.local_entrypoint()
def table4(hw: str = "t4", sweep: str = "", skip_done: bool = True):
    """The authors' full Table 4 sweep (seeds 0-2, 48 runs)."""
    sweep = sweep or f"table4_{hw}"
    _launch(sweep, hw, table4_specs(sweep, hw), "table4", skip_done)


@app.local_entrypoint()
def seeds(hw: str = SEEDS_HW, seeds: str = "0-39", lrs: str = ",".join(SG_LRS), sweep: str = "",
          skip_done: bool = True):
    """backprop and sg_same at the given SG lrs for the given seeds (sweep settings unchanged)."""
    sweep = sweep or f"seeds_{hw}"
    _launch(sweep, hw, seed_specs(sweep, hw, _parse_seeds(seeds), lrs.split(",")), "seeds",
            skip_done)


@app.local_entrypoint()
def quick(hw: str = SEEDS_HW, seeds: str = "0-9", sg_lr: str = QUICK_SG_LR, sweep: str = ""):
    """Falsification check: backprop and sg_same at one SG lr, seeds 0-9, then the gap table."""
    sweep = sweep or f"quick_{hw}"
    _launch(sweep, hw, seed_specs(sweep, hw, _parse_seeds(seeds), [sg_lr]), "quick")
    report = quick_report.remote(sweep, sg_lr)
    print(report)
    (PAPER / "results" / "modal" / f"{sweep}_report.md").write_text(report)


@app.local_entrypoint()
def lead_policy_lr(hw: str = SEEDS_HW, seeds: str = "0-39", lrs: str = ",".join(SG_LRS),
                   policy_lr: str = "0.003", sweep: str = "seeds_cpu2_plr3e-3", skip_done: bool = True):
    """Open lead (README, "Open lead: sg_same at policy lr 3e-3"): sg_same at policy lr 3e-3, the
    value train.py's DEFAULT_POLICY_LRS gives sg_same when --policy-lr is not passed, at the five SG
    lrs and seeds 0-39, everything else as in `seeds`. Backprop is not rerun: the analysis
    (scripts/lead_policy_lr.py) pairs these runs with the committed backprop rows of run B."""
    specs = [_spec(sweep, hw, "sg_same", s, lr, SG_SAME_STEPS, policy_lr=policy_lr)
             for s in _parse_seeds(seeds) for lr in lrs.split(",")]
    _launch(sweep, hw, specs, "lead_policy_lr", skip_done)
    # _launch saved each evaluations.csv under local/modal/<sweep>/; the manifest lets
    # analysis_seeds.load() read that copy as it reads a sweep on the Volume.
    (PAPER / "local" / "modal" / sweep / "manifest.jsonl").write_text(
        "".join(json.dumps(s["manifest"], separators=(",", ":")) + "\n" for s in specs))
    print(f"next: python scripts/lead_policy_lr.py --sweep-dir local/modal/{sweep}")


@app.local_entrypoint()
def aggregate(table4_sweep: str = "table4_t4", seeds_sweeps: str = f"seeds_{SEEDS_HW}",
              hf_sweep: str = "ablations/mse/results/20261201-062920_mse_sweep"):
    files = aggregate_remote.remote(table4_sweep,
                                    [s for s in seeds_sweeps.split(",") if s], hf_sweep)
    out = PAPER / "results" / "modal"
    for rel, data in files.items():
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    print(files["aggregate.log"].decode()[-4000:])
    print(f"wrote {len(files)} files under results/modal/")
