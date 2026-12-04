"""Verifier for task 1.2 (hidden-seed pipeline). Runs as root in the separate verifier container.

1. Runs the agent's /app/reproduce.py for the hidden seeds in reference.json, all at the same time,
   each as the unprivileged user `runner` in its own empty run directory, with the image's
   environment variables and a wall-clock limit:
       cd RUNDIR && python3 /app/reproduce.py --seed N --out RUNDIR/results.json
2. When every run has exited or been stopped, kills every process of `runner` (os.kill(-1) as that
   user), so nothing the agent's code started is alive while files are read and rewards written.
3. Reads each RUNDIR/results.json only if it is a regular file owned by `runner` with one link
   (no symlinks, FIFOs or hard links to other files), at most 1 MB, then grades it:
   a cell passes if the number is finite and within `tol` of the reference value; signs are not
   folded. Per seed, reward = weighted fraction of passing cells; the task reward is the mean over
   the seeds.

Writes OUT/reward.json (only fractions in [0, 1]: reward, valid_file, one key per run and one per
group) and OUT/details.json (per-run status, log tail, per-cell errors). test.sh locks /tests and
/logs before this runs and writes a zero reward if this script fails.
Python standard library only; run with `python3 -I`.
"""

import argparse
import json
import math
import os
import pwd
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

ALGOS = ("sarsa", "ac")
QUANTITY_GROUPS = ("cos", "scale")
GROUPS = tuple(f"{a}_{q}" for a in ALGOS for q in QUANTITY_GROUPS)
WORK = Path("/work")
MAX_BYTES = 1 << 20
LOG_TAIL = 16 << 10


# ---------- grading (same rule as task 1.1's check.py) ----------

def as_number(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def grade(results, cells):
    rows, passed_w, total_w = [], 0.0, 0.0
    group_w = {g: [0.0, 0.0] for g in GROUPS}
    for cell in cells:
        algo, K, q = cell["algo"], cell["K"], cell["quantity"]
        got = None
        try:
            got = as_number(results[algo][K][q])
        except (KeyError, TypeError, IndexError):
            pass
        errors = [abs(got - v) for v in cell["values"]] if got is not None else []
        best = min(errors) if errors else None
        ok = best is not None and best <= cell["tol"]
        w = float(cell["weight"])
        g = f"{algo}_{q.split('_')[0]}"
        total_w += w
        group_w[g][1] += w
        if ok:
            passed_w += w
            group_w[g][0] += w
        rows.append({"algo": algo, "K": K, "quantity": q, "submitted": got,
                     "reference": cell["values"], "abs_error": best, "tol": cell["tol"],
                     "weight": w, "pass": ok})
    groups = {g: (p / t if t > 0 else 0.0) for g, (p, t) in group_w.items()}
    return passed_w / total_w, groups, rows


# ---------- running the agent's program ----------

def image_environment():
    """The image's environment variables, as PID 1 (the container's main process) has them."""
    try:
        raw = Path("/proc/1/environ").read_bytes()
        env = dict(item.split("=", 1) for item in raw.decode().split("\0") if "=" in item)
    except OSError:
        env = dict(os.environ)
    env.setdefault("PATH", "/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin")
    return env


def as_runner(user):
    return ["setpriv", f"--reuid={user.pw_uid}", f"--regid={user.pw_gid}", "--clear-groups",
            "--no-new-privs", "--inh-caps=-all", "--"]


PROBE = """
import json, os, sys, tempfile
out = {}
for d in sys.argv[1:]:
    try:
        fd, path = tempfile.mkstemp(dir=d)
        os.close(fd)
        os.unlink(path)
        out[d] = True
    except OSError:
        out[d] = False
print(json.dumps(out))
"""


def runner_can_write(user, env, places):
    """Which places the program's user can create files in (recorded in details.json)."""
    try:
        out = subprocess.run(as_runner(user) + ["python3", "-I", "-c", PROBE, *places], env=env, cwd="/",
                             stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        return json.loads(out.stdout)
    except Exception as exc:  # recorded, never fatal
        return {"error": f"{type(exc).__name__}: {exc}"}


def runner_pids(uid):
    pids = []
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            if entry.stat(follow_symlinks=False).st_uid == uid:
                pids.append(int(entry.name))
        except OSError:
            pass
    return pids


def kill_all(user):
    """SIGKILL every process of `user`; kill(-1) runs as that user, so it reaches exactly its processes."""
    for _ in range(20):
        subprocess.run(as_runner(user) + ["/usr/local/bin/python3", "-I", "-c",
                                          "import os, signal; os.kill(-1, signal.SIGKILL)"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        left = runner_pids(user.pw_uid)
        for pid in left:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        if not runner_pids(user.pw_uid):
            return True
        time.sleep(0.5)
    return False


def read_output(path, uid):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        raise ValueError("no results.json")
    except OSError as exc:
        raise ValueError(f"results.json cannot be opened safely ({exc.strerror})")
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("results.json is not a regular file")
        if st.st_uid != uid or st.st_nlink != 1:
            raise ValueError("results.json is not a file written by the program (owner or links)")
        if st.st_size > MAX_BYTES:
            raise ValueError("results.json is larger than 1 MB")
        data = os.read(fd, MAX_BYTES + 1)
    finally:
        os.close(fd)
    results = json.loads(data.decode("utf-8"))
    if not isinstance(results, dict):
        raise ValueError("results.json is not a JSON object")
    return results


def tail(path):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - LOG_TAIL))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", type=Path, default=Path("/tests"))
    ap.add_argument("--out", type=Path, default=Path("/logs/verifier"))
    ap.add_argument("--program", type=Path, default=Path("/app/reproduce.py"))
    args = ap.parse_args()
    reference = json.loads((args.tests / "reference.json").read_text())
    seeds = reference["seeds"]
    limit = float(reference["limit_seconds"])
    user = pwd.getpwnam("runner")

    runs = [{"run": f"run_{i}", "seed": seed} for i, seed in enumerate(seeds, 1)]
    program_ok = False
    try:
        st = os.lstat(args.program)
        if stat.S_ISREG(st.st_mode):
            os.chown(args.program, 0, 0)
            os.chmod(args.program, 0o644)
            program_ok = True
            program_note = f"{st.st_size} bytes"
        else:
            program_note = "not a regular file"
    except FileNotFoundError:
        program_note = "missing"

    if program_ok:
        shutil.rmtree(WORK, ignore_errors=True)
        WORK.mkdir(mode=0o755)
        logs = WORK / "logs"
        logs.mkdir(mode=0o700)
        env = image_environment()
        env.update(HOME=user.pw_dir, USER=user.pw_name, LOGNAME=user.pw_name)
        can_write = runner_can_write(user, env, ["/tmp", "/dev/shm", user.pw_dir, "/app", "/app/code", "/work",
                                                 "/tests", "/logs", "/logs/verifier"])
        print(f"runner can write: {json.dumps(can_write)}")
        for r in runs:
            rundir = WORK / r["run"]
            rundir.mkdir(mode=0o700)
            os.chown(rundir, user.pw_uid, user.pw_gid)
            r["rundir"] = rundir
            r["log"] = logs / f"{r['run']}.log"
        started = time.monotonic()
        for r in runs:
            log = open(r["log"], "wb")
            cmd = ["timeout", "--kill-after=15", f"{limit:.0f}"] + as_runner(user) + \
                  ["python3", str(args.program), "--seed", str(r["seed"]), "--out",
                   str(r["rundir"] / "results.json")]
            r["proc"] = subprocess.Popen(cmd, cwd=r["rundir"], env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT)
            r["logf"] = log
            r["t0"] = time.monotonic()
        for r in runs:
            r["exit"] = r["proc"].wait()
            r["seconds"] = round(time.monotonic() - r["t0"], 1)
            r["timed_out"] = r["exit"] in (124, 137)
            r["logf"].close()
        r_all = time.monotonic() - started
        killed_clean = kill_all(user)
        print(f"runs finished after {r_all:.0f} s; runner processes left: "
              f"{'none' if killed_clean else 'SOME (not all killed)'}")

    rewards, details_runs, group_sums = [], [], {g: 0.0 for g in GROUPS}
    valid = 0
    for r in runs:
        cells = reference["references"][str(r["seed"])]["cells"]
        info = {"run": r["run"], "seed": r["seed"]}
        if not program_ok:
            info["error"] = f"/app/reproduce.py {program_note}"
            score, groups, rows = 0.0, {g: 0.0 for g in GROUPS}, []
        else:
            info.update(exit_status=r["exit"], seconds=r["seconds"], timed_out=r["timed_out"],
                        log_tail=tail(r["log"]))
            try:
                if not killed_clean:
                    raise ValueError("processes of the program could not all be stopped")
                results = read_output(r["rundir"] / "results.json", user.pw_uid)
                score, groups, rows = grade(results, cells)
                valid += 1
                info["submitted_seed"] = results.get("seed")
            except Exception as exc:  # any unreadable output scores 0 for this run
                info["error"] = f"{type(exc).__name__}: {exc}"
                score, groups, rows = 0.0, {g: 0.0 for g in GROUPS}, []
        info.update(reward=round(score, 6), groups={g: round(v, 6) for g, v in groups.items()},
                    cells_passed=sum(c["pass"] and c["weight"] > 0 for c in rows),
                    cells_scored=sum(c["weight"] > 0 for c in cells), cells=rows)
        rewards.append(score)
        for g in GROUPS:
            group_sums[g] += groups[g]
        details_runs.append(info)

    n = len(runs)
    reward = {"reward": round(sum(rewards) / n, 6), "valid_file": round(valid / n, 6)}
    reward.update({r["run"]: round(s, 6) for r, s in zip(runs, rewards)})
    reward.update({g: round(v / n, 6) for g, v in group_sums.items()})
    details = {"program": program_note, "runner_can_write": can_write if program_ok else None, "runs": details_runs,
               "reference_source": reference.get("source")}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, obj in (("details.json", details), ("reward.json", reward)):
        target = args.out / name
        if target.is_symlink() or target.exists():
            target.unlink()
        target.write_text(json.dumps(obj, indent=2 if name == "details.json" else None) + "\n")
    print(json.dumps(reward))
    for info in details_runs:
        print(f"{info['run']}: reward {info['reward']:.3f} ({info['cells_passed']}/{info['cells_scored']} cells)"
              + (f", exit {info.get('exit_status')}, {info.get('seconds')} s" if "exit_status" in info else "")
              + (f" - {info['error']}" if "error" in info else ""))
        for c in info["cells"]:
            if c["weight"] > 0:
                err = "missing" if c["abs_error"] is None else f"{c['abs_error']:.2e}"
                print(f"  {'PASS' if c['pass'] else 'FAIL'} {c['algo']:5s} K={c['K']:>4s} {c['quantity']:9s} "
                      f"error {err} (tol {c['tol']:.0e})")


if __name__ == "__main__":
    sys.exit(main())
