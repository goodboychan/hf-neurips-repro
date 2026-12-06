"""Verifier of the construction task (Harbor). Runs as root in the separate verifier container, no network.

1. Copies the spec into an empty run directory owned by the unprivileged user `runner` and runs the agent's
   program there as `runner` (setpriv, no capabilities), with the limits the instruction states:
       timeout 30 s; prlimit: address space 2 GiB, files 16 MiB, CPU 40 s, no core files, at most 64 processes
       cd /work/run && python3 /app/solution.py /work/run/spec.json /work/run/out.npz
   with a fixed minimal environment (nothing of the verifier container's own environment is passed on). The
   container has one CPU (task.toml).
2. Kills every process of `runner` (os.kill(-1) as that user), so nothing the program started is alive while its
   output is read and the reward written.
3. If the program exited with status 0, reads /work/run/out.npz only if it is a regular file owned by `runner` with
   one link, at most 2 MB, then scores
   it with verifier_core.score_bytes and the hidden seed in /tests/task.json (plus the paper-protocol prompts for the
   paper's two variants). The hidden prompts are generated only now, in this root process.

Writes OUT/reward.json ({"reward", "valid"}) and OUT/details.json (program status, time, log tail, per-block errors,
the SHA-256 of verifier_core.py). test.sh locks /tests and /logs before this runs and writes a zero reward if this
script fails. Run with `python3 -I`.
"""

import argparse
import base64
import hashlib
import io
import json
import os
import pwd
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

TESTS = Path("/tests")
sys.path.insert(0, str(TESTS))
import numpy as np  # noqa: E402
import verifier_core as vc  # noqa: E402

WORK = Path("/work")
TIME_LIMIT = 30
LOG_TAIL = 16 << 10
LIMITS = ["prlimit", f"--as={2 << 30}", f"--fsize={16 << 20}", "--cpu=40", "--core=0", "--nproc=64", "--"]


def program_environment(user):
    """The program's whole environment: the image's settings that matter, nothing inherited."""
    return {"PATH": "/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin", "HOME": user.pw_dir,
            "USER": user.pw_name, "LOGNAME": user.pw_name, "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}


def as_runner(user):
    return ["setpriv", f"--reuid={user.pw_uid}", f"--regid={user.pw_gid}", "--clear-groups",
            "--no-new-privs", "--inh-caps=-all", "--"]


def runner_pids(uid):
    pids = []
    for entry in os.scandir("/proc"):
        if entry.name.isdigit():
            try:
                if entry.stat(follow_symlinks=False).st_uid == uid:
                    pids.append(int(entry.name))
            except OSError:
                pass
    return pids


def kill_all(user):
    for _ in range(20):
        subprocess.run(as_runner(user) + ["/usr/local/bin/python3", "-I", "-c",
                                          "import os, signal; os.kill(-1, signal.SIGKILL)"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        for pid in runner_pids(user.pw_uid):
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
        raise ValueError("no out.npz")
    except OSError as exc:
        raise ValueError(f"out.npz cannot be opened safely ({exc.strerror})")
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("out.npz is not a regular file")
        if st.st_uid != uid or st.st_nlink != 1:
            raise ValueError("out.npz is not a file written by the program (owner or links)")
        if st.st_size > vc.MAX_BYTES:
            raise ValueError("out.npz is larger than 2 MB")
        return os.read(fd, vc.MAX_BYTES + 1)
    finally:
        os.close(fd)


def tail(path):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - LOG_TAIL))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def load_extra(task):
    """The paper-protocol prompts of the paper's two variants: a base64-encoded .npy (text, so that a git clone
    without git-lfs gets the real bytes), checked against its SHA-256."""
    name = task.get("extra_prompts")
    if not name:
        return None
    raw = (TESTS / name).read_bytes()
    if name.endswith(".b64"):
        raw = base64.decodebytes(raw)
    if task.get("extra_prompts_sha256") and hashlib.sha256(raw).hexdigest() != task["extra_prompts_sha256"]:
        raise RuntimeError("paper-protocol prompts do not match their SHA-256")
    return np.load(io.BytesIO(raw), allow_pickle=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/logs/verifier"))
    ap.add_argument("--program", type=Path, default=Path("/app/solution.py"))
    args = ap.parse_args()
    task = json.loads((TESTS / "task.json").read_text())
    spec, seed = task["spec"], task["seed"]
    extra = load_extra(task)
    user = pwd.getpwnam("runner")
    details = {"variant": task["variant"], "verifier_core_sha256":
               hashlib.sha256((TESTS / "verifier_core.py").read_bytes()).hexdigest()}
    result = {"valid": False, "reward": 0.0, "blocks": None, "error_message": None}

    program_ok = False
    try:
        st = os.lstat(args.program)
        if stat.S_ISREG(st.st_mode):
            os.chown(args.program, 0, 0)
            os.chmod(args.program, 0o644)
            program_ok = True
            details["program"] = f"{st.st_size} bytes"
        else:
            details["program"] = "not a regular file"
    except FileNotFoundError:
        details["program"] = "missing"

    if program_ok:
        shutil.rmtree(WORK, ignore_errors=True)
        WORK.mkdir(mode=0o755)
        run = WORK / "run"
        run.mkdir(mode=0o700)
        (run / "spec.json").write_text(json.dumps(spec, indent=1) + "\n")
        os.chown(run / "spec.json", user.pw_uid, user.pw_gid)
        os.chown(run, user.pw_uid, user.pw_gid)
        log_path = WORK / "program.log"
        env = program_environment(user)   # no PYTHONPATH: the program cannot import verifier_core (change 1)
        cmd = ["timeout", "--kill-after=5", str(TIME_LIMIT)] + as_runner(user) + LIMITS + \
              ["python3", str(args.program), str(run / "spec.json"), str(run / "out.npz")]
        t0 = time.monotonic()
        with open(log_path, "wb") as log:
            exit_status = subprocess.run(cmd, cwd=run, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                         stderr=subprocess.STDOUT).returncode
        seconds = round(time.monotonic() - t0, 3)
        killed_clean = kill_all(user)
        details.update(exit_status=exit_status, seconds=seconds, timed_out=exit_status in (124, 137),
                       runner_processes_left=not killed_clean, log_tail=tail(log_path))
        try:
            if not killed_clean:
                raise ValueError("processes of the program could not all be stopped")
            if details["timed_out"]:
                raise ValueError("the program ran out of time")
            if exit_status != 0:
                raise ValueError(f"the program exited with status {exit_status}")
            data = read_output(run / "out.npz", user.pw_uid)
            result = vc.score_bytes(spec, data, seed, extra)
        except Exception as exc:  # any unreadable output scores 0
            result["error_message"] = f"{type(exc).__name__}: {exc}"
    else:
        result["error_message"] = f"/app/solution.py {details['program']}"

    details.update(result)
    reward = {"reward": round(float(result["reward"]), 6), "valid": 1.0 if result["valid"] else 0.0}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, obj in (("details.json", details), ("reward.json", reward)):
        target = args.out / name
        if target.is_symlink() or target.exists():
            target.unlink()
        target.write_text(json.dumps(obj, indent=2 if name == "details.json" else None, default=str) + "\n")
    print(json.dumps(reward))
    print(f"program: {details['program']}; exit {details.get('exit_status')}, {details.get('seconds')} s; "
          f"valid {result['valid']}; {result.get('error_message') or ''}")
    for b, v in (result.get("blocks") or {}).items():
        print(f"  block {b}: error {v['error']:.2e}, score {v['reward']:.4f}")


if __name__ == "__main__":
    sys.exit(main())
