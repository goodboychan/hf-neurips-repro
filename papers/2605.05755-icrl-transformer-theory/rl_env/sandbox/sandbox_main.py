"""Entry point of the GRPO sandbox container: run one program, hand back only its output file.

    python3 -I /opt/rlenv/sandbox_main.py        (the container's command; see Dockerfile and runner.py)

The container is started by runner.py with no network, a read-only root, a small /tmp, no capabilities, an
unprivileged user, 1 CPU, 2 GiB and a pid limit. This script copies /in/spec.json to a fresh run directory in /tmp,
runs `python3 /in/solution.py <run>/spec.json <run>/out.npz` there with the same limits as the Harbor verifier
(30 s wall clock, address space 2 GiB, files 16 MiB, CPU 40 s, no core files), then prints ONE JSON line: exit
status, time, the last 4 KB of the program's output, and the output file as base64 (only if it is a regular file,
not a link, at most 2 MB). When this script exits, Docker stops every process left in the container.

Nothing secret is in the container: the trainer generates the hidden prompts and scores the returned bytes itself
with verifier_core.py, so the program can at most choose the bytes of its own output file. This script makes itself
non-dumpable first, so the program (same user) cannot open /proc/<this pid>/fd/1 and print a result line of its
own; runner.py also rejects a container output with more than one result line.
"""

import base64
import ctypes
import json
import os
import resource
import shutil
import signal
import stat
import subprocess
import time

TIME_LIMIT = 30
MAX_BYTES = 2 * 1024 * 1024
LOG_TAIL = 4096


def limits():
    os.setsid()
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (40, 40))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def not_dumpable():
    """prctl(PR_SET_DUMPABLE, 0): /proc/<pid>/fd of this process becomes unreadable to processes of the same user."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(4, 0, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_DUMPABLE, 0) failed")


def main():
    not_dumpable()
    run = "/tmp/run"
    os.makedirs(run, mode=0o700, exist_ok=True)
    shutil.copyfile("/in/spec.json", f"{run}/spec.json")
    out = f"{run}/out.npz"
    log_path = "/tmp/program.log"
    t0 = time.monotonic()
    timed_out = False
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(["python3", "/in/solution.py", f"{run}/spec.json", out], cwd=run,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                preexec_fn=limits, close_fds=True)
        try:
            exit_status = proc.wait(timeout=TIME_LIMIT)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            exit_status = proc.wait()
    seconds = time.monotonic() - t0
    # Stop anything the program left behind that we can reach, before reading its output.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass
    result = {"exit": exit_status, "seconds": round(seconds, 3), "timed_out": timed_out}
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - LOG_TAIL))
            result["log_tail"] = f.read().decode("utf-8", "replace")
    except OSError:
        result["log_tail"] = ""
    payload = None
    if not timed_out:
        try:
            fd = os.open(out, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    result["file_error"] = "out.npz is not a regular file"
                elif st.st_size > MAX_BYTES:
                    result["file_error"] = "out.npz is larger than 2 MB"
                else:
                    payload = os.read(fd, MAX_BYTES + 1)
            finally:
                os.close(fd)
        except FileNotFoundError:
            result["file_error"] = "no out.npz"
        except OSError as exc:
            result["file_error"] = f"out.npz cannot be opened safely ({exc.strerror})"
    if payload is not None and len(payload) > MAX_BYTES:
        payload, result["file_error"] = None, "out.npz is larger than 2 MB"
    result["npz_b64"] = base64.b64encode(payload).decode() if payload is not None else None
    print("RLENV-RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
