"""Run one program for the demo Space and hand back only its output file (a Space has no Docker).

    python3 -I run_program.py < {"program": TEXT, "spec": SPEC, "python": INTERPRETER, "uid": UID or null}

Prints ONE line, "RLDEMO-RESULT " + JSON: exit status, time, the last 4 KB of the program's output and the output
file as base64 (only if it is a regular file, not a link, at most 2 MB). demo_core.score() then scores the bytes
with verifier_core.py in the app's own process; nothing secret is ever in the program's reach.

The same steps and limits as the GRPO sandbox's rl_env/sandbox/sandbox_main.py (commit 55115a5), without the
container:
  - the program is written to a fresh temporary job folder (in/solution.py, in/spec.json) and runs as
    `python3 in/solution.py run/spec.json run/out.npz` with run/ as its working directory;
  - separate user (when this runner is root, demo_core passes a uid): the program runs as an unprivileged uid of
    its own (a pool of 16, one run at a time per uid, no supplementary groups). It cannot write the interpreter's
    or the app's folders, read the app's environment or signal its processes; its output file must be its own;
    the files it leaves in the world-writable folders (/tmp, /var/tmp, /dev/shm, /run/lock) are deleted after
    the run. Otherwise (same user) the program runs as the app's user, and demo_core runs only programs the Live
    gate allows (or that do not parse, so that no statement of theirs runs);
  - limits as sandbox_main.py: 30 s wall clock, address space 2 GiB, files 16 MiB, CPU 40 s, no core files; plus
    the container's 256 open files and a process limit of 64 tasks (the container's pid limit): the uid's own
    tasks with a separate user, the user's current tasks + 64 otherwise;
  - the interpreter runs with -I -S and sees numpy 2.0.2 and the standard library only (the sandbox image held
    numpy only): its sys.path gets a folder holding links to numpy and nothing else; -S means no .pth or
    sitecustomize file is read;
  - the environment holds only HOME and TMPDIR (both the run folder), PATH, LANG and the one-thread variables of
    the sandbox image (OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1);
  - after the program ends (or is killed at 30 s), every process it left behind is killed: this process is a
    child subreaper, so a program's daemons (double fork, setsid) are re-parented here and found;
  - the job folder is deleted.
This process makes itself non-dumpable first, so a program of the same user cannot write to its stdout through
/proc; demo_core also rejects an output with more than one result line.
"""

import base64
import ctypes
import importlib.util
import json
import os
import resource
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

TIME_LIMIT = 30
MAX_BYTES = 2 * 1024 * 1024
LOG_TAIL = 4096
EXTRA_TASKS = 64
ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
       "PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}
# Run as the program's own interpreter with -I -S: add the numpy-only folder to the end of sys.path, give back the
# exit()/quit() helpers that site.py would have defined, and run the program as __main__.
BOOT = ("import sys, site, runpy; site.setquit(); site.setcopyright(); site.sethelper(); "
        "sys.path.append(sys.argv[1]); sys.argv = sys.argv[2:]; runpy.run_path(sys.argv[0], run_name='__main__')")

_libc = ctypes.CDLL(None, use_errno=True)


def _prctl(option, value):
    if _libc.prctl(option, value, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), f"prctl({option}) failed")


SHARED_TMP = ("/tmp", "/var/tmp", "/dev/shm", "/run/lock")


def tasks_of(uid):
    """{pid: threads} of the processes of a uid that /proc shows; RLIMIT_NPROC counts the threads."""
    out = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/status") as f:
                fields = dict(line.split(":", 1) for line in f if ":" in line)
            if int(fields["Uid"].split()[0]) == uid:
                out[int(pid)] = int(fields["Threads"])
        except (OSError, KeyError, ValueError):
            pass
    return out


def kill_uid(uid):
    """Kill every process of a sandbox uid (none should be left; a crashed runner could leave some)."""
    killed = 0
    for _ in range(50):
        pids = tasks_of(uid)
        if not pids:
            break
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
                killed += 1
            except ProcessLookupError:
                pass
        reap()
        time.sleep(0.02)
    return killed


def remove_files_of(uid):
    """Delete what a sandbox uid left at the top of the world-writable folders; returns how many entries."""
    removed, seen = 0, set()
    for top in SHARED_TMP:
        real = os.path.realpath(top)
        if real in seen or not os.path.isdir(real):
            continue
        seen.add(real)
        for entry in os.scandir(real):
            try:
                st = entry.stat(follow_symlinks=False)
                if st.st_uid != uid:
                    continue
                if stat.S_ISDIR(st.st_mode):
                    for root, dirs, _files in os.walk(entry.path):     # it may have made them unwritable
                        for d in dirs:
                            if not os.path.islink(os.path.join(root, d)):
                                os.chmod(os.path.join(root, d), 0o700)
                    os.chmod(entry.path, 0o700)
                    shutil.rmtree(entry.path)
                else:
                    os.unlink(entry.path)
                removed += 1
            except OSError:
                pass
    return removed


def numpy_folder(job):
    """A folder holding links to numpy (and its bundled libraries) only."""
    spec = importlib.util.find_spec("numpy")
    site_dir = os.path.dirname(os.path.dirname(spec.origin))
    lib = os.path.join(job, "lib")
    os.mkdir(lib, 0o755)
    for name in ("numpy", "numpy.libs"):
        if os.path.isdir(os.path.join(site_dir, name)):
            os.symlink(os.path.join(site_dir, name), os.path.join(lib, name))
    return lib


def children_of(pid):
    out = []
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open(f"/proc/{p}/stat") as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        if ppid == pid:
            out.append(int(p))
    return out


def reap():
    try:
        while os.waitpid(-1, os.WNOHANG)[0] > 0:
            pass
    except ChildProcessError:
        pass


def kill_leftovers(deadline=10.0):
    """Kill every descendant (orphans come back to this subreaper) until none is left; returns how many were killed."""
    me, killed, end = os.getpid(), set(), time.monotonic() + deadline
    while time.monotonic() < end:
        kids = children_of(me)
        if not kids:
            reap()
            return len(killed)
        for pid in kids:
            try:
                os.kill(pid, signal.SIGKILL)
                killed.add(pid)
            except ProcessLookupError:
                pass
        reap()
        time.sleep(0.02)
    return len(killed)


def main():
    _prctl(4, 0)    # PR_SET_DUMPABLE 0
    _prctl(36, 1)   # PR_SET_CHILD_SUBREAPER 1
    job_in = json.loads(sys.stdin.read())
    uid = job_in.get("uid")
    if uid is not None and (os.geteuid() != 0 or not isinstance(uid, int) or uid < 1000):
        raise SystemExit("a separate user needs a root runner and an unprivileged uid")
    os.umask(0o022)
    job = tempfile.mkdtemp(prefix="rldemo-job-")
    result = {"exit": None, "file_error": "the runner failed", "npz_b64": None}
    try:
        os.chmod(job, 0o711 if uid is not None else 0o700)     # the sandbox uid may pass through, not list
        lib = numpy_folder(job)
        src, run = os.path.join(job, "in"), os.path.join(job, "run")
        os.mkdir(src, 0o755)
        os.mkdir(run, 0o700)
        with open(os.path.join(src, "solution.py"), "w") as f:
            f.write(job_in["program"])
        with open(os.path.join(src, "spec.json"), "w") as f:
            f.write(json.dumps(job_in["spec"], indent=1))          # as rl_env/sandbox/runner.py writes it
        shutil.copyfile(os.path.join(src, "spec.json"), os.path.join(run, "spec.json"))
        out = os.path.join(run, "out.npz")
        log_path = os.path.join(job, "program.log")
        env = dict(ENV, HOME=run, TMPDIR=run)
        user = {}
        if uid is not None:
            kill_uid(uid)
            os.chown(run, uid, uid)
            os.chown(os.path.join(run, "spec.json"), uid, uid)
            user = dict(user=uid, group=uid, extra_groups=[])
            nproc = sum(tasks_of(uid).values()) + EXTRA_TASKS
        else:
            nproc = sum(tasks_of(os.getuid()).values()) + EXTRA_TASKS

        def limits():
            os.setsid()
            resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
            resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
            resource.setrlimit(resource.RLIMIT_CPU, (40, 40))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
            resource.setrlimit(resource.RLIMIT_NPROC, (nproc, nproc))

        t0 = time.monotonic()
        timed_out = False
        with open(log_path, "wb") as log:
            proc = subprocess.Popen([job_in["python"], "-I", "-S", "-c", BOOT, lib, os.path.join(src, "solution.py"),
                                     os.path.join(run, "spec.json"), out], cwd=run, env=env,
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    preexec_fn=limits, close_fds=True, **user)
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
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        left = kill_leftovers()
        if uid is not None:
            left += kill_uid(uid)
        result = {"exit": exit_status, "seconds": round(seconds, 3), "timed_out": timed_out, "leftovers_killed": left,
                  "separate_user": uid is not None}
        try:
            with open(log_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - LOG_TAIL))
                result["log_tail"] = f.read().decode("utf-8", "replace")
        except OSError:
            result["log_tail"] = ""
        payload = None
        if not timed_out:                          # as sandbox_main.py, with its error texts
            try:
                fd = os.open(out, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                try:
                    st = os.fstat(fd)
                    if not stat.S_ISREG(st.st_mode):
                        result["file_error"] = "out.npz is not a regular file"
                    elif uid is not None and st.st_uid != uid:
                        result["file_error"] = "out.npz is not the program's own file"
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
    finally:
        kill_leftovers(2.0)
        if uid is not None:
            kill_uid(uid)
            result["shared_tmp_removed"] = remove_files_of(uid)
        for root, dirs, _files in os.walk(job):      # a program may have made its folders unwritable
            for d in dirs:
                path = os.path.join(root, d)
                if os.path.islink(path):              # never follow a link the program made
                    continue
                try:
                    os.chmod(path, 0o700)
                except OSError:
                    pass
        shutil.rmtree(job, ignore_errors=True)
    sys.stdout.write("RLDEMO-RESULT " + json.dumps(result) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
