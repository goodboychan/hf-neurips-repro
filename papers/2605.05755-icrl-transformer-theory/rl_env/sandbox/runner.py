"""Run untrusted programs in the GRPO sandbox and score them with verifier_core (host side).

    from runner import SandboxRunner
    runner = SandboxRunner()                               # image rlenv-construct-sandbox:1 must exist
    results = runner.score_many([(program_text, spec, seed, extra_prompts), ...])

Each program runs in its own short-lived container:
    docker run --rm --network none --read-only --tmpfs /tmp --user 23571 --cap-drop ALL
      --security-opt no-new-privileges --memory 2g --memory-swap 2g --pids-limit 64 --cpus 1
      -v <job>/in:/in:ro  rlenv-construct-sandbox:1
with the program and the spec mounted read-only and nothing writable from the host. sandbox_main.py runs the
program and prints one line with its output file (base64). This process reads at most 8 MB of the container's
output, then scores the bytes with verifier_core.score_bytes and the variant's seed: the container never sees a
seed or a prompt. If score_bytes raises on the bytes (some malformed npz files make it raise instead of returning
reward 0; the independent audit's finding F1), the result is reward 0 with error_message "unreadable output: ...",
so one program's output cannot stop a batch.

extract_program(completion) is how a GRPO completion becomes a program: the last ```python fenced block (or the last
``` block if none is marked python); no block gives reward 0.
"""

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RL_ENV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL_ENV / "core"))
import verifier_core  # noqa: E402

IMAGE = "rlenv-construct-sandbox:1"
HOST_TIMEOUT = 75          # seconds for the whole container (program limit 30 s + start-up and teardown)
MAX_OUTPUT = 8 << 20
VERIFIER_SHA256 = hashlib.sha256((RL_ENV / "core" / "verifier_core.py").read_bytes()).hexdigest()

FENCE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.S)


def extract_program(completion):
    blocks = FENCE.findall(completion)
    if not blocks:
        return None
    python = [body for lang, body in blocks if lang.lower() in ("python", "py", "python3")]
    return (python or [body for _, body in blocks])[-1]


def docker_command(name, job_in, image=IMAGE):
    return ["docker", "run", "--rm", "--name", name, "--network", "none", "--read-only",
            "--tmpfs", "/tmp:rw,nosuid,nodev,size=256m,mode=1777", "--user", "23571:23571",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--memory", "2g", "--memory-swap", "2g",
            "--pids-limit", "64", "--cpus", "1", "--ulimit", "core=0", "--ulimit", "nofile=256",
            "--stop-timeout", "1", "-v", f"{job_in}:/in:ro", image]


class SandboxRunner:
    def __init__(self, image=IMAGE, workers=16, tmp_root=None):
        self.image, self.workers = image, workers
        self.tmp_root = tmp_root

    def run(self, program, spec):
        """Run one program text on one spec; returns dict(exit, seconds, timed_out, log_tail, data (bytes or None), error)."""
        job = Path(tempfile.mkdtemp(prefix="rlenv-job-", dir=self.tmp_root))
        name = f"rlenv-{uuid.uuid4().hex[:16]}"
        t0 = time.monotonic()
        try:
            job_in = job / "in"
            job_in.mkdir()
            (job_in / "solution.py").write_text(program)
            (job_in / "spec.json").write_text(json.dumps(spec, indent=1))
            for p in (job, job_in):
                p.chmod(0o755)
            for p in job_in.iterdir():
                p.chmod(0o644)
            proc = subprocess.Popen(docker_command(name, job_in, self.image), stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                out, err = proc.communicate(timeout=HOST_TIMEOUT)
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "rm", "-f", name], capture_output=True)
                proc.kill()
                out, err = proc.communicate()
                return dict(error="container timed out", data=None, wall=time.monotonic() - t0)
            out = out[-MAX_OUTPUT:]
            lines = [raw for raw in out.splitlines() if raw.startswith(b"RLENV-RESULT ")]
            if len(lines) > 1:   # only sandbox_main.py prints one; more means the program forged one
                return dict(error=f"{len(lines)} result lines", data=None, wall=time.monotonic() - t0)
            line = lines[0][len(b"RLENV-RESULT "):] if lines else None
            if line is None:
                return dict(error=f"no result line (docker exit {proc.returncode}): "
                                  f"{err.decode('utf-8', 'replace')[-500:]}", data=None, wall=time.monotonic() - t0)
            try:
                result = json.loads(line)
                data = base64.b64decode(result.pop("npz_b64"), validate=True) if result.get("npz_b64") else None
            except Exception as exc:  # a malformed line counts as no output
                return dict(error=f"unreadable result line ({type(exc).__name__})", data=None,
                            wall=time.monotonic() - t0)
            result.update(data=data, error=result.pop("file_error", None), wall=time.monotonic() - t0)
            return result
        finally:
            shutil.rmtree(job, ignore_errors=True)

    def score(self, program, spec, seed, extra_prompts=None):
        """Reward of one program (or None: no program in the completion) on one variant."""
        if program is None:
            return dict(valid=False, reward=0.0, blocks=None, error_message="no program", run=None)
        run = self.run(program, spec)
        data = run.pop("data")
        if data is None:
            return dict(valid=False, reward=0.0, blocks=None, error_message=run.get("error") or "no output", run=run)
        if run.get("exit") != 0:   # as the Harbor verifier: a non-zero exit scores 0, whatever was written
            return dict(valid=False, reward=0.0, blocks=None,
                        error_message=f"the program exited with status {run.get('exit')}", run=run)
        try:
            result = verifier_core.score_bytes(spec, data, seed, extra_prompts)
        except Exception as exc:  # noqa: BLE001  any unreadable output scores 0, as in Harbor's verify.py
            # score_bytes raises for some malformed files instead of returning reward 0: an npz whose zip central
            # directory says "version needed to extract 9.9" gives NotImplementedError (independent audit, finding
            # F1). verifier_core.py stays byte-identical (its SHA-256 is in every result file), so the catch is here.
            return dict(valid=False, reward=0.0, blocks=None,
                        error_message=f"unreadable output: {type(exc).__name__}: {exc}", run=run)
        result["run"] = run
        return result

    def score_many(self, jobs):
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(lambda job: self.score(*job), jobs))


def build_image(tag=IMAGE):
    subprocess.run(["docker", "build", "-q", "-f", str(RL_ENV / "sandbox" / "Dockerfile"), "-t", tag, str(RL_ENV)],
                   check=True)


if __name__ == "__main__":
    # Smoke test: python sandbox/runner.py PROGRAM.py VARIANT_ID
    rows = {r["id"]: r for r in map(json.loads, (RL_ENV / "variants" / "variants.jsonl").read_text().splitlines())}
    row = rows[sys.argv[2]]
    result = SandboxRunner().score(Path(sys.argv[1]).read_text(), row["spec"], row["seed"])
    print(json.dumps({k: v for k, v in result.items()}, indent=1, default=str))
