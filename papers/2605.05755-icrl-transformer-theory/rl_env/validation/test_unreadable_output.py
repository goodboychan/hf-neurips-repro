"""Regression test for the independent audit's finding F1: an output file that makes verifier_core.score_bytes raise
must score 0 on every scoring path, not stop the scorer (cleanroom/rlenv_audit_report.md, Part 3).

    local/rlenv-venv/bin/python -I rl_env/validation/test_unreadable_output.py \
        [--log rl_env/validation/unreadable_output.log]

Run from the paper folder; needs the sandbox image rlenv-construct-sandbox:1 (run_all.sh setup) and, for check 4,
rl_demo/ next to rl_env/.

VERSION99 below writes a valid two-matrix npz (np.savez, P = V = 0) and then sets the "version needed to extract"
field of every zip central-directory header to 99 ("9.9"). Python's zipfile raises NotImplementedError for it,
which verifier_core.read_matrices does not catch. verifier_core.py is not changed (its SHA-256 is in every result
file); the callers catch it instead (sandbox/runner.py SandboxRunner.score, rl_demo/demo_core.py score).

1. verifier_core.py has its recorded SHA-256, and the bytes VERSION99 writes still make score_bytes itself raise
   (so the checks below exercise the callers' catch, not a changed verifier).
2. SandboxRunner.score on VERSION99 (Docker sandbox, h003): reward 0, valid False, error message
   "unreadable output: NotImplementedError: zip file version 9.9".
3. One SandboxRunner.score_many batch with the oracle and VERSION99 on h003 and paper-ac (4 jobs, 4 workers): the
   batch returns, the oracle keeps reward 1.0 on both variants, VERSION99 gets 0 with the message of check 2.
4. rl_demo/demo_core.score, the demo Space's scorer: VERSION99 run by the demo's own runner (run_program.py; the
   Live gate is bypassed for this harmless test program, as test_app.py does for its own), and the exact bytes the
   sandbox returned in check 2: reward 0 with the same message.
Exit status 1 if any check fails.
"""

import argparse
import io
import json
import sys
import time
import zipfile
from pathlib import Path

RL_ENV = Path(__file__).resolve().parents[1]
PAPER = RL_ENV.parent
sys.path[:0] = [str(RL_ENV / "sandbox"), str(RL_ENV / "validation"), str(RL_ENV / "core")]
import verifier_core as vc  # noqa: E402
from runner import VERIFIER_SHA256, SandboxRunner  # noqa: E402
from validate_sandbox import extra_prompts, load_rows  # noqa: E402

RECORDED_SHA256 = "debfe8ddc43945433528c5ba1b87ecb1cd14434c0332523a64b3dde35fd71fba"
MESSAGE = "unreadable output: NotImplementedError: zip file version 9.9"

VERSION99 = '''import json
import sys

import numpy as np

spec = json.load(open(sys.argv[1]))
D = spec["D"]
np.savez(sys.argv[2], P=np.zeros((D, D)), V=np.zeros((D, D)))
data = bytearray(open(sys.argv[2], "rb").read())
at = data.find(b"PK\\x01\\x02")
while at >= 0:                                   # every central-directory header
    data[at + 6:at + 8] = (99).to_bytes(2, "little")   # version needed to extract: 9.9
    at = data.find(b"PK\\x01\\x02", at + 4)
open(sys.argv[2], "wb").write(bytes(data))
'''

LINES, FAILS = [], []


def log(msg):
    print(msg, flush=True)
    LINES.append(msg)


def check(ok, message):
    log(f"{'PASS' if ok else 'FAIL'} {message}")
    if not ok:
        FAILS.append(message)


def brief(res):
    return {k: res.get(k) for k in ("valid", "reward", "error_message")}


def call(fn, *args, **kwargs):
    """fn(...) or, if it raises, {"raised": "<type>: <message>"} (how the unfixed callers fail)."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        return {"raised": f"{type(exc).__name__}: {exc}"}


def zero(res):
    return (res.get("reward") == 0.0 and res.get("valid") is False and res.get("error_message") == MESSAGE
            and res.get("blocks") is None and (res.get("run") or {}).get("exit") == 0 and not res.get("not_run"))


def shown(res):
    return res if "raised" in res else brief(res)


def central_offsets(data):
    out, at = [], data.find(b"PK\x01\x02")
    while at >= 0:
        out.append(at)
        at = data.find(b"PK\x01\x02", at + 4)
    return out


def central_versions(data):
    return [int.from_bytes(data[at + 6:at + 8], "little") for at in central_offsets(data)]


def set_central_versions(data, version):
    data = bytearray(data)
    for at in central_offsets(data):
        data[at + 6:at + 8] = version.to_bytes(2, "little")
    return bytes(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path)
    args = ap.parse_args()
    t0 = time.time()
    rows = {r["id"]: r for r in load_rows()}
    oracle = (RL_ENV / "solution" / "oracle.py").read_text()
    log(f"verifier_core {VERIFIER_SHA256[:16]}; numpy {vc.np.__version__}; Python {sys.version.split()[0]}")

    # 1. the verifier itself is unchanged and still raises on these bytes
    check(VERIFIER_SHA256 == RECORDED_SHA256, "verifier_core.py has the SHA-256 of every recorded result")
    runner = SandboxRunner(workers=4)
    h003, pac = rows["h003"], rows["paper-ac"]
    run = runner.run(VERSION99, h003["spec"])
    data = run.get("data")
    check(run.get("exit") == 0 and data is not None,
          f"VERSION99 runs in the sandbox and returns its file (exit {run.get('exit')}, "
          f"{None if data is None else len(data)} bytes)")
    versions = central_versions(data)
    check(len(versions) == 2 and set(versions) == {99}, f"its two central-directory headers say version {versions}")
    buf = io.BytesIO()
    vc.np.savez(buf, P=vc.np.zeros((2, 2)), V=vc.np.zeros((2, 2)))
    usual = central_versions(buf.getvalue())[0]   # what np.savez writes there
    plain = set_central_versions(data, usual)
    with zipfile.ZipFile(io.BytesIO(plain)) as z:
        names = sorted(z.namelist())
    again = vc.score_bytes(h003["spec"], plain, h003["seed"])
    check(names == ["P.npy", "V.npy"] and again["valid"] and again["reward"] == 0.0,
          f"with the field set back to np.savez's {usual} it is a valid npz {names} (P = V = 0: {brief(again)})")
    try:
        vc.score_bytes(h003["spec"], data, h003["seed"])
        raised = None
    except Exception as exc:  # noqa: BLE001
        raised = f"{type(exc).__name__}: {exc}"
    check(raised == "NotImplementedError: zip file version 9.9",
          f"verifier_core.score_bytes itself still raises on these bytes ({raised})")

    # 2. SandboxRunner.score
    res = call(runner.score, VERSION99, h003["spec"], h003["seed"], extra_prompts(h003))
    check(zero(res), f"SandboxRunner.score on h003 scores 0: {shown(res)}")

    # 3. a mixed score_many batch
    jobs = [(p, r["spec"], r["seed"], extra_prompts(r)) for r in (h003, pac) for p in (oracle, VERSION99)]
    out = call(runner.score_many, jobs)
    check(isinstance(out, list) and len(out) == 4,
          f"score_many returns all 4 results{'' if isinstance(out, list) else ': ' + str(out)}")
    if isinstance(out, list):
        for (prog, spec, *_), r, vid in zip(jobs, out, ("h003", "h003", "paper-ac", "paper-ac")):
            if prog == oracle:
                check(r["reward"] == 1.0 and r["valid"], f"batch: the oracle on {vid} keeps reward 1.0 ({brief(r)})")
            else:
                check(zero(r), f"batch: VERSION99 on {vid} scores 0 ({brief(r)})")

    # 4. the demo scorer
    sys.path.insert(0, str(PAPER / "rl_demo"))
    import demo_core as dc
    log(f"demo: isolation {dc.ISOLATION}; program interpreter {dc.PROGRAM_PYTHON}")
    check(dc.sha256(dc.verifier_core.__file__) == RECORDED_SHA256,
          f"demo_core loads the same verifier_core.py ({Path(dc.verifier_core.__file__).relative_to(PAPER)})")
    res = call(dc.score, VERSION99, h003["spec"], h003["seed"], dc.extra_prompts("h003"), test_bypass_gate=True)
    check(zero(res), f"demo_core.score runs VERSION99 on h003 and scores 0: {shown(res)}")
    real_run = dc.run_program
    try:   # the exact bytes the sandbox returned in check 2, through the rest of demo_core.score
        dc.run_program = lambda program, spec, **kw: dict(exit=0, data=data, error=None)
        res = call(dc.score, "# stand-in: run_program returns the sandbox's bytes\n", h003["spec"], h003["seed"],
                   dc.extra_prompts("h003"))
    finally:
        dc.run_program = real_run
    check(zero(res), f"demo_core.score on the sandbox's bytes scores 0: {shown(res)}")

    log(f"{time.time() - t0:.1f} s; {'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED'}")
    if args.log:
        args.log.write_text("\n".join(LINES) + "\n")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
