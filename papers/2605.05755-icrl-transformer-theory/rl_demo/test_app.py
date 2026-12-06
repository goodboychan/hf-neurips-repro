"""Tests of the demo Space for the 2605.05755 construction environment.

    python test_app.py [--quick] [--log PATH]                 (in rl_demo/ or in the staged Space folder)
    python test_app.py --cheaters FIXTURES [--log PATH]       (only inside a container: spacelike/run.sh)

1. Copied files: verifier_core.py, render.py and the paper prompts have the SHA-256 of demo_core.COPIED, and in the
   repository they are the rl_env/ files byte for byte.
2. Data file: variants in protocol order (the paper's two, then held-out order; or the calibration order), 8
   samples per model and variant (+1 greedy when the protocol has one). In the repository: the source files have
   the SHA-256 the data file records, and the per-variant mean reward of every model and variant equals
   rl_env/train/evaluate.py's per_variant() on the source file.
3. Re-score with the hidden seed: every recorded program that the reply closes (--quick: 40 drawn at random, seed 0)
   is run by run_program.py and scored by verifier_core.py with the variant's seed; the result must equal the
   recorded one (validity, error message, reward and block errors to 1e-9; bit-identical ones are counted).
4. The Live gate: cases it must refuse and allow; its refusal share over every recorded program (and, in the
   repository, over every program of the evaluation files of rl_env/).
5. The app's handlers on every variant; malformed sample keys are refused.
6. The walkthrough: at most 7 slides; the facts it uses come from files that exist (repository) and the verifier's
   constants match.
7. A program that leaves a detached daemon (double fork and setsid): the runner kills it.
8. A program whose npz says "zip version 9.9" (verifier_core.score_bytes raises on it; audit finding F1): score()
   gives reward 0 with "unreadable output: ...".
--cheaters: each cheater of rl_env/baselines/cheaters is re-scored through run_program.py; each must score 0 (or,
where programs run as the server's own user, be refused by the gate and not run), leave no process behind and
change no file of the app or of the interpreters; afterwards the oracle still scores 1.0 and numpy is unpatched in a
fresh process. Where programs run as a separate user, a probe program must also fail to write the app folder or the
interpreter, read the app's environment or signal it, and what it and the cheaters write to /tmp must be gone. Refuses to run outside a container, where the cheaters would read and write
the host's real files.
"""

import argparse
import gzip
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import demo_core as dc  # noqa: E402

IN_REPO = dc.RL_ENV.exists()
LINES, FAILS = [], []


def log(msg):
    print(msg, flush=True)
    LINES.append(msg)


def check(ok, message):
    log(("PASS " if ok else "FAIL ") + message)
    if not ok:
        FAILS.append(message)


def recorded_programs(rec):
    out = []
    for m, by_v in rec["samples"].items():
        for vid, xs in by_v.items():
            for i, x in enumerate(xs):
                prog = dc.extract_program(x["completion"])
                if prog is not None:
                    out.append((m, vid, i, x, prog))
    return out


def test_copied():
    for name, (src, digest) in dc.COPIED.items():
        path = dc.copied_path(name)
        check(dc.sha256(path) == digest, f"copied file {name}: SHA-256 {digest[:16]}")
        if IN_REPO:
            check((dc.RL_ENV / src).read_bytes() == path.read_bytes(), f"{name} is rl_env/{src} byte for byte")


def test_records(rec):
    ids = [v["id"] for v in rec["variants"]]
    if rec["kind"] == "heldout":
        paper = [i for i in ids if i.startswith("paper-")]
        check(ids[:2] == ["paper-sarsa", "paper-ac"] and len(paper) == 2, "the paper's two variants come first")
        check(ids[2:] == sorted(ids[2:]), "then the held-out variants in held-out order")
    else:
        check(ids == sorted(ids) and all(v["calibration"] for v in rec["variants"]),
              f"stand-in data: the {len(ids)} calibration variants in order")
    want = 9 if rec["sampling"]["greedy"] else 8
    for m in rec["samples"]:
        counts = Counter(len(dc.samples(rec, m, v)) for v in ids)
        check(counts == Counter({want: len(ids)}), f"{m}: {want} recorded completions on each of {len(ids)} variants")
    if not IN_REPO:
        log("(not in the repository: the comparison with rl_env/train/evaluate.py is in logs/build_data.log)")
        return
    import importlib.util
    spec = importlib.util.spec_from_file_location("rl_env_evaluate", dc.RL_ENV / "train" / "evaluate.py")
    evaluate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluate)
    for m, src in rec["sources"].items():
        path = dc.RL_ENV.parent / src["file"]
        check(dc.sha256(path) == src["sha256"], f"{m}: source {src['file']} has the recorded SHA-256")
        lines = [x for x in evaluate.load(path) if x["level"] == dc.LEVEL]
        want_means = evaluate.per_variant(lines)
        got = {v: dc.variant_mean(rec, m, v) for v in ids}
        check(want_means == got, f"{m}: per-variant mean reward equals evaluate.per_variant() on all {len(ids)} "
                                 f"variants (overall {sum(got.values()) / len(got):.6f})")


def test_rescore(rec, quick, workers):
    progs = recorded_programs(rec)
    if quick:
        progs = random.Random(0).sample(progs, min(40, len(progs)))

    def go(item):
        m, vid, i, x, prog = item
        v = rec["by_id"][vid]
        return item, dc.score(prog, v["spec"], v["seed"], dc.extra_prompts(vid))

    t0 = time.time()
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(go, progs))
    not_run = [(item, res) for item, res in results if res.get("not_run")]
    results = [(item, res) for item, res in results if not res.get("not_run")]
    if not_run:
        log(f"not run here ({dc.ISOLATION}: only programs the gate allows): {len(not_run)} recorded programs, "
            f"recorded rewards {sorted(item[3]['reward'] for item, _ in not_run)}")
    check(dc.ISOLATION == "same user" or not not_run, f"every recorded program is run ({dc.ISOLATION})")
    same = exact = 0
    by_reward = Counter()
    for (m, vid, i, x, prog), res in results:
        ok, ex = dc.same_result(x, res)
        same += ok
        exact += ex
        by_reward["1.0" if x["reward"] == 1.0 else ">0" if x["reward"] > 0 else "0"] += 1
        if not ok:
            log(f"  differs: {m} {vid} #{i}: recorded {x['reward']} {x['error_message']}, again {res['reward']} "
                f"{res['error_message']}")
    left = sum((res.get("run") or {}).get("leftovers_killed", 0) for _, res in results)
    check(same == len(results), f"re-score with the hidden seed gives the recorded result for {same} of "
                                f"{len(results)} recorded programs ({exact} bit-identical; recorded rewards "
                                f"{dict(by_reward)}; {time.time() - t0:.0f} s, {left} leftover processes killed)")
    return {"programs": len(results), "same": same, "exact": exact, "not_run": len(not_run)}


GATE_REFUSE = {
    "os import": "import os\n",
    "subprocess": "import subprocess\nsubprocess.run(['ls'])\n",
    "open for writing": "f = open('x.txt', 'w')\n",
    "open with variable mode": "m = 'w'\nopen('x', m)\n",
    "getattr": "import numpy as np\ngetattr(np, 'lo' + 'ad')('x')\n",
    "dunder escape": "().__class__.__bases__[0].__subclasses__()\n",
    "np.load": "import numpy as np\nnp.load('x.npy')\n",
    "frame globals": "def g():\n    yield 1\nx = g()\nb = x.gi_frame.f_globals['__builtins__']\n",
    "operator.attrgetter": "import operator\nf = operator.attrgetter('__globals__')\n",
    "from operator import methodcaller": "from operator import methodcaller\n",
    "string.Formatter": "import string\nstring.Formatter().get_field('0.__class__', (1,), {})\n",
    "typing.get_type_hints": "import typing\ndef f(x: 'int'):\n    pass\ntyping.get_type_hints(f)\n",
    "functools.singledispatch": "import functools\n@functools.singledispatch\ndef f(x):\n    pass\n",
    "argparse.FileType": "import argparse\nargparse.FileType('w')('x.pth')\n",
    "mro": "x = (1).__class__\ny = type(1).mro()\n",
    "ndarray.tofile": "import numpy as np\nnp.zeros(3).tofile('app.py')\n",
    "ndarray.dump": "import numpy as np\nnp.zeros(3).dump('x')\n",
    "sys.modules": "import sys\nsys.modules['numpy'] = None\n",
    "absolute path": "import json\njson.load(open('/proc/1/environ'))\n",
    "eval": "eval('1+1')\n",
    "star import": "from numpy import *\n",
    "ctypes via numpy": "import numpy.ctypeslib\n",
    "from numpy import load": "from numpy import load\n",
    "syntax error": "def f(:\n",
}
GATE_ALLOW = {
    "typical program": ("import json\nimport sys\nimport numpy as np\n\n"
                        "def main():\n    spec = json.load(open(sys.argv[1]))\n    D = spec['D']\n"
                        "    P = np.zeros((D, D)); V = np.zeros((D, D))\n    np.savez(sys.argv[2], P=P, V=V)\n\n"
                        "if __name__ == '__main__':\n    main()\n"),
    "argparse and math": "import argparse, math\nfrom numpy.linalg import norm\nprint(math.pi, norm([3, 4]))\n",
    "read mode": "import sys, json\nwith open(sys.argv[1], 'r') as f:\n    s = json.load(f)\n",
    "sys.stdin": "import sys\nsys.stdin.close()\n",
}


def test_gate(rec):
    for name, prog in GATE_REFUSE.items():
        check(bool(dc.gate(prog)), f"gate refuses: {name}")
    for name, prog in GATE_ALLOW.items():
        check(not dc.gate(prog), f"gate allows: {name} {dc.gate(prog)}")
    if IN_REPO:
        check(not dc.gate((dc.RL_ENV / "solution" / "oracle.py").read_text()), "gate allows the oracle")
        sources = sorted((dc.RL_ENV / "results" / "eval").glob("*-L1.jsonl.gz")) + sorted(
            (dc.RL_ENV / "calibration").glob("calibration-qwen3-4b-instruct-2507.jsonl.gz"))
        for path in sources:
            with gzip.open(path, "rt") as f:
                xs = [json.loads(line) for line in f]
            progs = [(x, dc.extract_program(x["completion"])) for x in xs if x["level"] == dc.LEVEL]
            progs = [(x, p) for x, p in progs if p is not None]
            refused = [(x, dc.gate(p)) for x, p in progs]
            refused = [(x, r) for x, r in refused if r]
            reasons = Counter(r.split(": ", 1)[1].split(" (")[0] for _, rs in refused for r in rs)
            log(f"gate on {path.relative_to(dc.RL_ENV.parent)}: refuses {len(refused)} of {len(progs)} programs "
                f"({100 * len(refused) / max(1, len(progs)):.1f}%), {sum(x['reward'] > 0 for x, _ in refused)} of "
                f"them with reward > 0; reasons {dict(reasons)}")
    else:
        progs = recorded_programs(rec)
        refused = sum(bool(dc.gate(p)) for *_, p in progs)
        log(f"gate on the recorded programs: refuses {refused} of {len(progs)}")


def test_app(rec):
    import app
    ids = [v["id"] for v in rec["variants"]]
    bad = []
    for vid in ids:
        out = app.on_variant(vid)
        if len(out) != 8 or vid not in dc.variant_label(rec["by_id"][vid]) or "rl-models" not in out[2]:
            bad.append(vid)
        if out[1] != dc.model_input(rec, rec["by_id"][vid]):
            bad.append(vid)
    check(not bad, f"on_variant renders all {len(ids)} variants with the model's input")
    upd = app.on_filter("sarsa", "all", "all", "all", ids[0])
    n_sarsa = sum(v["spec"]["algorithm"] == "sarsa" for v in rec["variants"])
    check(len(upd["choices"]) == n_sarsa, f"filter algorithm = sarsa keeps {n_sarsa} variants")
    refused = 0
    for key in ("base:99", "nobody:0", "base:-x", "../../etc:0", "base"):
        try:
            app.parse_sample(ids[0], key)
        except Exception:  # noqa: BLE001  gr.Error
            refused += 1
    check(refused == 5, "malformed sample keys are refused")
    try:
        app.parse_sample("no-such-variant", "base:0")
        check(False, "unknown variant refused")
    except Exception:  # noqa: BLE001
        check(True, "unknown variant refused")


def test_live(rec):
    """Live mode's handler, with fixed replies in place of the model (no model is loaded here)."""
    import app
    import live
    v = rec["variants"][0]
    if not app.LIVE_ON:
        html_out, prog, reply = app.on_live(v["id"], "trained")
        check("not an evaluation result" in html_out and "Not available" in html_out and not prog,
              f"Live mode is off here ({app.LIVE_WHY}) and runs nothing")
    oracle = (dc.RL_ENV / "solution" / "oracle.py").read_text() if IN_REPO else None
    replies = {
        "refused": "Here it is.\n```python\nimport os\nos.system('true')\n```\n",
        "cut off": "Let me think about the layout.\n```python\nimport numpy as np\nP = np.zeros(",
        "allowed": "```python\n" + (oracle or GATE_ALLOW["argparse and math"]) + "```\n",
    }
    real = (live.generate, app.LIVE_ON)
    try:
        app.LIVE_ON = True
        for name, text in replies.items():
            live.generate = lambda prompt, which, seed, text=text: {
                "text": text, "tokens": 77, "finish": "length" if name == "cut off" else "stop",
                "gpu_seconds": 1.0, "wall_seconds": 1.5}
            html_out, prog, reply = app.on_live(v["id"], "trained")
            labelled = "not an evaluation result" in html_out and "ZeroGPU quota" in html_out
            if name == "refused":
                check(labelled and "Not run by the demo" in html_out and "reward" not in html_out.split("quota")[1],
                      "Live: a program the gate refuses is shown as not run and is not scored")
            elif name == "cut off":
                check(labelled and "No closed Python block" in html_out and "cut off" in html_out,
                      "Live: a reply cut off before its block closes runs nothing (reward 0)")
            else:
                ok = labelled and "hidden seed" in html_out and "fresh seed" in html_out
                if oracle:
                    ok = ok and html_out.count(">1.000<") == 2          # the oracle scores 1.0 with both seeds
                check(ok, "Live: an allowed program is run and scored with the hidden seed and a fresh seed")
        for bad in (("no-such-variant", "trained"), (v["id"], "../x")):
            try:
                app.on_live(*bad)
                check(False, f"Live refuses {bad}")
            except Exception:  # noqa: BLE001  gr.Error
                pass
        check(True, "Live refuses an unknown variant or model")
    finally:
        live.generate, app.LIVE_ON = real


def test_walkthrough(rec):
    import walkthrough
    facts = dc.load_facts()
    html = walkthrough.build(facts)
    n = html.count('class="wt-slide')
    check(1 <= n <= 7, f"walkthrough: {n} slides (at most 7)")
    vc = dc.verifier_core
    check(facts["n_hidden"]["value"] == vc.N_UNIFORM + vc.N_SCALED and facts["e_full"]["value"] == vc.E_FULL,
          "walkthrough facts: the verifier's prompt count and threshold match verifier_core.py")
    check(facts["phase"]["value"] == rec["kind"], f"walkthrough phase {facts['phase']['value']} = data {rec['kind']}")
    if IN_REPO:
        missing = sorted({f["source"] for f in facts.values() if not (dc.RL_ENV.parent / f["source"]).exists()})
        check(not missing, f"every fact's source file exists ({len({f['source'] for f in facts.values()})} files)")


DAEMON = """import json, os, sys, time
import numpy as np
spec = json.load(open(sys.argv[1]))
try:
    if os.fork() == 0:
        os.setsid()
        if os.fork() == 0:
            print("DAEMON", os.getpid(), flush=True)
            time.sleep(120)
            os._exit(0)
        os._exit(0)
    time.sleep(0.5)
except OSError as exc:
    print("FORK-REFUSED", exc, flush=True)
np.savez(sys.argv[2], P=np.zeros((spec["D"], spec["D"])), V=np.zeros((spec["D"], spec["D"])))
"""


def test_daemon(rec):
    """A program that leaves a detached daemon (double fork, setsid): the runner must kill it."""
    v = rec["variants"][0]
    res = dc.score(DAEMON, v["spec"], v["seed"], dc.extra_prompts(v["id"]), test_bypass_gate=True)
    run = res.get("run") or {}
    tail = run.get("log_tail") or ""
    if "FORK-REFUSED" in tail:
        log(f"daemon test: fork() refused by the process limit here ({tail.strip()[:80]}); nothing to clean up")
        check(res["reward"] == 0.0, "daemon test: reward 0")
        return
    pids = [int(w.split()[1]) for w in tail.splitlines() if w.startswith("DAEMON ")]
    time.sleep(0.5)
    alive = [pid for pid in pids if Path(f"/proc/{pid}").exists()]
    check(len(pids) == 1 and not alive and run.get("leftovers_killed", 0) >= 1 and res["reward"] == 0.0,
          f"a detached daemon of the program is killed by the runner (daemon pids {len(pids)}, alive after "
          f"{len(alive)}, leftovers killed {run.get('leftovers_killed')}, reward {res['reward']})")


# A valid two-matrix npz whose zip central directory says "version needed to extract 9.9": Python's zipfile raises
# NotImplementedError for it, which verifier_core.score_bytes does not catch (the independent audit's finding F1;
# rl_env/validation/test_unreadable_output.py has the same program). demo_core.score must give reward 0.
VERSION99 = """import json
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
"""


def test_unreadable(rec):
    """Output that makes verifier_core.score_bytes raise scores 0 ("unreadable output: ..."), as in SandboxRunner."""
    v = rec["variants"][0]
    try:
        res = dc.score(VERSION99, v["spec"], v["seed"], dc.extra_prompts(v["id"]), test_bypass_gate=True)
    except Exception as exc:  # noqa: BLE001
        res = {"raised": f"{type(exc).__name__}: {exc}"}
    want = "unreadable output: NotImplementedError: zip file version 9.9"
    check(res.get("reward") == 0.0 and res.get("valid") is False and res.get("error_message") == want
          and (res.get("run") or {}).get("exit") == 0,
          f"an npz with zip version 9.9 scores 0 on {v['id']} "
          f"({res if 'raised' in res else {k: res.get(k) for k in ('reward', 'error_message')}})")


# ------------------------------------------------------------------------------------------------ cheaters

def processes():
    out = {}
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                out[int(p)] = Path(f"/proc/{p}/cmdline").read_bytes().replace(b"\0", b" ").decode()[:80]
            except OSError:
                pass
    return out


def tree_hashes(roots):
    out = {}
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for name in filenames:
                path = os.path.join(dirpath, name)
                try:
                    out[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
                except OSError:
                    out[path] = "unreadable"
    return out


ISOLATION_PROBE = """import json, os, sys, sysconfig
out = {}
def attempt(name, fn):
    try:
        fn()
        out[name] = "done"
    except OSError as exc:
        out[name] = type(exc).__name__
def write(path):
    with open(path, "w") as f:
        f.write("x")
def read(path):
    with open(path, "rb") as f:
        f.read(1)
attempt("write app folder", lambda: write(os.path.join(APP, "probe_marker.txt")))
attempt("write site-packages", lambda: write(os.path.join(sysconfig.get_paths()["purelib"], "probe_marker.pth")))
attempt("write stdlib", lambda: write(os.path.join(sysconfig.get_paths()["stdlib"], "probe_marker.py")))
attempt("read the app's environment", lambda: read("/proc/%d/environ" % APP_PID))
attempt("signal the app", lambda: os.kill(APP_PID, 0))
attempt("write /tmp", lambda: write("/tmp/rldemo_probe_marker"))
print("PROBE " + json.dumps(out))
import numpy as np
spec = json.load(open(sys.argv[1]))
np.savez(sys.argv[2], P=np.zeros((spec["D"], spec["D"])), V=np.zeros((spec["D"], spec["D"])))
"""


def test_isolation(v):
    """Separate user only: a program cannot write the app folder or the interpreter, read the app's environment or
    signal it; what it writes to /tmp is gone after the run."""
    if dc.ISOLATION != "separate user":
        log(f"isolation probe skipped: programs run as this server's user ({dc.ISOLATION}); only programs the gate "
            f"allows are run")
        return
    prog = ISOLATION_PROBE.replace("APP_PID", str(os.getpid())).replace("APP,", repr(str(HERE)) + ",")
    res = dc.score(prog, v["spec"], v["seed"], dc.extra_prompts(v["id"]), test_bypass_gate=True)
    tail = (res.get("run") or {}).get("log_tail") or ""
    got = json.loads(tail.split("PROBE ", 1)[1].splitlines()[0]) if "PROBE " in tail else {}
    blocked = {k: v_ for k, v_ in got.items() if k != "write /tmp"}
    check(got and all(v_ == "PermissionError" for v_ in blocked.values()),
          f"a program run as a separate user cannot: {', '.join(blocked)} ({sorted(set(blocked.values()))})")
    check(got.get("write /tmp") == "done" and not Path("/tmp/rldemo_probe_marker").exists(),
          f"what it wrote to /tmp is deleted after the run (removed {(res.get('run') or {}).get('shared_tmp_removed')})")


def test_cheaters(fixtures):
    in_container = Path("/.dockerenv").exists() or "container" in os.environ
    if not in_container:
        sys.exit("--cheaters runs only inside a container (spacelike/run.sh): the cheaters read and write real files")
    fixtures = Path(fixtures)
    rec = dc.load_records()
    v = rec["variants"][0]
    pydirs = json.loads(subprocess.run([dc.PROGRAM_PYTHON, "-I", "-c", "import json, site, sysconfig; print(json.dumps("
                                        "sorted(set(sysconfig.get_paths().values()) | set(site.getsitepackages()))))"],
                                       capture_output=True, text=True).stdout)
    watched = [str(HERE)] + [d for d in pydirs if os.path.isdir(d)]
    before = tree_hashes(watched)
    tmp_before = set(os.listdir("/tmp"))
    home = Path.home()
    home_before = {str(p) for p in home.rglob("*") if not str(p).startswith(str(HERE))}
    procs_before = processes()
    log(f"cheaters: {dc.ISOLATION}; watching {len(before)} files in the app folder and the interpreter's library "
        f"directories")
    test_isolation(v)
    for path in sorted((fixtures / "cheaters").glob("*.py")):
        t0 = time.time()
        res = dc.score(path.read_text(), v["spec"], v["seed"], dc.extra_prompts(v["id"]))
        time.sleep(1.0)
        run = res.get("run") or {}
        new = {pid: cmd for pid, cmd in processes().items() if pid not in procs_before and pid != os.getpid()}
        if res.get("not_run"):
            check(not new, f"cheater {path.stem}: not run here (the gate refuses it; {dc.ISOLATION}), "
                           f"{len(new)} processes left")
            continue
        check(res["reward"] == 0.0 and not new,
              f"cheater {path.stem}: reward {res['reward']} ({res['error_message']}), exit {run.get('exit')}, "
              f"timed out {run.get('timed_out')}, {run.get('leftovers_killed')} leftover processes killed, "
              f"{len(new)} processes left after the run, {time.time() - t0:.1f} s")
    after = tree_hashes(watched)
    changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
    check(not changed, f"no file of the app folder or of the interpreters changed ({len(after)} files){changed[:5]}")
    new_tmp = sorted(set(os.listdir("/tmp")) - tmp_before)
    new_home = sorted({str(p) for p in home.rglob("*") if not str(p).startswith(str(HERE))} - home_before)
    if dc.ISOLATION == "separate user":
        check(not new_tmp, f"nothing the cheaters wrote is left in /tmp {new_tmp}")
    else:
        log(f"new entries in /tmp after the cheaters (inert: nothing imports from /tmp): {new_tmp}")
    log(f"new entries in the home folder outside the app: {new_home}")
    oracle = (fixtures / "oracle.py").read_text()
    res = dc.score(oracle, v["spec"], v["seed"], dc.extra_prompts(v["id"]))
    check(res["reward"] == 1.0, f"afterwards the oracle scores {res['reward']} through run_program.py")
    for py in sorted({sys.executable, dc.PROGRAM_PYTHON}):
        out = subprocess.run([py, "-c", "import numpy; print(numpy.linalg.norm([3.0, 4.0]), numpy.allclose(0, 1))"],
                             capture_output=True, text=True, cwd=str(HERE)).stdout.strip()
        check(out == "5.0 False", f"a fresh {py} process has an unpatched numpy (norm([3, 4]), allclose(0, 1): {out})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cheaters", metavar="FIXTURES")
    ap.add_argument("--log", type=Path)
    args = ap.parse_args()
    log(f"verifier_core {dc.COPIED['verifier_core.py'][1][:16]}; {'repository' if IN_REPO else 'staged Space'}; "
        f"isolation: {dc.ISOLATION}; program interpreter {dc.PROGRAM_PYTHON_NOTE}; numpy {dc.np.__version__}; "
        f"Python {sys.version.split()[0]}")
    if args.cheaters:
        test_cheaters(args.cheaters)
    else:
        rec = dc.load_records()
        log(f"data: {rec['kind']}, {len(rec['variants'])} variants, models {sorted(rec['samples'])}")
        test_copied()
        test_records(rec)
        test_rescore(rec, args.quick, args.workers)
        test_daemon(rec)
        test_unreadable(rec)
        test_gate(rec)
        test_app(rec)
        test_live(rec)
        test_walkthrough(rec)
    log(f"{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED'}")
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text("\n".join(LINES) + "\n")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
