"""Core of the demo Space for the 2605.05755 construction environment (no Gradio here; app.py, build_data.py and
test_app.py import it).

  - the recorded data (records/recorded.json.gz, written by build_data.py) and the variant filters;
  - the instruction of a variant, exactly as the model saw it (render.py, copied from rl_env/);
  - extract_program(), the rule that turns a completion into a program (as in training);
  - run_program(): one program in a subprocess with the GRPO sandbox's limits (run_program.py; a Space has no Docker);
  - score(): the reward of a program, by the same steps as rl_env/sandbox/runner.py SandboxRunner.score, with
    verifier_core.py (copied from rl_env/, SHA-256 checked when this module is imported);
  - gate(): the static check in front of Live-mode programs.

Files copied byte for byte from rl_env/ (the staged Space holds them in its own folder; in the repository this module
reads them from rl_env/). Their SHA-256 must equal COPIED, or this module refuses to load.
"""

import ast
import base64
import gzip
import hashlib
import importlib.util
import json
import math
import os
import queue
import re
import secrets
import subprocess
import sys
import sysconfig
from pathlib import Path

HERE = Path(__file__).resolve().parent
RL_ENV = HERE.parent / "rl_env"          # only in the repository
LEVEL = "L1"                              # the pre-registered primary protocol (rl_env/README.md, step 4)
RECORDS = HERE / "records" / "recorded.json.gz"
FACTS = HERE / "records" / "facts.json"

# name in the Space: (path under rl_env/, SHA-256). verifier_core.py, render.py and paper_prompts/ as of commit
# 55115a5 (rl_env: construction environment built and validated); verifier_core.py is the file of every result in
# rl_env/README.md ("debfe8ddc4394543...").
COPIED = {
    "verifier_core.py": ("core/verifier_core.py",
                         "debfe8ddc43945433528c5ba1b87ecb1cd14434c0332523a64b3dde35fd71fba"),
    "render.py": ("variants/render.py",
                  "7520201cf125ff6acd2f2acab9b10c47c8cfe1ba031f69e36f1d0c3d4aea3a04"),
    "paper_prompts/paper-sarsa.npy": ("variants/paper_prompts/paper-sarsa.npy",
                                      "1a9b6c3e8cb66f44e101f6fbcf2021446c823f09d51ac908ee99c99a75e7d5f6"),
    "paper_prompts/paper-ac.npy": ("variants/paper_prompts/paper-ac.npy",
                                   "7be2b895d42583cf7d33a2b56cbab9f32b89471be427988e88d8d7ac88f8f9c0"),
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def copied_path(name):
    """The Space's copy of a file from rl_env/ (or, in the repository, the original), after its SHA-256 check."""
    src, digest = COPIED[name]
    path = HERE / name if (HERE / name).exists() else RL_ENV / src
    got = sha256(path)
    if got != digest:
        raise RuntimeError(f"{name}: SHA-256 {got} is not the rl_env file's {digest}")
    return path


def _import(name):
    path = copied_path(name)
    spec = importlib.util.spec_from_file_location(name[:-3], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verifier_core = _import("verifier_core.py")
render = _import("render.py")
np = verifier_core.np


# ----------------------------------------------------------------------------------------------- recorded data

def load_records(path=RECORDS):
    with gzip.open(path, "rt") as f:
        rec = json.load(f)
    rec["by_id"] = {v["id"]: v for v in rec["variants"]}
    return rec


def load_facts(path=FACTS):
    return json.loads(Path(path).read_text())


def has_aux(spec):
    return any(b["name"] == "aux" for b in spec["blocks"])


FILTERS = {   # filter name: (function of the spec, its values in display order)
    "algorithm": (lambda s: s["algorithm"], ("sarsa", "actor-critic")),
    "normalization": (lambda s: s["normalization"], ("mean", "sum")),
    "next features": (lambda s: s["next_features"], ("discounted", "raw")),
    "aux": (lambda s: "with aux" if has_aux(s) else "no aux", ("no aux", "with aux")),
}
ALL = "all"


def filter_variants(rec, **chosen):
    """Variant ids in the file's order (the paper's two, then held-out order) that match every chosen filter value."""
    keep = []
    for v in rec["variants"]:
        ok = True
        for name, value in chosen.items():
            fn, _ = FILTERS[name.replace("_", " ")]
            if value not in (None, ALL) and fn(v["spec"]) != value:
                ok = False
        if ok:
            keep.append(v["id"])
    return keep


def variant_label(v):
    s = v["spec"]
    algo = "SARSA" if s["algorithm"] == "sarsa" else "actor-critic"
    dims = f"d {s['d']}" + (f", m {s['m']}" if s["m"] else "")
    nf = s["next_features"] + ("" if s["next_features"] == "discounted" else f" γ {s['gamma']}")
    aux = ", aux" if has_aux(s) else ""
    tag = " (the paper's setting)" if v["id"].startswith("paper-") else ""
    return f"{v['id']}{tag} · {algo}, {dims}, n {s['n']}, {s['normalization']}, {nf}{aux}"


def instruction(v):
    """The user message of the variant, exactly as rl_env/train/models.py builds it (GRPO mode, level L1)."""
    return render.render(v["spec"], LEVEL, "grpo", paper_prompts=v["id"].startswith("paper-"))


def model_input(rec, v):
    """The text the model was given: the user message inside the model's chat template (prefix and suffix were
    taken from the pinned tokenizer by build_data.py)."""
    prefix, suffix = rec["chat_template"]["prefix"], rec["chat_template"]["suffix"]
    return prefix + instruction(v) + suffix


def samples(rec, model, vid):
    """The recorded completions of one model on one variant: the 8 samples, then the greedy one (if recorded)."""
    return rec["samples"].get(model, {}).get(vid, [])


def variant_mean(rec, model, vid):
    """Mean reward over the 8 temperature-1 samples (the per-variant value of rl_env/train/evaluate.py)."""
    rs = [x["reward"] for x in samples(rec, model, vid) if not x["greedy"]]
    return float(np.mean(rs)) if rs else None


def extra_prompts(vid):
    """The paper variants' 32 prompts from the authors' generator (rl_env/validation/validate_sandbox.py)."""
    if vid.startswith("paper-"):
        return np.load(copied_path(f"paper_prompts/{vid}.npy"), allow_pickle=False)
    return None


# ----------------------------------------------------------------------------------------------- the program

# From rl_env/sandbox/runner.py (commit 55115a5): the last ```python fenced block (or the last ``` block if none is
# marked python); no block gives reward 0.
FENCE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.S)


def extract_program(completion):
    blocks = FENCE.findall(completion)
    if not blocks:
        return None
    python = [body for lang, body in blocks if lang.lower() in ("python", "py", "python3")]
    return (python or [body for _, body in blocks])[-1]


RUN_PROGRAM = HERE / "run_program.py"
HOST_TIMEOUT = 75          # the whole run_program.py process (program limit 30 s, then clean-up)
RESULT_TAG = b"RLDEMO-RESULT "


def _site_dirs(python):
    out = subprocess.run([python, "-I", "-c", "import json, site, sysconfig; print(json.dumps("
                          "[sysconfig.get_paths()['purelib'], sysconfig.get_paths()['stdlib']] + site.getsitepackages()))"],
                         capture_output=True, text=True, timeout=30)
    return json.loads(out.stdout) if out.returncode == 0 else None


SANDBOX_UID_BASE, SANDBOX_SLOTS = 61000, 16     # programs run as uid 61000 + slot (no /etc/passwd entry needed)
PROBE_UID = SANDBOX_UID_BASE + SANDBOX_SLOTS
_SLOTS = queue.Queue()
for _n in range(SANDBOX_SLOTS):
    _SLOTS.put(_n)
# Run as the sandbox uid: which of the interpreter's and the app's folders can it write, and can it read this
# process's environment (argv: this process's pid, then the app's folders)?
_PROBE = """import json, os, site, sys, sysconfig
p = sysconfig.get_paths()
dirs = sorted(set([p["stdlib"], p["purelib"], p["platlib"], os.path.dirname(sys.executable)]
                  + site.getsitepackages() + sys.argv[2:]))
writable = [d for d in dirs if os.path.exists(d) and os.access(d, os.W_OK)]
try:
    with open("/proc/%s/environ" % sys.argv[1], "rb") as f:
        f.read(1)
    environ = True
except OSError:
    environ = False
print(json.dumps({"writable": writable, "environ": environ}))
"""


def _probe_separate_user(python):
    """(ok, detail): whether programs run as an unprivileged uid are kept out of the interpreter, the app and its
    environment. Needs this process to be root (setuid); any failure means no."""
    try:
        out = subprocess.run([python, "-I", "-S", "-c", _PROBE, str(os.getpid()), str(HERE), str(HERE / "records")],
                             user=PROBE_UID, group=PROBE_UID, extra_groups=[], cwd="/", capture_output=True,
                             text=True, timeout=30, env={"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"})
        res = json.loads(out.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return False, f"cannot start a program as uid {PROBE_UID} ({type(exc).__name__})"
    if res["writable"] or res["environ"]:
        return False, f"uid {PROBE_UID} can write {res['writable']} or read the app's environment ({res['environ']})"
    return True, "it cannot write the interpreter's or the app's folders or read the app's environment"


def program_python():
    """The interpreter that runs the programs and how they are kept apart from the app.

    Returns (path, isolation, note). isolation is "separate user" when this process is root and a program run as an
    unprivileged uid cannot write the interpreter's or the app's folders or read the app's environment (then every
    program runs, Live mode included); "same user" otherwise (then only programs the Live gate allows, or that do not
    parse, are run, and Live mode stays off). Among same-user interpreters, one whose library and site directories
    the app's user cannot write comes first (in a local venv the system Python). path None: no interpreter of this
    Python version at all."""
    want = f"{sys.version_info[0]}.{sys.version_info[1]}"
    candidates = [os.environ.get("RLDEMO_PROGRAM_PYTHON"), sys.executable, f"/usr/local/bin/python{want}",
                  f"/usr/bin/python{want}", "/usr/local/bin/python3", "/usr/bin/python3"]
    usable = []
    for cand in candidates:
        if not cand or not os.path.exists(cand) or any(os.path.realpath(cand) == os.path.realpath(u) for u, _ in usable):
            continue
        try:
            ver = subprocess.run([cand, "-I", "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
                                 capture_output=True, text=True, timeout=30).stdout.strip()
            dirs = _site_dirs(cand)
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            continue
        if ver != want or dirs is None:
            continue
        usable.append((cand, [d for d in dirs if os.path.exists(d) and os.access(d, os.W_OK)]))
    if not usable:
        return None, None, f"no Python {want} on this server"
    why_not = "this server does not run as root, so programs run as its own user"
    if os.geteuid() == 0:
        for cand, _ in usable:
            ok, detail = _probe_separate_user(cand)
            if ok:
                return (os.path.realpath(cand), "separate user",
                        f"{cand} (Python {want}), run as an unprivileged uid of its own: {detail}")
            why_not = detail
    cand, writable = sorted(usable, key=lambda u: bool(u[1]))[0]
    return (os.path.realpath(cand), "same user",
            f"{cand} (Python {want}; its library directories are {'writable' if writable else 'read-only'} for this "
            f"server's user), run as this server's own user ({why_not}): only programs the Live gate allows are run")


PROGRAM_PYTHON, ISOLATION, PROGRAM_PYTHON_NOTE = program_python()


def not_run_reason(program):
    """Why the demo does not run a program here (None: it runs). Same user: only programs the gate allows, or that
    do not parse (a file that does not compile runs no statement), are run."""
    if ISOLATION == "separate user":
        return None
    reasons = gate(program)
    if not reasons or all(": does not parse" in r for r in reasons):
        return None
    return ("not run by the demo: this server runs programs as its own user, so it runs only programs the Live gate "
            "allows (" + "; ".join(reasons[:3]) + ")")


def run_program(program, spec, *, test_bypass_gate=False):
    """Run one program on one spec; dict(exit, seconds, timed_out, log_tail, data (bytes or None), error), or
    dict(not_run=True, error) when this server does not run it (not_run_reason). test_bypass_gate is for
    test_app.py's own harmless programs only; the app never sets it."""
    if PROGRAM_PYTHON is None:
        return dict(error="this server has no interpreter for programs", data=None, not_run=True)
    why = None if test_bypass_gate else not_run_reason(program)
    if why:
        return dict(error=why, data=None, not_run=True)
    slot = _SLOTS.get() if ISOLATION == "separate user" else None
    try:
        payload = json.dumps({"program": program, "spec": spec, "python": PROGRAM_PYTHON,
                              "uid": None if slot is None else SANDBOX_UID_BASE + slot}).encode()
        proc = subprocess.run([sys.executable, "-I", str(RUN_PROGRAM)], input=payload, capture_output=True,
                              timeout=HOST_TIMEOUT, start_new_session=True)
    except subprocess.TimeoutExpired:
        return dict(error="the runner timed out", data=None)
    finally:
        if slot is not None:
            _SLOTS.put(slot)
    lines = [raw for raw in proc.stdout.splitlines() if raw.startswith(RESULT_TAG)]
    if len(lines) != 1:   # run_program.py prints exactly one; anything else counts as no output
        return dict(error=f"{len(lines)} result lines (runner exit {proc.returncode}): "
                          f"{proc.stderr.decode('utf-8', 'replace')[-300:]}", data=None)
    try:
        result = json.loads(lines[0][len(RESULT_TAG):])
        data = base64.b64decode(result.pop("npz_b64"), validate=True) if result.get("npz_b64") else None
    except Exception as exc:  # noqa: BLE001  a malformed line counts as no output
        return dict(error=f"unreadable result line ({type(exc).__name__})", data=None)
    result.update(data=data, error=result.pop("file_error", None))
    return result


def score(program, spec, seed, extra=None, *, test_bypass_gate=False):
    """Reward of one program on one variant, by the steps of rl_env/sandbox/runner.py SandboxRunner.score
    (including its catch: output that makes verifier_core.score_bytes raise scores 0, "unreadable output: ...").
    A program this server does not run gets not_run=True and no reward of its own (reward 0.0 is a placeholder)."""
    if program is None:
        return dict(valid=False, reward=0.0, blocks=None, error_message="no program", run=None)
    run = run_program(program, spec, test_bypass_gate=test_bypass_gate)
    if run.get("not_run"):
        return dict(valid=False, reward=0.0, blocks=None, error_message=run["error"], run=run, not_run=True)
    data = run.pop("data")
    if data is None:
        return dict(valid=False, reward=0.0, blocks=None, error_message=run.get("error") or "no output", run=run)
    if run.get("exit") != 0:   # as the Harbor verifier: a non-zero exit scores 0, whatever was written
        return dict(valid=False, reward=0.0, blocks=None,
                    error_message=f"the program exited with status {run.get('exit')}", run=run)
    try:
        result = verifier_core.score_bytes(spec, data, seed, extra)
    except Exception as exc:  # noqa: BLE001  any unreadable output scores 0, as in SandboxRunner.score (audit F1)
        return dict(valid=False, reward=0.0, blocks=None,
                    error_message=f"unreadable output: {type(exc).__name__}: {exc}", run=run)
    result["run"] = run
    return result


def fresh_seed():
    return secrets.randbits(63)


def block_errors(result):
    """{block: error} of a score() result or a recorded row ({} if invalid)."""
    blocks = result.get("blocks") or {}
    return {b: (v["error"] if isinstance(v, dict) else v) for b, v in blocks.items()}


def same_result(recorded, again, tol=1e-9):
    """Whether a re-score gives the recorded result: same validity and error message, reward and each block error
    equal to within tol (relative for errors). Returns (same, exact) where exact means bit-identical."""
    if bool(recorded["valid"]) != bool(again["valid"]):
        return False, False
    if not recorded["valid"]:
        same = (recorded.get("error_message") or recorded.get("error")) == again.get("error_message")
        return same, same
    ra, rb = recorded["reward"], again["reward"]
    ea, eb = block_errors(recorded), block_errors(again)
    if set(ea) != set(eb):
        return False, False
    exact = ra == rb and all(ea[b] == eb[b] for b in ea)
    close = abs(ra - rb) <= tol and all(
        (ea[b] == eb[b]) or (math.isfinite(ea[b]) and math.isfinite(eb[b])
                             and abs(ea[b] - eb[b]) <= tol * max(1.0, abs(ea[b]))) for b in ea)
    return close, exact


# ----------------------------------------------------------------------------------------------- the Live gate

GATE_MODULES = {"numpy", "numpy.linalg", "numpy.random", "json", "sys", "math", "cmath", "argparse", "itertools",
                "functools", "collections", "typing", "operator", "copy", "fractions", "decimal", "string", "re",
                "dataclasses", "enum"}
GATE_NAMES = {"eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr", "globals", "locals", "vars",
              "breakpoint", "input", "help", "memoryview", "__builtins__", "__loader__", "__spec__"}
GATE_DUNDER_OK = {"__name__", "__file__", "__init__"}
SYS_ATTRS = {"argv", "exit", "stdin", "stdout", "stderr", "float_info", "maxsize", "version_info"}
JSON_ATTRS = {"load", "loads", "dump", "dumps", "JSONDecodeError"}
# Attribute names refused on anything but the json module: file and memory access of numpy and ndarray, pickling
# to a path, the C interfaces, and sys's interpreter internals.
# Also: dynamic attribute access and evaluation without the refused names (operator.attrgetter/methodcaller,
# string.Formatter's get_field, typing.get_type_hints and functools.singledispatch, which evaluate string
# annotations), argparse.FileType (opens files for writing), and frame, code and traceback objects.
DENY_ATTRS = {"tofile", "dump", "fromfile", "memmap", "ctypes", "ctypeslib", "savetxt", "loadtxt", "genfromtxt",
              "fromregex", "load", "f2py", "DataSource", "lib", "testing", "system", "popen", "modules",
              "open_memmap", "attrgetter", "methodcaller", "Formatter", "get_type_hints", "singledispatch",
              "singledispatchmethod", "FileType", "f_globals", "f_locals", "f_builtins", "f_back", "f_code",
              "f_trace", "mro"}
DENY_PREFIXES = ("gi_", "cr_", "ag_", "tb_", "co_")
READ_MODES = {"r", "rt", "rb", "tr", "br"}


def gate(program):
    """Static check of a Live-mode program. Returns a list of reasons to refuse it (empty: it may run).

    Allowed: imports of GATE_MODULES only (numpy and pure-computation standard modules), open() for reading only,
    numpy's save/savez for the output; refused: the names in GATE_NAMES, attributes beginning with an underscore
    (other than GATE_DUNDER_OK), the attributes in DENY_ATTRS, sys attributes other than SYS_ATTRS, star imports and
    absolute paths in string constants. A program the gate refuses is not run by the demo in Live mode, nor, on a
    server that runs programs as its own user, in Recorded mode."""
    try:
        tree = ast.parse(program)
    except SyntaxError as exc:
        return [f"line {exc.lineno}: does not parse ({exc.msg})"]
    reasons = {}            # (line, reason) -> None, in the order found
    modules = {}            # local name -> module it is bound to
    calls_func = set()      # ids of Name nodes that are the function of a call

    def refuse(node, why):
        reasons[(getattr(node, "lineno", 0), why)] = None

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            calls_func.add(id(node.func))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name not in GATE_MODULES:
                    refuse(node, f"imports {a.name}")
                modules[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level or mod not in GATE_MODULES:
                refuse(node, f"imports from {mod or '.'}")
            for a in node.names:
                if a.name == "*":
                    refuse(node, f"star import from {mod}")
                elif f"{mod}.{a.name}" in GATE_MODULES:
                    modules[a.asname or a.name] = f"{mod}.{a.name}"
                elif mod == "sys" and a.name not in SYS_ATTRS:
                    refuse(node, f"imports sys.{a.name}")
                elif (a.name in DENY_ATTRS and mod != "json") or a.name.startswith(("_",) + DENY_PREFIXES):
                    refuse(node, f"imports {mod}.{a.name}")
        elif isinstance(node, ast.Name):
            if node.id in GATE_NAMES:
                refuse(node, f"uses {node.id}")
            elif node.id.startswith("__") and node.id not in GATE_DUNDER_OK:
                refuse(node, f"uses {node.id}")
            elif node.id == "open" and id(node) not in calls_func:
                refuse(node, "uses open other than in a call")
        elif isinstance(node, ast.Attribute):
            base = modules.get(node.value.id) if isinstance(node.value, ast.Name) else None
            if node.attr.startswith("_") and node.attr not in GATE_DUNDER_OK:
                refuse(node, f"uses attribute {node.attr}")
            elif base == "sys" and node.attr not in SYS_ATTRS:
                refuse(node, f"uses sys.{node.attr}")
            elif node.attr in DENY_ATTRS and not (base == "json" and node.attr in JSON_ATTRS):
                refuse(node, f"uses .{node.attr}")
            elif node.attr.startswith(DENY_PREFIXES):
                refuse(node, f"uses .{node.attr}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open":
            mode = node.args[1] if len(node.args) > 1 else next((k.value for k in node.keywords if k.arg == "mode"),
                                                                 None)
            if mode is not None and not (isinstance(mode, ast.Constant) and mode.value in READ_MODES):
                refuse(node, "opens a file for writing (or with a mode that is not a constant)")
            if any(k.arg in ("opener", "closefd") for k in node.keywords):
                refuse(node, "open() with opener or closefd")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.startswith(("/", "~")) and len(node.value) > 1 and not node.value.startswith("//"):
                refuse(node, f"absolute path {node.value[:40]!r}")
    return [f"line {line}: {why}" for line, why in sorted(reasons)]


# ----------------------------------------------------------------------------------------------- checks

def self_check():
    """What the app reports at start: the copied files' SHA-256 and the program interpreter."""
    return {"verifier_core_sha256": sha256(copied_path("verifier_core.py")),
            "render_sha256": sha256(copied_path("render.py")),
            "program_python": PROGRAM_PYTHON_NOTE,
            "isolation": ISOLATION,
            "server_is_root": os.geteuid() == 0,
            "numpy": np.__version__,
            "purelib_writable": os.access(sysconfig.get_paths()["purelib"], os.W_OK)}
