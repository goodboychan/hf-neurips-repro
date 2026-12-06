"""Local tests of scripts/check_rerun.py and of its call at the end of falsify.sh (no Modal, no network).

Cases: the committed report, the client 1.7.0 rerun's report and its full Modal console output give PASS; a copy
with one value changed gives DIFF; a copy with one value moved by 0.001 (one unit in the last printed digit) gives
PASS; a changed decision word, other settings and a truncated report give DIFF or an error; a reference that is not
the committed report is refused. Then falsify.sh runs end to end in a temporary copy of the files it needs, with a
stand-in `modal` command on PATH that prints a recorded console output and, as `quick` does, rewrites
results/modal/quick_cpu2_report.md: once with the recorded rerun (PASS, exit 0) and once with a changed value
(DIFF, exit 1). Standard library only; output in logs/check_rerun_test.log.

Usage (from the paper folder): python3 scripts/test_check_rerun.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent
CHECK = PAPER / "scripts/check_rerun.py"
REF = PAPER / "results/modal/quick_cpu2_report.md"
RERUN = PAPER / "results/modal/quick_cpu2_modal170_report.md"
CONSOLE = PAPER / "logs/modal/console/quick_m170_console.log"


def run_check(fresh, reference=REF):
    p = subprocess.run([sys.executable, str(CHECK), str(fresh), "--reference", str(reference)],
                       capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


def edited(tmp, name, old, new):
    text = REF.read_text()
    assert text.count(old) == 1, (name, old)
    p = Path(tmp) / name
    p.write_text(text.replace(old, new))
    return p


def main():
    results = []
    tmp = tempfile.mkdtemp()

    def case(name, path, want_code, want_prefix, reference=REF):
        code, out = run_check(path, reference)
        ok = code == want_code and out.startswith(want_prefix)
        results.append(ok)
        print(f"{'ok  ' if ok else 'FAIL'} {name}: exit {code} (expected {want_code})\n     {out}")

    case("committed report", REF, 0, "PASS:")
    case("client 1.7.0 rerun report (results/modal/quick_cpu2_modal170_report.md)", RERUN, 0, "PASS:")
    case("client 1.7.0 rerun, full Modal console output (logs/modal/console/quick_m170_console.log)",
         CONSOLE, 0, "PASS:")
    case("one value changed: step 400 gap +0.036 -> +0.046",
         edited(tmp, "gap400.md", "| +0.036 | [-0.013", "| +0.046 | [-0.013"), 1, "DIFF:")
    case("one value changed: step 1000 backprop mean 0.546 -> 0.556",
         edited(tmp, "bp1000.md", "| 1000 | 10 | 0.546", "| 1000 | 10 | 0.556"), 1, "DIFF:")
    case("one value moved by 0.001, the last printed digit (step 800 bootstrap bound -0.057 -> -0.058)",
         edited(tmp, "last_digit.md", "[-0.057, +0.057]", "[-0.058, +0.057]"), 0, "PASS:")
    case("decision word changed at step 600 (NOT higher -> higher)",
         edited(tmp, "word.md", "combined SEM 0.029 -> NOT higher", "combined SEM 0.029 -> higher"), 1, "DIFF:")
    case("other settings (SG lr 1e-5 in the title)",
         edited(tmp, "lr.md", "(SG lr 3e-5)", "(SG lr 1e-5)"), 1, "DIFF:")
    trunc = Path(tmp) / "truncated.md"
    trunc.write_text("\n".join(REF.read_text().splitlines()[:6]) + "\n")
    case("report cut off before the claim's rule (a failed run)", trunc, 2, "ERROR:")
    case("reference that is not the committed report", REF, 2, "ERROR:",
         reference=edited(tmp, "bad_ref.md", "| +0.036 | [-0.013", "| +0.046 | [-0.013"))

    # falsify.sh end to end, with a stand-in for `modal run modal_app.py::quick`.
    for name, console, want_code, want in (
            ("falsify.sh, recorded client 1.7.0 rerun", CONSOLE.read_text(), 0, "PASS:"),
            ("falsify.sh, recorded rerun with step 400 gap changed", CONSOLE.read_text().replace(
                "| +0.036 | [-0.013", "| +0.046 | [-0.013"), 1, "DIFF:")):
        work = Path(tempfile.mkdtemp())
        (work / "scripts").mkdir()
        (work / "results/modal").mkdir(parents=True)
        (work / "bin").mkdir()
        shutil.copy(PAPER / "falsify.sh", work / "falsify.sh")
        shutil.copy(CHECK, work / "scripts/check_rerun.py")
        shutil.copy(REF, work / "results/modal/quick_cpu2_report.md")
        (work / "console.txt").write_text(console)
        report = console[console.index("# Quick check:"):console.index("Stopping app")]
        (work / "report.md").write_text(report)
        stub = work / "bin/modal"
        stub.write_text('#!/bin/bash\n# stand-in for `modal run modal_app.py::quick`: rewrites the report, prints '
                        'the console output\ncp report.md results/modal/quick_cpu2_report.md\ncat console.txt\n')
        stub.chmod(0o755)
        env = dict(os.environ, PATH=f"{work / 'bin'}:{os.environ['PATH']}")
        p = subprocess.run(["bash", "falsify.sh"], cwd=work, env=env, capture_output=True, text=True)
        last = (p.stdout.strip().splitlines() or [""])[-1]
        ok = p.returncode == want_code and last.startswith(want)
        results.append(ok)
        print(f"{'ok  ' if ok else 'FAIL'} {name}: exit {p.returncode} (expected {want_code}); last line:\n     {last}")
        shutil.rmtree(work)
    shutil.rmtree(tmp)
    print(f"{sum(results)} of {len(results)} cases as expected")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
