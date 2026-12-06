"""Pass/fail check of re-run level b: a fresh `falsify.sh` report against the committed one.

`falsify.sh` runs `modal run modal_app.py::quick` (backprop and sg_same at SG lr 3e-5, seeds 0-9, one Modal CPU
container per run), which prints the gap table and the claim's own check. This script compares that report with the
committed results/modal/quick_cpu2_report.md and prints one line, `PASS: ...` or `DIFF: ...`. `falsify.sh` calls it
at the end with the captured output of the run.

What is compared, line by line, from the title line ("# Quick check: ...") to the claim's rule ("**Claim's rule
..."): the text of each line with its decimal numbers taken out must be identical (settings, steps, n, "higher" or
"NOT higher", "does not hold", "1 of 4 steps"), and each decimal number (means, SEMs, gaps, interval bounds, the
paper's values) must lie within TOL of the committed one.

TOL = 0.001, one unit in the last printed digit. The recorded differences between x86 CPUs are about 1e-7 per run in
reward (README, "Independent re-runs": `quick` against `seeds` on other Modal containers, within 1e-7; the client
1.7.0 rerun, within 6.1e-8; the clean-room VM, within 3.05e-8). Every number in the table is a mean, a difference, an
SEM or an interval bound over the 10 runs (the bootstrap uses a fixed generator seed), so it moves by a few times
1e-7 at most (the t-interval adds 2.26 SEMs). Printed with 3 decimals, such a move changes a printed number only when
the number sits within that distance of a rounding boundary, and then by exactly 0.001. Anything larger, or any change
in the words, is a DIFF. The two Modal runs so far (client 1.6.4 and 1.7.0) printed byte-identical reports.

The reference must be the committed report: its SHA-256 is checked (`quick` rewrites results/modal/<sweep>_report.md,
so `falsify.sh` copies the committed file before the run). Standard library only.

Usage (from the paper folder):
  python3 scripts/check_rerun.py FRESH [--reference results/modal/quick_cpu2_report.md]
FRESH is a report file or the captured console output of `falsify.sh`. Exit status: 0 PASS, 1 DIFF, 2 error.
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent
REFERENCE = "results/modal/quick_cpu2_report.md"
REFERENCE_SHA256 = "8b714b962490e59a9d733f8d7ce1e28c4a7924325f454343002332f22011b535"
TOL = 0.001
NUM = re.compile(r"[+-]?\d+\.\d+")   # decimals only: steps, n, "1 of 4", "3e-5" and "400-1000" stay in the text


def report_lines(text):
    """The non-blank lines from the title line to the claim's rule line (None if there is no complete report)."""
    lines = [ln.rstrip() for ln in text.splitlines()]
    start = next((i for i, ln in enumerate(lines) if ln.startswith("# Quick check:")), None)
    if start is None:
        return None
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("**Claim's rule")), None)
    if end is None:
        return None
    return [ln for ln in lines[start:end + 1] if ln.strip()]


def label(line):
    """A short name for a line in messages: its step, or its first words."""
    m = re.match(r"\| (\d+) \|", line) or re.match(r"- step (\d+):", line)
    return f"step {m.group(1)}" if m else line[:40]


def compare(fresh, ref):
    """(n_numbers, n_identical, problems); problems are short strings, empty if the reports agree."""
    problems, n_num, n_same = [], 0, 0
    if len(fresh) != len(ref):
        return 0, 0, [f"{len(fresh)} report lines, committed {len(ref)}"]
    for f, r in zip(fresh, ref):
        if NUM.sub("#", f) != NUM.sub("#", r):
            problems.append(f"line '{f}' differs from the committed '{r}'")
            continue
        for a, b in zip(NUM.findall(f), NUM.findall(r)):
            n_num += 1
            d = abs(float(a) - float(b))
            n_same += a == b
            if d > TOL + 1e-12:
                problems.append(f"{label(r)}: {a} against the committed {b}")
    return n_num, n_same, problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("fresh", help="report file or captured console output of falsify.sh")
    ap.add_argument("--reference", default=str(PAPER / REFERENCE),
                    help=f"copy of the committed report (default {REFERENCE})")
    a = ap.parse_args()

    ref_bytes = Path(a.reference).read_bytes()
    sha = hashlib.sha256(ref_bytes).hexdigest()
    if sha != REFERENCE_SHA256:
        print(f"ERROR: the reference {a.reference} is not the committed {REFERENCE} (SHA-256 {sha[:12]}, committed "
              f"{REFERENCE_SHA256[:12]}); restore it with `git checkout {REFERENCE}` or from the Space")
        return 2
    ref = report_lines(ref_bytes.decode())
    fresh = report_lines(Path(a.fresh).read_text(errors="replace"))
    if fresh is None:
        print(f"ERROR: no complete report (from '# Quick check:' to \"**Claim's rule\") in {a.fresh}")
        return 2

    n_num, n_same, problems = compare(fresh, ref)
    if problems:
        more = f" (and {len(problems) - 3} more)" if len(problems) > 3 else ""
        print(f"DIFF: {len(problems)} difference{'s' if len(problems) != 1 else ''} from the committed {REFERENCE}: "
              + "; ".join(problems[:3]) + more)
        return 1
    rule = re.sub(r"\*\*", "", fresh[-1])
    rule = rule[:rule.index(". The paper")] if ". The paper" in rule else rule
    within = f", {n_num - n_same} within the tolerance {TOL}" if n_same < n_num else f", tolerance {TOL}"
    print(f"PASS: matches the committed {REFERENCE} ({len(fresh)} lines, the same words; {n_same} of {n_num} "
          f"numbers identical{within}). {rule}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
