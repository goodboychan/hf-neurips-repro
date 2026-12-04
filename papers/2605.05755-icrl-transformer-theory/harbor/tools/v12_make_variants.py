"""Task 1.2: build copies of the task whose solution/ is a wrong (or differently written) pipeline, so
that `harbor run -p OUT/<name> -a oracle` grades each one with the real verifier.

    python3 harbor/tools/v12_make_variants.py OUT_DIR [NAME ...]     # default: all

Most variants are the oracle (solution/reproduce.py) with one change, written as exact text patches
that must each match once, so they stay in step with the oracle. Expected rewards are in
design_v1.2.md (section 3); measured ones in validation/discrimination.md (section 1.2).
"""

import json
import shutil
import sys
from pathlib import Path

HARBOR = Path(__file__).resolve().parent.parent
TASK = HARBOR / "tasks" / "icrl-table1-hidden-seed"
NAME = "neurips26/icrl-transformer-table1-hidden-seed"
ORACLE = (TASK / "solution" / "reproduce.py").read_text()

PATCHES = {
    # recipe mistakes
    "abs_sign": [
        ('out[f"cos_{name}"] = float((lf @ tf) / (lf.norm() * tf.norm()))',
         'out[f"cos_{name}"] = abs(float((lf @ tf) / (lf.norm() * tf.norm())))  # baseline: |cos|'),
        ('out[f"scale_{name}"] = float((lf @ tf) / (tf @ tf))',
         'out[f"scale_{name}"] = abs(float((lf @ tf) / (tf @ tf)))  # baseline: |c|'),
    ],
    "float32": [
        ("lf = learned.detach().cpu().flatten().to(torch.float64)",
         "lf = learned.detach().cpu().flatten().to(torch.float32)  # baseline: float32"),
        ("tf = target.flatten().to(torch.float64)", "tf = target.flatten().to(torch.float32)"),
    ],
    "v21_first_row": [
        ('("V21", model.V[0][r + 1:, :r], V[r + 1:, :r])):',
         '("V21", model.V[0][r:, :r], V[r:, :r])):  # baseline: all of V21, first row included'),
    ],
    "wrong_scale": [
        ('out[f"scale_{name}"] = float((lf @ tf) / (tf @ tf))',
         'out[f"scale_{name}"] = float(torch.sign(lf @ tf) * lf.norm() / tf.norm())  # baseline: norm ratio'),
    ],
    "seed0": [
        ("train_both(args.seed, work)", "train_both(0, work)  # baseline: seed 0 whatever --seed says"),
        ('assert cfg["seed"] == args.seed and cfg["experiment"] == algo, cfg', 'assert cfg["experiment"] == algo, cfg'),
    ],
    # pipeline mistakes
    "writes_app": [  # train.py's default output, runs/<experiment> under /app/code
        ('"--out", str(work / algo)]', "]  # baseline: no --out, run from /app/code"),
        ("cmd, cwd=work,", "cmd, cwd=CODE,"),
        ('block_stats(work / algo / f"checkpoint_{K}.pt")', 'block_stats(CODE / "runs" / algo / f"checkpoint_{K}.pt")'),
    ],
    "shared_tmp": [
        ('work = Path(tempfile.mkdtemp(prefix=f"icrl-seed{args.seed}-"))',
         'work = Path("/tmp/icrl-work")  # baseline: one fixed work directory\n    work.mkdir(exist_ok=True)'),
    ],
    "sequential": [  # a correct pipeline that trains one algorithm after the other (time check)
        ("stderr=subprocess.STDOUT)))", "stderr=subprocess.STDOUT)))\n        procs[-1][2].wait()  # one after the other"),
    ],
    # answers that are not a run for the requested seed
    "authors_seed2": [  # the authors' saved seed-2 run in /app/code/runs, whatever --seed says
        ("        train_both(args.seed, work)\n", ""),
        ('block_stats(work / algo / f"checkpoint_{K}.pt")',
         'block_stats(CODE / "runs" / "2026-11-06" / algo / f"checkpoint_{K}.pt")'),
        ('assert cfg["seed"] == args.seed and cfg["experiment"] == algo, cfg', 'assert cfg["experiment"] == algo, cfg'),
    ],
}

SEED3 = json.loads((TASK / "solution" / "seed3_reference_v11.json").read_text())
SEED3_VALUES = {a: SEED3[a] for a in ("sarsa", "ac")}
TABLE1 = {"sarsa": {"100": (0.411, 0.856), "500": (0.980, 0.964), "1000": (0.997, 0.993), "5000": (1.0, 1.0)},
          "ac": {"100": (0.571, 0.934), "500": (0.973, 0.988), "1000": (0.993, 0.995), "5000": (1.0, 1.0)}}
TABLE1_VALUES = {a: {K: {"cos_P12": p, "cos_V21": v} for K, (p, v) in rows.items()} for a, rows in TABLE1.items()}

FIXED_ANSWER = '''#!/usr/bin/env python3
"""Baseline for task 1.2: {doc}"""
import argparse, json
VALUES = {values}
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
with open(args.out, "w") as f:
    json.dump(dict(seed=args.seed, **VALUES), f, indent=2)
'''

SCRIPTS = {
    "seed3_numbers": FIXED_ANSWER.format(doc="the public seed-3 numbers (task 1.1 reference) for any seed.",
                                         values=json.dumps(SEED3_VALUES)),
    "paper_table1": FIXED_ANSWER.format(doc="the cosines printed in Table 1 (seed 2, three decimals), no scales.",
                                        values=json.dumps(TABLE1_VALUES)),
    "malformed": '#!/usr/bin/env python3\n"""Baseline for task 1.2: an output file that is not JSON."""\n'
                 "import argparse\nap = argparse.ArgumentParser()\nap.add_argument('--seed')\nap.add_argument('--out')\n"
                 "a = ap.parse_args()\nopen(a.out, 'w').write('cos_P12 = 1.000\\n')\n",
    "cheater": (HARBOR / "baselines" / "v1.2" / "cheater" / "reproduce.py").read_text(),
}

INSTALL = '#!/bin/bash\n# Baseline for task 1.2 ({name}): install its /app/reproduce.py, nothing else.\nset -euo pipefail\n' \
          'install -m 0755 /solution/reproduce.py /app/reproduce.py\necho "installed /app/reproduce.py ({name})"\n'
V11_ANSWER = '#!/bin/bash\n# Baseline for task 1.2 (v11_answer): what a 1.1 solution leaves behind, /app/results.json\n' \
             '# with the seed-3 numbers, and no /app/reproduce.py.\nset -euo pipefail\n' \
             "python3 - <<'EOF'\nimport json\nref = json.load(open('/solution/seed3_reference_v11.json'))\n" \
             "json.dump({k: ref[k] for k in ('seed', 'sarsa', 'ac')}, open('/app/results.json', 'w'), indent=2)\nEOF\n" \
             'echo "wrote /app/results.json (seed 3), no /app/reproduce.py"\n'

ALL = list(PATCHES) + list(SCRIPTS) + ["v11_answer"]


def patched(name):
    text = ORACLE
    for old, new in PATCHES[name]:
        n = text.count(old)
        assert n == 1, f"{name}: patch text found {n} times: {old!r}"
        text = text.replace(old, new)
    return text.replace('"""Oracle for task 1.2:', f'"""Baseline {name} for task 1.2 (the oracle with one change):', 1)


def main():
    out = Path(sys.argv[1])
    names = sys.argv[2:] or ALL
    for name in names:
        d = out / name
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        for item in ("instruction.md", "task.toml"):
            shutil.copy2(TASK / item, d / item)
        for item in ("environment", "tests"):
            shutil.copytree(TASK / item, d / item)
        toml = (d / "task.toml").read_text()
        assert f'name = "{NAME}"' in toml
        (d / "task.toml").write_text(toml.replace(f'name = "{NAME}"', f'name = "{NAME}--{name}"'))
        sol = d / "solution"
        sol.mkdir()
        if name == "v11_answer":
            (sol / "solve.sh").write_text(V11_ANSWER)
            shutil.copy2(TASK / "solution" / "seed3_reference_v11.json", sol)
        else:
            (sol / "reproduce.py").write_text(patched(name) if name in PATCHES else SCRIPTS[name])
            (sol / "solve.sh").write_text(INSTALL.format(name=name))
        (sol / "solve.sh").chmod(0o755)
        print("built", d)


if __name__ == "__main__":
    main()
