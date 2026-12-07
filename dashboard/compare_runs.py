"""Compare two copies of one Trackio project database: every run of OLD must be in NEW under the same
name, with the same values at the same steps and the same config.

  python dashboard/compare_runs.py OLD.db NEW.db --new-field training_seed=0

Used when runs are added to a project (2509.23209, training seed 1, 8 Dec) to show that the runs already
there did not change. `--new-field KEY=VALUE` names a config field that NEW adds to the old runs, with the
value it must have. `_Created` (the time of the build) is not compared. Runs only in NEW are counted and
must not be in OLD's name space (their names are listed by their first path part). Exit status 1 on any
difference. Reads both files read-only; no Trackio import.
"""

import argparse
import collections
import json
import sqlite3
import sys


def load(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    configs = {n: json.loads(c) for n, c in db.execute("SELECT run_name, config FROM configs")}
    values = collections.defaultdict(dict)
    rows = 0
    for name, step, payload in db.execute("SELECT run_name, step, metrics FROM metrics"):
        rows += 1
        assert step not in values[name], f"{path}: {name} step {step} stored twice"
        values[name][step] = json.loads(payload)
    db.close()
    return configs, values, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--new-field", action="append", default=[], metavar="KEY=VALUE (JSON)")
    args = ap.parse_args()
    added = {k: json.loads(v) for k, v in (f.split("=", 1) for f in args.new_field)}
    old_cfg, old_val, old_rows = load(args.old)
    new_cfg, new_val, new_rows = load(args.new)
    problems = []
    n_values = 0
    for name, cfg in old_cfg.items():
        if name not in new_cfg:
            problems.append(f"{name}: not in NEW")
            continue
        want = {k: v for k, v in cfg.items() if k != "_Created"} | added
        got = {k: v for k, v in new_cfg[name].items() if k != "_Created"}
        if want != got:
            keys = sorted(k for k in set(want) | set(got) if want.get(k) != got.get(k))
            problems.append(f"{name}: config differs in {keys}")
        if old_val[name] != new_val.get(name):
            problems.append(f"{name}: values differ")
        n_values += sum(len(m) for m in old_val[name].values())
    only_new = sorted(set(new_cfg) - set(old_cfg))
    heads = collections.Counter(n.split("/")[0] for n in only_new)
    old_heads = {n.split("/")[0] for n in old_cfg}
    if set(heads) & old_heads:
        problems.append(f"new runs under an old first path part: {sorted(set(heads) & old_heads)}")
    print(f"OLD: {len(old_cfg)} runs, {old_rows} logged steps, {n_values} values; NEW: {len(new_cfg)} runs, "
          f"{new_rows} logged steps")
    print(f"runs of OLD found in NEW with identical values and identical config (apart from _Created"
          f"{''.join(f', and {k}={json.dumps(v)} added' for k, v in added.items())}): "
          f"{len(old_cfg) - len({p.split(':')[0] for p in problems if ':' in p})} of {len(old_cfg)}")
    print(f"runs only in NEW: {len(only_new)} ({', '.join(f'{k}/...: {v}' for k, v in sorted(heads.items()))})")
    for p in problems[:20]:
        print(f"  ! {p}")
    print(f"RESULT: {'old runs unchanged' if not problems else 'DIFFERENT'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
