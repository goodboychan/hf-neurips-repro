"""The seed explorer's numbers against the committed analysis outputs.

Checks, for both runs switches (run B at policy lr 1e-3, and the open lead with sgprop at policy lr 3e-3):

  1. All-subsets panel = committed subsets.json: over all 9,880 3-seed subsets, the share that passes the claim's
     check and the share that reaches the paper's gap at every step 400-1000, at the SG lr of the held-out test and
     with the lr picked per subset, and the per-subset lr counts.
  2. Held-out panel = committed primary_test.csv (every column), and its decision = the committed report's.
  3. "Your seeds" (one call of analysis_seeds.subsets on exactly the chosen seeds) = the row of the all-subsets
     table, for every 3-seed subset and every SG lr mode (5 fixed lrs and the per-subset pick): the claim's check,
     "gap at least the paper's", the gap, and the picked lr (select_lr) against the pick inside subsets().
  4. Per-step shares of the all-subsets panel = the README figure's values (results/figures/gap_vs_paper.csv).
  5. The app builds, and each interaction's handler runs in a few hundred milliseconds here.

Run from the paper folder:  python explorer/test_explorer.py   (also works under pytest)
Exit status 0 if every check passes.
"""
import itertools
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core as C  # noqa: E402

A = C.A
TOL = 1e-12          # for floats recomputed from the same rows; bitwise equality is reported separately


def rel(p):
    return str(Path(p).resolve().relative_to(C.ROOT))


def committed(key):
    d = C.DATASETS[key]["analysis_dir"]
    return d, json.loads((d / "subsets.json").read_text()), \
        pd.read_csv(d / "primary_test.csv", dtype={"sg_lr": str})


def test_subsets_json():
    ok = True
    for key in C.DATASETS:
        d, sub, prim = committed(key)
        data = C.load(key)
        sel = prim["sg_lr"].iloc[0]
        fixed, pick = data.modes[sel], data.modes[C.PICK]
        app = {"n_subsets": len(data.combos), "seeds": f"{data.seeds[0]}-{data.seeds[-1]}",
               "selected_ahead_beyond_sems_all_steps": float(fixed.check.mean()),
               "selected_gap_ge_paper_all_steps": float(fixed.reach.mean()),
               "per_subset_ahead_beyond_sems_all_steps": float(pick.check.mean()),
               "per_subset_gap_ge_paper_all_steps": float(pick.reach.mean()),
               "per_subset_lr_counts": {lr: int((pick.lr == lr).sum()) for lr in data.lrs}}
        print(f"\n[1] {key}: all-subsets panel vs {rel(d / 'subsets.json')} (held-out SG lr {sel})")
        for k, v in sub.items():
            same = app[k] == v
            ok &= same
            counts = ""
            if isinstance(v, float):
                counts = f"  ({round(app[k] * app['n_subsets'])} of {app['n_subsets']})"
            print(f"  {'OK  ' if same else 'DIFF'} {k}: app {app[k]} | committed {v}{counts}")
        extra = set(app) - set(sub)
        assert not extra, extra
    assert ok


def test_held_out():
    ok = True
    for key in C.DATASETS:
        d, _, prim = committed(key)
        h = C.held_out(key)
        t = h["table"].reset_index(drop=True)
        print(f"\n[2] {key}: held-out panel vs {rel(d / 'primary_test.csv')}")
        same_cols = list(t.columns) == list(prim.columns)
        ok &= same_cols
        print(f"  {'OK  ' if same_cols else 'DIFF'} columns: {list(t.columns)}")
        for col in prim.columns:
            if not pd.api.types.is_numeric_dtype(prim[col]):
                same = (t[col].astype(str) == prim[col].astype(str)).all()
                print(f"  {'OK  ' if same else 'DIFF'} {col}: {list(t[col])}")
            else:
                diff = float(np.max(np.abs(t[col].to_numpy(float) - prim[col].to_numpy(float))))
                same = diff <= TOL
                bitwise = bool((t[col].to_numpy(float) == prim[col].to_numpy(float)).all())
                print(f"  {'OK  ' if same else 'DIFF'} {col}: max abs diff {diff:.3g}"
                      f"{' (bitwise equal)' if bitwise else ''}")
            ok &= bool(same)
        if key == "plr1e-3":
            m = re.search(r"\*\*Result: (.*)\.\*\*", (d / "report.md").read_text())
            want = m.group(1)
        else:
            want = re.search(r"\*\*Outcome: (\w+)\*\*", (d / "lead_decision.md").read_text()).group(1)
        got = h["text"] if key == "plr1e-3" else h["code"]
        same = got == want
        ok &= same
        src = "report.md" if key == "plr1e-3" else "lead_decision.md"
        print(f"  {'OK  ' if same else 'DIFF'} decision: app '{got}' | committed {src} '{want}'")
    assert ok


def test_your_seeds_consistency():
    ok = True
    for key in C.DATASETS:
        data = C.load(key)
        print(f"\n[3] {key}: 'Your seeds' (one-subset call) vs the all-subsets table, every 3-seed subset")
        for mode in data.lrs + [C.PICK]:
            m = data.modes[mode]
            n_bad, max_gap_diff, n_check = 0, 0.0, 0
            t0 = time.time()
            for i, combo in enumerate(data.combos):
                y = C.your_seeds(key, combo, mode)
                gap = np.array([r["gap"] for r in y["rows"]])
                max_gap_diff = max(max_gap_diff, float(np.max(np.abs(gap - m.gap[i]))))
                bad = (y["check"] != bool(m.check[i]) or y["reach"] != bool(m.reach[i])
                       or y["check"] != y["check_from_subsets"] or y["reach"] != y["reach_from_subsets"]
                       or y["lr"] != m.lr[i])
                n_bad += bad
                n_check += y["check"]
            same = n_bad == 0 and max_gap_diff == 0.0
            ok &= same
            print(f"  {'OK  ' if same else 'DIFF'} mode {mode:>4}: {len(data.combos)} subsets, {n_bad} disagree "
                  f"(check, reach, lr), max gap diff {max_gap_diff:.3g}; claim's check passes in {n_check} "
                  f"({time.time() - t0:.0f} s)")
        # more than 3 seeds: the one-subset call still agrees with its own per-step comparisons
        for seeds in ([0, 1, 2, 3], list(range(10)), list(range(40))):
            for mode in (data.lrs[1], C.PICK):
                y = C.your_seeds(key, seeds, mode)
                same = y["check"] == y["check_from_subsets"] and y["reach"] == y["reach_from_subsets"]
                ok &= same
                print(f"  {'OK  ' if same else 'DIFF'} {len(seeds)} seeds ({seeds[0]}-{seeds[-1]}), mode {mode}: "
                      f"lr {y['lr']}, check {y['check']} ({y['n_higher']} of 4), reach {y['reach']}")
    assert ok


def test_figure_values():
    """The README figure's per-step subset values (selected lr, run B) against the app's per-step shares."""
    fig = pd.read_csv(C.ROOT / "results/figures/gap_vs_paper.csv", dtype={"sg_lr": str})
    lr = fig["sg_lr"].iloc[0]
    ok = True
    print(f"\n[4] plr1e-3: per-step shares vs {rel(C.ROOT / 'results/figures/gap_vs_paper.csv')} (SG lr {lr}, "
          "written with 6 decimals)")
    for r in fig.itertuples():
        s = C.among_subsets("plr1e-3", lr, r.step)
        p = next(p for p in s["per_step"] if p["step"] == r.step)
        diffs = {"share_ge_paper": abs(p["share_ge_paper"] - r.subset_share_ge_paper),
                 "median": abs(p["median"] - r.subset_median), "max": abs(p["max"] - r.subset_max),
                 "n": abs(s["n"] - r.subsets)}
        same = all(v <= 5e-7 for v in diffs.values())
        ok &= same
        print(f"  {'OK  ' if same else 'DIFF'} step {r.step}: share >= paper {p['share_ge_paper']:.6f} "
              f"(figure {r.subset_share_ge_paper:.6f}), median {p['median']:+.6f}, max {p['max']:+.6f}")
    assert ok


def test_app_handlers():
    import app
    print("\n[5] app handlers (this machine; the free CPU Space is slower)")
    calls = [("plr1e-3", [0, 1, 2], C.PICK, 600), ("plr1e-3", [3, 15, 20], "3e-5", 1000),
             ("plr3e-3", [11, 13, 15], C.PICK, 400), ("plr1e-3", list(range(10)), "1e-4", 800),
             ("plr1e-3", [5], C.PICK, 600)]
    worst = 0.0
    for args in calls:
        t0 = time.time()
        out = app.refresh(*args)
        dt = time.time() - t0
        worst = max(worst, dt)
        print(f"  refresh{args}: {1000 * dt:.0f} ms, {len(out)} outputs")
    for key in C.DATASETS:
        for mode in (C.PICK, "3e-5"):
            for by in ("gap", "rows"):
                seeds, info = C.closest(key, mode, by)
                print(f"  closest by {by:>4} ({key}, mode {mode}): seeds {seeds}, lr {info['lr']}, "
                      f"worst-step margin to the paper's gap {info['margin']:+.4f}, RMS to Table 4 {info['rms']:.4f}")
    assert worst < 3.0


def main():
    t0 = time.time()
    print("Seed explorer test (explorer/test_explorer.py)")
    print(f"core.ROOT = {'explorer/.. (paper folder)' if C.ROOT != HERE else 'staged Space folder'}; "
          f"numpy {np.__version__}, pandas {pd.__version__}")
    results = {}
    for name, fn in [(n, f) for n, f in globals().items() if n.startswith("test_")]:
        try:
            fn()
            results[name] = "PASS"
        except AssertionError:
            results[name] = "FAIL"
    print("\nSummary")
    for k, v in results.items():
        print(f"  {v} {k}")
    print(f"{sum(v == 'PASS' for v in results.values())} of {len(results)} checks pass "
          f"({time.time() - t0:.0f} s)")
    return 0 if all(v == "PASS" for v in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
