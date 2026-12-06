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
  6. The always-zero estimator panel (run B): for all 40 seeds at every SG lr, its MSE and zero-estimator means, SEMs,
     ratios and counts = the committed results/mse_baseline/summary.csv; the per-run file's MSE and reward = the
     committed runs_long.csv of panels 1-3; for 54 seed selections, its values = a plain recomputation from the
     per-run file, and every shown cell and count is in the panel's HTML; for the open lead it shows a note.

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


def _plain_zero(d, seeds, variant, lr, est):
    """Independent of mse_baseline.py: mean and SEM (x10^3) of MSE and zero_mse per step, plain pandas."""
    out = []
    for s in C.STEPS:
        x = d[(d.variant == variant) & (d.sg_lr == lr) & (d.estimator == est) & (d.step == s) & d.seed.isin(seeds)]
        assert sorted(x.seed) == sorted(seeds)
        m, z = x.mse.to_numpy(float) * 1e3, x.zero_mse.to_numpy(float) * 1e3
        out.append({"mse": m.mean(), "mse_sem": m.std(ddof=1) / np.sqrt(len(m)),
                    "zero": z.mean(), "zero_sem": z.std(ddof=1) / np.sqrt(len(z)), "above": x.mse > x.zero_mse,
                    "seeds": list(x.seed)})
    above = np.ones(len(seeds), bool)
    for o in out:
        above &= pd.Series(o["above"].to_numpy(), index=o["seeds"]).reindex(sorted(seeds)).to_numpy()
    return out, int(above.sum())


def _fpm(m, s):
    d = 1 if abs(m) >= 10 else (2 if abs(m) >= 1 else 3)
    return f"{m:.{d}f} ± {s:.{d}f}"


def test_zero_estimator():
    """Panel 4 (always-zero estimator) against the committed files: summary.csv for all 40 seeds, the per-run rows
    for chosen seeds (an independent recomputation), the shown table cells and counts, and runs_long.csv."""
    import app
    ok = True
    d = C.mse_runs()
    summ = pd.read_csv(C.MSE_SUMMARY, dtype={"sg_lr": str})
    data = C.load("plr1e-3")
    print(f"\n[6] plr1e-3: always-zero estimator panel vs {rel(C.MSE_SUMMARY)} (all 40 seeds, written with 6 "
          "significant digits)")
    fields = ["mse", "mse_sem", "zero", "zero_sem", "mse_over_zero", "runs_mse_above_zero"]
    for lr in data.lrs:
        v = C.zero_view(data.seeds, lr)
        worst, n = 0.0, 0
        for key, label in (("backprop", "backprop runs, backprop estimator"),
                           ("sgprop", f"sg_same lr {lr} runs, sgprop estimator")):
            for s, got in zip(v["steps"], v[key]):
                row = summ[(summ.sweep == "seeds_cpu2") & (summ.row == label) & (summ.step == s)]
                assert len(row) == 1, (label, s)
                for f in fields:
                    want = float(row[f].iloc[0])
                    worst = max(worst, abs(got[f] - want) / max(abs(want), 1e-300))
                    n += 1
        same = worst <= 5e-6
        ok &= same
        print(f"  {'OK  ' if same else 'DIFF'} SG lr {lr}: {n} values (backprop and sgprop rows, steps 200-1000, "
              f"{', '.join(fields)}), largest relative difference {worst:.2g}; zero below the method's MSE at every "
              f"step in {v['backprop_above_zero_every_step']} and {v['sgprop_above_zero_every_step']} of 40 runs")

    rl = pd.read_csv(C.RUN_B / "runs_long.csv", dtype={"sg_lr": str})
    own = d[(d.step >= 200) & (((d.variant == "backprop") & (d.estimator == "backprop"))
                               | ((d.variant == "sg_same") & (d.estimator == "sgprop")))]
    j = own.merge(rl, on=["variant", "sg_lr", "seed", "step"], suffixes=("", "_rl"))
    same = len(j) == len(rl) == len(own) and (j.mse == j.mse_rl).all() and (j.reward == j.reward_rl).all()
    ok &= bool(same)
    print(f"  {'OK  ' if same else 'DIFF'} per-run rows: MSE and reward of the {len(j)} (run, step) rows equal "
          f"{rel(C.RUN_B / 'runs_long.csv')} bitwise (the rows of panels 1-3)")

    rng = np.random.default_rng(0)
    picks = [([0, 1, 2], C.PICK), ([3, 15, 20], "3e-5"), (list(range(10)), "1e-4"), (list(range(40)), C.PICK),
             ([11, 23, 33], "1e-5"), ([5, 6], "3e-4")]
    picks += [(sorted(int(s) for s in rng.choice(40, 3, replace=False)), m)
              for m in [C.PICK] + data.lrs for _ in range(8)]
    n_bad, worst = 0, 0.0
    for seeds, mode in picks:
        y = C.your_seeds("plr1e-3", seeds, mode)
        html, _ = app.panel_zero("plr1e-3", seeds, y)
        v = C.zero_view(seeds, y["lr"])
        for key, variant, lr, est in (("backprop", "backprop", "none", "backprop"),
                                      ("sgprop", "sg_same", y["lr"], "sgprop")):
            plain, above = _plain_zero(d, seeds, variant, lr, est)
            n_bad += above != v[key + "_above_zero_every_step"]
            for p, got in zip(plain, v[key]):
                for f in ("mse", "mse_sem", "zero", "zero_sem"):
                    worst = max(worst, abs(p[f] - got[f]))
                cells = [_fpm(p["mse"], p["mse_sem"]), _fpm(p["zero"], p["zero_sem"]),
                         f'{p["mse"] / p["zero"]:.0f}×']
                n_bad += sum(f">{c}<" not in html for c in cells)
            n_bad += (f"<b>{above} of {len(seeds)}</b>" not in html)
    same = n_bad == 0 and worst <= 1e-9
    ok &= same
    print(f"  {'OK  ' if same else 'DIFF'} {len(picks)} seed selections (3, 2, 10 and 40 seeds; fixed SG lrs and "
          f"the pick): panel values against a plain recomputation from the per-run file, largest difference "
          f"{worst:.2g} (x10^-3); every shown cell (mean ± SEM, ratio) and both counts found in the panel HTML; "
          f"{n_bad} mismatches")
    html, plot = app.panel_zero("plr3e-3", [0, 1, 2], C.your_seeds("plr3e-3", [0, 1, 2], C.PICK))
    same = "first option" in html and plot.get("visible") is False
    ok &= same
    print(f"  {'OK  ' if same else 'DIFF'} open lead: the panel shows a note and hides the chart (no zero-estimator "
          f"file for those runs)")
    assert ok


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
