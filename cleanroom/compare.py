"""Compare VM runs with committed rows, and analyse the sg_same 1-step variant."""
import sys, glob, os
import numpy as np, pandas as pd
from scipy import stats
P = "/root/hf-neurips-repro/papers/2605.27946-synthetic-gradients-bandit"
ref = pd.read_csv(f"{P}/results/modal/seeds_cpu2/analysis/runs_long.csv", dtype={"sg_lr": str})
STEPS = [200, 400, 600, 800, 1000]
def rows(name):
    p = f"/root/runs/{name}/evaluations.csv"
    if not os.path.exists(f"/root/runs/{name}/done"):
        return None
    ev = pd.read_csv(p)
    est = "backprop" if name.startswith("bp") else "sgprop"
    out = {}
    for s in STEPS:
        at = ev[ev.step == s]
        out[s] = (float(at.eval_reward.iloc[0]),
                  float(at[(at.scope == "overall") & (at.estimator == est)].mean_squared_l2_error.iloc[0]))
    return out
print("## Parity / wiring spot checks against runs_long.csv")
worst_r = worst_m = 0
for name, variant, lr, seed in [("bp_s0", "backprop", "none", 0), ("bp_s23", "backprop", "none", 23),
                                ("sg2_3e-5_s23", "sg_same", "3e-5", 23), ("sg2_3e-5_s37", "sg_same", "3e-5", 37)]:
    got = rows(name)
    if got is None:
        print(name, "not done"); continue
    for s in STEPS:
        r = ref[(ref.variant == variant) & (ref.sg_lr == lr) & (ref.seed == seed) & (ref.step == s)].iloc[0]
        dr, dm = abs(got[s][0] - r.reward), abs(got[s][1] - r.mse)
        worst_r, worst_m = max(worst_r, dr), max(worst_m, dm)
        print(f"{name:<14} step {s:>4}: reward repo {r.reward:.8f} vm {got[s][0]:.8f} | mse repo {r.mse:.8f} vm {got[s][1]:.8f}")
    # seed-swap check: distance to every committed seed over all five steps
    cand = ref[(ref.variant == variant) & (ref.sg_lr == lr)].pivot(index="seed", columns="step", values="reward")
    d = (cand[STEPS] - np.array([got[s][0] for s in STEPS])).abs().max(axis=1).sort_values()
    print(f"   nearest committed seed over steps 200-1000: {d.index[0]} (max diff {d.iloc[0]:.2e}); next: seed {d.index[1]} ({d.iloc[1]:.2e})")
print(f"largest abs diff: reward {worst_r:.3g}, mse {worst_m:.3g}")

print("\n## sg_same with --same-batch-sg-steps 1 (one SG step on the full batch, the main-experiment setting)")
bp = ref[(ref.variant == "backprop")].pivot(index="seed", columns="step", values="reward")
sg2 = {lr: ref[(ref.variant == "sg_same") & (ref.sg_lr == lr)].pivot(index="seed", columns="step", values="reward") for lr in ("1e-5", "3e-5", "1e-4", "3e-4")}
for lr in ("3e-5", "1e-4", "3e-4"):
    data = {}
    for f in sorted(glob.glob(f"/root/runs/sg1_{lr}_s*/done")):
        name = f.split("/")[-2]; seed = int(name.split("_s")[-1])
        data[seed] = {s: v[0] for s, v in rows(name).items()}
    if not data:
        continue
    sg1all = pd.DataFrame(data).T.sort_index()
    sel = sg1all.loc[sg1all.index < 10, 1000]
    print(f"\n[selection score, mean step-1000 reward over seeds 0-9 present ({len(sel)}): {sel.mean():.4f}]")
    for part, sg1 in (("seeds 0-9", sg1all[sg1all.index < 10]), ("held-out seeds >= 10", sg1all[sg1all.index >= 10])):
      if len(sg1) < 2:
        continue
      seeds = sg1.index
      print(f"\n### SG lr {lr}, {part}, seeds {list(seeds)} (n={len(seeds)}); backprop and 2-step rows are the committed ones for the same seeds")
      print("| step | backprop | sg_same 2-step (committed) | sg_same 1-step (VM) | gap 1-step - bp, 95% t | paper gap |")
      print("|---|---|---|---|---|---|")
      pg = {200: .037, 400: .109, 600: .111, 800: .094, 1000: .081}
      for s in STEPS:
          d = (sg1[s] - bp.loc[seeds, s]).to_numpy()
          m = d.mean(); h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float('nan')
          se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
          print(f"| {s} | {bp.loc[seeds, s].mean():.3f} ± {se(bp.loc[seeds, s]):.3f} | {sg2[lr].loc[seeds, s].mean():.3f} ± {se(sg2[lr].loc[seeds, s]):.3f} | "
                f"{sg1[s].mean():.3f} ± {se(sg1[s]):.3f} | {m:+.3f} [{m-h:+.3f}, {m+h:+.3f}] | {pg[s]:+.3f} |")
