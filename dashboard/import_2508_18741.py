"""2508.18741 (soft BRM): excess population MSBE against the sample size n, per width and data regime.

There is no training curve to show; the natural run structure in the committed results is one curve
per (seed set, data regime, width H) with the sample size n as the step, as in the paper's Table 6.

Sources (committed, papers/2508.18741-soft-brm-statistical-complexity/):
- results/seed<0|1>/summary.json (written by the authors' analyze.py), [data][H]: "n", "msbe_mean",
  "msbe_se" (excess population MSBE of the SGDA output, mean and SE over 50 repetitions), "oracle_mean"
  (the exact empirical minimizer; repetitions where it is undefined are left out, "oracle_nan").
- results/figures/rate_check.csv: the T = 80,000 check (seed 1, H = 16, n = 3200 and 6400; series
  "seed1_T80000"), n x MSBE and its SE as plotted. The H = 32 values of that check are only in the raw
  JSONL on the Hub, so they are not in the dashboard. T of the main runs (40,000) is the `T` column of the
  same file.

Runs: seed<s>/<data>/H<H> (T = 40,000) and seed1/iid/H16/T80000. Step = n.
Metrics (main runs): excess_msbe/sgda_mean, excess_msbe/sgda_se, excess_msbe/exact_minimizer_mean, and
the claim's quantity n x excess MSBE: n_x_excess_msbe/sgda (= n * msbe_mean), n_x_excess_msbe/sgda_se
(= n * msbe_se), n_x_excess_msbe/exact_minimizer (= n * oracle_mean); the T80000 run has the two
n_x_excess_msbe/sgda* metrics from rate_check.csv.
"""

import csv
import json

from common import RunSpec, Sources

PAPER = "2508.18741"
PROJECT = "2508_18741-softbrm"
P = "papers/2508.18741-soft-brm-statistical-complexity"
RATE = f"{P}/results/figures/rate_check.csv"


def build_runs() -> list[RunSpec]:
    runs = []
    for seed in (0, 1):
        for data, width in (("iid", "8"), ("iid", "16"), ("iid", "32"), ("trajectory", "16")):
            src = Sources()
            s = json.load(open(src.use(f"{P}/results/seed{seed}/summary.json")))[data][width]
            t_vals = {row["T"] for row in csv.DictReader(open(src.use(RATE)))
                      if row["series"] == f"seed{seed}" and row["panel"] == "n_x_msbe"}
            assert t_vals == {"40000"}, t_vals
            run = RunSpec(name=f"seed{seed}/{data}/H{width}", group=f"seed{seed}",
                          config={"seed_set": seed, "data": data, "width_H": int(width), "T": 40000,
                                  "paper": PAPER, **src.config()})
            for i, n in enumerate(s["n"]):
                run.add(n, "excess_msbe/sgda_mean", s["msbe_mean"][i])
                run.add(n, "excess_msbe/sgda_se", s["msbe_se"][i])
                run.add(n, "excess_msbe/exact_minimizer_mean", s["oracle_mean"][i])
                run.add(n, "n_x_excess_msbe/sgda", n * s["msbe_mean"][i])
                run.add(n, "n_x_excess_msbe/sgda_se", n * s["msbe_se"][i])
                run.add(n, "n_x_excess_msbe/exact_minimizer", n * s["oracle_mean"][i])
            runs.append(run)
    src = Sources()
    rows = [r for r in csv.DictReader(open(src.use(RATE)))
            if r["series"] == "seed1_T80000" and r["panel"] == "n_x_msbe"]
    assert {(r["H"], r["T"]) for r in rows} == {("16", "80000")} and len(rows) == 2
    run = RunSpec(name="seed1/iid/H16/T80000", group="seed1",
                  config={"seed_set": 1, "data": "iid", "width_H": 16, "T": 80000,
                          "paper": PAPER, **src.config()})
    for r in rows:
        run.add(int(r["n"]), "n_x_excess_msbe/sgda", float(r["value"]))
        run.add(int(r["n"]), "n_x_excess_msbe/sgda_se", float(r["se"]))
    runs.append(run)
    return runs


if __name__ == "__main__":
    from build import main
    main([PAPER])
