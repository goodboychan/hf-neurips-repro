"""Figure for the Table 6 claim: the n^-1 rate of the excess MSBE, and the T = 80,000 check for seed 1.

Sources (nothing is retrained):
  - results/seed0/summary.json, results/seed1/summary.json: the author analysis (analyze.py) of our two seed sets;
  - the authors' summary.json at the pinned commit (the numbers behind Table 6), from the author checkout;
  - the raw per-repetition files seed1/results_iid.jsonl and T80k/results_T80000.jsonl, for the seed-1 slope with
    n = 3200 and 6400 taken at T = 80,000. They are on the Hub; results/RAW_RESULTS.md lists their SHA-256, which
    this script checks. The slope and its 95% bootstrap interval come from slope_ci() in the authors' analyze.py,
    the function that produced the other intervals. As a check, the script recomputes the seed-1 slope at
    T = 40,000 from the raw file and compares it with results/seed1/summary.json.

Left: n x excess population MSBE against n for H = 16, i.i.d. data (n >= 200, the range the claim and the slopes
use), mean +- standard error over 50 repetitions. A flat curve is slope -1; the gray curve shows what an n^-1/2
rate would look like from the same start. Right: the fitted slope over n = 200..6400 with its 95% bootstrap
interval, for H = 16 and H = 32, against -1 (the theorem) and -1/2 (prior bounds).

Writes rate_check.svg, rate_check.png and rate_check.csv (the plotted values) to --out.

Usage (from the paper folder; numpy==2.5.5 and matplotlib==3.11.2 as in env/requirements.txt):
  git clone https://github.com/jajajang/soft-brm-stability external/soft-brm-stability
  git -C external/soft-brm-stability checkout 9694ceb6a0213187a74880d7ace3773975bb3f95
  python scripts/plot_rate.py [--raw local/raw] [--author-code external/soft-brm-stability] [--out results/figures]
Missing raw files are downloaded from the Space at the revision named in RAW_RESULTS.md.
"""
import argparse
import csv
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RAW = ["seed1/results_iid.jsonl", "T80k/results_T80000.jsonl"]
N_MIN = 200
CLAIM_BAND = (0.385, 0.443)  # n x excess MSBE range in the claim (H = 16, i.i.d., n = 200..6400)

# Colours (dataviz reference palette, light mode): slot 1 blue for our runs at the paper's T, slot 2 orange for the
# paper, slot 3 aqua for the T = 80,000 check; references are neutral gray. Orange and aqua are below 3:1 on white,
# so the series also differ in marker shape, and the README tables are the table view.
OURS, PAPER, T80 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, REF, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#8a8a8a", "#ffffff"


def raw_files(raw_dir, raw_md):
    """Check (and if missing, download) the raw files against the SHA-256 in RAW_RESULTS.md."""
    text = raw_md.read_text()
    rev = re.search(r"/tree/([0-9a-f]{40})", text)[1]
    space = re.search(r"huggingface\.co/spaces/([\w.-]+/[\w.-]+)/tree/", text)[1]
    for f in RAW:
        want = re.search(re.escape(f) + r"\]\([^)]*\) \| \d+ \| `([0-9a-f]{64})`", text)[1]
        p = raw_dir / f
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/spaces/{space}/resolve/{rev}/{f}"
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, p)
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != want:
            sys.exit(f"{p}: SHA-256 {got} does not match RAW_RESULTS.md ({want})")
    return {f: raw_dir / f for f in RAW}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="local/raw")
    ap.add_argument("--author-code", default="external/soft-brm-stability")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    author = Path(a.author_code)
    if not (author / "analyze.py").exists():
        sys.exit(f"no analyze.py in {author}: clone the author code at the pinned commit (see the docstring)")
    sys.path.insert(0, str(author.resolve()))
    from analyze import final, load, slope_ci  # noqa: E402  (the authors' functions, unchanged)

    paths = raw_files(Path(a.raw), Path("results/RAW_RESULTS.md"))
    summ = {"paper": json.loads((author / "summary.json").read_text())["iid"],
            "seed0": json.loads(Path("results/seed0/summary.json").read_text())["iid"],
            "seed1": json.loads(Path("results/seed1/summary.json").read_text())["iid"]}

    # Seed 1 with n = 3200 and 6400 at T = 80,000 (same data, initialisation and minibatches as seed1/).
    s1, t80 = load(paths[RAW[0]]), load(paths[RAW[1]])
    t80_rows, t80_slope, check = {}, {}, {}
    for H in (16, 32):
        tab = {r["config"]["n"]: r for r in s1 if r["config"]["width"] == H and r["config"]["data"] == "iid"}
        ns = [n for n in sorted(tab) if n >= N_MIN]
        check[H] = slope_ci(np.array(ns), [final(tab[n], "msbe") for n in ns])
        for r in t80:
            if r["config"]["width"] == H:
                assert r["config"]["checkpoints"][-1] == 80000, r["config"]
                # the T = 40,000 checkpoint of this run is the seed-1 study's final value
                assert np.array_equal(np.asarray(r["msbe"]["40000"]), final(tab[r["config"]["n"]], "msbe"))
                tab[r["config"]["n"]] = r
                t80_rows[(H, r["config"]["n"])] = final(r, "msbe")
        t80_slope[H] = slope_ci(np.array(ns), [final(tab[n], "msbe") for n in ns])
        assert np.allclose(check[H], summ["seed1"][str(H)]["msbe_slope"], rtol=0, atol=1e-12), (check[H], H)

    rows, nbig = [], [3200, 6400]
    e = {k: summ[k]["16"] for k in summ}
    for k in ("paper", "seed0", "seed1"):
        for i, n in enumerate(e[k]["n"]):
            rows.append({"panel": "n_x_msbe", "H": 16, "series": k, "T": 40000, "n": n,
                         "value": n * e[k]["msbe_mean"][i], "se": n * e[k]["msbe_se"][i]})
    for n in nbig:
        v = t80_rows[(16, n)]
        rows.append({"panel": "n_x_msbe", "H": 16, "series": "seed1_T80000", "T": 80000, "n": n,
                     "value": n * v.mean(), "se": n * v.std(ddof=1) / np.sqrt(len(v))})
    for H in (16, 32):
        for k in ("paper", "seed0", "seed1"):
            s, lo, hi = summ[k][str(H)]["msbe_slope"]
            rows.append({"panel": "slope", "H": H, "series": k, "T": 40000, "value": s, "lo": lo, "hi": hi})
        s, lo, hi = t80_slope[H]
        rows.append({"panel": "slope", "H": H, "series": "seed1_T80000_at_n3200_6400", "T": 80000,
                     "value": s, "lo": lo, "hi": hi})
    with open(out / "rate_check.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["panel", "H", "series", "T", "n", "value", "se", "lo", "hi"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{float(v):.6g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "svg.hashsalt": "rate",
                         "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.0, 4.6), dpi=200, layout="constrained",
                                 gridspec_kw={"width_ratios": [1.1, 1]})
    fig.patch.set_facecolor(SURFACE)

    # Left: n x excess MSBE, H = 16 i.i.d.
    sel = [i for i, n in enumerate(e["seed0"]["n"]) if n >= N_MIN]
    ns = np.array(e["seed0"]["n"])[sel]
    ax.axhspan(*CLAIM_BAND, color="#f2f2f2", zorder=0)
    ax.text(ns[0] * 0.93, CLAIM_BAND[0] - 0.008, "range in the claim, 0.385–0.443", color=INK2, fontsize=7.5,
            va="top")
    y0 = ns[0] * e["seed0"]["msbe_mean"][sel[0]]
    grid = np.geomspace(ns[0], ns[-1], 50)
    ax.plot(grid, y0 * np.sqrt(grid / ns[0]), color=REF, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(500, 0.66, "an $n^{-1/2}$ rate (prior bounds)\nwould rise like this", color=INK2, fontsize=7.5,
            ha="left", va="top")
    off = {"seed0": 0.97, "seed1": 1.03}
    hs = {}
    for k, label, mk, fill in (("seed0", "Seed 0: exact rerun (= Table 6)", "o", True),
                               ("seed1", "Seed 1: 50 new repetitions, T = 40,000", "s", False)):
        y = np.array([ns_ * m for ns_, m in zip(e[k]["n"], e[k]["msbe_mean"])])[sel]
        se = np.array([ns_ * m for ns_, m in zip(e[k]["n"], e[k]["msbe_se"])])[sel]
        hs[k] = ax.errorbar(ns * off[k], y, yerr=se, color=OURS, lw=1.6 if fill else 1.2, marker=mk, ms=6,
                            mfc=OURS if fill else SURFACE, mec=OURS, mew=1.4, capsize=0, elinewidth=1,
                            ls="-" if fill else (0, (3, 2)), zorder=3, label=label)
    y80 = [r["value"] for r in rows if r["series"] == "seed1_T80000"]
    se80 = [r["se"] for r in rows if r["series"] == "seed1_T80000"]
    hs["t80"] = ax.errorbar(np.array(nbig) * 1.12, y80, yerr=se80, color=T80, marker="D", ms=6, mec=SURFACE,
                            mew=1, lw=0, elinewidth=1, capsize=0, zorder=4, label="Seed 1 at T = 80,000")
    for n, y in zip(nbig, y80):
        y40 = [r["value"] for r in rows if r["panel"] == "n_x_msbe" and r["series"] == "seed1" and r["n"] == n][0]
        ax.annotate("", (n * 1.12, y + 0.004), (n * 1.03, y40 - 0.004),
                    arrowprops={"arrowstyle": "->", "color": T80, "lw": 1.2, "shrinkA": 0, "shrinkB": 3})
    ax.set_xscale("log")
    ax.set_xticks(ns, [f"{n:,}" for n in ns])
    ax.minorticks_off()
    ax.set_xlim(ns[0] / 1.25, ns[-1] * 1.3)
    ax.set_ylim(0.30, 0.80)
    ax.set_xlabel("n (samples)")
    ax.set_ylabel("n × excess population MSBE")
    ax.set_title("H = 16, i.i.d.: n × excess MSBE stays flat (slope −1)", loc="left", fontsize=10)

    # Right: slopes with 95% bootstrap intervals.
    series = [("paper", "Paper, Table 6", PAPER, "D", True),
              ("seed0", "Seed 0 rerun", OURS, "o", True),
              ("seed1", "Seed 1, T = 40,000", OURS, "s", False),
              ("t80", "Seed 1, T = 80,000\nat n = 3,200, 6,400", T80, "D", True)]
    labels, ypos = [], []
    y = 0
    for H in (16, 32):
        for k, label, col, mk, fill in series:
            s, lo, hi = t80_slope[H] if k == "t80" else summ[k][str(H)]["msbe_slope"]
            bx.hlines(y, lo, hi, color=col, lw=2, zorder=2)
            bx.plot(s, y, mk, ms=7, color=col, mfc=col if fill else SURFACE, mec=col if not fill else SURFACE,
                    mew=1.4 if not fill else 1, zorder=3)
            bx.text(hi + 0.012, y, f"{s:.3f} [{lo:.3f}, {hi:.3f}]".replace("-", "−"), va="center", fontsize=7.5, color=INK2)
            labels.append(label)
            ypos.append(y)
            y += 1
        bx.text(-1.11, y - 4.35, f"H = {H}", fontsize=9, color=INK, va="center", fontweight="bold")
        y += 0.7
    bx.axvline(-1.0, color=INK2, lw=1, zorder=1)
    bx.axvline(-0.5, color=REF, lw=1, ls=(0, (4, 3)), zorder=1)
    bx.text(-1.0 + 0.008, y - 0.75, "−1 (theorem)", ha="left", va="center", fontsize=7.5, color=INK2)
    bx.text(-0.5 - 0.008, y - 0.75, "−1/2 (prior bounds)", ha="right", va="center", fontsize=7.5, color=INK2)
    bx.set_yticks(ypos, labels, fontsize=8)
    bx.set_ylim(y - 0.2, -1.1)
    bx.set_xlim(-1.12, -0.45)
    bx.set_xlabel("Slope of log excess MSBE on log n over n = 200–6,400")
    bx.set_title("Fitted slope, 95% bootstrap interval", loc="left", fontsize=10)
    for a_ in (ax, bx):
        a_.grid(True, axis="y" if a_ is ax else "x", color=GRID, lw=0.8)
        a_.set_axisbelow(True)
        for side in ("top", "right"):
            a_.spines[side].set_visible(False)
        a_.tick_params(length=0)
    fig.legend(handles=[hs["seed0"], hs["seed1"], hs["t80"]], loc="outside lower left", ncol=3, frameon=False,
               fontsize=8.5, labelcolor=INK2, handlelength=1.8, columnspacing=1.6)
    fig.savefig(out / "rate_check.png", facecolor=SURFACE, metadata={"Software": None})
    fig.savefig(out / "rate_check.svg", facecolor=SURFACE, metadata={"Date": None})
    for H in (16, 32):
        print(f"H = {H}: seed 1 slope recomputed from raw {np.round(check[H], 4)} (= summary.json); "
              f"with n = 3200, 6400 at T = 80,000: {np.round(t80_slope[H], 4)}")
    print(f"wrote {out}/rate_check.svg, .png and .csv")


if __name__ == "__main__":
    main()
