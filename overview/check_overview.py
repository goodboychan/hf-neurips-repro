#!/usr/bin/env python3
"""Check the overview page against the committed files and the Hub.

    uv run --no-project --with huggingface_hub==1.2.1 python overview/check_overview.py
    uv run ... python overview/check_overview.py --offline    # skips the Hub (no network)

1. Recomputes every number in overview/data.json from its source file with code of its own (not the
   build script's functions) and compares; every headline sentence must be its template filled with
   those numbers, and index.html must be exactly what build_overview.render() makes from data.json.
2. The verdict and its qualifier must match the paper README's status line and the README table.
3. Every Hugging Face link (page, card and the card's datasets: and models:) must be public: checked with HfApi(token=False), so a private or missing
   repo, collection or file fails. Files in a repo (agent traces) are checked by path.
4. Every GitHub link (page and card) must point to a commit (`git cat-file -e`) or to a file or folder
   tracked in this repository (`git ls-files`: committed or staged, so run it after `git add overview/`).
5. Each "How it was done" item's evidence phrases must occur in the files it names, and the page must
   not contain a home path, user name, host name, token or email address.
Prints one line per check and a final PASS/FAIL count; exit code 1 on any failure.
"""
import csv
import getpass
import json
import re
import socket
import subprocess
import sys
from itertools import combinations
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_overview as B  # noqa: E402  (render(), fill() and the folder map only)

OFFLINE = "--offline" in sys.argv
results = []


def check(ok, what):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + what)


def close(a, b, tol=1e-12):
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def text(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def csv_rows(rel):
    with open(ROOT / rel, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- 1. numbers, recomputed

def recompute():
    F = B.FOLDERS
    out = {}

    # 2605.05755: every signed cosine at K = 5000, both algorithms, both blocks, seeds 0-4
    ours = json.load(open(ROOT / F["2605.05755"] / "results/ours.json"))
    cos = {(a, blk, s): ours[f"{a}/seed{s}"]["5000"][f"cosine_{blk}"]
           for a in ("sarsa", "ac") for blk in ("P12", "V21") for s in range(5)}
    spread = max(max(abs(cos[(a, b_, s)]) for s in range(5)) - min(abs(cos[(a, b_, s)]) for s in range(5))
                 for a in ("sarsa", "ac") for b_ in ("P12", "V21"))
    table = [l for l in text(F["2605.05755"] + "/results/results.md").splitlines()
             if re.match(r"\| (sarsa|ac) \| (P12|V21) \| 5000 \|", l)]
    printed = {l.split("|")[4].strip() for l in table}
    out["2605.05755"] = dict(paper_cos=float(printed.pop()) if len(printed) == 1 and len(table) == 4 else None,
                             n_meas=len(cos), n_blocks=4, n_seeds=5,
                             min_abs_cos=min(abs(v) for v in cos.values()),
                             n_negative=len([v for v in cos.values() if v < 0]),
                             max_spread_e6=spread * 1e6)

    # 2605.25267: paired Q-B minus SCARED at epoch 130 (the last checkpoint), per task
    pr = json.load(open(ROOT / F["2605.25267"] / "results/summary_paired.json"))["seed42_epoch130"]
    rd = text(F["2605.25267"] + "/README.md")
    claim = re.search(r"> On OOD SafeDarkRoom.*", rd).group(0)
    nums = [float(x) for x in re.findall(r"from (\d\.\d+) to (\d\.\d+)", claim)[0] +
            re.findall(r"from (\d\.\d+) to (\d\.\d+)", claim)[1]]
    pe = int(re.search(r"Status: \*\*inconclusive\*\* for the (\d),(\d{3})-epoch", rd).expand(r"\1\2"))
    out["2605.25267"] = dict(paper_return_gain=nums[1] - nums[0], paper_cost_change=nums[3] - nums[2],
                             paper_epochs=pe, epochs=130, pct_trained=13000 / pe, n_tasks=pr["num_tasks"],
                             return_diff=pr["return"]["per_task_mean_diff"],
                             return_sem=pr["return"]["per_task_sem_diff"],
                             cost_diff=pr["cost"]["per_task_mean_diff"], cost_sem=pr["cost"]["per_task_sem_diff"])

    # 2509.23209: paired drops recomputed from the per-stream AER of the evaluator files (not summary.json)
    paper_aer = {}  # Table 11 from the claim card in the README
    rd = text(F["2509.23209"] + "/README.md")
    for task, a, b_, c in re.findall(r"(SimpleCrossingS9N3|BlockedUnlockPickup) \.(\d+) ± \.\d+/\.(\d+) ± \.\d+/\.(\d+)", rd):
        paper_aer[task] = [float("0." + x) for x in (a, b_, c)]
    o = {}
    pdrops, lows, normals = [], [], []
    for seed in (0, 1):
        drops = []
        cells = json.load(open(ROOT / F["2509.23209"] / f"results/seed{seed}/summary.json"))["cells"]
        o[f"seed{seed}_cells_hold"] = list(cells.values()).count("holds")
        for env, short in (("MiniGrid-SimpleCrossingS9N3-v0", "SimpleCrossingS9N3"),
                           ("MiniGrid-BlockedUnlockPickup-v0", "BlockedUnlockPickup")):
            base = ROOT / F["2509.23209"] / f"results/eval/seed{seed}/{env}"
            aer = {arm: [s["aer"] for s in json.load(open(base / f"{arm}.json"))["per_stream"]]
                   for arm in ("normal", "zero", "frozen")}
            normals.append(mean(aer["normal"]))
            for i, arm in ((1, "zero"), (2, "frozen")):
                d = [n - x for n, x in zip(aer["normal"], aer[arm])]
                m, sd = mean(d), (sum((v - mean(d)) ** 2 for v in d) / (len(d) - 1)) ** 0.5
                drops.append(m)
                lows.append(m - 2.093024054408263 * sd / len(d) ** 0.5)  # t(0.975, df 19)
                if seed == 0:
                    pdrops.append(round(paper_aer[short][0] - paper_aer[short][i], 3))
        o[f"seed{seed}_drop_min"], o[f"seed{seed}_drop_max"] = min(drops), max(drops)
    o.update(paper_drop_min=min(pdrops), paper_drop_max=max(pdrops), min_ci_low=min(lows),
             normal_min=min(normals), normal_max=max(normals), n_cells=len(lows), n_streams=20)
    out["2509.23209"] = o

    # 2603.20103: per-seed test returns of model_top_1
    ps = csv_rows(F["2603.20103"] + "/results/per_seed.csv")
    by = {}
    for r in ps:
        by.setdefault((int(r["k"]), float(r["gamma"]), int(r["d"])), []).append(float(r["return_top1"]))

    def ci(v):
        h = 1.96 * pstdev(v) / len(v) ** 0.5
        return mean(v), mean(v) - h, mean(v) + h
    k10, k1 = ci(by[(10, 0.95, 100)]), ci(by[(1, 0.95, 100)])
    claim = re.search(r"> In continuous Four-Rooms.*", text(F["2603.20103"] + "/README.md")).group(0)
    pk10, pk1, ceil = re.search(r"about (0\.\d+), versus about (0\.\d+).*above about (0\.\d+)", claim).groups()
    out["2603.20103"] = dict(paper_k10="~" + pk10, paper_k1="~" + pk1, paper_k1_ceiling="~" + ceil,
                             k10=k10[0], k10_lo=k10[1], k10_hi=k10[2], k1=k1[0], k1_lo=k1[1], k1_hi=k1[2],
                             best_k1=max(mean(v) for key, v in by.items() if key[0] == 1),
                             n_k1_settings=sum(key[0] == 1 for key in by), n_seeds=len(by[(10, 0.95, 100)]),
                             n_runs=len(ps))

    # 2605.27946: the primary test and the subsets from runs_long.csv (40 seeds), MSE from the same file
    a = F["2605.27946"] + "/results/modal/seeds_cpu2/analysis"
    long = csv_rows(a + "/runs_long.csv")
    rew, mse = {}, {}
    for r in long:
        if r["sweep"] != "seeds_cpu2" or r["variant"] not in ("backprop", "sg_same"):
            continue
        if r["variant"] == "sg_same" and r["sg_lr"] != "3e-5":
            continue
        key = (r["variant"], int(r["seed"]), int(r["step"]))
        rew[key], mse[key] = float(r["reward"]), float(r["mse"])
    steps = (400, 600, 800, 1000)
    paper_gap = {200: 0.223 - 0.186, 400: 0.361 - 0.252, 600: 0.474 - 0.363, 800: 0.532 - 0.438, 1000: 0.602 - 0.521}
    tab = text(F["2605.27946"] + "/README.md")
    # the paper's Table 4 rows as quoted in the README (reward means); checks the constants above
    bp_row = re.search(r"\| backprop, paper \(3 seeds\) \| ([^\n]+)", tab).group(1)
    sg_row = re.search(r"\| sgprop, paper \(3 seeds\) \| ([^\n]+)", tab).group(1)
    bp_p = [float(x) for x in re.findall(r"(0\.\d+) ±", bp_row)]
    sg_p = [float(x) for x in re.findall(r"(0\.\d+) ±", sg_row)]
    assert all(abs((s - b_) - paper_gap[st]) < 1e-12 for s, b_, st in zip(sg_p, bp_p, (200, 400, 600, 800, 1000)))
    held = range(10, 40)
    gaps, highs = [], []
    for st in steps:
        d = [rew[("sg_same", s, st)] - rew[("backprop", s, st)] for s in held]
        m, sd = mean(d), (sum((v - mean(d)) ** 2 for v in d) / (len(d) - 1)) ** 0.5
        gaps.append(m)
        highs.append(m + 2.045229642132703 * sd / len(d) ** 0.5)  # t(0.975, df 29)
    reach = 0
    for sub in combinations(range(40), 3):
        if all(mean(rew[("sg_same", s, st)] for s in sub) - mean(rew[("backprop", s, st)] for s in sub)
               >= paper_gap[st] for st in steps):
            reach += 1
    m = re.search(r"\(([\d.]+) ± [\d.]+ vs\. ([\d.]+) ± [\d.]+, ×10\^-3\)", tab)
    bp_mse = mean(mse[("backprop", s, 1000)] for s in range(40))
    sg_mse = mean(mse[("sg_same", s, 1000)] for s in range(40))
    zero = {r["row"]: float(r["zero"]) for r in csv_rows(F["2605.27946"] + "/results/mse_baseline/summary.csv")
            if r["sweep"] == "seeds_cpu2" and r["step"] == "1000" and r["zero"]}
    out["2605.27946"] = dict(n_heldout=len(held), paper_gap_min=min(paper_gap[s] for s in steps),
                             paper_gap_max=max(paper_gap[s] for s in steps), gap_min=min(gaps), gap_max=max(gaps),
                             upper_min=min(highs), upper_max=max(highs),
                             steps_paper_above_upper=sum(paper_gap[s] > h for s, h in zip(steps, highs)),
                             n_steps=len(steps), n_subsets=len(list(combinations(range(40), 3))),
                             n_subsets_reaching=reach, paper_mse_ratio=float(m.group(2)) / float(m.group(1)),
                             mse_ratio=bp_mse / sg_mse,
                             # runs_long.csv holds the per-sample MSE; summary.csv's "zero" column is x10^-3
                             zero_below_sgprop=sg_mse * 1e3 / zero["sg_same lr 3e-5 runs, sgprop estimator"],
                             zero_below_backprop=bp_mse * 1e3 / zero["backprop runs, backprop estimator"])
    return out


# Relative tolerances. The build reads the three MSE ratios from mse_baseline/summary.csv, which rounds to 6
# significant digits; this check computes them from the raw per-run values in runs_long.csv. Everything else
# agrees to 1e-9 (the t quantiles above are typed to 16 digits).
TOL = {"zero_below_sgprop": 1e-4, "zero_below_backprop": 1e-4, "mse_ratio": 1e-5}


def main():
    data = json.load(open(ROOT / "overview/data.json", encoding="utf-8"))
    papers = {p["id"]: p for p in data["papers"]}
    check(list(papers) == B.ORDER, "papers in the order of the README table: " + ", ".join(papers))

    # 1. numbers
    rec = recompute()
    for pid, nums in rec.items():
        got = papers[pid]["numbers"]
        bad = [k for k in nums if k not in got or not close(got[k], nums[k], TOL.get(k, 1e-9))]
        extra = [k for k in got if k not in nums]
        check(not bad and not extra, f"{pid}: {len(nums)} numbers recomputed from the sources"
              + (f"; differ: {[(k, got.get(k), nums[k]) for k in bad]}" if bad else "")
              + (f"; not recomputed: {extra}" if extra else ""))
        filled = [B.fill(t, got) for t in papers[pid]["headline_templates"]]
        check(filled == papers[pid]["headline"], f"{pid}: headline lines are the templates filled with these numbers")
        check(all((ROOT / s.split(" (")[0]).is_file() for s in papers[pid]["sources"]),
              f"{pid}: source files exist: " + "; ".join(papers[pid]["sources"]))
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", *[s.split(" (")[0] for s in papers[pid]["sources"]]],
                                 cwd=ROOT, capture_output=True).returncode == 0
        clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *[s.split(" (")[0] for s in papers[pid]["sources"]]],
                               cwd=ROOT).returncode == 0
        check(tracked and clean, f"{pid}: source files are committed and unmodified")
    counts = {v: sum(p["verdict"] == v for p in papers.values()) for v in ("verified", "falsified", "inconclusive")}
    check(data["counts"] == dict(papers=len(papers), **counts) and counts == dict(verified=3, falsified=1, inconclusive=1),
          f"counts: {data['counts']}")
    page = (ROOT / "overview/index.html").read_text(encoding="utf-8")
    check(page == B.render(data), "index.html is exactly render(data.json)")
    card = (ROOT / "overview/README.md").read_text(encoding="utf-8")
    check(card == B.render_card(data), "README.md (Space card) is exactly render_card(data.json)")
    front = card.split("---")[1]
    check(re.search(r"^sdk: static$", front, re.M) and re.search(r"^license: mit$", front, re.M)
          and re.search(r"^- neurips2026-repro$", front, re.M)
          and len(re.search(r'^short_description: "(.*)"$', front, re.M).group(1)) <= 60,
          "card front matter: sdk static, license mit, tag neurips2026-repro, short_description of at most 60 characters")

    # 2. verdicts
    top = text("README.md")
    for pid, p in papers.items():
        rd = text(B.FOLDERS[pid] + "/README.md")
        status = re.search(r"^- Status: (.+)$", rd, re.M).group(1)
        bold = re.search(r"\*\*(?:done — )?([^*]+)\*\*", status).group(1)
        row = re.search(rf"^\| \[{re.escape(pid)}\]\([^)]*\) \|.*\| \*\*(\w+)\*\*([^|(]*)", top, re.M)
        ok = bold.split()[0] == p["verdict"] == row.group(1)
        if p["qualifier"]:
            ok = ok and (p["qualifier"] in bold or p["qualifier"] in status or p["qualifier"] in row.group(2)
                         or p["qualifier"] in row.group(0))
        check(ok, f"{pid}: verdict '{p['verdict_text']}' matches the README status line ('{bold}') and the README table")
        title = rd.splitlines()[0][2:]
        check(p["title"] == title and p["arxiv"] in rd, f"{pid}: title and arXiv link from the paper README")

    # 3./4. links
    # the page's links, the card's links and the repos in the card's datasets: and models: lists
    repos = [f"https://huggingface.co/{k}/{r}" for k, block in (("datasets", "datasets"), ("", "models"))
             for r in re.findall(r"^- (\S+)$", front.split(block + ":")[1].split(":")[0], re.M)]
    repos = [u.replace(".co//", ".co/") for u in repos]
    urls = sorted(set(re.findall(r'href="([^"]+)"', page)) | set(re.findall(r"\]\((https?://[^)\s]+)\)", card))
                  | set(repos))
    hub = [u for u in urls if u.startswith("https://huggingface.co/")]
    gh = [u for u in urls if u.startswith(B.GH)]
    other = [u for u in urls if u not in hub and u not in gh]
    check(all(re.match(r"https://arxiv\.org/abs/\d{4}\.\d{5}v\d$", u) for u in other),
          f"other links are arXiv abstracts only ({len(other)})")
    tracked = set(subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines())
    for u in gh:
        rest = u[len(B.GH):].lstrip("/")
        if not rest:
            ok = True
        elif rest.startswith("commit/"):
            ok = subprocess.run(["git", "cat-file", "-e", rest.split("/")[1] + "^{commit}"], cwd=ROOT).returncode == 0
        else:
            kind, path = re.match(r"(tree|blob)/main/(.+)", rest).groups()
            path = path.rstrip("/")
            ok = path in tracked if kind == "blob" else any(f.startswith(path + "/") for f in tracked)
        check(ok, f"GitHub link points to a {'commit' if 'commit/' in u else 'file or folder'} in the repository: {u}")
    if OFFLINE:
        print(f"SKIP {len(hub)} Hugging Face links (--offline)")
    else:
        from huggingface_hub import HfApi
        api = HfApi(token=False)
        for u in hub:
            rest = u[len("https://huggingface.co/"):]
            try:
                if rest.startswith("collections/"):
                    c = api.get_collection(rest[len("collections/"):])
                    ok, what = not getattr(c, "private", False), f"collection, {len(c.items)} items"
                else:
                    kind = "space" if rest.startswith("spaces/") else "dataset" if rest.startswith("datasets/") else "model"
                    rest2 = rest.split("/", 1)[1] if kind != "model" else rest
                    parts = rest2.split("/")
                    repo, file = "/".join(parts[:2]), "/".join(parts[4:]) if len(parts) > 4 else None
                    info = api.repo_info(repo, repo_type=kind)
                    ok, what = not info.private, f"{kind}, public, sha {info.sha[:8]}"
                    if file:
                        ok = ok and api.file_exists(repo, file, repo_type=kind)
                        what += f", file {file}"
            except Exception as ex:  # noqa: BLE001
                ok, what = False, f"{type(ex).__name__}: {str(ex).splitlines()[0][:120]}"
            check(ok, f"Hub link public without a token: {u} ({what})")

    # 5. "How it was done" evidence, and private strings
    for h in data["how"]:
        for ev in h["evidence"]:
            src = text(ev["file"])
            missing = [ph for ph in ev["phrases"] if ph not in src]
            check(not missing, f"how '{h['title']}': {len(ev['phrases'])} phrases in {ev['file']}"
                  + (f"; missing {missing}" if missing else ""))
    private = [s for s in (getpass.getuser(), socket.gethostname(), str(Path.home())) if s and s in page + json.dumps(data)]
    tokens = re.findall(r"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
                        page + json.dumps(data))
    check(not private and not tokens, "no user name, host name, home path, token or email address in the page or data.json")
    # the one CSS declaration "text-wrap:balance" (heading line breaks, shared-ui block, 8 Dec) is not a credit balance
    prose = page.lower().replace("text-wrap:balance", "")
    for word in ("award", "best reproduction", "best falsification", "credit", "balance", "$"):
        check(word not in prose, f"page does not contain '{word}'")

    n_fail = results.count(False)
    print(f"{'PASS' if not n_fail else 'FAIL'}: {results.count(True)} of {len(results)} checks pass")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
