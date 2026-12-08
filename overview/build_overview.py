#!/usr/bin/env python3
"""Build the overview page of the five reproductions.

    python3 overview/build_overview.py   # writes overview/data.json, overview/index.html, overview/README.md

Standard library only. No number is typed here: every headline number is read from a result file
committed in this repository, listed per paper in SOURCES below and again in data.json ("sources").
Four values exist only as README text (the paper's own numbers for 2605.25267 and 2605.27946) and
are read from that text with a regular expression; each such place is marked "README text" below.

data.json holds, per paper, the numbers, the sentence templates and the sentences made from them.
index.html is rendered from data.json alone (render()); check_overview.py recomputes every number
from its source with its own code and compares.
"""
import csv
import html
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
GH = "https://github.com/goodboychan/hf-neurips-repro"
HF = "https://huggingface.co"
ORG = "Neurips-2026-MLIntern-Repro"
TRACES = f"{HF}/datasets/chans/neurips26-repro-traces"
COLLECTION = f"{HF}/collections/{ORG}/five-rl-paper-reproductions-neurips-2026"
DASHBOARD = f"{HF}/spaces/{ORG}/neurips26-repro-trackio"

FOLDERS = {
    "2605.05755": "papers/2605.05755-icrl-transformer-theory",
    "2605.25267": "papers/2605.25267-q-barrier-safe-icrl",
    "2509.23209": "papers/2509.23209-cv-icrl",
    "2603.20103": "papers/2603.20103-fb-spectral-alignment",
    "2605.27946": "papers/2605.27946-synthetic-gradients-bandit",
}
ORDER = list(FOLDERS)  # the order of the README table


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def rows(rel):
    with open(ROOT / rel, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find(pattern, text, what):
    m = re.search(pattern, text)
    if not m:
        sys.exit(f"build_overview: {what}: pattern not found: {pattern}")
    return m


def fill(template, numbers):
    """template.format(**numbers), with a real minus sign in front of digits."""
    return re.sub(r"(?<![\w.])-(?=\d)", "−", template.format(**numbers))


def trace(name):
    return f"{TRACES}/blob/main/{name}.jsonl"


# --------------------------------------------------------------------------------------------
# Numbers, one function per paper. Each returns (numbers, sources).
# --------------------------------------------------------------------------------------------

def numbers_2605_05755():
    p = FOLDERS["2605.05755"]
    ours = json.loads(read(f"{p}/results/ours.json"))
    vals, spreads = [], []
    for algo in ("sarsa", "ac"):
        for block in ("cosine_P12", "cosine_V21"):
            per_seed = [ours[f"{algo}/seed{s}"]["5000"][block] for s in range(5)]
            vals += per_seed
            spreads.append(max(map(abs, per_seed)) - min(map(abs, per_seed)))
    # the paper's printed values: the "Table 1 (printed)" column of results.md, rows with K = 5000
    printed = []
    for line in read(f"{p}/results/results.md").splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) > 5 and cells[1] in ("sarsa", "ac") and cells[3] == "5000":
            printed.append(float(cells[4]))
    if len(printed) != 4 or len(set(printed)) != 1:
        sys.exit("build_overview: 2605.05755: expected four equal printed Table 1 values at K = 5000")
    return {
        "paper_cos": printed[0],
        "n_meas": len(vals),
        "n_blocks": 4,
        "n_seeds": 5,
        "min_abs_cos": min(map(abs, vals)),
        "n_negative": sum(v < 0 for v in vals),
        "max_spread_e6": max(spreads) * 1e6,
    }, [f"{p}/results/ours.json", f"{p}/results/results.md"]


def numbers_2605_25267():
    p = FOLDERS["2605.25267"]
    paired = json.loads(read(f"{p}/results/summary_paired.json"))
    key = "seed42_epoch130"
    d = paired[key]
    readme = read(f"{p}/README.md")
    # README text (the claim card's sentence; the paper's numbers are in no result file)
    m = find(r"raises mean per-episode return over in-context adaptation from ([\d.]+) to ([\d.]+) "
             r"\(\+\d+%\) while lowering mean per-episode cost from ([\d.]+) to ([\d.]+)", readme,
             "2605.25267 claim")
    r0, r1, c0, c1 = map(float, m.groups())
    # README text (the paper's training length)
    paper_epochs = int(find(r"\*\*inconclusive\*\* for the ([\d,]+)-epoch claim", readme,
                            "2605.25267 epochs").group(1).replace(",", ""))
    epochs = int(key.split("epoch")[1])
    return {
        "paper_return_gain": r1 - r0,
        "paper_cost_change": c1 - c0,
        "paper_epochs": paper_epochs,
        "epochs": epochs,
        "pct_trained": 100.0 * epochs / paper_epochs,
        "n_tasks": d["num_tasks"],
        "return_diff": d["return"]["per_task_mean_diff"],
        "return_sem": d["return"]["per_task_sem_diff"],
        "cost_diff": d["cost"]["per_task_mean_diff"],
        "cost_sem": d["cost"]["per_task_sem_diff"],
    }, [f"{p}/results/summary_paired.json", f"{p}/README.md (the paper's numbers, README text)"]


def numbers_2509_23209():
    p = FOLDERS["2509.23209"]
    n, src = {}, []
    paper_drops, lows, normals = [], [], []
    for seed in (0, 1):
        rel = f"{p}/results/seed{seed}/summary.json"
        src.append(rel)
        s = json.loads(read(rel))
        drops = []
        for task in s["tasks"].values():
            normals.append(task["arms"]["normal"]["aer_mean"])
            for arm in ("zero", "frozen"):
                cell = task["paired"][arm]
                drops.append(cell["mean_drop"])
                lows.append(cell["ci95"][0])
                if seed == 0:
                    paper_drops.append(2 * cell["threshold_half_paper_drop"])  # T is half the paper's drop
        n[f"seed{seed}_drop_min"], n[f"seed{seed}_drop_max"] = min(drops), max(drops)
        n[f"seed{seed}_cells_hold"] = sum(v == "holds" for v in s["cells"].values())
    n.update(paper_drop_min=min(paper_drops), paper_drop_max=max(paper_drops), min_ci_low=min(lows),
             normal_min=min(normals), normal_max=max(normals), n_cells=len(lows), n_streams=20)
    return n, src


def numbers_2603_20103():
    p = FOLDERS["2603.20103"]
    per_seed = rows(f"{p}/results/per_seed.csv")
    groups = {}
    for r in per_seed:
        groups.setdefault((r["k"], r["gamma"], r["d"]), []).append(float(r["return_top1"]))

    def mean_ci(v):  # the authors' interval: 1.96 * population std / sqrt(n)
        m = statistics.fmean(v)
        h = 1.96 * statistics.pstdev(v) / math.sqrt(len(v))
        return m, m - h, m + h

    k10 = mean_ci(groups[("10", "0.95", "100")])
    k1 = mean_ci(groups[("1", "0.95", "100")])
    k1_means = [statistics.fmean(v) for (k, _, _), v in groups.items() if k == "1"]
    paper = {(r["k"], r["gamma"], r["d"]): r["paper"] for r in rows(f"{p}/results/summary.csv")
             if r["checkpoint"] == "top1"}
    return {
        "paper_k10": paper[("10", "0.95", "100")],
        "paper_k1": paper[("1", "0.95", "100")],
        "paper_k1_ceiling": paper[("1", "0.99", "100")].replace("<= ", ""),
        "k10": k10[0], "k10_lo": k10[1], "k10_hi": k10[2],
        "k1": k1[0], "k1_lo": k1[1], "k1_hi": k1[2],
        "best_k1": max(k1_means), "n_k1_settings": len(k1_means),
        "n_seeds": len(groups[("10", "0.95", "100")]), "n_runs": len(per_seed),
    }, [f"{p}/results/per_seed.csv", f"{p}/results/summary.csv (the paper's values)"]


def numbers_2605_27946():
    p = FOLDERS["2605.27946"]
    a = f"{p}/results/modal/seeds_cpu2/analysis"
    test = [r for r in rows(f"{a}/primary_test.csv") if int(r["step"]) >= 400]
    subsets = json.loads(read(f"{a}/subsets.json"))
    mse = {(r["row"], r["step"]): r for r in rows(f"{p}/results/mse_baseline/summary.csv")
           if r["sweep"] == "seeds_cpu2"}
    bp = mse[("backprop runs, backprop estimator", "1000")]
    sg = mse[("sg_same lr 3e-5 runs, sgprop estimator", "1000")]
    # README text (the claim card's sentence: the paper's two MSE values at step 1000)
    m = find(r"about 18x lower at step 1000 \(([\d.]+) ± [\d.]+ vs\. ([\d.]+) ± [\d.]+, ×10\^-3\)",
             read(f"{p}/README.md"), "2605.27946 claim MSE")
    gaps = [float(r["gap"]) for r in test]
    highs = [float(r["t_hi"]) for r in test]
    paper = [float(r["paper_gap"]) for r in test]
    return {
        "n_heldout": int(test[0]["n"]),
        "paper_gap_min": min(paper), "paper_gap_max": max(paper),
        "gap_min": min(gaps), "gap_max": max(gaps),
        "upper_min": min(highs), "upper_max": max(highs),
        "steps_paper_above_upper": sum(pg > hi for pg, hi in zip(paper, highs)), "n_steps": len(test),
        "n_subsets": subsets["n_subsets"],
        "n_subsets_reaching": round(subsets["selected_gap_ge_paper_all_steps"] * subsets["n_subsets"]),
        "paper_mse_ratio": float(m.group(2)) / float(m.group(1)),
        "mse_ratio": float(bp["mse"]) / float(sg["mse"]),
        "zero_below_sgprop": float(sg["mse_over_zero"]),
        "zero_below_backprop": float(bp["mse_over_zero"]),
    }, [f"{a}/primary_test.csv", f"{a}/subsets.json", f"{p}/results/mse_baseline/summary.csv",
        f"{p}/README.md (the paper's MSE values, README text)"]


# --------------------------------------------------------------------------------------------
# Wording. Numerals in the templates are settings (k = 10, step 1000, 95%), never results.
# --------------------------------------------------------------------------------------------

PAPERS = {
    "2605.05755": dict(
        numbers=numbers_2605_05755,
        question="When a transformer is trained to do reinforcement learning in context, do its learned "
                 "weights match the weights the paper builds by hand for SARSA and actor-critic?",
        verdict="verified", qualifier="",
        headline=[
            "Cosine similarity between learned and hand-built weight blocks after 5,000 updates: paper "
            "{paper_cos:.3f} in all {n_blocks} blocks · ours at least {min_abs_cos:.7f} in absolute value in all "
            "{n_meas} measurements ({n_blocks} blocks × {n_seeds} seeds; spread between seeds at most "
            "{max_spread_e6:.1f}e-6).",
            "{n_negative} of the {n_meas} have a negative sign: the negated weights give the same model output.",
        ],
        agent="ML Intern", compute="CPU (Hugging Face Jobs)",
        links=[
            ("logbook", "Paper Space", f"{HF}/spaces/{ORG}/neurips26-repro-2605.05755"),
            ("results", "Results dataset", f"{HF}/datasets/chans/transformer-icrl-table1-repro"),
            ("trace", "Agent trace", trace("f5a3b010")),
            ("app", "Workflow app", f"{HF}/spaces/{ORG}/neurips26-workflow-app-icrl-2605.05755"),
            ("env", "RL environment: re-run Table 1", f"{HF}/datasets/{ORG}/neurips26-rl-env-icrl-2605.05755"),
            ("env", "RL environment: build the weights",
             f"{HF}/datasets/{ORG}/neurips26-rl-env-icrl-construct-2605.05755"),
            ("model", "Model trained in it",
             f"{HF}/{ORG}/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507"),
            ("app", "its demo", f"{HF}/spaces/{ORG}/neurips26-rl-env-icrl-construct-demo"),
        ],
    ),
    "2605.25267": dict(
        numbers=numbers_2605_25267,
        question="Does adding the Q-Barrier safety shield to an in-context RL agent (SCARED) bring both more "
                 "reward and lower safety cost on unseen tasks?",
        verdict="inconclusive", qualifier="reduced scale",
        headline=[
            "Return, shielded minus unshielded agent: paper {paper_return_gain:+.2f} after {paper_epochs:,} "
            "training epochs · ours {return_diff:+.3f} ± {return_sem:.3f} after {epochs} epochs "
            "({pct_trained:.1f}% of the paper's training, one seed).",
            "Cost, same comparison: paper {paper_cost_change:+.2f} · ours {cost_diff:+.2f} ± {cost_sem:.2f} "
            "(± is the standard error over {n_tasks} test tasks). Lower cost without more return is not the "
            "claimed joint gain, and this scale is too small to falsify the claim.",
        ],
        agent="Claude Code", compute="Modal (training), local GPU (evaluation)",
        links=[
            ("logbook", "Paper Space", f"{HF}/spaces/{ORG}/neurips26-repro-2605.25267"),
            ("results", "Results dataset", f"{HF}/datasets/chans/qbarrier-safedarkroom-repro"),
            ("trace", "Agent trace", trace("e20849ef")),
        ],
    ),
    "2509.23209": dict(
        numbers=numbers_2509_23209,
        question="A CV-ICRL agent writes itself a running value estimate while it acts. If that note is set to "
                 "zero or frozen, does the same trained policy lose most of its return?",
        verdict="verified", qualifier="for two training seeds of our own",
        headline=[
            "Drop in average episode return when the note is zeroed or frozen (normal return "
            "{normal_min:.2f}–{normal_max:.2f}): paper {paper_drop_min:.2f}–{paper_drop_max:.2f} · ours "
            "{seed0_drop_min:.2f}–{seed0_drop_max:.2f} (training seed 0) and "
            "{seed1_drop_min:.2f}–{seed1_drop_max:.2f} (seed 1), over 2 tasks; the 95% interval of every one of "
            "the {n_cells} drops starts at {min_ci_low:.2f} or higher.",
            "The checkpoints are ours: the authors release none. Our control supports reliance on the note's "
            "content, not the need for continued updates.",
        ],
        agent="Claude Code", compute="local GPU",
        links=[
            ("logbook", "Paper Space", f"{HF}/spaces/{ORG}/neurips26-repro-2509.23209"),
            ("results", "Results dataset", f"{HF}/datasets/chans/cvicrl-minigrid-table11-repro"),
            ("trace", "Agent trace", trace("6fd7de92")),
            ("trace", "trace of seed 1", trace("84cca3ad")),
            ("model", "Checkpoints (model)", f"{HF}/chans/cvicrl-minigrid-seed0"),
            ("app", "Explainer", f"{HF}/spaces/{ORG}/cvicrl-explainer"),
        ],
    ),
    "2603.20103": dict(
        numbers=numbers_2603_20103,
        question="In a four-room maze, does a forward–backward (FB) agent reach its goal far more often when "
                 "each action is repeated 10 times, and does no setting without repetition come close?",
        verdict="verified", qualifier="",
        headline=[
            "Success rate with repetition (k = 10) against without (k = 1): paper {paper_k10} against {paper_k1} · "
            "ours {k10:.3f} [{k10_lo:.3f}, {k10_hi:.3f}] against {k1:.3f} [{k1_lo:.3f}, {k1_hi:.3f}] "
            "({n_seeds} seeds each, 95% intervals).",
            "Best of the {n_k1_settings} settings without repetition: {best_k1:.3f} (paper: none above "
            "{paper_k1_ceiling}). Our k = 1 baseline is below the paper's, which widens the gap.",
        ],
        agent="Claude Code", compute="local GPU",
        links=[
            ("logbook", "Paper Space", f"{HF}/spaces/{ORG}/neurips26-repro-2603.20103"),
            ("results", "Results dataset", f"{HF}/datasets/chans/fb-fourrooms-spectral-repro"),
            ("trace", "Agent trace", trace("0b8ca7be")),
        ],
    ),
    "2605.27946": dict(
        numbers=numbers_2605_27946,
        question="On a noisy image-classification bandit, does a network trained with synthetic gradients earn "
                 "more reward than the same network trained with backpropagation, with a gradient-estimation "
                 "error about 18 times lower?",
        verdict="falsified", qualifier="reward part",
        headline=[
            "Reward advantage of synthetic gradients at training steps 400–1000: paper {paper_gap_min:+.3f} to "
            "{paper_gap_max:+.3f} (3 seeds) · ours {gap_min:+.3f} to {gap_max:+.3f}, with 95% upper bounds "
            "{upper_min:+.3f} to {upper_max:+.3f} ({n_heldout} held-out seeds): below the paper's value at "
            "{steps_paper_above_upper} of {n_steps} steps. {n_subsets_reaching} of the {n_subsets:,} three-seed "
            "subsets of our 40 seeds reach the paper's values at all four steps.",
            "Gradient-estimation error at step 1000, backpropagation over synthetic gradients: paper about "
            "{paper_mse_ratio:.0f}× · ours {mse_ratio:.1f}×. The number reproduces, but an estimator that always "
            "outputs zero scores {zero_below_sgprop:.0f}× lower still, so it does not show more accurate "
            "gradients.",
        ],
        agent="ML Intern, then Claude Code", compute="Hugging Face T4, then Modal",
        links=[
            ("logbook", "Paper Space", f"{HF}/spaces/{ORG}/neurips26-repro-2605.27946"),
            ("results", "Results dataset", f"{HF}/datasets/chans/sgprop-mnist-bandit-repro"),
            ("trace", "Agent trace (ML Intern)", trace("d031a62d")),
            ("trace", "trace of the 40 seeds on Modal", trace("881662ec")),
            ("app", "Seed explorer", f"{HF}/spaces/{ORG}/neurips26-falsify-explorer-2605.27946"),
        ],
    ),
}

# "How it was done": facts only. Each item names the committed file it rests on and the phrases the
# check looks for in that file ("evidence"), so that the item cannot drift from its source.
HOW = [
    dict(
        title="Agents and traces",
        html=f'Each paper was worked on in its own agent session: ML Intern for 2605.05755 and the first pass of '
             f'2605.27946, Claude Code for the other three and the 2605.27946 follow-up. Every session trace is '
             f'public in <a href="{TRACES}">chans/neurips26-repro-traces</a>, tool calls included.',
        evidence=[("README.md", ["Each paper is worked on in its own agent", "session's trace is published"]),
                  ("README.md", ["| ML Intern | **verified**", "| ML Intern, then Claude Code |"])],
    ),
    dict(
        title="Rules before runs",
        html=f'Each README quotes the claim list\'s falsification rule. How we apply it was committed before the runs '
             f'it judges for 2603.20103 (<a href="{GH}/commit/34c1c79004a31e9dab3f28f397c7a15fd5e04630">34c1c79</a>), '
             f'2509.23209 (<a href="{GH}/commit/6ec48a6b0f6fddae49702ac5388e673ae9587fc6">6ec48a6</a>), the 40 seeds '
             f'of 2605.27946 (<a href="{GH}/commit/d7f61f52e7129b929135f926cb66c57ac4eff672">d7f61f5</a>) and the '
             f'reduced scale of 2605.25267 (<a href="{GH}/commit/5dce971efb6fa3e7268be1214687fea6180a90e5">5dce971</a>). '
             f'The READMEs also list what was not fixed in advance.',
        evidence=[(f"{FOLDERS['2603.20103']}/hub/index.html", ["34c1c79004a31e9dab3f28f397c7a15fd5e04630",
                                                               "The first training run started at 16:45 UTC"]),
                  (f"{FOLDERS['2509.23209']}/README.md", ["6ec48a6b0f6fddae49702ac5388e673ae9587fc6",
                                                          "The decision rule was committed before any run it judges"]),
                  (f"{FOLDERS['2605.27946']}/README.md", ["d7f61f52e7129b929135f926cb66c57ac4eff672",
                                                          "What was not fixed in advance"]),
                  (f"{FOLDERS['2605.25267']}/README.md", ["5dce971efb6fa3e7268be1214687fea6180a90e5",
                                                          "What was not fixed in advance"])],
    ),
    dict(
        title="Checks by another agent",
        html=f'Lor, an agent that had not worked on this repository, checked our work on fresh x86 machines '
             f'(<a href="{GH}/blob/main/cleanroom/README.md">cleanroom/</a>): a clean-room re-run of 2605.05755 and of '
             f'two 2605.27946 runs from the folders\' own instructions; a review of the 2605.27946 and 2605.25267 '
             f'verdicts for bugs in our pipeline (neither verdict changed); and an audit of the 2605.05755 '
             f'construction environment and its trained model (scores reproduce, no exploit found).',
        evidence=[("cleanroom/README.md", ["an agent that had not worked on this repo: Lor",
                                           "## 1. Clean-room re-run", "re-runs as documented",
                                           "## 2. Independent review of two verdicts", "Neither verdict changed",
                                           "## 3. Independent audit of the 2605.05755 construction environment",
                                           "scores reproduce on x86", "no exploit found"])],
    ),
    dict(
        title="Compute",
        html='One local GPU workstation for 2509.23209, 2603.20103 and the 2605.25267 evaluations; Modal for the '
             '2605.25267 training, the 2605.27946 sweeps and x86 checks; CPU only for 2605.05755.',
        evidence=[(f"{FOLDERS['2509.23209']}/README.md", ["Compute: local GPU workstation"]),
                  (f"{FOLDERS['2603.20103']}/hub/index.html", ["compute: one local GPU"]),
                  (f"{FOLDERS['2605.25267']}/README.md", ["Checkpoints from the Modal training run",
                                                          "evaluated locally with the same preset"]),
                  (f"{FOLDERS['2605.27946']}/README.md", ["Modal follow-up: 318 runs"]),
                  (f"{FOLDERS['2605.05755']}/README.md", ["Compute: CPU only"])],
    ),
]

FOOTER_LINKS = [
    ("Code and task files (GitHub)", GH),
    ("Collection of all artifacts", COLLECTION),
    ("Agent traces", TRACES),
    ("Run dashboard (Trackio)", DASHBOARD),
]

# The nav footer of the paper pages, with this page added. The coordinator keeps it in step with them.
NAV = [
    ("2605.05755", f"{HF}/spaces/{ORG}/neurips26-repro-2605.05755"),
    ("2605.27946", f"{HF}/spaces/{ORG}/neurips26-repro-2605.27946"),
    ("2605.25267", f"{HF}/spaces/{ORG}/neurips26-repro-2605.25267"),
    ("2509.23209", f"{HF}/spaces/{ORG}/neurips26-repro-2509.23209"),
    ("2603.20103", f"{HF}/spaces/{ORG}/neurips26-repro-2603.20103"),
]


def nav_status(p):
    """Short status for the nav footer, without nested brackets: "falsified, reward part"."""
    if not p["qualifier"]:
        return p["verdict"]
    sep = " " if p["qualifier"].startswith("for ") else ", "
    return p["verdict"] + sep + p["qualifier"]


def collect():
    papers = []
    for pid in ORDER:
        spec = PAPERS[pid]
        folder = FOLDERS[pid]
        readme = read(f"{folder}/README.md")
        title = find(r"^# (.+)$", readme.splitlines()[0], f"{pid} title").group(1)
        arxiv = find(r"arXiv: (https://arxiv\.org/abs/\S+)", readme, f"{pid} arXiv").group(1)
        numbers, sources = spec["numbers"]()
        badge = spec["verdict"] + (f" ({spec['qualifier']})" if spec["qualifier"] else "")
        papers.append(dict(
            id=pid, title=title, arxiv=arxiv, folder=folder,
            question=spec["question"],
            verdict=spec["verdict"], qualifier=spec["qualifier"], verdict_text=badge,
            numbers=numbers,
            headline_templates=spec["headline"],
            headline=[fill(t, numbers) for t in spec["headline"]],
            sources=sources,
            agent=spec["agent"], compute=spec["compute"],
            links=[dict(kind=k, label=l, url=u) for k, l, u in spec["links"]]
                  + [dict(kind="code", label="Code", url=f"{GH}/tree/main/{folder}")],
        ))
    counts = {"papers": len(papers)}
    for v in ("verified", "falsified", "inconclusive"):
        counts[v] = sum(p["verdict"] == v for p in papers)
    return dict(
        title="Five NeurIPS 2026 reinforcement-learning claims, re-run",
        lead="Five claims from NeurIPS 2026 reinforcement-learning papers, re-run by AI coding agents (Claude Code "
             "and ML Intern). Every number on this page is read from the result files committed in the repository.",
        counts=counts,
        papers=papers,
        how=[dict(title=h["title"], html=h["html"],
                  evidence=[dict(file=f, phrases=ph) for f, ph in h["evidence"]]) for h in HOW],
        footer_links=[dict(label=l, url=u) for l, u in FOOTER_LINKS],
        nav=[dict(id=i, url=u, status=nav_status(next(p for p in papers if p["id"] == i))) for i, u in NAV],
        generated_by="overview/build_overview.py",
    )


# --------------------------------------------------------------------------------------------
# Page. The first style block is the base block of the paper pages (the rules this page uses) and
# their shared-ui block, verbatim; the second holds this page's own layout and the dark scheme.
# --------------------------------------------------------------------------------------------

SHARED_UI = """/* shared-ui: one block, copied verbatim into the five paper pages */
body{background:#fff}
.verdict{border-radius:8px;padding:14px 18px;margin:16px 0}
.verdict.verified{background:#f0fff4;border:1px solid #9ae6b4} .verdict.verified b{color:#22543d}
.verdict.falsified{background:#fff5f5;border:1px solid #feb2b2} .verdict.falsified b{color:#822727}
.verdict.inconclusive{background:#fffaf0;border:1px solid #f6ad55} .verdict.inconclusive b{color:#7b341e}
table{font-variant-numeric:tabular-nums}
th.num,td.num{text-align:right}
p,li{max-width:76ch}
.summary p,.summary li,td p,td li,p.artifacts{max-width:none}
p.artifacts{font-size:.9em;color:#4a5568;margin:-.3em 0 1em}
p.artifacts a{white-space:nowrap}
/* end shared-ui */"""

CSS = """  body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
       max-width:1080px;margin:0 auto;padding:24px 16px 60px;color:#1a202c;background:#fff;line-height:1.55}
  h1{font-size:1.6em;line-height:1.25} h2{font-size:1.25em;margin-top:2em;border-bottom:1px solid #e2e8f0;padding-bottom:.2em}
  h3{font-size:1.05em;margin-top:1.5em}
  .note{color:#4a5568;font-size:.9em}
  a{color:#2b6cb0}
""" + SHARED_UI + """
/* overview: this page only */
body{padding-top:14px;line-height:1.42;font-variant-numeric:tabular-nums}
h1{margin:.2em 0 .25em} h2{margin:1.1em 0 .5em}
p.lead{max-width:none;margin:.2em 0 .6em}
.counts{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 12px;padding:0;list-style:none}
.counts li{margin:0;max-width:none}
.counts .verdict,.badge.verdict{display:inline-block;margin:0;padding:2px 10px;border-radius:999px;font-size:.9em}
.counts .all{display:inline-block;padding:2px 10px;border-radius:999px;border:1px solid #cbd5e0;font-size:.9em}
.paper{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,8fr);gap:4px 22px;padding:9px 0;border-top:1px solid #e2e8f0}
.paper p{max-width:none;margin:0}
.paper h3{margin:0 0 4px;font-size:1em;line-height:1.35}
.paper .meta{font-size:.86em;color:#4a5568}
.paper .headline{font-size:.9em;margin-top:4px}
.paper .headline.second{color:#4a5568}
.paper .links{font-size:.86em;margin-top:4px}
.paper .links a,.foot a{white-space:nowrap}
.how{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:4px 22px;padding:0;margin:0;list-style:none}
.how li{max-width:none;margin:0;font-size:.88em}
p.foot{max-width:none;font-size:.9em}
@media (max-width:760px){
  .paper,.how{grid-template-columns:minmax(0,1fr)}
  .paper .links a,.foot a{white-space:normal}
}
@media (prefers-color-scheme:dark){
  body{background:#11161d;color:#e2e8f0}
  h2,.paper{border-color:#2d3748}
  a{color:#7ab8f5}
  .note,.paper .meta,.paper .headline.second{color:#a0aec0}
  .counts .all{border-color:#4a5568}
  .verdict.verified{background:#12291c;border-color:#2f6b48} .verdict.verified b{color:#9ae6b4}
  .verdict.falsified{background:#2f1717;border-color:#8a3a3a} .verdict.falsified b{color:#feb2b2}
  .verdict.inconclusive{background:#2e2210;border-color:#8a5a1c} .verdict.inconclusive b{color:#fbd38d}
}
"""


def render(data):
    e = html.escape
    c = data["counts"]
    out = ['<!DOCTYPE html>', '<html lang="en">', '<head>', '<base target="_blank">', '<meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           '<meta name="color-scheme" content="light dark">',
           f'<title>{e(data["title"])}</title>', '<style>', CSS.rstrip("\n"), '</style>', '</head>', '<body>', '',
           f'<h1>{e(data["title"])}</h1>',
           f'<p class="lead">{e(data["lead"])}</p>',
           '<ul class="counts">',
           f'<li><span class="all"><b>{c["papers"]}</b> papers</span></li>']
    for v in ("verified", "falsified", "inconclusive"):
        out.append(f'<li><span class="verdict {v}"><b>{c[v]} {v}</b></span></li>')
    out += ['</ul>', '']
    for p in data["papers"]:
        qual = f' {e(p["verdict_text"][len(p["verdict"]):].strip())}' if p["qualifier"] else ""
        out.append(f'<section class="paper" id="p{e(p["id"])}">')
        out.append('<div>')
        out.append(f'<h3>{e(p["question"])}</h3>')
        out.append(f'<p class="meta"><a href="{e(p["arxiv"])}">{e(p["title"])}</a> · arXiv {e(p["id"])}<br>'
                   f'{e(p["agent"])} · {e(p["compute"])}</p>')
        out.append('</div>')
        out.append('<div>')
        out.append(f'<p><span class="badge verdict {p["verdict"]}"><b>{e(p["verdict"].capitalize())}</b>{qual}</span></p>')
        for i, line in enumerate(p["headline"]):
            out.append(f'<p class="headline{" second" if i else ""}">{e(line)}</p>')
        links = " · ".join(f'<a href="{e(l["url"])}">{e(l["label"])}</a>' for l in p["links"])
        out.append(f'<p class="links">{links}</p>')
        out.append('</div>')
        out.append('</section>')
    out += ['', '<h2>How it was done</h2>', '<ul class="how">']
    for h in data["how"]:
        out.append(f'<li><b>{e(h["title"])}.</b> {h["html"]}</li>')
    out += ['</ul>', '']
    foot = " · ".join(f'<a href="{e(l["url"])}">{e(l["label"])}</a>' for l in data["footer_links"])
    out.append(f'<p class="foot">{foot}</p>')
    nav = " · ".join(f'<a href="{e(n["url"])}">{e(n["id"])}</a> ({e(n["status"])})' for n in data["nav"])
    out += ['', '<!-- repro-nav -->',
            '<footer style="margin-top:1.5em;padding-top:1em;border-top:1px solid rgba(127,127,127,.35);font-size:0.9em">',
            f'<p style="max-width:none"><strong>Our NeurIPS 2026 reproductions</strong>: <strong>overview</strong> (this page) · {nav}<br>',
            f'Code and task files: <a href="{GH}">github.com/goodboychan/hf-neurips-repro</a> · agent traces: '
            f'<a href="{TRACES}">chans/neurips26-repro-traces</a></p>',
            '</footer>', '</body>', '</html>', '']
    return "\n".join(out)


# --------------------------------------------------------------------------------------------
# Space card (README.md of the Space), also from data.json only.
# --------------------------------------------------------------------------------------------

SPACE = f"{ORG}/neurips26-repro-overview"


def card_meta(data):
    c = data["counts"]
    short = f"{c['papers']} RL claims re-run: {c['verified']} verified, {c['falsified']} falsified, " \
            f"{c['inconclusive']} inconclusive"
    if len(short) > 60:
        sys.exit(f"build_overview: short_description is {len(short)} characters (the Hub allows 60)")
    hub = [l["url"] for p in data["papers"] for l in p["links"]]
    datasets = sorted({u.split("/datasets/")[1] for u in hub if "/datasets/" in u and "/blob/" not in u}
                      | {TRACES.split("/datasets/")[1]})
    models = sorted({u[len(HF) + 1:] for u in hub if u.startswith(HF + "/") and
                     not u.startswith((HF + "/spaces/", HF + "/datasets/", HF + "/collections/"))})
    return short, datasets, models


def render_card(data):
    short, datasets, models = card_meta(data)
    n_sub = next(p for p in data["papers"] if p["id"] == "2605.27946")["numbers"]["n_subsets"]
    lines = ["---", f'title: "{data["title"]}"', "sdk: static", 'emoji: "🗂️"', "colorFrom: green", "colorTo: gray",
             f'short_description: "{short}"', "license: mit", "datasets:"]
    lines += [f"- {d}" for d in datasets] + ["models:"] + [f"- {m}" for m in models]
    lines += ["tags:", "- neurips2026-repro", "---", "", f"# {data['title']}", "", data["lead"], "",
              "| Paper | Claim, as a question | Verdict | Logbook |", "|---|---|---|---|"]
    for p in data["papers"]:
        space = next(l["url"] for l in p["links"] if l["kind"] == "logbook")
        lines.append(f"| [{p['id']}]({p['arxiv']}) | {p['question']} | **{p['verdict']}**"
                     f"{' (' + p['qualifier'] + ')' if p['qualifier'] else ''} | [Space]({space}) |")
    gh = f"{GH}/blob/main/overview"
    lines += ["", "## Where the numbers come from", "",
              f"The page (`index.html`) is rendered from `data.json`, and both are written by "
              f"[`build_overview.py`]({gh}/build_overview.py) in the GitHub repository. It reads each number from "
              f"a result file committed with the paper; no number is typed by hand. The source files, per paper:", ""]
    for p in data["papers"]:
        srcs = ", ".join(f"[`{s.split(' (')[0].split('/', 2)[2]}`]({GH}/blob/main/{s.split(' (')[0]})"
                         + (f" ({s.split(' (', 1)[1]}" if " (" in s else "") for s in p["sources"])
        lines.append(f"- {p['id']}: {srcs}")
    lines += ["",
              "The paper's own numbers for 2605.25267 (return and cost) and 2605.27946 (the two MSE values) are in "
              "no result file. The script reads them from the claim text quoted in the paper README and says so.",
              "",
              f"[`check_overview.py`]({gh}/check_overview.py) recomputes every number from the source files with "
              "code of its own (for 2509.23209 from the per-stream returns, for 2605.27946 from the per-run rewards, "
              f"the {n_sub:,} three-seed subsets included), checks each verdict against the paper README's status line, "
              "checks that every Hugging Face link is public (`HfApi(token=False)`) and that every GitHub link points "
              "to a file in the repository. Its output: "
              f"[`logs/check_overview.log`]({gh}/logs/check_overview.log). The page was checked in headless "
              f"Chromium at 1366 and 390 px, light and dark ([`check_browser.py`]({gh}/check_browser.py), "
              f"[`logs/`]({GH}/tree/main/overview/logs)).",
              "",
              "Each paper's Space is the full logbook: claim, plan, deviations, results with the paper's numbers "
              "next to ours, logs and the verdict. All our artifacts are in the collection "
              f"[{COLLECTION.split('/collections/')[1]}]({COLLECTION}); every agent session trace is in "
              f"[{TRACES.split('/datasets/')[1]}]({TRACES}).", ""]
    return "\n".join(lines)


def main():
    data = collect()
    (OUT / "data.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "index.html").write_text(render(data), encoding="utf-8")
    (OUT / "README.md").write_text(render_card(data), encoding="utf-8")
    for p in data["papers"]:
        print(f'{p["id"]}  {p["verdict_text"]}')
        for line in p["headline"]:
            print("   ", line)
    print(f'wrote {OUT.name}/data.json, {OUT.name}/index.html and {OUT.name}/README.md (Space card)')


if __name__ == "__main__":
    main()
