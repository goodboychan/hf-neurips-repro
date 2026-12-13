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
            "Cosine similarity between learned and hand-built weight blocks after training on 5,000 sampled MDP "
            "tasks (K = 5,000): paper {paper_cos:.3f} in all {n_blocks} blocks · ours at least {min_abs_cos:.7f} in absolute value in all "
            "{n_meas} measurements ({n_blocks} blocks × {n_seeds} seeds; spread between seeds at most "
            "{max_spread_e6:.1f}e-6).",
            "{n_negative} of the {n_meas} have a negative sign: the negated weights give the same model output.",
        ],
        agent="ML Intern", compute="CPU (Hugging Face Jobs)",
        links=[
            ("logbook", "Logbook", f"{HF}/spaces/{ORG}/neurips26-repro-2605.05755"),
            ("results", "Data", f"{HF}/datasets/chans/transformer-icrl-table1-repro"),
            ("trace", "Trace", trace("f5a3b010")),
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
            ("logbook", "Logbook", f"{HF}/spaces/{ORG}/neurips26-repro-2605.25267"),
            ("results", "Data", f"{HF}/datasets/chans/qbarrier-safedarkroom-repro"),
            ("trace", "Trace", trace("e20849ef")),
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
            ("logbook", "Logbook", f"{HF}/spaces/{ORG}/neurips26-repro-2509.23209"),
            ("results", "Data", f"{HF}/datasets/chans/cvicrl-minigrid-table11-repro"),
            ("trace", "Trace", trace("6fd7de92")),
            ("app", "Explainer", f"{HF}/spaces/{ORG}/cvicrl-explainer"),
            ("model", "Checkpoints (model)", f"{HF}/chans/cvicrl-minigrid-seed0"),
            ("trace", "trace of seed 1", trace("84cca3ad")),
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
            ("logbook", "Logbook", f"{HF}/spaces/{ORG}/neurips26-repro-2603.20103"),
            ("results", "Data", f"{HF}/datasets/chans/fb-fourrooms-spectral-repro"),
            ("trace", "Trace", trace("0b8ca7be")),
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
            ("logbook", "Logbook", f"{HF}/spaces/{ORG}/neurips26-repro-2605.27946"),
            ("results", "Data", f"{HF}/datasets/chans/sgprop-mnist-bandit-repro"),
            ("trace", "Trace", trace("d031a62d")),
            ("app", "Seed explorer", f"{HF}/spaces/{ORG}/neurips26-falsify-explorer-2605.27946"),
            ("trace", "trace of the 40 seeds on Modal", trace("881662ec")),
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
                  (f"{FOLDERS['2603.20103']}/hub/index.html", ["<dt>Compute</dt><dd>one local GPU"]),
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

SHARED_UI = """/* shared-ui: one block, copied verbatim into the six paper pages and the overview (scripts/ui_sync_pages.py) */
@font-face{font-family:"Repro Serif";src:url("fonts/ReproSerif-Roman.woff2") format("woff2");font-weight:400 700;font-style:normal;font-display:swap}
@font-face{font-family:"Repro Serif";src:url("fonts/ReproSerif-Italic.woff2") format("woff2");font-weight:400;font-style:italic;font-display:swap}
:root{color-scheme:light dark;--ink:#1a202c;--muted:#4a5568;--bg:#fff;--wash:#f4f6f9;--zebra:#fafbfc;--rule:#dde3ea;--link:#2b6cb0;
  --ok:#276749;--no:#c53030;--mid:#975a16;--paper:#f47230;--ours:#257de0;--measure:40rem;
  --serif:"Repro Serif",Georgia,Cambria,"Times New Roman",serif;
  --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,"Liberation Mono",monospace}
@media (prefers-color-scheme:dark){:root{--ink:#e2e8f0;--muted:#a3b1c2;--bg:#12171e;--wash:#1a212b;--zebra:#151b23;--rule:#2d3748;
  --link:#7ab8f5;--ok:#68d391;--no:#fc8181;--mid:#f6ad55}}
body{font-family:var(--serif);font-size:17px;line-height:1.6;color:var(--ink);background:var(--bg);
  font-variant-numeric:lining-nums tabular-nums;-webkit-text-size-adjust:100%;text-size-adjust:100%}
h1,h2,h3{font-family:var(--serif);font-weight:600;line-height:1.25;color:var(--ink)}
h1{font-size:1.75em;margin:.4em 0 .15em;max-width:32em;text-wrap:balance}
p,li{text-wrap:pretty}
.nw{white-space:nowrap}
h2{font-size:1.3em;margin:2.2em 0 .6em;padding-bottom:.25em;border-bottom:1px solid var(--rule)}
h3{font-size:1.08em;margin:1.7em 0 .4em}
p,li,dl.prov,.quote,.verdict,.plain{max-width:var(--measure)}
.summary p,.summary li,td p,td li,.answer p,.plain li{max-width:none}
p{margin:.75em 0} li{margin:.35em 0}
a{color:var(--link);text-decoration-thickness:1px;text-underline-offset:.15em}
a:focus-visible,summary:focus-visible{outline:2px solid var(--link);outline-offset:2px;border-radius:2px}
.note,figcaption{color:var(--muted)}
code,pre{font-family:var(--mono);font-variant-numeric:normal}
code{background:var(--wash);color:var(--ink);border-radius:3px;padding:.05em .35em;font-size:max(12px,.84em)}
sup,sub{font-size:max(12px,.75em);line-height:0}
pre{background:var(--wash);color:var(--ink);border:1px solid var(--rule);border-radius:6px;font-size:max(12px,.78em);line-height:1.45}
pre code{background:none;padding:0;font-size:1em}
table{font-family:var(--sans);font-size:.8em;line-height:1.45;font-variant-numeric:lining-nums tabular-nums}
th,td{border:1px solid var(--rule)}
th{background:var(--wash);color:var(--ink);font-weight:600}
tr:nth-child(even){background:var(--zebra)}
th.num,td.num{text-align:right}
figure img{box-sizing:border-box;max-width:100%;height:auto;background:#fff;border:1px solid var(--rule);border-radius:6px}
figcaption{font-size:.84em;line-height:1.5}
details{border-color:var(--rule)!important}
.quote{background:none;border:0;border-left:2px solid var(--rule);padding:.05em 0 .05em 1.1em;margin:1em 0;color:var(--ink)}
.verdict,.summary{background:none;border:0;border-left:4px solid var(--v,var(--rule));border-radius:0;padding:.1em 0 .2em 1em;margin:1.2em 0}
.verified{--v:var(--ok)} .falsified{--v:var(--no)} .inconclusive{--v:var(--mid)}
.verdict b,.summary .headline{color:var(--ink)} .verdict>b:first-child,.summary .headline b{color:var(--v)}
.plain,.rerun{background:none;border:0;border-radius:0;border-top:1px solid var(--rule);border-bottom:1px solid var(--rule);padding:.3em 0 .5em}
.plain .plain-h,.rerun>p:first-child{font-family:var(--sans);font-size:.85em}
table.rr tr{background:transparent;border-color:var(--rule)}
p.artifacts{font-family:var(--sans);font-size:.82em;color:var(--muted);margin:.4em 0 .5em;max-width:none}
p.artifacts a{white-space:nowrap}
p.artifacts a,dl.prov a,nav.toc a,p.foot a,footer a{display:inline-block;padding:3px 0;margin:2px 0}
.scroll{overflow-x:auto}
p.kind{font-family:var(--sans);font-size:.95em;color:var(--muted);margin:0 0 .9em}
dl.prov{display:grid;grid-template-columns:7em minmax(0,1fr);align-items:baseline;gap:0 1em;margin:.4em 0 1.6em;font-family:var(--sans);font-size:.8em;line-height:1.5;color:var(--muted)}
dl.prov dt{color:var(--ink);font-weight:600} dl.prov dd{margin:0;overflow-wrap:anywhere}
dl.prov code{font-size:.95em}
.answer{border-left:4px solid var(--v);padding:.1em 0 .2em 1em;margin:.9em 0 .7em}
.answer .verdict-line{margin:0 0 .25em}
.answer.bare{border-left:0;padding-left:0}
.answer .headline{margin:.15em 0}
.answer-row{display:flex;flex-wrap:wrap;align-items:flex-start;gap:.5em 2.2em}
.answer-row .headline{flex:1 1 20rem;max-width:var(--measure)}
.badge{font-family:var(--sans);font-size:.92em;color:var(--muted)}
.badge b{color:var(--v);font-weight:700}
.badge b::before{content:"";display:inline-block;width:.6em;height:.6em;margin-right:.45em;border-radius:2px;background:var(--v)}
svg.mark{display:block;flex:0 0 auto;max-width:100%;height:auto;margin:.2em 0;overflow:visible}
svg.mark text{font-family:var(--sans);font-size:12px;color:var(--muted);fill:currentColor;font-variant-numeric:lining-nums tabular-nums}
svg.mark .lab{color:var(--ink)}
svg.mark .ax{stroke:var(--rule);stroke-width:1} svg.mark .zero{stroke:var(--muted);stroke-width:1}
svg.mark .p{fill:var(--paper);stroke:var(--paper)} svg.mark .o{fill:var(--ours);stroke:var(--ours)}
svg.mark line.p,svg.mark line.o{fill:none;stroke-width:2;stroke-linecap:round}
@media (prefers-color-scheme:dark){figure img{padding:6px;border-color:#fff}}
@media (max-width:760px){body{font-size:16px} h1{font-size:1.5em} dl.prov{grid-template-columns:6.2em minmax(0,1fr)}}
@media (prefers-reduced-motion:reduce){*{scroll-behavior:auto!important;transition:none!important;animation:none!important}}
/* end shared-ui */"""

CSS = """  body{max-width:1240px;margin:0 auto;padding:24px 16px 60px}
""" + SHARED_UI + """
/* overview: this page only */
body{padding-top:14px}
h1{margin:.2em 0 .2em} h2{margin:1.6em 0 .5em}
p.lead{max-width:var(--measure);margin:.2em 0 .7em}
.counts{display:flex;flex-wrap:wrap;gap:.2em 1.4em;margin:0 0 1.2em;padding:0;list-style:none;font-family:var(--sans);font-size:.88em}
.counts li{margin:0;max-width:none}
.counts .c b::before{content:"";display:inline-block;width:.6em;height:.6em;margin-right:.45em;border-radius:2px;background:var(--v)}
.counts .c b{color:var(--v)}
.paper{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,8fr);gap:.4em 2em;padding:1.1em 0 1.2em;border-top:1px solid var(--rule)}
.paper p{max-width:none;margin:0}
.paper h3{margin:0 0 .35em;font-size:1.04em;line-height:1.35}
.paper .meta{font-family:var(--sans);font-size:.8em;line-height:1.5;color:var(--muted)}
.paper .answer{margin:0}
.paper .headline{font-size:.95em;line-height:1.5;margin:.15em 0}
.paper .headline.second{color:var(--muted);font-size:.88em}
.paper svg.mark{margin:.55em 0 .5em}
@media (min-width:1100px){
  .paper .answer{display:grid;grid-template-columns:minmax(0,1fr) 330px;column-gap:2em;align-content:start}
  .paper .answer>*{grid-column:1}
  .paper .answer>svg.mark{grid-column:2;grid-row:1 / span 3;margin:.2em 0 0}
  .paper .answer>.links{grid-column:1 / span 2}
}
.links{display:grid;grid-template-columns:4.4em 2.6em 3em minmax(0,1fr);column-gap:1.1em;margin-top:.5em;
       font-family:var(--sans);font-size:.82em;line-height:1.5}
.links a{display:inline-block;padding:3px 0}
.links .more{display:flex;flex-wrap:wrap;gap:.5em 1.1em}
.links .more a{color:var(--muted)}
.how{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.5em 2em;padding:0;margin:0;list-style:none}
.how li{max-width:none;margin:0;font-size:.88em}
p.foot{max-width:none;font-family:var(--sans);font-size:.85em}
.foot a{white-space:nowrap}
@media (max-width:760px){
  .paper,.how{grid-template-columns:minmax(0,1fr)}
  .links .more{grid-column:1 / -1;margin-top:.15em}
  .foot a{white-space:normal}
}
"""


# --------------------------------------------------------------------------------------------
# The paper-against-ours mark: one small inline SVG per paper, drawn from data.json's numbers alone.
# Paper orange, ours blue (the colours of papers/2605.27946-synthetic-gradients-bandit/scripts/plot_gap.py).
# Every axis starts and ends on round values that include zero and every drawn value; a zero line is drawn
# wherever zero is on the axis. A point is a value without an interval, a bar a range of values.
# --------------------------------------------------------------------------------------------

def _f(v):
    return float(str(v).lstrip("~"))


def _t(v):
    """Tick label: 0.5, 0.10, -4 with a real minus sign."""
    txt = f"{v:g}" if abs(v - round(v, 2)) < 1e-9 else f"{v:.2f}"
    return txt.replace("-", "−")


def _pm(v, d):
    return f"{v:+.{d}f}".replace("-", "−")


def mark_spec(p):
    """The panels of the mark for one paper, or None where a mark would add nothing (and why)."""
    n = p["numbers"]
    if p["id"] == "2605.05755":
        return None  # paper 1.000 and ours at least 0.9999924: on any axis that starts at 0 the two coincide
    if p["id"] == "2605.25267":
        return dict(label_w=46, panels=[
            dict(title="return, shielded − unshielded", step=0.1, ticks=[0, 0.2], rows=[
                ("paper", "p", "pt", _f(n["paper_return_gain"]), None, None),
                ("ours", "o", "pt", n["return_diff"], n["return_diff"] - n["return_sem"], n["return_diff"] + n["return_sem"])]),
            dict(title="cost, same comparison", step=1, ticks=[-4, -2, 0], rows=[
                ("paper", "p", "pt", _f(n["paper_cost_change"]), None, None),
                ("ours", "o", "pt", n["cost_diff"], n["cost_diff"] - n["cost_sem"], n["cost_diff"] + n["cost_sem"])])],
            aria=f"Return, shielded minus unshielded agent: paper {_pm(_f(n['paper_return_gain']), 2)}; ours "
                 f"{_pm(n['return_diff'], 3)} ± {n['return_sem']:.3f} (one standard error). Cost, same comparison: paper "
                 f"{_pm(_f(n['paper_cost_change']), 2)}; ours {_pm(n['cost_diff'], 2)} ± {n['cost_sem']:.2f}. "
                 f"Both axes include zero, marked by a line.")
    if p["id"] == "2509.23209":
        return dict(label_w=54, panels=[
            dict(title="drop in average episode return, 4 cells each", step=0.5, ticks=[0, 0.5, 1], rows=[
                ("paper", "p", "bar", None, n["paper_drop_min"], n["paper_drop_max"]),
                ("seed 0", "o", "bar", None, n["seed0_drop_min"], n["seed0_drop_max"]),
                ("seed 1", "o", "bar", None, n["seed1_drop_min"], n["seed1_drop_max"])])],
            aria=f"Drop in average episode return when the note is zeroed or frozen, range over 2 tasks and 2 "
                 f"interventions: paper {n['paper_drop_min']:.2f} to {n['paper_drop_max']:.2f}; ours, training seed 0, "
                 f"{n['seed0_drop_min']:.2f} to {n['seed0_drop_max']:.2f}; seed 1, {n['seed1_drop_min']:.2f} to "
                 f"{n['seed1_drop_max']:.2f}. Axis from 0 (no drop) to 1.")
    if p["id"] == "2603.20103":
        return dict(label_w=92, panels=[
            dict(title="success rate, 5 seeds each, 95% intervals", step=0.5, ticks=[0, 0.5, 1], rows=[
                ("k = 10, paper", "p", "pt", _f(n["paper_k10"]), None, None),
                ("k = 10, ours", "o", "pt", n["k10"], n["k10_lo"], n["k10_hi"]),
                ("k = 1, paper", "p", "pt", _f(n["paper_k1"]), None, None),
                ("k = 1, ours", "o", "pt", n["k1"], n["k1_lo"], n["k1_hi"])])],
            aria=f"Success rate with repetition k = 10: paper about {_f(n['paper_k10']):.2f}, ours {n['k10']:.3f} "
                 f"[{n['k10_lo']:.3f}, {n['k10_hi']:.3f}]; without repetition k = 1: paper about {_f(n['paper_k1']):.2f}, "
                 f"ours {n['k1']:.3f} [{n['k1_lo']:.3f}, {n['k1_hi']:.3f}]. Axis from 0 to 1.")
    if p["id"] == "2605.27946":
        return dict(label_w=46, panels=[
            dict(title="reward advantage at steps 400–1000", step=0.05, ticks=[0, 0.05, 0.1, 0.15], rows=[
                ("paper", "p", "bar", None, n["paper_gap_min"], n["paper_gap_max"]),
                ("ours", "o", "bar+", n["upper_max"], n["gap_min"], n["gap_max"])])],
            aria=f"Reward advantage of synthetic gradients at training steps 400 to 1000: paper {_pm(n['paper_gap_min'], 3)} "
                 f"to {_pm(n['paper_gap_max'], 3)} (bar); ours {_pm(n['gap_min'], 3)} to {_pm(n['gap_max'], 3)} (bar), "
                 f"with 95% upper bounds up to {_pm(n['upper_max'], 3)} (thin line). The highest upper bound is below the "
                 f"paper's lowest value. Axis from 0, marked by a line, to 0.15.")
    raise KeyError(p["id"])


def mark_svg(p):
    spec = mark_spec(p)
    if spec is None:
        return ""
    W, LW, ROW, TITLE, AXIS, GAP = 330, spec["label_w"], 18, 17, 19, 10
    x0, x1 = LW + 8, W - 10
    parts, y = [], 0
    for k, pan in enumerate(spec["panels"]):
        vals = [0.0] + [v for r in pan["rows"] for v in r[3:] if v is not None]
        st = pan["step"]
        lo = math.floor(min(vals) / st - 1e-9) * st
        hi = math.ceil(max(vals) / st + 1e-9) * st
        X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
        parts.append(f'<text x="0" y="{y + 12}">{html.escape(pan["title"])}</text>')
        top = y + TITLE + 2
        bottom = top + ROW * len(pan["rows"])
        parts.append(f'<line class="ax" x1="{x0}" y1="{bottom}" x2="{x1}" y2="{bottom}"/>')
        for t in pan["ticks"]:
            anchor = "start" if X(t) <= x0 + 1 else "end" if X(t) >= x1 - 1 else "middle"
            parts.append(f'<line class="ax" x1="{X(t):.1f}" y1="{bottom}" x2="{X(t):.1f}" y2="{bottom + 3}"/>'
                         f'<text x="{X(t):.1f}" y="{bottom + 15}" text-anchor="{anchor}">{_t(t)}</text>')
        if lo <= 0 <= hi:
            parts.append(f'<line class="zero" x1="{X(0):.1f}" y1="{top - 1}" x2="{X(0):.1f}" y2="{bottom}"/>')
        for i, (lab, c, kind, v, a, b) in enumerate(pan["rows"]):
            cy = top + ROW * i + ROW / 2
            parts.append(f'<text class="lab" x="0" y="{cy + 4:.1f}">{html.escape(lab)}</text>')
            if kind in ("bar", "bar+"):
                if kind == "bar+":  # the range of the upper bounds, as a thin line to the highest one
                    parts.append(f'<line class="{c}" x1="{X(b):.1f}" y1="{cy}" x2="{X(v):.1f}" y2="{cy}" stroke-width="1.5"/>'
                                 f'<line class="{c}" x1="{X(v):.1f}" y1="{cy - 5}" x2="{X(v):.1f}" y2="{cy + 5}" stroke-width="1.5"/>')
                parts.append(f'<rect class="{c}" x="{X(a):.1f}" y="{cy - 4.5}" width="{max(X(b) - X(a), 2):.1f}" height="9" rx="2"/>')
            else:
                if a is not None:
                    parts.append(f'<line class="{c}" x1="{X(a):.1f}" y1="{cy}" x2="{X(b):.1f}" y2="{cy}"/>'
                                 f'<line class="{c}" x1="{X(a):.1f}" y1="{cy - 4}" x2="{X(a):.1f}" y2="{cy + 4}"/>'
                                 f'<line class="{c}" x1="{X(b):.1f}" y1="{cy - 4}" x2="{X(b):.1f}" y2="{cy + 4}"/>')
                if c == "p":
                    px = X(v)
                    parts.append(f'<path class="p" d="M{px:.1f} {cy - 5.5}L{px + 5.5:.1f} {cy}L{px:.1f} {cy + 5.5}L{px - 5.5:.1f} {cy}Z"/>')
                else:
                    parts.append(f'<circle class="o" cx="{X(v):.1f}" cy="{cy}" r="4.2"/>')
        y = bottom + AXIS + (GAP if k < len(spec["panels"]) - 1 else 0)
    return (f'<svg class="mark" role="img" aria-label="{html.escape(spec["aria"])}" width="{W}" height="{y}" '
            f'viewBox="0 0 {W} {y}" xmlns="http://www.w3.org/2000/svg">' + "".join(parts) + '</svg>')


def badge(p):
    qual = f' {html.escape(p["verdict_text"][len(p["verdict"]):].strip())}' if p["qualifier"] else ""
    return f'<span class="badge {p["verdict"]}"><b>{html.escape(p["verdict"].capitalize())}</b>{qual}</span>'


def answer_html(p):
    """The answer block of a paper page: the badge, the overview's first headline line and the mark."""
    return "\n".join([
        f'<div class="answer {p["verdict"]}" data-ui="answer">',
        f'<p class="verdict-line">{badge(p)}</p>',
        '<div class="answer-row">',
        f'<p class="headline">{html.escape(p["headline"][0])}</p>',
    ] + ([mark_svg(p)] if mark_svg(p) else []) + ['</div>', '</div>'])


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
        out.append(f'<li><span class="c {v}"><b>{c[v]} {v}</b></span></li>')
    out += ['</ul>', '']
    for p in data["papers"]:
        out.append(f'<section class="paper" id="p{e(p["id"])}">')
        out.append('<div>')
        out.append(f'<h3 id="paper-{e(p["id"])}">{e(p["question"])}</h3>')
        out.append(f'<p class="meta"><a href="{e(p["arxiv"])}">{e(p["title"])}</a> · arXiv {e(p["id"])}<br>'
                   f'{e(p["agent"])} · {e(p["compute"])}</p>')
        out.append('</div>')
        out.append(f'<div class="answer {p["verdict"]}">')
        out.append(f'<p class="verdict-line">{badge(p)}</p>')
        for i, line in enumerate(p["headline"]):
            out.append(f'<p class="headline{" second" if i else ""}">{e(line)}</p>')
            if i == 0 and mark_svg(p):
                out.append(mark_svg(p))
        main = [l for l in p["links"] if l["kind"] in ("logbook", "results", "trace")][:3]
        if [l["kind"] for l in main] != ["logbook", "results", "trace"]:
            sys.exit(f"build_overview: {p['id']}: the first links must be the logbook, the data and a trace")
        rest = [l for l in p["links"] if l not in main]
        out.append('<div class="links" data-ui="links">' + "".join(f'<a href="{e(l["url"])}">{e(l["label"])}</a>' for l in main)
                   + '<span class="more">' + "".join(f'<a href="{e(l["url"])}">{e(l["label"])}</a>' for l in rest)
                   + '</span></div>')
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
    lines = ["---", f'title: "{data["title"]}"', "sdk: static", 'emoji: "🗂️"', "colorFrom: indigo", "colorTo: gray",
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
