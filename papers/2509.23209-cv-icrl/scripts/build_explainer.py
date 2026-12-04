"""Build the explainer Space (static HTML + JS) from the committed results and the evaluation traces.

Inputs
  results/seed0/summary.json, results/eval/seed0/<task>/<arm>.json   (committed)
  TRACES/<task>/<arm>.npz   raw critic prediction and written token per step and stream
                            (local/eval/seed0, or eval/seed0 of the Hub dataset)
  explainer/index.html      the one-screen page; explainer/walkthrough.html, the six-section walkthrough.
                            Templates: every number is an @@key@@ marker filled from scripts/hub_facts.py
                            (a literal decimal number fails the build)
  explainer/note.js, explainer/app.js, explainer/img/*   copied as they are
  explainer/space_card.md   the Space card; its section "## Why I chose this concept" is the user's text and is
                            copied verbatim (no markers, no number check)
Output OUT/ (default local/hub/explainer): index.html, note.js, note_sc.json, note_bup.json (the one-screen page),
walkthrough.html, app.js, data.json, img/ (the walkthrough), README.md (Space card).

note_<task>.json (the one-screen page). Scores as strings formatted by hub_facts.fmt, everything else in thousandths.
Per task: name, n_steps, block (10), window (1,000), train_max (highest value token in the training data),
typical_run (0-based index of the run nearest the 20-run averages: the smallest sum over the four arms of
|run AER - 20-run mean AER| in summary.json, ties to the lower index; the page's guide opens this run). Per arm:
  mean                    20-run mean AER (summary.json); paper: [mean, SD] of Table 11, or null (frozen_final)
  first_win, last_win     20-run mean of the per-run window averages (as win_ret of data.json) for the first and
                          the last 1,000 moves
  runs[i].aer, .eps       the run's AER and number of finished episodes
  runs[i].level           the written token averaged over all 8,000 steps
  runs[i].tok             written token as change points [[step, thousandths], ...] (every step)
  runs[i].lo, runs[i].hi  lowest and highest raw critic prediction in each block of 10 steps (800 each)
  runs[i].ep              finished episodes, flat: [end_step, return, end_step, return, ...]

data.json (the walkthrough). Values the page prints are stored as the page prints them: AER and token levels as strings formatted
by hub_facts.fmt (as in summary.md), everything else in thousandths (integers), so the page never rounds.
Per task: name, max_steps, facts (training token range, first guess m0, final normal token, frozen_final level,
as strings), paper (Table 11 mean ± SD strings). Per task and arm (normal, zero, frozen, frozen_final):
  aer, episodes           per-stream AER (strings) and episode count (summary.json / evaluator JSON)
  aer_mean, aer_sd        20-stream mean and population SD (strings, summary.json)
  tok_mean                mean written token over the 20 streams at steps 0, 10, ..., 7990 (thousandths)
  win_ret                 per 1,000-step window: each stream's mean return of the episodes that ended in the
                          window, then the mean over the 20 streams (the AER recipe, per window; thousandths)
  streams[i].tok          written token as change points [[step, thousandths], ...] (every step, 3 decimals)
  streams[i].raw          raw critic prediction at steps 0, 10, ..., 7990 (thousandths)
  streams[i].ep           finished episodes as [end_step, return in thousandths]
  streams[i].win          this stream's mean return per 1,000-step window (thousandths)
Every episode is at most max_steps (324 / 576) long, so every stream ends at least one episode in every window.
Episode end steps are not stored by the evaluator. They are recovered from the returns: MiniGrid pays
1 - 0.9 * steps / max_steps on success and 0 on timeout, so an episode's length follows from its
return (exact for every episode of every stream; checked against the 8,000-step budget below).
scripts/check_explainer.py re-derives every value independently.
The card names the GitHub commit the build ran at (git HEAD); if the inputs have uncommitted changes it says so, and
check_explainer.py refuses such a build unless --allow-dirty.
Usage: python scripts/build_explainer.py [--traces DIR] [--out DIR] [--model M --dataset D --space S --github URL]
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parent
sys.path.insert(0, str(HERE))
import hub_facts  # noqa: E402

ARMS = ["normal", "zero", "frozen", "frozen_final"]
MAX_STEPS = {"sc": 324, "bup": 576}  # Minigrid defaults: 4 * 9**2 (crossing, size 9); 16 * 6**2 (room size 6)
DS = 10        # trace downsampling for the page
WINDOW = 1000  # steps per window of the return curve; longer than any episode (see win_ret above)
N_STEPS = 8000
BLOCK = 10     # steps per block of the guess band on the one-screen page
NOTE_FILES = {"sc": "note_sc.json", "bup": "note_bup.json"}
LABEL = {"sc": "SimpleCrossing", "bup": "BlockedUnlockPickup"}
PAGES = ["index.html", "walkthrough.html"]
WHY = "## Why I chose this concept\n"
# Sources named on the Space card (verified against the Hub by check_explainer.py --hub)
DATASET_REV = "3a22b240eb39978d7241b93e9144b283d83ca3cc"
MODEL_REV = "fe3a4b9f6743a77fbf2e4ce3e267fbc46b4132ea"
GITHUB_REPO = "https://github.com/goodboychan/hf-neurips-repro"
INPUTS = ["explainer", "scripts/build_explainer.py", "scripts/check_explainer.py", "scripts/hub_facts.py",
          "scripts/aggregate.py", "results"]
ALLOW = {"2509.23209", "4.0", "1,000",  # arXiv id; CC BY 4.0; window length and the clips' start step
         "2605.05755", "2605.27946", "2605.25267", "2603.20103", "2508.18741"}  # arXiv ids in the shared repro-nav footer


def episode_ends(returns, max_steps):
    """End step (0-based global step) of each finished episode, from its return."""
    r = np.asarray(returns, dtype=np.float64)
    length = np.where(r > 0, (1 - r) * max_steps / 0.9, max_steps)
    lr = np.round(length)
    assert np.abs(length - lr).max() < 1e-3, "episode length is not a whole number of steps"
    ends = np.cumsum(lr.astype(int)) - 1
    assert len(ends) == 0 or (ends[-1] < N_STEPS and N_STEPS - 1 - ends[-1] < max_steps), "length budget"
    return ends


def milli(x):
    return int(round(1000 * float(x)))


def change_points(x):
    m = np.array([milli(v) for v in x])
    idx = np.flatnonzero(np.r_[True, m[1:] != m[:-1]])
    return [[int(i), int(m[i])] for i in idx]


def window_means(ends, ret):
    """Mean return of the episodes that ended in each window of WINDOW steps (every window has one)."""
    out = np.zeros(N_STEPS // WINDOW)
    for w in range(N_STEPS // WINDOW):
        sel = ends // WINDOW == w
        assert sel.any(), "a stream without an episode end in a window"
        out[w] = ret[sel].mean()
    return out


def build_note(traces):
    """note_<task>.json for the one-screen page (see the module docstring)."""
    summary = json.loads((PAPER_DIR / "results/seed0/summary.json").read_text())
    out = {}
    for k, env in hub_facts.TASKS.items():
        t = summary["tasks"][env]
        task = {"task": k, "name": LABEL[k], "n_steps": N_STEPS, "block": BLOCK, "window": WINDOW,
                "train_max": milli(t["training_token_range"][1]), "arms": {}}
        for arm in ARMS:
            ev = json.loads((PAPER_DIR / f"results/eval/seed0/{env}/{arm}.json").read_text())
            rows = sorted(ev["per_stream"], key=lambda r: r["seed"])
            assert [r["seed"] for r in rows] == list(range(20))
            npz = np.load(Path(traces) / env / f"{arm}.npz")
            raw, tok = npz["raw_predictions"], npz["written_tokens"]
            assert raw.shape == tok.shape == (N_STEPS, 20)
            s = t["arms"][arm]
            runs, win = [], np.zeros((20, N_STEPS // WINDOW))
            for i, r in enumerate(rows):
                ret = np.asarray(r["episode_returns"], dtype=np.float64)
                ends = episode_ends(ret, MAX_STEPS[k])
                win[i] = window_means(ends, ret)
                blocks = raw[:, i].astype(np.float64).reshape(-1, BLOCK)
                runs.append({
                    "aer": hub_facts.fmt(s["per_stream_aer"][i]), "eps": r["episodes"],
                    "level": milli(tok[:, i].mean(dtype=np.float64)),
                    "tok": change_points(tok[:, i]),
                    "lo": [milli(v) for v in blocks.min(axis=1)], "hi": [milli(v) for v in blocks.max(axis=1)],
                    "ep": [x for e, v in zip(ends, ret) for x in (int(e), milli(v))],
                })
            paper = hub_facts.PAPER[env].get(arm)
            task["arms"][arm] = {
                "mean": hub_facts.fmt(s["aer_mean"]),
                "paper": [hub_facts.fmt(paper[0]), hub_facts.fmt(paper[1])] if paper else None,
                "first_win": milli(win[:, 0].mean()), "last_win": milli(win[:, -1].mean()),
                "runs": runs,
            }
        task["typical_run"] = typical_run(t)
        out[k] = task
    return out


def typical_run(t):
    """The run nearest the 20-run averages over the four arms (see the module docstring)."""
    dev = [sum(abs(t["arms"][a]["per_stream_aer"][i] - t["arms"][a]["aer_mean"]) for a in ARMS) for i in range(20)]
    return min(range(20), key=lambda i: (dev[i], i))


def source_commit():
    """(HEAD commit, whether the build inputs differ from it); (None, True) outside a git checkout."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PAPER_DIR, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", *INPUTS], cwd=PAPER_DIR, capture_output=True,
                               text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None, True
    return sha, bool(dirty)


def fill(text, subs):
    for key, val in subs.items():
        text = text.replace(key, val)
    return text


def split_card(text):
    """(before, the user's section body, after): the section under WHY runs to the next '## ' heading."""
    head, sep, rest = text.partition(WHY)
    assert sep, "the card has no section " + WHY.strip()
    nxt = rest.find("\n## ")
    assert nxt >= 0, "the user's section must be followed by another section"
    return head, rest[:nxt + 1], rest[nxt + 1:]


def render_card(text, f, subs):
    """Fill markers and placeholders everywhere except in the user's section, which is copied verbatim."""
    head, why, tail = split_card(text)
    head, tail = (fill(hub_facts.render(part, f, allow=ALLOW), subs) for part in (head, tail))
    assert "__" not in head + tail, "unfilled placeholder in the card"
    return head + WHY + why + tail


def card_subs(a):
    sha, dirty = source_commit()
    commit = (sha or "unknown") + (" (plus uncommitted changes)" if dirty else "")
    return {"__MODEL_REV__": MODEL_REV, "__DATASET_REV__": DATASET_REV, "__COMMIT__": commit,
            "__COMMIT_URL__": f"{GITHUB_REPO}/tree/{sha}/papers/2509.23209-cv-icrl" if sha else a.github,
            "__MODEL__": a.model, "__DATASET__": a.dataset, "__SPACE__": a.space, "__GITHUB__": a.github}


def build_data(traces):
    summary = json.loads((PAPER_DIR / "results/seed0/summary.json").read_text())
    data = {"ds": DS, "window": WINDOW, "n_steps": N_STEPS, "tasks": {}}
    for k, env in hub_facts.TASKS.items():
        t = summary["tasks"][env]
        lo, hi = t["training_token_range"]
        f = hub_facts.facts()
        task = {"name": hub_facts.SHORT[k], "env": env, "max_steps": MAX_STEPS[k],
                "train_range": [milli(lo), milli(hi)],
                "facts": {key: f[f"{k}_{key}"] for key in ("train_min", "train_max", "m0", "normal_final_token",
                                                            "ff_token")},
                "paper": {a: f"{hub_facts.fmt(m)} ± {hub_facts.fmt(sd)}" for a, (m, sd) in hub_facts.PAPER[env].items()},
                "arms": {}}
        for arm in ARMS:
            ev = json.loads((PAPER_DIR / f"results/eval/seed0/{env}/{arm}.json").read_text())
            rows = sorted(ev["per_stream"], key=lambda r: r["seed"])
            assert [r["seed"] for r in rows] == list(range(20))
            npz = np.load(Path(traces) / env / f"{arm}.npz")
            raw, tok = npz["raw_predictions"], npz["written_tokens"]
            assert raw.shape == tok.shape == (N_STEPS, 20)
            s = t["arms"][arm]
            streams, win = [], np.zeros((20, N_STEPS // WINDOW))
            for i, r in enumerate(rows):
                ends = episode_ends(r["episode_returns"], MAX_STEPS[k])
                ret = np.asarray(r["episode_returns"], dtype=np.float64)
                win[i] = window_means(ends, ret)
                streams.append({
                    "tok": change_points(tok[:, i]),
                    "raw": [milli(v) for v in raw[::DS, i]],
                    "ep": [[int(e), milli(v)] for e, v in zip(ends, ret)],
                    "win": [milli(v) for v in win[i]],
                })
            task["arms"][arm] = {
                "aer": [hub_facts.fmt(x) for x in s["per_stream_aer"]],
                "episodes": [r["episodes"] for r in rows],
                "aer_mean": hub_facts.fmt(s["aer_mean"]), "aer_sd": hub_facts.fmt(s["aer_pop_sd"]),
                "tok_mean": [milli(v) for v in tok[::DS].mean(axis=1, dtype=np.float64)],
                "win_ret": [milli(v) for v in win.mean(axis=0)],
                "streams": streams,
            }
        data["tasks"][k] = task
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default=str(PAPER_DIR / "local/eval/seed0"))
    ap.add_argument("--out", default=str(PAPER_DIR / "local/hub/explainer"))
    ap.add_argument("--model", default="chans/cvicrl-minigrid-seed0")
    ap.add_argument("--dataset", default="chans/cvicrl-minigrid-table11-repro")
    ap.add_argument("--space", default="Neurips-2026-MLIntern-Repro/neurips26-repro-2509.23209")
    ap.add_argument("--github", default="https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2509.23209-cv-icrl")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    src = PAPER_DIR / "explainer"
    data = build_data(a.traces)
    (out / "data.json").write_text(json.dumps(data, separators=(",", ":")))
    for k, task in build_note(a.traces).items():
        (out / NOTE_FILES[k]).write_text(json.dumps(task, separators=(",", ":")))
    f = hub_facts.facts()
    subs = card_subs(a)
    page_subs = {key: subs[key] for key in ("__MODEL__", "__DATASET__", "__SPACE__", "__GITHUB__")}
    for name in PAGES:
        page = fill(hub_facts.render((src / name).read_text(), f, allow=ALLOW, html=True), page_subs)
        assert "__" not in page.replace("__proto__", ""), "unfilled placeholder"
        (out / name).write_text(page)
    for name in ("app.js", "note.js"):
        shutil.copy(src / name, out / name)
    if (src / "img").exists():
        shutil.copytree(src / "img", out / "img")
    (out / "README.md").write_text(render_card((src / "space_card.md").read_text(), f, subs))
    sizes = {p.name: p.stat().st_size for p in sorted(out.glob("*.json"))}
    print(json.dumps({"out": str(out.relative_to(PAPER_DIR)) if out.is_relative_to(PAPER_DIR) else "OUT",
                      "json_bytes": sizes, "commit": subs["__COMMIT__"]}))
    assert sizes["data.json"] < 2_000_000, "walkthrough data over 2 MB"
    assert all(sizes[n] < 700_000 for n in NOTE_FILES.values()), "one-screen data over 700 kB per task"


if __name__ == "__main__":
    main()
