"""Build the explainer Space (static HTML + JS) from the committed results and the evaluation traces.

Inputs
  results/seed0/summary.json, results/eval/seed0/<task>/<arm>.json   (committed)
  TRACES/<task>/<arm>.npz   raw critic prediction and written token per step and stream
                            (local/eval/seed0, or eval/seed0 of the Hub dataset)
  explainer/index.html      page template: every number is an @@key@@ marker filled from
                            scripts/hub_facts.py (a literal decimal number fails the build)
  explainer/app.js, explainer/img/*   copied as they are
Output OUT/ (default local/hub/explainer): index.html, app.js, data.json, img/, README.md (Space card).

data.json. Values the page prints are stored as the page prints them: AER and token levels as strings formatted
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
Usage: python scripts/build_explainer.py [--traces DIR] [--out DIR] [--model M --dataset D --space S --github URL]
"""
import argparse
import json
import shutil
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
ALLOW = {"2509.23209", "4.0", "1,000",  # arXiv id; CC BY 4.0; window length and the clips' start step
         "2605.05755", "2605.27946", "2605.25267", "2508.18741"}  # arXiv ids in the shared repro-nav footer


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
                for w in range(N_STEPS // WINDOW):
                    sel = ends // WINDOW == w
                    assert sel.any(), "a stream without an episode end in a window"
                    win[i, w] = ret[sel].mean()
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
    f = hub_facts.facts()
    page = hub_facts.render((src / "index.html").read_text(), f, allow=ALLOW, html=True)
    for key, val in (("__MODEL__", a.model), ("__DATASET__", a.dataset), ("__SPACE__", a.space), ("__GITHUB__", a.github)):
        page = page.replace(key, val)
    assert "__" not in page.replace("__proto__", ""), "unfilled placeholder"
    (out / "index.html").write_text(page)
    shutil.copy(src / "app.js", out / "app.js")
    if (src / "img").exists():
        shutil.copytree(src / "img", out / "img")
    (out / "README.md").write_text(hub_facts.render((src / "space_card.md").read_text(), f, allow=ALLOW)
                                   .replace("__MODEL__", a.model).replace("__DATASET__", a.dataset)
                                   .replace("__SPACE__", a.space).replace("__GITHUB__", a.github))
    size = (out / "data.json").stat().st_size
    print(json.dumps({"out": str(out.relative_to(PAPER_DIR)) if out.is_relative_to(PAPER_DIR) else "OUT",
                      "data_json_bytes": size}))
    assert size < 2_000_000, "page data over 2 MB"


if __name__ == "__main__":
    main()
