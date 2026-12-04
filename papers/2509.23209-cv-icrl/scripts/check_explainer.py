"""Check the built explainer Space against the result files, independently of build_explainer.py.

1. data.json (the walkthrough): every value re-derived from results/seed0/summary.json,
   results/eval/seed0/<task>/<arm>.json and the trace .npz files: per-stream AER, means and SD (as printed), paper
   values, token facts, the written token at every one of the 8,000 steps, the raw prediction and the 20-stream mean
   token at every 10th step, each episode's return and end step (episode lengths must add up within the 8,000-step
   budget and match MiniGrid's reward 1 - 0.9 * length / max_steps), and the window averages.
2. note_sc.json, note_bup.json (the one-screen page): the same way: per-run AER, episode count, average written
   token, the written token at every step, the lowest and highest raw prediction of every 10-step block, every
   episode's end step and return, the first and last window averages, the 20-run means and the paper values, and the
   typical run (nearest the 20-run averages over the four arms) that the guide opens.
3. Claims: every statement the one-screen page and the card make about the data (write-back rules, "every run
   scores below one half", "nearly every episode succeeds", ...) is asserted on the traces and result files, and
   so is each sentence of the guide (the three step buttons): its numbers are the values of note_sc.json that the
   score tiles show, and each step's way of writing (note.js GUIDE) is the one its sentence is about.
4. index.html and walkthrough.html: equal to their templates rendered from the current facts; every decimal number
   in their visible text is a fact value (or an allowed fixed number); <base target="_blank">, the shared-ui style
   block (byte-equal to the paper page's) and the repro-nav footer (equal in both pages); the walkthrough is linked
   once from index.html.
5. No outside requests (scripts, styles, images and data are local; note.js and app.js fetch only their own data
   files), page data under the size limits, no private strings.
6. README.md (Space card): equal to the rendered card; the tags; the user's section "Why I chose this concept" is
   filled (not the placeholder) unless --draft, and its decimal numbers are fact values; the build inputs are
   unchanged since the commit the card names unless --allow-dirty.
7. --hub (network): the local trace files have the SHA-256 of the files at the dataset revision named on the card,
   and the checkpoints at the model revision have the SHA-256 recorded for every evaluation arm.
Usage: python scripts/check_explainer.py SITE_DIR [--traces DIR] [--model M --dataset D --space S --github URL]
       [--draft] [--allow-dirty] [--hub]
"""
import argparse
import getpass
import hashlib
import json
import re
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parent
sys.path.insert(0, str(HERE))
import hub_facts  # noqa: E402

TASKS = {"sc": ("MiniGrid-SimpleCrossingS9N3-v0", 324), "bup": ("MiniGrid-BlockedUnlockPickup-v0", 576)}
ARMS = ["normal", "zero", "frozen", "frozen_final"]


def f3(x):
    s = f"{x:.3f}"
    return "−" + s[1:] if s.startswith("-") else s


def m(x):
    return int(round(1000 * float(x)))


def check_note(site, traces, summary):
    """note_<task>.json, derived again from the traces and result files. Returns the number of runs checked."""
    n = 0
    for k, (env, max_steps) in TASKS.items():
        D = json.loads((site / f"note_{k}.json").read_text())
        S = summary["tasks"][env]
        assert D["task"] == k and D["n_steps"] == 8000 and D["block"] == 10 and D["window"] == 1000
        assert D["name"] == {"sc": "SimpleCrossing", "bup": "BlockedUnlockPickup"}[k]
        assert D["train_max"] == m(S["training_token_range"][1])
        assert list(D["arms"]) == ARMS
        aer = np.array([S["arms"][arm]["per_stream_aer"] for arm in ARMS])        # 4 x 20
        mean = np.array([S["arms"][arm]["aer_mean"] for arm in ARMS])[:, None]
        dev = np.abs(aer - mean).sum(axis=0)
        assert D["typical_run"] == int(np.flatnonzero(dev == dev.min())[0]), (k, "typical run")
        for arm in ARMS:
            A, SA = D["arms"][arm], S["arms"][arm]
            ev = json.loads((PAPER_DIR / f"results/eval/seed0/{env}/{arm}.json").read_text())
            rows = sorted(ev["per_stream"], key=lambda r: r["seed"])
            npz = np.load(Path(traces) / env / f"{arm}.npz")
            raw, tok = npz["raw_predictions"].astype(np.float64), npz["written_tokens"].astype(np.float64)
            assert A["mean"] == f3(SA["aer_mean"])
            paper = hub_facts.PAPER[env].get(arm)
            assert A["paper"] == ([f3(paper[0]), f3(paper[1])] if paper else None)
            assert len(A["runs"]) == 20
            first, last = [], []
            for i, (R, r) in enumerate(zip(A["runs"], rows)):
                rets = np.asarray(r["episode_returns"], dtype=np.float64)
                assert R["aer"] == f3(SA["per_stream_aer"][i]) and abs(rets.mean() - SA["per_stream_aer"][i]) < 1e-9
                assert R["eps"] == r["episodes"] == len(rets)
                assert R["level"] == m(tok[:, i].mean()), (k, arm, i, "level")
                full = np.empty(8000, dtype=np.int64)
                cps = R["tok"] + [[8000, None]]
                assert cps[0][0] == 0
                for (s0, v0), (s1, _) in zip(cps[:-1], cps[1:]):
                    assert s1 > s0 and (s0 == 0 or v0 != prev)
                    full[s0:s1], prev = v0, v0
                assert np.array_equal(full, [m(v) for v in tok[:, i]]), (k, arm, i, "token")
                blocks = raw[:, i].reshape(800, 10)
                assert R["lo"] == [m(v) for v in blocks.min(axis=1)], (k, arm, i, "lo")
                assert R["hi"] == [m(v) for v in blocks.max(axis=1)], (k, arm, i, "hi")
                ends, got = np.array(R["ep"][0::2]), R["ep"][1::2]
                assert got == [m(v) for v in rets], (k, arm, i, "returns")
                lengths = np.diff(np.r_[-1, ends])
                ok = np.where(rets > 0, np.abs(rets - (1 - 0.9 * lengths / max_steps)) < 1e-6, lengths == max_steps)
                assert ok.all() and (lengths <= max_steps).all(), (k, arm, i, "lengths")
                assert ends[-1] <= 7999 and 7999 - ends[-1] < max_steps, (k, arm, i, "budget")
                first.append(rets[ends < 1000].mean())
                last.append(rets[ends >= 7000].mean())
                n += 1
            assert A["first_win"] == m(np.mean(first)) and A["last_win"] == m(np.mean(last)), (k, arm, "windows")
    return n


def check_claims(site, traces, summary, f):
    """Each statement the one-screen page (index.html, note.js) and the card make about the data."""
    claims = []

    def claim(text, ok):
        assert ok, f"claim fails: {text}"
        claims.append(text)
    claim("the history is the last 400 moves (lede)", f["train_H"] == "400")
    same = []
    for env, _ in TASKS.values():
        for arm in ("normal", "normal_ts1", "normal_ts2"):
            z = np.load(Path(traces) / env / f"{arm}.npz")
            same.append(np.array_equal(z["written_tokens"], np.maximum.accumulate(z["raw_predictions"], axis=0)))
    claim("all 6 normal traces (3 evaluation seeds x 2 tasks) equal the running max of the guesses (card, user's section)",
          len(same) == 6 and all(same))
    for k, (env, _) in TASKS.items():
        S = summary["tasks"][env]
        D = json.loads((site / f"note_{k}.json").read_text())
        tr = {}
        for arm in ARMS:
            z = np.load(Path(traces) / env / f"{arm}.npz")
            tr[arm] = (z["raw_predictions"], z["written_tokens"])
        train_max = S["training_token_range"][1]
        aer = {arm: np.array(S["arms"][arm]["per_stream_aer"]) for arm in ARMS}
        raw, tok = tr["normal"]
        claim(f"{k}: normal writes the highest guess so far (card 1)",
              np.array_equal(tok, np.maximum(0, np.maximum.accumulate(raw, axis=0))))
        claim(f"{k}: the first guess is above 0, so max(0, .) never changes it (card 1)", (raw[0] > 0).all())
        claim(f"{k}: zero writes 0 at every move (card 1)", (tr["zero"][1] == 0).all())
        raw_f, tok_f = tr["frozen"]
        claim(f"{k}: frozen keeps the first guess for the whole run (card 1)",
              np.array_equal(tok_f, np.broadcast_to(raw_f[0], tok_f.shape)))
        tok_ff = tr["frozen_final"][1]
        claim(f"{k}: held high is fixed at the level the normal run ended on (card 1)",
              np.array_equal(tok_ff, np.broadcast_to(tok[-1], tok_ff.shape)))
        claim(f"{k}: normal, nearly every episode succeeds (card 2)", S["arms"]["normal"]["success_rate_mean"] >= 0.99)
        rets0 = [x for r in D["arms"]["zero"]["runs"] for x in r["ep"][1::2]]
        claim(f"{k}: zero, most episodes run out of time (card 2)",
              np.mean(np.array(rets0) == 0) > 0.5 and S["arms"]["zero"]["success_rate_mean"] < 0.5)
        claim(f"{k}: frozen, some runs do well, others score close to 0 (cards 2, 3)",
              (aer["frozen"] >= 0.5).sum() >= 3 and (aer["frozen"] <= 0.1).sum() >= 3)
        A = D["arms"]
        claim(f"{k}: held high, high from the first episodes, overall as high as normal (card 2)",
              A["frozen_final"]["first_win"] >= 900
              and abs(S["arms"]["frozen_final"]["aer_mean"] - S["arms"]["normal"]["aer_mean"]) <= 0.01)
        claim(f"{k}: at 0, every run scores below one half (card 3)", (aer["zero"] < 0.5).all())
        claim(f"{k}: near 1, every run scores high, updated or not (card 3)",
              min(aer["normal"].min(), aer["frozen_final"].min()) >= 0.85
              and min(r["level"] for a in ("normal", "frozen_final") for r in A[a]["runs"]) >= 900)
        claim(f"{k}: frozen notes are near one half (card 3)",
              all(300 <= r["level"] <= 700 for r in A["frozen"]["runs"]))
        claim(f"{k}: the held-high note and the final normal note top every note in the training data (card 3, card)",
              (tok_ff > train_max).all() and (tok[-1] > train_max).all())
        # the guide's third sentence, "The note's level sorts the runs, updated or not", on both tasks
        low, high = ("zero", "frozen"), ("normal", "frozen_final")
        claim(f"{k}: guide 3, frozen and held high never update (each run's note is one value from the first move)",
              all((tr[a][1] == tr[a][1][0]).all() for a in ("frozen", "frozen_final")))
        claim(f"{k}: guide 3, the level sorts the runs, updated or not: every normal and held-high run has a higher "
              "average note and a higher score than every zero and frozen run",
              max(r["level"] for a in low for r in A[a]["runs"]) < min(r["level"] for a in high for r in A[a]["runs"])
              and max(aer[a].max() for a in low) < min(aer[a].min() for a in high))
    # the guide's sentences (index.html) against the data the score tiles show (note_sc.json), and the steps (note.js)
    index = (site / "index.html").read_text()
    say = {int(n): re.sub(r"<[^>]+>", "", t) for n, t in re.findall(r'<span data-say="(\d)"[^>]*>(.*?)</span>', index)}
    js = (site / "note.js").read_text()
    steps = dict(re.findall(r'(\d): \{ arm: "(\w+)", card: "c-(?:result|level)" \}', js))
    claim("guide: three steps, each with its sentence; step 1 sets zero, 2 held high, 3 frozen (note.js GUIDE)",
          sorted(say) == [0, 1, 2, 3] and steps == {"1": "zero", "2": "frozen_final", "3": "frozen"})
    D, S = json.loads((site / "note_sc.json").read_text()), summary["tasks"][TASKS["sc"][0]]
    A = D["arms"]
    num = {n: hub_facts.NUMBER.findall(t) for n, t in say.items()}
    claim("guide 1: its numbers are normal's and zero's 20-run average and the paper's zero value, as the tiles show them",
          num[1] == [A["normal"]["mean"], A["zero"]["mean"], A["zero"]["paper"][0]])
    claim("guide 1: with the note at 0 the score falls, in all 20 runs (SimpleCrossing)",
          S["arms"]["zero"]["aer_mean"] < S["arms"]["normal"]["aer_mean"] and S["paired"]["zero"]["streams_with_drop"] == 20)
    claim("guide 2: its number is held high's 20-run average, as the tiles show it",
          num[2] == [A["frozen_final"]["mean"]])
    claim("guide 2: held high is never updated, yet back at normal: within 0.01 of normal (SimpleCrossing)",
          abs(S["arms"]["frozen_final"]["aer_mean"] - S["arms"]["normal"]["aer_mean"]) <= 0.01)
    claim("guide: the first line and step 3 state no numbers", num[0] == [] and num[3] == [])
    return claims


def section(html, start, end):
    i = html.index(start)
    return html[i:html.index(end, i) + len(end)]


def check_card(site, f, b, a):
    """The card names the commit it was built at; the build inputs must be unchanged since then (committed and in
    the working tree), unless --allow-dirty."""
    card = (site / "README.md").read_text()
    named = re.search(r"built from GitHub commit \[`([0-9a-f]{40})`\]", card)
    head_sha, dirty = b.source_commit()
    sha = named.group(1) if named else head_sha
    if named and not dirty:
        changed = subprocess.run(["git", "diff", "--name-only", sha, "--", *b.INPUTS], cwd=PAPER_DIR,
                                 capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(changed)
    tmpl = (PAPER_DIR / "explainer/space_card.md").read_text()
    head, why, tail = b.split_card(tmpl)
    subs = {"__MODEL_REV__": b.MODEL_REV, "__DATASET_REV__": b.DATASET_REV,
            "__COMMIT__": (sha or "unknown") + (" (plus uncommitted changes)" if dirty else ""),
            "__COMMIT_URL__": f"{b.GITHUB_REPO}/tree/{sha}/papers/2509.23209-cv-icrl" if sha else a.github,
            "__MODEL__": a.model, "__DATASET__": a.dataset, "__SPACE__": a.space, "__GITHUB__": a.github}
    parts = []
    for part in (head, tail):
        part = hub_facts.render(part, f, allow=b.ALLOW)
        for key, val in subs.items():
            part = part.replace(key, val)
        parts.append(part)
    assert card == parts[0] + b.WHY + why + parts[1], "README.md differs from the rendered card"
    front = card.split("---\n")[1]
    tags = re.findall(r"^- (.+)$", front.split("tags:\n")[1].split("pinned:")[0], flags=re.M)
    assert tags == ["neurips2026-repro", "paper-2509.23209", "explainer", "reinforcement-learning"], tags
    user = why.replace("<!-- written by the user -->", "").strip()
    fact_numbers = set()
    for v in f.values():
        fact_numbers |= set(hub_facts.NUMBER.findall(str(v)))
    extra = set(hub_facts.NUMBER.findall(user)) - fact_numbers
    assert not extra, f"numbers in the user's section that are not fact values: {sorted(extra)}"
    if not a.draft:
        assert "<!-- written by the user -->" not in why and user, "the user's section is still the placeholder"
    if not a.allow_dirty:
        assert sha and not dirty, "built from uncommitted inputs (commit first, or --allow-dirty)"
    return {"user_section_filled": bool(user), "commit": subs["__COMMIT__"]}


def check_hub(traces, summary, b, a):
    from huggingface_hub import HfApi  # only for --hub
    api = HfApi()
    paths = [f"eval/seed0/{env}/{arm}.npz" for env, _ in TASKS.values() for arm in ARMS + ["normal_ts1", "normal_ts2"]]
    info = api.get_paths_info(a.dataset, paths, repo_type="dataset", revision=b.DATASET_REV)
    assert sorted(i.path for i in info) == sorted(paths)
    for i in info:
        local = hashlib.sha256((Path(traces) / i.path.split("seed0/", 1)[1]).read_bytes()).hexdigest()
        assert i.lfs.sha256 == local, f"{i.path} differs from the dataset at {b.DATASET_REV}"
    model = a.model
    pts = [p for p in api.list_repo_files(model, revision=b.MODEL_REV) if p.endswith(".pt")]
    minfo = {i.path.split("/")[0]: i.lfs.sha256 for i in api.get_paths_info(model, pts, revision=b.MODEL_REV)}
    for env, _ in TASKS.values():
        shas = {a["checkpoint_sha256"] for a in summary["tasks"][env]["arms"].values()}
        assert shas == {minfo[env]}, f"{env}: the model at {b.MODEL_REV} is not the evaluated checkpoint"
    return {"dataset_revision": b.DATASET_REV, "trace_files_match": len(paths),
            "model_revision": b.MODEL_REV, "checkpoints_match": len(minfo)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("site")
    ap.add_argument("--traces", default=str(PAPER_DIR / "local/eval/seed0"))
    ap.add_argument("--model", default="chans/cvicrl-minigrid-seed0")      # the same defaults as build_explainer.py
    ap.add_argument("--dataset", default="chans/cvicrl-minigrid-table11-repro")
    ap.add_argument("--space", default="Neurips-2026-MLIntern-Repro/neurips26-repro-2509.23209")
    ap.add_argument("--github", default="https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2509.23209-cv-icrl")
    ap.add_argument("--draft", action="store_true", help="accept the card's placeholder for the user's section")
    ap.add_argument("--allow-dirty", action="store_true", help="accept a build from uncommitted inputs")
    ap.add_argument("--hub", action="store_true", help="also compare the traces and the model with the Hub (network)")
    a = ap.parse_args()
    site = Path(a.site)
    data = json.loads((site / "data.json").read_text())
    summary = json.loads((PAPER_DIR / "results/seed0/summary.json").read_text())
    n_checked = 0
    assert data["n_steps"] == 8000 and data["ds"] == 10 and data["window"] == 1000
    for k, (env, max_steps) in TASKS.items():
        D, S = data["tasks"][k], summary["tasks"][env]
        assert D["max_steps"] == max_steps
        lo, hi = S["training_token_range"]
        assert D["train_range"] == [m(lo), m(hi)]
        tok_s = S["tokens"]
        want_facts = {"train_min": f3(lo), "train_max": f3(hi),
                      "m0": f3(tok_s["normal"]["first_write_back_value_mean"]),
                      "normal_final_token": f3(tok_s["normal"]["written_token"]["final_mean"]),
                      "ff_token": f3(tok_s["frozen_final"]["written_token"]["final_mean"])}
        assert D["facts"] == want_facts, (k, D["facts"], want_facts)
        assert D["paper"] == {arm: f"{f3(mu)} ± {f3(sd)}" for arm, (mu, sd) in hub_facts.PAPER[env].items()}
        for arm in ARMS:
            A, SA = D["arms"][arm], S["arms"][arm]
            ev = json.loads((PAPER_DIR / f"results/eval/seed0/{env}/{arm}.json").read_text())
            rows = sorted(ev["per_stream"], key=lambda r: r["seed"])
            npz = np.load(Path(a.traces) / env / f"{arm}.npz")
            raw, tok = npz["raw_predictions"], npz["written_tokens"]
            assert A["aer"] == [f3(x) for x in SA["per_stream_aer"]]
            assert A["aer_mean"] == f3(SA["aer_mean"]) and A["aer_sd"] == f3(SA["aer_pop_sd"])
            assert A["episodes"] == [r["episodes"] for r in rows] == [len(r["episode_returns"]) for r in rows]
            assert A["tok_mean"] == [m(v) for v in tok[::10].astype(np.float64).mean(axis=1)]
            win_all = np.zeros((20, 8))
            for i, r in enumerate(rows):
                st = A["streams"][i]
                # written token at every step from the change points
                full = np.empty(8000, dtype=np.int64)
                cps = st["tok"] + [[8000, None]]
                assert cps[0][0] == 0
                for (s0, v0), (s1, _) in zip(cps[:-1], cps[1:]):
                    assert s1 > s0
                    full[s0:s1] = v0
                assert np.array_equal(full, [m(v) for v in tok[:, i]]), (k, arm, i, "token")
                assert st["raw"] == [m(v) for v in raw[::10, i]], (k, arm, i, "raw")
                rets = np.asarray(r["episode_returns"], dtype=np.float64)
                assert [e[1] for e in st["ep"]] == [m(v) for v in rets], (k, arm, i, "returns")
                ends = np.array([e[0] for e in st["ep"]])
                lengths = np.diff(np.r_[-1, ends])
                pay = np.where(lengths == max_steps, rets, 1 - 0.9 * lengths / max_steps)
                ok = np.where(rets > 0, np.abs(rets - (1 - 0.9 * lengths / max_steps)) < 1e-6,
                              lengths == max_steps)
                assert ok.all() and (lengths <= max_steps).all(), (k, arm, i, "lengths", pay[~ok][:3])
                assert ends[-1] <= 7999 and 7999 - ends[-1] < max_steps, (k, arm, i, "budget")
                assert abs(rets.mean() - SA["per_stream_aer"][i]) < 1e-9, (k, arm, i, "aer from episodes")
                for w in range(8):
                    win_all[i, w] = rets[ends // 1000 == w].mean()
                assert st["win"] == [m(v) for v in win_all[i]]
                n_checked += 1
            assert A["win_ret"] == [m(v) for v in win_all.mean(axis=0)]
    n_note = check_note(site, a.traces, summary)
    f = hub_facts.facts()
    claims = check_claims(site, a.traces, summary, f)
    # the pages
    import build_explainer as b
    subs = {"__MODEL__": a.model, "__DATASET__": a.dataset, "__SPACE__": a.space, "__GITHUB__": a.github}
    fact_numbers = set()
    for v in f.values():
        fact_numbers |= set(hub_facts.NUMBER.findall(str(v)))
    shown_all, pages = set(), {}
    for name in ("index.html", "walkthrough.html"):
        page = (site / name).read_text()
        tmpl = hub_facts.render((PAPER_DIR / "explainer" / name).read_text(), f, allow=b.ALLOW, html=True)
        for key, val in subs.items():
            tmpl = tmpl.replace(key, val)
        assert page == tmpl, f"{name} differs from the template rendered with the current facts"
        shown = set(hub_facts.NUMBER.findall(hub_facts.visible_text(page)))
        extra = shown - fact_numbers - set(b.ALLOW)
        assert not extra, f"numbers on {name} that are not fact values: {sorted(extra)}"
        shown_all |= shown
        for tag_src in re.findall(r'<(?:script|img|link|iframe|source)\b[^>]*?(?:src|href)="([^"]+)"', page):
            assert not re.match(r"(https?:)?//", tag_src), f"outside resource in {name}: {tag_src}"
        pages[name] = page
    index = pages["index.html"]
    assert index.count('<base target="_blank">') == 1
    shared = section((PAPER_DIR / "hub/index.html").read_text(), "/* shared-ui:", "/* end shared-ui */")
    assert section(index, "/* shared-ui:", "/* end shared-ui */") == shared, "shared-ui block differs"
    nav = [section(p, "<!-- repro-nav -->", "</footer>") for p in pages.values()]
    assert nav[0] == nav[1], "repro-nav footers differ"
    assert len(re.findall(r'href="walkthrough\.html"', index)) == 1, "walkthrough.html must be linked once"
    # scripts: no outside requests
    svg_ns = {"http://www.w3.org/2000/svg"}
    js = (site / "app.js").read_text()
    assert set(re.findall(r"https?://[^\s\"'`]+", js)) <= svg_ns, "URL in app.js"
    assert re.findall(r"fetch\(([^)]*)\)", js) == ['"data.json"'], "app.js fetches something else"
    js = (site / "note.js").read_text()
    assert set(re.findall(r"https?://[^\s\"'`]+", js)) <= svg_ns, "URL in note.js"
    assert re.findall(r"fetch\(([^)]*)\)", js) == ["FILES[task]"], "note.js fetches something else"
    assert 'const FILES = { sc: "note_sc.json", bup: "note_bup.json" };' in js
    assert "innerHTML = RULE[state.arm]" in js and js.count("innerHTML") == 1, "innerHTML only for the fixed rules"
    size = sum(p.stat().st_size for p in site.rglob("*") if p.is_file())
    assert (site / "data.json").stat().st_size < 2_000_000
    assert all((site / f"note_{k}.json").stat().st_size < 700_000 for k in TASKS)
    pat = re.compile("|".join(re.escape(s) for s in (getpass.getuser(), socket.gethostname(), str(Path.home()))))
    for p in site.rglob("*"):
        if p.is_file():
            assert not pat.search(p.read_bytes().decode("latin-1")), f"private string in {p.name}"
    card = check_card(site, f, b, a)
    hub = check_hub(a.traces, summary, b, a) if a.hub else "not checked (--hub)"
    print(json.dumps({"walkthrough_streams_checked": n_checked, "onescreen_runs_checked": n_note,
                      "claims_checked": len(claims), "numbers_on_pages": len(shown_all),
                      "pages_match_templates": True, "shared_ui_block": "equal", "card": card, "hub": hub,
                      "json_bytes": {p.name: p.stat().st_size for p in sorted(site.glob("*.json"))},
                      "site_bytes": size, "repos": {"model": a.model, "dataset": a.dataset, "space": a.space}},
                     indent=1))
    for c in claims:
        print("claim holds:", c)
    print("explainer check passed")


if __name__ == "__main__":
    main()
