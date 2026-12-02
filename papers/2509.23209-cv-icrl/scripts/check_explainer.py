"""Check the built explainer Space against the result files, independently of build_explainer.py.

1. data.json: every value re-derived from results/seed0/summary.json, results/eval/seed0/<task>/<arm>.json and
   the trace .npz files: per-stream AER, means and SD (as printed), paper values, token facts, the written token
   at every one of the 8,000 steps, the raw prediction and the 20-stream mean token at every 10th step, each
   episode's return and end step (episode lengths must add up within the 8,000-step budget and match MiniGrid's
   reward 1 - 0.9 * length / max_steps), and the window averages.
2. index.html: equal to the template rendered from the current facts, and every decimal number in its visible
   text is one of the fact values (or an allowed fixed number).
3. No outside requests (scripts, styles, images and data are local), page data under 2 MB, no private strings.
Usage: python scripts/check_explainer.py SITE_DIR [--traces DIR] [--model M --dataset D --space S --github URL]
"""
import argparse
import getpass
import json
import re
import socket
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("site")
    ap.add_argument("--traces", default=str(PAPER_DIR / "local/eval/seed0"))
    ap.add_argument("--model", default="chans/cvicrl-minigrid-seed0")      # the same defaults as build_explainer.py
    ap.add_argument("--dataset", default="chans/cvicrl-minigrid-table11-repro")
    ap.add_argument("--space", default="Neurips-2026-MLIntern-Repro/neurips26-repro-2509.23209")
    ap.add_argument("--github", default="https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2509.23209-cv-icrl")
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
    # the page
    f = hub_facts.facts()
    sys.path.insert(0, str(HERE))
    import build_explainer as b
    page = (site / "index.html").read_text()
    tmpl = hub_facts.render((PAPER_DIR / "explainer/index.html").read_text(), f, allow=b.ALLOW, html=True)
    model, dataset, space = a.model, a.dataset, a.space
    tmpl = (tmpl.replace("__MODEL__", model).replace("__DATASET__", dataset).replace("__SPACE__", space)
            .replace("__GITHUB__", a.github))
    assert page == tmpl, "index.html differs from the template rendered with the current facts"
    fact_numbers = set()
    for v in f.values():
        fact_numbers |= set(hub_facts.NUMBER.findall(str(v)))
    shown = set(hub_facts.NUMBER.findall(hub_facts.visible_text(page)))
    extra = shown - fact_numbers - set(b.ALLOW)
    assert not extra, f"numbers on the page that are not fact values: {sorted(extra)}"
    # no outside requests
    for tag_src in re.findall(r'<(?:script|img|link|iframe|source)\b[^>]*?(?:src|href)="([^"]+)"', page):
        assert not re.match(r"(https?:)?//", tag_src), f"outside resource: {tag_src}"
    js = (site / "app.js").read_text()
    assert set(re.findall(r"https?://[^\s\"'`]+", js)) <= {"http://www.w3.org/2000/svg"}, "URL in app.js"
    assert re.findall(r"fetch\(([^)]*)\)", js) == ['"data.json"'], "app.js fetches something else"
    size = sum(p.stat().st_size for p in site.rglob("*") if p.is_file())
    assert (site / "data.json").stat().st_size < 2_000_000
    pat = re.compile("|".join(re.escape(s) for s in (getpass.getuser(), socket.gethostname(), str(Path.home()))))
    for p in site.rglob("*"):
        if p.is_file():
            assert not pat.search(p.read_bytes().decode("latin-1")), f"private string in {p.name}"
    print(json.dumps({"streams_checked": n_checked, "numbers_on_page": len(shown), "page_matches_template": True,
                      "data_json_bytes": (site / "data.json").stat().st_size, "site_bytes": size,
                      "repos": {"model": model, "dataset": dataset, "space": space}}, indent=1))
    print("explainer check passed")


if __name__ == "__main__":
    main()
