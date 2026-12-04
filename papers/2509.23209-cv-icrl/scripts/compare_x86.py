"""Compare the x86 evaluation of our published checkpoints with the reported results (README, x86 check).

The reported results (results/eval/seed0, results/seed0) were run on the local aarch64 GPU (torch 2.7.1+cu128).
The x86 run evaluates the same two epoch-15 checkpoints, downloaded from the model repo, in the environment
env/setup.sh gives x86 machines (Python 3.9.15, torch 2.6.0, CUDA 12.4 wheel). What is compared, and what
counts as a disagreement, was fixed in the README before the x86 evaluation ran:

  Exact            every x86 arm used the published checkpoint (SHA-256), and the write-back rule holds
                   element-wise in every x86 trace (aggregate.token_checks: np.array_equal).
  Close            the first raw prediction v_0 of each of the 20 streams, x86 against ours: |diff| <= TOL_V0.
  Same conclusion  the gate passes on both tasks, and the four cells and the verdict equal ours.
  Within noise     per arm, |AER_x86 - AER_ours| <= the arm's yardstick: NORMAL_YARDSTICK for the three
                   normal arms (3 x the largest torch-seed range of our normal arm, 0.0015); 2 x SE for zero,
                   frozen and frozen_final, SE = sample SD of our 20 per-stream AER / sqrt(20).
Reported without a rule: whether the traces are bit-identical, the first step at which the raw predictions
differ, and how many streams have the same episode returns on both machines.

Usage:
  python scripts/compare_x86.py --x86-traces DIR|hub [--ours-traces DIR|hub] [--out results_x86]
DIR holds <task>/<arm>.npz. "hub" downloads the traces from the Hub dataset at a pinned revision (ours from
eval/seed0/, the x86 ones from eval/seed0_x86/), so `--x86-traces hub --ours-traces hub` needs no GPU. The x86 outputs
live in results_x86/ (the layout of `RESULTS=results_x86 ./run.sh`), apart from results/, which the explainer's
input check covers.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

import aggregate

PAPER = Path(__file__).resolve().parent.parent
TASKS = aggregate.TASKS
SHORT = {t: t.replace("MiniGrid-", "").replace("-v0", "") for t in TASKS}
ARMS = ["normal", "zero", "frozen", "normal_ts1", "normal_ts2", "frozen_final"]
EXPECTED_SHA256 = {  # the files in chans/cvicrl-minigrid-seed0 (run.sh, CKPT_SHA256)
    "MiniGrid-SimpleCrossingS9N3-v0": "130bb86455ad5f4bbd03f9595e715e4c560593b890a485db934359459f8195c7",
    "MiniGrid-BlockedUnlockPickup-v0": "39926706d35dfa22d7a646ec600a24e7c0e63d70c135d3e8a5c344524de27271",
}
TOL_V0 = 1e-5            # absolute; CPU against our GPU differs by at most 4.2e-7 (README, x86 check)
NORMAL_YARDSTICK = 0.0045  # 3 x 0.0015, the largest range of our normal arm over torch seeds 0, 1, 2
SE_FACTOR = 2.0
HUB_DATASET = "chans/cvicrl-minigrid-table11-repro"
HUB_REVISION = "3a22b240eb39978d7241b93e9144b283d83ca3cc"      # our traces, eval/seed0/
HUB_REVISION_X86 = "65cc0c10e8fffa50d6492c4ed8232086c53e5ade"  # the x86 traces, eval/seed0_x86/ (uploaded 4 Dec)


def condition(arm):
    return "normal" if arm.startswith("normal") else arm


def load_eval(root, env, arm):
    d, rows = aggregate.load(Path(root, env, f"{arm}.json"))
    return d, rows


def traces(root, env, arm, x86=False):
    if root == "hub":
        from huggingface_hub import hf_hub_download
        folder, rev = ("eval/seed0_x86", HUB_REVISION_X86) if x86 else ("eval/seed0", HUB_REVISION)
        path = hf_hub_download(HUB_DATASET, f"{folder}/{env}/{arm}.npz", repo_type="dataset", revision=rev)
    else:
        path = Path(root, env, f"{arm}.npz")
    z = np.load(path)
    return path, z["raw_predictions"], z["written_tokens"]


def first_diff_step(a, b, tol=0.0):
    rows = np.nonzero(np.any(np.abs(a.astype(np.float64) - b.astype(np.float64)) > tol, axis=1))[0]
    return int(rows[0]) if rows.size else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours-eval", default=str(PAPER / "results/eval/seed0"))
    ap.add_argument("--x86-eval", default=str(PAPER / "results_x86/eval/seed0"))
    ap.add_argument("--ours-summary", default=str(PAPER / "results/seed0/summary.json"))
    ap.add_argument("--x86-summary", default=str(PAPER / "results_x86/seed0/summary.json"))
    ap.add_argument("--ours-traces", default=str(PAPER / "local/eval/seed0"))
    ap.add_argument("--x86-traces", required=True)
    ap.add_argument("--out", default=str(PAPER / "results_x86"))
    a = ap.parse_args()
    ours_sum = json.loads(Path(a.ours_summary).read_text())
    x86_sum = json.loads(Path(a.x86_summary).read_text())
    res = {"plan": {"tol_v0": TOL_V0, "normal_yardstick": NORMAL_YARDSTICK, "se_factor": SE_FACTOR},
           "exact": {}, "close": {}, "conclusion": {}, "noise": {}, "identity": {}}

    # Exact: checkpoint and write-back rule
    exact_ok = True
    for env in TASKS:
        for arm in ARMS:
            d, _ = load_eval(a.x86_eval, env, arm)
            sha_ok = d["checkpoint_sha256"] == EXPECTED_SHA256[env]
            npz, _, _ = traces(a.x86_traces, env, arm, x86=True)
            rule = aggregate.token_checks(npz, condition(arm), (-np.inf, np.inf))["write_back_rule_exact"]
            in_summary = x86_sum["tasks"][env]["tokens"][arm]["write_back_rule_exact"]
            assert rule == in_summary, (env, arm)
            res["exact"][f"{env}:{arm}"] = {"checkpoint_sha256_ok": sha_ok, "write_back_rule_exact": rule}
            exact_ok &= sha_ok and rule
    res["exact_all"] = bool(exact_ok)

    # Close: v_0 per stream; also: is v_0 the same in every x86 arm (as it is in ours)?
    close_ok = True
    for env in TASKS:
        _, raw_o, _ = traces(a.ours_traces, env, "normal")
        _, raw_x, _ = traces(a.x86_traces, env, "normal", x86=True)
        v0o, v0x = raw_o[0].astype(np.float64), raw_x[0].astype(np.float64)
        diff = np.abs(v0x - v0o)
        same_in_arms = all(np.array_equal(traces(a.x86_traces, env, arm, x86=True)[1][0], raw_x[0]) for arm in ARMS)
        res["close"][env] = {"v0_ours": v0o.tolist(), "v0_x86": v0x.tolist(), "max_abs_diff": float(diff.max()),
                             "mean_abs_diff": float(diff.mean()), "bit_identical": bool(np.array_equal(raw_o[0], raw_x[0])),
                             "within_tol": bool(diff.max() <= TOL_V0), "x86_v0_same_in_all_arms": same_in_arms}
        close_ok &= diff.max() <= TOL_V0
    res["close_all"] = bool(close_ok)

    # Same conclusion
    cells_o, cells_x = ours_sum["cells"], x86_sum["cells"]
    gate_x = {env: x86_sum["gate"][env]["passes"] for env in TASKS}
    res["conclusion"] = {"gate_x86": gate_x, "cells_ours": cells_o, "cells_x86": cells_x,
                         "verdict_ours": ours_sum["verdict_by_rule"], "verdict_x86": x86_sum["verdict_by_rule"],
                         "paired_x86": {f"{env}:{arm}": x86_sum["tasks"][env]["paired"][arm] for env in TASKS
                                        for arm in ("zero", "frozen")}}
    res["conclusion_same"] = bool(all(gate_x.values()) and cells_o == cells_x
                                  and ours_sum["verdict_by_rule"] == x86_sum["verdict_by_rule"])

    # Within noise, and identity of the trajectories
    noise_ok = True
    for env in TASKS:
        for arm in ARMS:
            so, sx = ours_sum["tasks"][env]["arms"][arm], x86_sum["tasks"][env]["arms"][arm]
            per_o, per_x = np.array(so["per_stream_aer"], dtype=float), np.array(sx["per_stream_aer"], dtype=float)
            if arm.startswith("normal"):
                yard, kind = NORMAL_YARDSTICK, "3 x torch-seed range"
            else:
                yard, kind = SE_FACTOR * float(per_o.std(ddof=1) / np.sqrt(per_o.size)), "2 x SE over 20 streams"
            delta = sx["aer_mean"] - so["aer_mean"]
            dd = per_x - per_o
            half = float(stats.t.ppf(0.975, dd.size - 1) * dd.std(ddof=1) / np.sqrt(dd.size)) if np.any(dd) else 0.0
            ok = abs(delta) <= yard
            noise_ok &= ok
            res["noise"][f"{env}:{arm}"] = {"aer_ours": so["aer_mean"], "aer_x86": sx["aer_mean"], "delta": delta,
                                            "yardstick": yard, "yardstick_kind": kind, "within_noise": bool(ok),
                                            "paired_delta_ci95": [float(dd.mean() - half), float(dd.mean() + half)]}
            _, ro, wo = traces(a.ours_traces, env, arm)
            _, rx, wx = traces(a.x86_traces, env, arm, x86=True)
            _, rows_o = load_eval(a.ours_eval, env, arm)
            _, rows_x = load_eval(a.x86_eval, env, arm)
            same_eps = sum(r1["episode_returns"] == r2["episode_returns"] for r1, r2 in zip(rows_o, rows_x))
            res["identity"][f"{env}:{arm}"] = {
                "raw_bit_identical": bool(np.array_equal(ro, rx)), "written_bit_identical": bool(np.array_equal(wo, wx)),
                "first_step_raw_differs": first_diff_step(ro, rx),
                "first_step_raw_differs_by_more_than_tol": first_diff_step(ro, rx, TOL_V0),
                "streams_with_identical_episode_returns": int(same_eps)}
    res["noise_all"] = bool(noise_ok)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare.json").write_text(json.dumps(res, indent=2) + "\n")
    L = ["# x86 check: our published checkpoints on x86 against the reported results", "",
         f"Plan fixed in the README before the x86 run. Tolerance for v_0: {TOL_V0:g}; normal-arm yardstick "
         f"{NORMAL_YARDSTICK:g}; other arms {SE_FACTOR:g} x SE over the 20 streams.", "",
         "## Exact", "", "| Task | Arm | Checkpoint SHA-256 | Write-back rule exact |", "|---|---|---|---|"]
    for env in TASKS:
        for arm in ARMS:
            e = res["exact"][f"{env}:{arm}"]
            L.append(f"| {SHORT[env]} | {arm} | {'match' if e['checkpoint_sha256_ok'] else 'DIFFERS'} | "
                     f"{'yes' if e['write_back_rule_exact'] else 'NO'} |")
    L += ["", f"All exact: **{'yes' if res['exact_all'] else 'NO'}**", "", "## Close: first raw prediction v_0", "",
          "| Task | Max abs diff (20 streams) | Mean abs diff | Bit-identical | Within tolerance | x86 v_0 same in all arms |",
          "|---|---|---|---|---|---|"]
    for env in TASKS:
        c = res["close"][env]
        L.append(f"| {SHORT[env]} | {c['max_abs_diff']:.3g} | {c['mean_abs_diff']:.3g} | "
                 f"{'yes' if c['bit_identical'] else 'no'} | {'yes' if c['within_tol'] else 'NO'} | "
                 f"{'yes' if c['x86_v0_same_in_all_arms'] else 'no'} |")
    c = res["conclusion"]
    L += ["", "## Same conclusion", "", "| Task | Gate (x86) | Cell | Ours | x86 | x86 mean drop [95% CI] |",
          "|---|---|---|---|---|---|"]
    for env in TASKS:
        for arm in ("zero", "frozen"):
            k = f"{env}:{arm}"
            p = c["paired_x86"][k]
            L.append(f"| {SHORT[env]} | {'passes' if c['gate_x86'][env] else 'FAILS'} | {arm} | {c['cells_ours'][k]} | "
                     f"{c['cells_x86'][k]} | {p['mean_drop']:.3f} [{p['ci95'][0]:.3f}, {p['ci95'][1]:.3f}] |")
    L += ["", f"Verdict by the rule: ours *{c['verdict_ours']}*, x86 *{c['verdict_x86']}*; same conclusion: "
          f"**{'yes' if res['conclusion_same'] else 'NO'}**", "", "## Within noise: AER", "",
          "| Task | Arm | Ours | x86 | x86 − ours | Yardstick | Within | Paired diff 95% CI | Raw trace bit-identical | "
          "First step raw differs (> tol) | Streams with identical returns |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for env in TASKS:
        for arm in ARMS:
            n, i = res["noise"][f"{env}:{arm}"], res["identity"][f"{env}:{arm}"]
            fd = "–" if i["first_step_raw_differs"] is None else str(i["first_step_raw_differs"])
            fdt = "–" if i["first_step_raw_differs_by_more_than_tol"] is None else str(i["first_step_raw_differs_by_more_than_tol"])
            L.append(f"| {SHORT[env]} | {arm} | {n['aer_ours']:.4f} | {n['aer_x86']:.4f} | {n['delta']:+.4f} | "
                     f"{n['yardstick']:.4f} ({n['yardstick_kind']}) | {'yes' if n['within_noise'] else 'NO'} | "
                     f"[{n['paired_delta_ci95'][0]:+.4f}, {n['paired_delta_ci95'][1]:+.4f}] | "
                     f"{'yes' if i['raw_bit_identical'] else 'no'} | {fd} ({fdt}) | "
                     f"{i['streams_with_identical_episode_returns']} of 20 |")
    L += ["", f"All within noise: **{'yes' if res['noise_all'] else 'NO'}**"]
    (out / "compare.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
