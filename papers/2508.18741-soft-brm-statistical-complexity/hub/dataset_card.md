---
license: mit
tags:
- ml-intern
- reproduction
- rl-theory
---

<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:0 0 2em"><a href="https://hf.co/chat?mode=ml-intern"><img src="https://hf.co/datasets/huggingface/badges/resolve/main/built-with-ml-intern-lg.svg" alt="Built with ML Intern" style="margin:0"></a><a href="https://hf.co/chat?mode=ml-intern&prompt=Verify%20the%20numerical%20claim%20of%20another%20paper%20from%20its%20author%20code" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border:1.5px solid #eee;border-radius:16px;background:#f9fbfc;color:#c2410c;font-weight:600;font-size:14px;text-decoration:none">Verify another paper's claim ›</a></div>

# Reproduction data: "Statistical Complexity of Soft Bellman Residual Minimization" (NeurIPS 2026)

Reproduction of the Appendix E numerical study (Tables 5 and 6) of [arXiv 2508.18741](https://arxiv.org/abs/2508.18741),
from the authors' code ([jajajang/soft-brm-stability](https://github.com/jajajang/soft-brm-stability), commit `9694ceb`),
run unmodified. **Verdict: the Table 6 claim is verified** — see [`VERDICT.md`](https://huggingface.co/datasets/chans/neurips26-repro-2508-18741/blob/main/VERDICT.md).

| Path | What it is |
|---|---|
| `seed0/` | Exact rerun with `--seed 0`: raw per-repetition `results_iid.jsonl` / `results_traj.jsonl`, `summary.json`, `tables.tex`, full `run.log`. Matches the authors' raw files to 9.3e-13. |
| `seed1/` | Independent repetitions with `--seed 1` (fresh data, inits, minibatch sequences; same MDP): same files. |
| `seed0/stability_vs_n.png`, `seed1/stability_vs_n.png` | Regenerated Figure 1 for each seed set. |
| `environment.txt` | Python 3.12.16, NumPy 2.5.5, matplotlib 3.11.2 (pip freeze). |
| `smoke/` | Timing/verification smoke job (H=32, n=100, 2 reps). |

Headline numbers (excess population MSBE, slope of log(mean) on log n over n >= 200, 95% bootstrap interval over repetitions):

| Curve | Paper (Table 6) | Seed 0 (exact rerun) | Seed 1 (independent) |
|---|---|---|---|
| i.i.d. H=8 | -0.97 [-1.01, -0.92] | -0.97 [-1.01, -0.92] | -1.01 [-1.05, -0.97] |
| i.i.d. H=16 | -1.00 [-1.05, -0.95] | -1.00 [-1.05, -0.95] | -0.96 [-1.00, -0.92] |
| i.i.d. H=32 | -1.01 [-1.04, -0.97] | -1.01 [-1.04, -0.97] | -0.96 [-1.00, -0.92] |
| trajectory H=16 | -0.99 [-1.03, -0.94] | -0.99 [-1.03, -0.94] | -1.04 [-1.09, -0.99] |
| exact empirical minimizer | -1.06 [-1.11, -1.02] | -1.06 [-1.11, -1.02] | -1.02 [-1.05, -0.98] |

Every interval excludes -1/2; none shows growth of n x excess MSBE (H=16 i.i.d. stays in [0.385, 0.443] at seed 0 — exactly the claimed range — and [0.374, 0.491] at seed 1).
Primal-stability slopes (Table 5): paper -1.08/-1.05/-1.07/-1.01; seed 0 -1.08/-1.05/-1.07/-1.01 (exact); seed 1 -1.06/-1.00/-1.00/-1.06.

Run cost: about 16 minutes per seed set on 8 vCPU (authors: ~1 h on 2 cores for the full study).
