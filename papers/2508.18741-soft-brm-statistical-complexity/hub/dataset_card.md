---
license: mit
tags:
- ml-intern
- reproduction
- rl-theory
- neurips2026-repro
- paper-2508.18741
---

<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:0 0 2em"><a href="https://hf.co/chat?mode=ml-intern"><img src="https://hf.co/datasets/huggingface/badges/resolve/main/built-with-ml-intern-lg.svg" alt="Built with ML Intern" style="margin:0"></a><a href="https://hf.co/chat?mode=ml-intern&prompt=Verify%20the%20numerical%20claim%20of%20another%20paper%20from%20its%20author%20code" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border:1.5px solid #eee;border-radius:16px;background:#f9fbfc;color:#c2410c;font-weight:600;font-size:14px;text-decoration:none">Verify another paper's claim ›</a></div>

# Reproduction data: "Statistical Complexity of Soft Bellman Residual Minimization" (NeurIPS 2026)

Reproduction of the Appendix E numerical study (Tables 5 and 6) of [arXiv 2508.18741](https://arxiv.org/abs/2508.18741),
from the authors' code ([jajajang/soft-brm-stability](https://github.com/jajajang/soft-brm-stability), commit `9694ceb`),
run unmodified. **Verdict: the Table 6 claim is verified** — see [`VERDICT.md`](https://huggingface.co/datasets/chans/neurips26-repro-2508-18741/blob/main/VERDICT.md).

- Submission Space (page with the figure, script, environment, verdict): [Neurips-2026-MLIntern-Repro/neurips26-repro-2508.18741](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2508.18741)
- Code, README and logs on GitHub: [goodboychan/hf-neurips-repro, papers/2508.18741-soft-brm-statistical-complexity](https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2508.18741-soft-brm-statistical-complexity)
- Agent traces ([chans/neurips26-repro-traces](https://huggingface.co/datasets/chans/neurips26-repro-traces)):
  [ef7f1892.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/ef7f1892.jsonl) (the ML Intern
  session that made this reproduction) and
  [lor-cleanroom-2026-12-02.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/lor-cleanroom-2026-12-02.jsonl)
  (a clean-room re-run of `run_reproduction.sh` on a fresh x86 VM by another agent: both seed sets' `summary.json`
  and `tables.tex` identical; [report](https://github.com/goodboychan/hf-neurips-repro/blob/main/cleanroom/cleanroom_report.md))

| Path | What it is |
|---|---|
| `seed0/` | Exact rerun with `--seed 0`: raw per-repetition `results_iid.jsonl` / `results_traj.jsonl`, `summary.json`, `tables.tex`, full `run.log`. Matches the authors' raw files to about 1e-12 (9.3e-13 here, 1.5e-12 on the clean-room x86 VM). |
| `seed1/` | Independent repetitions with `--seed 1` (fresh data, inits, minibatch sequences; same MDP): same files. |
| `T80k/` | Follow-up check, seed 1 at T = 80,000 SGDA steps (twice the paper's T) for i.i.d. H = 16 and 32, n = 3200 and 6400: raw per-repetition `results_T80000.jsonl` (checkpoints at T = 5,000 … 80,000; the T = 40,000 values equal `seed1/`) and `run.log`. It shows that the seed-1 slope interval missing −1 comes from residual optimization error at n = 6400: with these two n at T = 80,000 the seed-1 slope is −0.995 [−1.032, −0.957] (H = 16) and −0.991 [−1.033, −0.950] (H = 32). |
| `seed0/stability_vs_n.png`, `seed1/stability_vs_n.png` | Regenerated Figure 1 for each seed set. |
| `environment.txt` | Python 3.12.16, NumPy 2.5.5, matplotlib 3.11.2 (pip freeze). |
| `smoke/` | Timing/verification smoke job (H=32, n=100, 2 reps). |

1.8 MB in all. Download it and read one seed set's summary:

```python
import json
from huggingface_hub import snapshot_download
path = snapshot_download("chans/neurips26-repro-2508-18741", repo_type="dataset")
summary = json.load(open(f"{path}/seed0/summary.json"))
```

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

## License

The files in this dataset are released under the MIT license. They are outputs of the authors' code
([jajajang/soft-brm-stability](https://github.com/jajajang/soft-brm-stability), commit `9694ceb`), run unmodified;
the code itself is not included here.
