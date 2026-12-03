---
title: NeurIPS26 repro 2508.18741 — soft BRM stability
sdk: static
emoji: "✅"
colorFrom: green
colorTo: blue
short_description: "Verified: MSBE slope −1.00, seed 0 matches authors to 1e-12"
license: mit
tags:
- ml-intern
- reproduction
- rl-theory
- neurips2026-repro
- paper-2508.18741
---

<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:0 0 2em"><a href="https://hf.co/chat?mode=ml-intern"><img src="https://hf.co/datasets/huggingface/badges/resolve/main/built-with-ml-intern-lg.svg" alt="Built with ML Intern" style="margin:0"></a><a href="https://hf.co/chat?mode=ml-intern&prompt=Verify%20the%20numerical%20claim%20of%20another%20paper%20from%20its%20author%20code" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border:1.5px solid #eee;border-radius:16px;background:#f9fbfc;color:#c2410c;font-weight:600;font-size:14px;text-decoration:none">Verify another paper's claim ›</a></div>

# Reproduction: Tables 5–6 of "Statistical Complexity of Soft Bellman Residual Minimization" (NeurIPS 2026, [arXiv 2508.18741](https://arxiv.org/abs/2508.18741))

**Verdict: the Appendix E / Table 6 claim is VERIFIED.** Open [`index.html`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2508.18741/blob/main/index.html) for the full report.

- Author code: [jajajang/soft-brm-stability](https://github.com/jajajang/soft-brm-stability) @ `9694ceb`, run unmodified.
- `run_reproduction.sh` reruns the whole study end to end (seed 0 exact + seed 1 independent, then the seed-1 T = 80,000 check in `T80k/`), about 50 min on 8 vCPU, pure NumPy.
- `seed0/` matches the authors' raw result files to **9.3e-13** (largest absolute difference over 28 configs x 6 metrics x 50 reps).
- Full data and logs: [chans/neurips26-repro-2508-18741](https://huggingface.co/datasets/chans/neurips26-repro-2508-18741) (dataset repo).
- Run history: the first attempt at the T = 80,000 check was stopped when its sandbox was canceled after about 1 h 15 min, before any configuration had finished, and its partial output was lost with that sandbox. The check was rerun from scratch on a new sandbox (`T80k/`). No experiment run failed otherwise; a few analysis and upload commands errored and were rerun (see the agent trace).
- Agent trace (the full ML Intern session, tool calls included, Hub dataset): [chans/neurips26-repro-traces · ef7f1892.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/ef7f1892.jsonl)
