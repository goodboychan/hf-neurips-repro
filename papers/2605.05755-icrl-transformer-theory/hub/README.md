---
title: "Repro: Transformer in-context RL Table 1 (arXiv 2605.05755)"
sdk: static
emoji: "✅"
colorFrom: green
colorTo: blue
short_description: "Verified: Table 1 cosines ≥ 0.99999 at K=5000, 5 seeds"
tags:
- neurips2026-repro
- paper-2605.05755
---

# Reproduction of the Table 1 claim — *Transformers Provably Implement In-Context Reinforcement Learning with Policy Improvement*

**Claim under test (quoted from the claim card):**

> "Table 1 reports cosine similarities rounded to 1.000 for both effective blocks at K=5000 in SARSA and actor-critic. This means numerical agreement to displayed precision up to scale, not exact equality."

## Verdict: **VERIFIED**

Re-training the authors' code from scratch — 5 seeds × {SARSA, actor-critic} × K ∈ {100, 500, 1000, 5000} random MDPs — gives |cosine| ∈ [0.999992, 0.999999] for all four effective blocks at K = 5000: 1.000 to displayed precision, never below the 0.99 falsification threshold, seed-to-seed spread ≤ 6×10⁻⁶, and |cosine| strictly increasing in K for every seed and block. Our seed-2 runs (the paper's default seed) match the authors' saved runs to ≤ 1.4×10⁻⁶ at K = 5000 (≤ 7.2×10⁻⁵ at the worst budget, K = 1000, for sarsa V21). Eight of the twenty K = 5000 measurements print −1.000 rather than +1.000 (both blocks in 4 of the 10 runs: SARSA seed 4 and AC seeds 0, 3, 4): these are exact members too — the construction family is (cP₁₂\*, c⁻¹V̄₂₁\*) for any nonzero c — and negating the full P and V parameter matrices of such a checkpoint (SARSA seed 4 and AC seed 0) leaves the forward output unchanged, max |Δoutput| = 0.0 for both, confirming the c = −1 mirror symmetry; those seeds' held-out returns match the other seeds'.

## How to run

`python run_all.py --workers N` on any CPU machine (dependencies in `requirements.txt`, Python 3.12.16; launching via Hugging Face Jobs is optional, not required). Optional flags: `--results-repo owner/name` pushes artifacts to a Hub dataset (needs `HF_TOKEN`), `--skip-train` re-analyzes completed checkpoints, `--smoke` runs one tiny configuration first. Expected wall time for the full experiment (10 trainings + 10 closed-loop evaluations): ≈60–75 min on 8 vCPUs with `--workers 8`, ≈2.5–3.5 h with `--workers 1`. The authors report ~28 min training + ~5 min evaluation on an Apple M5 laptop, single-threaded.

## Effective-block cosine similarity (unrounded)

Δ = ours seed 2 − authors' saved run. Mean/min/max over our 5 seeds on the scale-invariant |cosine|; the sign column is the sign of the recovered scalar c per seed (seeds ordered 2, 0, 1, 3, 4) — a c < 0 run converged to the exact negation −A\*, the c = −1 member of the family (verified by the sign-symmetry check, `results/verdict.json`). Scale c = ⟨learned, analytical⟩_F / ‖analytical‖²_F, seed 2.

| algo | block | K | Table 1 (printed) | authors' saved run | ours seed 2 | Δ vs saved | \|cos\| mean | \|cos\| min | \|cos\| max | sign of c per seed | scale c (seed 2) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sarsa | P12 | 100 | 0.411 | 0.4108245372772217 | 0.41082450851502517 | −2.9e−08 | 0.419626 | 0.359191 | 0.466533 | + + + + − | +0.12605 |
| sarsa | P12 | 500 | 0.980 | 0.9794855117797852 | 0.9794856809943248 | +1.7e−07 | 0.978959 | 0.977081 | 0.981309 | + + + + − | +0.52630 |
| sarsa | P12 | 1000 | 0.997 | 0.9966367483139038 | 0.9967058518512619 | +6.9e−05 | 0.996498 | 0.996154 | 0.996706 | + + + + − | +0.62522 |
| sarsa | P12 | 5000 | 1.000 | 0.9999996423721313 | 0.9999991822079125 | −4.6e−07 | 0.999999 | 0.9999987 | 0.9999992 | + + + + − | +0.66764 |
| sarsa | V21 | 100 | 0.856 | 0.8561937808990479 | 0.8561938396420606 | +5.9e−08 | 0.845538 | 0.837476 | 0.856194 | + + + + − | +1.16592 |
| sarsa | V21 | 500 | 0.964 | 0.9636631608009338 | 0.9636632610422793 | +1.0e−07 | 0.970626 | 0.963663 | 0.974743 | + + + + − | +1.59873 |
| sarsa | V21 | 1000 | 0.993 | 0.9928158521652222 | 0.9928880444568181 | +7.2e−05 | 0.991529 | 0.988350 | 0.993143 | + + + + − | +1.54440 |
| sarsa | V21 | 5000 | 1.000 | 0.9999985694885254 | 0.9999979620151481 | −6.1e−07 | 0.999997 | 0.9999924 | 0.9999980 | + + + + − | +1.49777 |
| ac | P12 | 100 | 0.571 | 0.5707516074180603 | 0.5707515736704087 | −3.4e−08 | 0.572732 | 0.544443 | 0.592804 | + − + − − | +0.45529 |
| ac | P12 | 500 | 0.973 | 0.9728211760520935 | 0.9728210864565978 | −9.0e−08 | 0.973460 | 0.972217 | 0.975368 | + − + − − | +1.10427 |
| ac | P12 | 1000 | 0.993 | 0.9927235245704651 | 0.9927232794754802 | −2.5e−07 | 0.992823 | 0.992607 | 0.993117 | + − + − − | +1.25338 |
| ac | P12 | 5000 | 1.000 | 0.9999992847442627 | 0.9999979284316896 | −1.4e−06 | 0.999998 | 0.9999979 | 0.9999986 | + − + − − | +1.31965 |
| ac | V21 | 100 | 0.934 | 0.9339737892150879 | 0.9339737406774505 | −4.9e−08 | 0.941170 | 0.933974 | 0.951829 | + − + − − | +0.74465 |
| ac | V21 | 500 | 0.988 | 0.9883735179901123 | 0.9883735967094305 | +7.9e−08 | 0.987416 | 0.983762 | 0.988765 | + − + − − | +0.84652 |
| ac | V21 | 1000 | 0.995 | 0.9949371218681335 | 0.9949370128515038 | −1.1e−07 | 0.995655 | 0.994643 | 0.996668 | + − + − − | +0.78963 |
| ac | V21 | 5000 | 1.000 | 0.999998927116394 | 0.9999986274759738 | −3.0e−07 | 0.999999 | 0.9999986 | 0.9999991 | + − + − − | +0.75781 |

The c / c⁻¹ pairing checks out numerically (e.g. sarsa seed 2: c_P12 = 0.66764, c_V21 = 1.49777 = 1/c_P12).

## Closed-loop held-out returns at K = 5000 (100 test MDPs, author evaluation defaults)

| algo | seed | transformer | teacher | oracle | random |
|---|---|---|---|---|---|
| sarsa | 2 | 0.4042 | 0.4029 | 0.5117 | −0.0457 |
| sarsa | 0 | 0.4013 | 0.3947 | 0.5117 | −0.0457 |
| sarsa | 1 | 0.4025 | 0.4121 | 0.5117 | −0.0457 |
| sarsa | 3 | 0.4251 | 0.4302 | 0.5117 | −0.0457 |
| sarsa | 4 | 0.3837 | 0.3724 | 0.5117 | −0.0457 |
| **sarsa mean** | — | **0.4034** | **0.4025** | 0.5117 | −0.0457 |
| ac | 2 | 0.3511 | 0.3467 | 0.4992 | −0.0331 |
| ac | 0 | 0.3648 | 0.3463 | 0.4992 | −0.0331 |
| ac | 1 | 0.3594 | 0.3406 | 0.4992 | −0.0331 |
| ac | 3 | 0.3317 | 0.3636 | 0.4992 | −0.0331 |
| ac | 4 | 0.3653 | 0.3505 | 0.4992 | −0.0331 |
| **ac mean** | — | **0.3545** | **0.3495** | 0.4992 | −0.0331 |

The transformer tracks its online teacher closely and stays well below the oracle — consistent with the paper's claim that the trained model implements the update rule (not value iteration) with policy improvement.

## Deviations from the authors' setup

- Hardware: 8-vCPU cloud CPU (AMD EPYC 7R13, CPU-only torch wheel) instead of an Apple M5 laptop; author `train.py`/`evaluate.py` invoked unchanged, every training/evaluation process single-threaded (`--threads 1`) as in the authors' setup, up to 8 runs in parallel, BLAS threads pinned.
- Effective-block cosines are computed in double precision; the authors' built-in `model.cosine_similarity` (float32) agrees with ours to ~1×10⁻⁶, cross-checked per checkpoint (`builtin_cosine_*` in `results/ours.json`).
- The authors' saved `runs/2026-11-06` numbers were fetched from raw.githubusercontent at the pinned commit (the pinned tarball does not include `runs/`) and used only for the comparison column; all our numbers come from fresh training into new directories.
- Single run per (algorithm, seed); no seeds averaged, no error bars — same protocol as the paper.
- Attempt history (see `logs/DRIVER_LOG_NOTE.md`): attempt 1 failed before any training completed — all 10 trainings hit a `ModuleNotFoundError` author-code import bug. The next pass trained 8 of the 10 runs to K=5000 (all five SARSA seeds and AC seeds 2/0/1); its per-run train logs are preserved, but its driver log was lost with the sandbox that hosted it. Attempt 2 re-used those 8 checkpoints, trained the remaining AC seeds 3/4 (`train_ac_seed3.log` and `train_ac_seed4.log` are from attempt 2), ran all evaluations and crashed in the report step (`KeyError 'cosine_cosine_P12'`). Attempts 3–5 re-ran analysis/evaluation reuse and the report on the saved checkpoints. The final pass (`driver_full.log`, a different machine: Intel Xeon 8375C, 16 vCPUs, 4 workers) regenerated the results with `--skip-train` including the per-algorithm sign-symmetry checks.

## Hardware and run time (measured)

- Experiment machine: 8-vCPU AMD EPYC 7R13, CPU-only torch 2.8.0, per-process single thread.
- Per-run wall time under that parallel load: SARSA 11.7–12.3 min, actor-critic 14.4–19.7 min per training (`results/runtime.json`); evaluation wall times were not separately measured (the final pass re-used evaluations).
- Full experiment: ≈60–75 min with `--workers 8` on 8 vCPUs.
- Authors' reference (Apple M5, single thread): ~120 s SARSA / ~159 s actor-critic training to K = 5000; ~312 s actor-critic evaluation; ~28 min + ~5 min total.

## Harbor RL environment

A [Harbor](https://harborframework.com) task built on this reproduction, where agents practise it or
are evaluated on it. The agent re-runs Table 1 with seed 3, which neither the paper nor the authors'
saved runs cover, and reports the 32 unrounded cosines and scale factors. A separate verifier
compares them with our seed-3 run. The tolerances are 1e-6 for cosines and 1e-4 for scale factors:
14x and 42x above the largest machine difference we measured, and 12x and 17x below the nearest
other seed. The oracle scores 1.0 on x86 (Modal, bit-identical to the reference) and on linux/arm64
Docker. Seeds 0, 1, 2, 4, the authors' saved run, the printed Table 1 and the `nop` agent score 0.

- Hub dataset (task, `registry.json`, baselines, job outputs): [Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755)
- Task README (scoring, tolerance tables, limits): [`harbor/`](https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2605.05755-icrl-transformer-theory/harbor)
- Run it: `harbor run --repo https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755 -a oracle`
- Agent trace of the Claude Code session that built, checked and published the task:
  [chans/neurips26-repro-traces · 9f1ce039.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/9f1ce039.jsonl)

## Links

- Paper: [arXiv:2605.05755v2](https://arxiv.org/abs/2605.05755)
- Author code pinned at `e9ad857a9603f89f69fa47a40bae45d4cc4757db`: [github.com/harris-liang/Transformer-in-context-RL](https://github.com/harris-liang/Transformer-in-context-RL)
- Agent trace (the full ML Intern session, tool calls included, Hub dataset): [chans/neurips26-repro-traces · f5a3b010.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/f5a3b010.jsonl)
- Full artifacts (checkpoints, per-run train/eval logs, unrounded JSONs, failed-attempt logs): [chans/transformer-icrl-table1-repro](https://huggingface.co/datasets/chans/transformer-icrl-table1-repro)
- In this Space: [`run_all.py`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755/blob/main/run_all.py) · [`requirements.txt`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755/blob/main/requirements.txt) · [`results/`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755/tree/main/results) · [`logs/`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755/tree/main/logs) — including [`logs/DRIVER_LOG_NOTE.md`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755/blob/main/logs/DRIVER_LOG_NOTE.md) on the one log that could not be recovered (the training-pass driver log).

<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:0 0 2em"><a href="https://hf.co/chat?mode=ml-intern"><img src="https://hf.co/datasets/huggingface/badges/resolve/main/built-with-ml-intern-lg.svg" alt="Built with ML Intern" style="margin:0"></a><a href="https://hf.co/chat?mode=ml-intern&prompt=Re-run%20the%20Table-1%20reproduction%20with%20ten%20more%20seeds" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border:1.5px solid #eee;border-radius:16px;background:#f9fbfc;color:#c2410c;font-weight:600;font-size:14px;text-decoration:none">Re-run with more seeds ›</a></div>
