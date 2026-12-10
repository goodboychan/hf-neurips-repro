# Transformers Provably Implement In-Context Reinforcement Learning with Policy Improvement

- arXiv: https://arxiv.org/abs/2605.05755v2
- Claim card: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2605.05755
- Authors: Haodong Liang, Lifeng LAI
- Status: **done — verified** (agent: ML Intern)
- Compute: CPU only, Hugging Face Jobs / sandbox CPU (8 vCPU); about 12 min per SARSA run and 14–20 min per actor-critic run with 8 runs in parallel (authors: ~2 min / ~3 min single-threaded on an Apple M5)
- Submission Space: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755
- Artifacts dataset (checkpoints, plots, unrounded JSONs): https://huggingface.co/datasets/chans/transformer-icrl-table1-repro
- RL environments: [Harbor task (Table 1)](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755) · [construction RL environment](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755) with its [trained model](https://huggingface.co/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507), [demo](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-demo) and [frontier-agent trials](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-agent-trials) (section [Construction RL environment](#construction-rl-environment))

## Claim (from the hackathon claim list)

> Table 1 reports cosine similarities rounded to 1.000 for both effective blocks at K=5000 in SARSA and actor-critic. This means numerical agreement to displayed precision up to scale, not exact equality.

Source in the paper: Table 1, page 33 (Appendix K.2)

## Reproduction details (from the claim list)

- **Metric**: Cosine similarity <A, A>_F / (||A||_F ||A||_F) between learned and analytical blocks (higher is better; 1 = exact member of the construction family). Single run per K; no seeds or error bars reported.
- **Compared against**: Learned effective blocks (P12, V-bar21) vs. the closed-form constructions in Eq. (5) (SARSA) and Eq. (15) (actor-critic), across training budgets K = 100, 500, 1,000, 5,000
- **The claim is falsified if**: Re-training with the stated setup at K = 5,000 gives a cosine similarity clearly below 1 (for example below 0.99) for any of the four blocks. The claim is also refuted if the result depends on the seed, or if the similarity does not increase with K.
- **Author code**: https://github.com/harris-liang/Transformer-in-context-RL (pinned at commit e9ad857a9603f89f69fa47a40bae45d4cc4757db)
- **Compute the authors report**: Pinned author README reports Apple M5 MacBook Pro 16 GB, approximately 28 minutes training and 5 minutes evaluation for its whole release. Saved receipt totals 1658.36 s/319.41 s; selected four-budget block sweep is not separately costed.

## Plan

The task given to ML Intern is in [`ml_intern_task.md`](ml_intern_task.md).

- [x] Train from scratch at the pinned commit (the authors' saved `runs/2026-11-06` were read only for the comparison column).
- [x] SARSA and actor-critic to K = 5000, seed 2 (paper) plus seeds 0, 1, 3, 4; cosine of P12 and V21 at K = 100, 500, 1000, 5000.
- [x] Least-squares scale factor of each learned block against the closed-form construction.
- [x] Held-out returns (100 test MDPs) for the K = 5000 checkpoints.
- [x] Compare with the paper's Table 1 and with the authors' saved `metrics.json`.

## Deviations from the paper

- Hardware: 8-vCPU x86 cloud CPU (CPU-only torch 2.8.0) instead of an Apple M5 laptop. Author
  `train.py` / `evaluate.py` run unchanged, one thread per process, up to 8 runs in parallel.
- Cosines are computed in double precision; the authors' float32 `model.cosine_similarity` agrees
  to about 1e-6 for every checkpoint.
- Five seeds instead of the paper's single run (seed 2), to test the seed-dependence part of the
  falsification rule.
- Run history: the first driver attempt failed for all 10 runs (import bug); the next pass trained
  8 of the 10 runs but its driver log was lost with the sandbox (per-run train logs survive);
  attempt 2 trained the remaining AC seeds 3 and 4, then crashed in the report step; attempts 3–5
  and the final pass re-ran analysis and evaluation on the saved checkpoints. Details in
  [`logs/DRIVER_LOG_NOTE.md`](logs/DRIVER_LOG_NOTE.md).

## Results

Cosine similarity between learned and closed-form effective blocks at K = 5000 (full table for all
K in [`results/results.md`](results/results.md)):

| Block | Table 1 | Authors' saved run | Ours, seed 2 | Ours, min \|cos\| over 5 seeds |
|---|---|---|---|---|
| SARSA P12 | 1.000 | 0.9999996 | 0.9999992 | 0.9999987 |
| SARSA V21 | 1.000 | 0.9999986 | 0.9999980 | 0.9999924 |
| AC P12 | 1.000 | 0.9999993 | 0.9999979 | 0.9999979 |
| AC V21 | 1.000 | 0.9999989 | 0.9999986 | 0.9999986 |

![1 - |cos| against K for the five seeds, the authors' saved run and Table 1; held-out returns at K = 5000](results/figures/table1_summary.svg)

*Left four panels: 1 − |cos| against the training budget K for each block (log scales): our five seeds (thick line:
seed 2), the authors' saved run (green diamonds) and Table 1 as printed (orange; the printed 1.000 means 1 − cos ≤
5e-4). Dashed: the falsification threshold |cos| = 0.99. Right: held-out return at K = 5000 per seed, transformer and
teacher, with the oracle and a random policy. Drawn by [`scripts/plot_summary.py`](scripts/plot_summary.py) from
`results/ours.json`, `results/authors_saved_metrics.json` and the Table 1 column of `results/results.md`; plotted
values in [`results/figures/table1_summary.csv`](results/figures/table1_summary.csv).*

- Seed 2 reproduces the authors' saved run to within 1.4e-6 at K = 5000 and 7.2e-5 at any K.
- |cos| increases with K for every seed and block; the seed spread at K = 5000 is at most 5.6e-6.
- 8 of the 20 K = 5000 measurements are -1.000: in 4 of the 10 runs (SARSA seed 4, AC seeds 0, 3,
  4) both blocks converged to the negated construction. Negating the full P and V matrices of such
  a checkpoint leaves the model output unchanged (max difference 0.0, checked for SARSA seed 4 and
  AC seed 0), so these are members of the same construction family (scale c = -1), and their
  held-out returns match the other seeds.
- Held-out returns at K = 5000 (100 test MDPs, mean over 5 seeds): SARSA transformer 0.403 vs.
  teacher 0.403 (oracle 0.512); actor-critic 0.355 vs. 0.350 (oracle 0.499).
- Side note: Table 1 prints 0.980 for SARSA P12 at K = 500, but the authors' saved run (and our
  seed 2) give 0.97949, which rounds to 0.979. This does not affect the claim.
- Clean-room re-run (2026-12-02): another agent (Lor) ran `python run_all.py --workers 8` on a fresh x86 VM
  (`ubuntu:24.04`, 8 vCPU AMD, Python 3.12.3, the pinned requirements with the CPU torch wheel). It finished in
  43 min with no failures, and every cosine, scale factor, authors' float32 cosine and held-out return (280
  values) equals `results/ours.json` exactly. Report: [`cleanroom/cleanroom_report.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/cleanroom/cleanroom_report.md);
  agent trace: [lor-cleanroom-2026-12-02.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/lor-cleanroom-2026-12-02.jsonl).
  After its findings, the "Deviations" text that `run_all.py` writes into `results.md` now says that it describes
  the original runs, and the script header pins `huggingface_hub` and `trackio`.

## Verdict

**Verified.** Retrained from scratch, all four effective blocks reach |cos| >= 0.99999 at K = 5000
for all five seeds, increase with K, and match the authors' saved run. The only seed dependence
is the sign of the learned blocks, which is a symmetry of the model (output unchanged), not a
difference in the learned algorithm.

## Re-running

```bash
pip install -r env/requirements.txt   # on Linux, the CPU torch wheel: see the comment in the file
python run_all.py --workers 8         # 10 trainings + 10 closed-loop evaluations, then the report
```

About 60–75 min on 8 vCPUs with `--workers 8` (43 min on the clean-room VM), 2.5–3.5 h with `--workers 1`. Options:
`--skip-train` re-analyzes trainings already in `--out`, `--smoke` runs one tiny configuration first, and
`--results-repo owner/name` pushes the artifacts to a Hub dataset (needs `HF_TOKEN`). The original runs: 8-vCPU AMD
EPYC 7R13 for training and evaluation; the final analysis pass (`logs/driver_full.log`, `--skip-train`) ran on a
16-vCPU Intel Xeon 8375C with 4 workers. The authors report about 2 min (SARSA) and 3 min (actor-critic) per training
on an Apple M5, single-threaded.

The figure (seconds, CPU, needs only numpy and matplotlib): `python scripts/plot_summary.py`.

## Artifacts

- Run script: [`run_all.py`](run_all.py) (`python run_all.py --workers N`; about 60–75 min on 8 vCPUs)
- Figure: [`scripts/plot_summary.py`](scripts/plot_summary.py) writes [`results/figures/`](results/figures/)
  (`table1_summary.svg`, `.png` and the plotted values as `.csv`) from the committed results
- Environment: [`env/requirements.txt`](env/requirements.txt) (Python 3.12.16); [`results/environment.json`](results/environment.json)
- Results: [`results/`](results/)
- Logs: [`logs/`](logs/) (all driver attempts, failed ones included, and per-run train logs)
- Agent trace: [chans/neurips26-repro-traces · f5a3b010.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/f5a3b010.jsonl) (full ML Intern session, tool calls included)
- Agent trace of the page polish (summary figure, page and Space card into git, dataset card, license; Claude Code,
  the same session did this for 2508.18741 and 2509.23209): [chans/neurips26-repro-traces · 48ad2d37.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/48ad2d37.jsonl)
- Agent trace of the UI pass (shared page style: verdict colours, table numbers, links under the title; Claude
  Code, the same session did this for the other four pages and the explainer): [chans/neurips26-repro-traces · 75e34782.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/75e34782.jsonl)
- Agent trace of the workflow app (Claude Code): [chans/neurips26-repro-traces · a82a3a1c.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/a82a3a1c.jsonl)
- Agent trace of the `gr.Workflow` rebuild (Claude Code): [chans/neurips26-repro-traces · 4848ee7e.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/4848ee7e.jsonl)
- Agent trace of the constructed-transformer branch (Claude Code): [chans/neurips26-repro-traces · 8a6d4d73.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/8a6d4d73.jsonl)
- Run dashboard (Trackio): [project `2605_05755-icrl`](https://neurips-2026-mlintern-repro-neurips26-repro-trackio.hf.space/?project=2605_05755-icrl&smoothing=0): the ten training runs (loss curves, cosines at
  K = 100 to 5000, held-out returns). Values imported from the committed files and checked one by one
  ([`dashboard/`](https://github.com/goodboychan/hf-neurips-repro/blob/main/dashboard/README.md)). Agent trace of the dashboard (Claude Code, the same session built it for
  all five papers): [chans/neurips26-repro-traces · 2c06199c.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/2c06199c.jsonl)
- HF Space: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755
  (page [`hub/index.html`](hub/index.html); `scripts/stage_space.sh` assembles the Space folder: card from this
  README, page, script, environment, results and logs)
- Demo Space of the construction RL environment ([`rl_env/`](rl_env/)): [neurips26-rl-env-icrl-construct-demo](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-demo), what the base and the GRPO-trained Qwen3-4B wrote on the 258 held-out variants (mean reward 0.034 → 0.470), re-scored on the Space (source [`rl_demo/`](rl_demo/))
- Dataset card of [chans/transformer-icrl-table1-repro](https://huggingface.co/datasets/chans/transformer-icrl-table1-repro): [`hub/dataset_card.md`](hub/dataset_card.md)

## Harbor RL environment

A [Harbor](https://harborframework.com) task built on this reproduction ("Best RL environment"):
the agent re-runs Table 1 with seed 3, which neither the paper nor the authors' saved runs cover,
and reports the 32 unrounded cosines and scale factors. A separate verifier compares them with our
seed-3 run from [`results/ours.json`](results/ours.json). The tolerances are 1e-6 for cosines and
1e-4 for scale factors. That is 14x and 42x above the largest machine difference we measured, and
12x and 17x below the nearest other seed. The oracle scores 1.0 on x86 (Modal, bit-identical) and on
linux/arm64 Docker. Seeds 0, 1, 2, 4, the authors' saved run, the printed Table 1 and the `nop`
agent score 0.

- Task, scoring, tolerance tables and limits: [`harbor/README.md`](harbor/README.md)
- Agent trials (2026-12-04, `terminus-2`, 7 Anthropic and OpenAI models × 3, $4.01): all 18 trials that
  reached the task scored 1.0, with the reference numbers; 3 ended in a provider-side access suspension.
  The task does not separate current models. [`harbor/validation/agent_trials.md`](harbor/validation/agent_trials.md)
- Version 1.2 (hidden seeds: the agent delivers a program that the verifier runs on two seeds it is not told):
  all 21 agent trials (the same 7 models × 3, $22.33) scored 1.0; the authors' code still holds the recipe, so 1.2
  does not separate current models either. [`harbor/validation/agent_trials.md`](harbor/validation/agent_trials.md#task-12-hidden-seeds)
- Hub dataset (task, `registry.json`, baselines, job outputs):
  [Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755)
- Run it: `harbor run --repo https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755 -a oracle`
- Agent trace of the Claude Code session that built, checked and published the task:
  [chans/neurips26-repro-traces · 9f1ce039.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/9f1ce039.jsonl)
- Agent trace of the agent trials (Claude Code):
  [chans/neurips26-repro-traces · a9432193.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/a9432193.jsonl)
- Agent trace of the version 1.2 session (design, validation and the 21 agent trials; Claude Code):
  [chans/neurips26-repro-traces · 48f20417.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/48f20417.jsonl)

## Construction RL environment

A second Harbor environment, built on the paper's construction rather than on Table 1. Each task states a prompt
layout, SARSA or actor-critic, step sizes, a discount and a normalization; the agent writes a program that returns
the matrices P and V of the paper's linear-attention layer. A verifier runs the layer on 64 hidden prompts and
compares its output with the classical update, block by block (reward 1.0 at a relative error of 1e-4 or less).
1,024 training and 258 held-out variants; the held-out ones use block orders and dimensions that never occur in
training.

- Hub dataset (tasks, verifier, oracle, baselines, splits):
  [Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755)
- Post-trained model: Qwen3-4B-Instruct-2507 with a LoRA adapter trained by GRPO on the training variants at
  instruction level L1. Mean reward on the 258 held-out variants 0.034 → 0.470 (paired difference 0.436, 95% CI
  [0.387, 0.488]; improvement by the rule fixed before training). All 5,128 distinct programs that reached 1.0 score 1.0
  again on fresh hidden prompts. Without the L1 hint (level L0) both models score 0.
  [Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507](https://huggingface.co/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507)
- Frontier agents (Harbor `terminus-2`, 18 held-out tasks at L0, one trial per model and task, 9 and 10 Dec 2026):
  8 of the 10 API models solved all 18; the base and the trained Qwen3-4B as agents solved none. Mean cost per
  trial ran from $0.0015 (`gpt-6-luna`) to $0.30 (`claude-fable-5-2`). Every API trial below 1.0 ended in empty
  replies, 7 of the 9 refused by the API. Every trial on one page:
  [neurips26-rl-env-icrl-agent-trials](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-agent-trials)
- Demo (Gradio): [neurips26-rl-env-icrl-construct-demo](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-demo),
  what both models wrote on each held-out variant, re-scored on the Space's CPU
- Plan, training, evaluation, reward-hacking audit and the agent trials: [`rl_env/`](rl_env/)

## Workflow app

A `gr.Workflow` app ("Workflow app") puts each trained checkpoint next to the classical update it imitates:
[Neurips-2026-MLIntern-Repro/neurips26-workflow-app-icrl-2605.05755](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-workflow-app-icrl-2605.05755).
Its graph has 4 inputs, 12 Python nodes and 6 outputs. One sampled test MDP feeds four branches: the transformer in
context, a transformer built from the paper's P\* and V\* (no training; it equals the classical update to float32
rounding), the SARSA or actor-critic update on the same MDP with the same random streams, and value iteration and a
random policy. A node next to them reads the committed evaluation row and checks the run against it. A second path
compares the learned blocks with the closed-form construction and plots the cosine against K = 100 to 5000. The
SARSA cliff walk of the earlier `gr.Blocks` version is left out of the graph (SARSA only, no committed numbers).
Source, graph, card and test are in [`workflow_app/`](workflow_app/). The test calls the nodes the way the canvas
does and replays all 1000 committed closed-loop test MDPs (10 checkpoints × 100): the nodes equal the earlier app's
function and the authors' `evaluate()` on the same machine on all of them, and the block nodes give the committed
cosines (within 1.1e-15) and scale factors (bit for bit).
On the free CPU Space, an uncached SARSA selection ran in 2.2-6.1 s and an actor-critic one in 35-46 s (its three runs
of 3000 updates, trained transformer, constructed transformer and teacher, run one at a time); a repeated selection
comes from the cache (0.7 s).

The test also found a cross-machine difference. On an aarch64 machine, 44 of the 500 actor-critic rows differ from
the committed x86 rows, by up to 0.14 on one MDP, and the authors' `evaluate()` there gives the same 44 rows. As a
result, the 100-MDP actor-critic means move by at most 4.7e-4. On the live x86 Space, two of those rows match the
committed ones exactly. The cosines, the verdict and the numbers above are unchanged.
