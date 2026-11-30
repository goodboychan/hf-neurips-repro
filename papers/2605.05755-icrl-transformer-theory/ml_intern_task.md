Reproduce or falsify this claim from the NeurIPS 2026 paper "Transformers Provably Implement In-Context Reinforcement Learning with Policy Improvement" (https://arxiv.org/abs/2605.05755v2).

Claim (Table 1, page 33, Appendix K.2): Table 1 reports cosine similarities rounded to 1.000 for both effective blocks at K=5000 in SARSA and actor-critic. This means numerical agreement to displayed precision up to scale, not exact equality.

Task: Train the single-layer linear attention model across K = 100, 500, 1000, 5000 random MDPs. Compute both effective-block cosine similarities with unrounded precision and report scale factors and held-out returns separately.

Metric: Cosine similarity <A, A>_F / (||A||_F ||A||_F) between learned and analytical blocks (higher is better; 1 = exact member of the construction family). Single run per K; no seeds or error bars reported.
Compared against: Learned effective blocks (P12, V-bar21) vs. the closed-form constructions in Eq. (5) (SARSA) and Eq. (15) (actor-critic), across training budgets K = 100, 500, 1,000, 5,000
The claim is falsified if: Re-training with the stated setup at K = 5,000 gives a cosine similarity clearly below 1 (for example below 0.99) for any of the four blocks. The claim is also refuted if the result depends on the seed, or if the similarity does not increase with K.
Author code: https://github.com/harris-liang/Transformer-in-context-RL (pinned at commit e9ad857a9603f89f69fa47a40bae45d4cc4757db)
Compute the authors report: about 28 minutes of training and 5 minutes of evaluation in total on an Apple M5 laptop (CPU, one thread). SARSA training to K=5000 took ~120 s, actor-critic ~159 s; actor-critic evaluation ~312 s.

Notes from reading the author code (please verify them yourself):
- Use the pinned commit. Install requirements.txt (numpy 2.0.2, torch 2.8.0 CPU, matplotlib, scipy). No GPU is needed.
- Do NOT reuse the authors' saved results. experiments.ipynb loads runs/2026-11-06 if it exists, so running the notebook as is only re-reads their numbers. Train from scratch into a new, empty output directory.
- Training CLI: `python train.py sarsa --seed S --out <new dir>` and `python train.py ac --seed S --out <new dir>`. Each run saves checkpoints and metrics.json with the cosine of P12 and V21 at K = 100, 500, 1000, 5000 (train.py BUDGETS). The paper setting is seed 2 (default_config).
- Closed-loop held-out returns: evaluate.py (evaluate(model, config), 100 test MDPs) on the K=5000 checkpoints.
- Scale factor: model.cosine_similarity only gives the cosine; compute the least-squares scale c = <learned, analytical>_F / ||analytical||_F^2 using model.theoretical_matrices, per block.

Please:
1. Read the paper and the author code at the pinned commit.
2. Plan the smallest experiment that tests this exact claim and estimate its cost before running anything. My suggestion: seed 2 (the paper's) plus seeds 0, 1, 3, 4, for both SARSA and actor-critic, all to K=5000; held-out returns for the K=5000 checkpoints. Run it as one script on a Hugging Face Jobs CPU flavor (no GPU), with a timeout.
3. Run it, keeping the setup as close to the paper as you can and noting every deviation.
4. Report a table with, per algorithm, block and K: the paper's Table 1 value, the authors' saved run (runs/2026-11-06/*/metrics.json), our seed-2 run, and mean, min and max over our seeds, with unrounded cosines and the scale factors; plus held-out returns. Then give the verdict (verified, falsified or inconclusive) with a short reason.
5. Put everything in a public Space for the hackathon submission: one script that runs the experiment end to end, the exact environment (requirements.txt with versions), the results, the full logs of every run (failed runs too) and the verdict. Ask me before creating the Space.
