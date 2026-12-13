---
title: "Workflow app: transformer vs. SARSA / actor-critic (arXiv 2605.05755)"
emoji: "🔁"
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
hf_oauth: true
pinned: false
license: mit
short_description: "Trained transformer next to the RL update it implements"
datasets:
- chans/transformer-icrl-table1-repro
tags:
- neurips2026-repro
- paper-2605.05755
- gradio-workflow
- reinforcement-learning
---

# The transformer next to the algorithm it implements (arXiv 2605.05755)

**What you'll see.** A trained transformer, a transformer built from the paper's formulas P\*, V\* with no training,
and the classical SARSA / actor-critic update learn side by side on the same MDP.
You pick a noise size ε for P\*, V\* and see one update move away from the classical one in proportion to ε, and the
returns follow it at large ε.
One figure puts your ε, the trained transformer and Table 1's printed cosine of 1.000 on the same axis.

[Paper](https://arxiv.org/abs/2605.05755) ·
[Reproduction page](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755) ·
[README](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.05755-icrl-transformer-theory/README.md) ·
[Checkpoints](https://huggingface.co/datasets/chans/transformer-icrl-table1-repro/tree/42c293d0b385ec5b1d9ead27b9d19ad6e1f75bc4) ·
[Author code](https://github.com/harris-liang/Transformer-in-context-RL/tree/e9ad857a9603f89f69fa47a40bae45d4cc4757db) ·
[App source](https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2605.05755-icrl-transformer-theory/workflow_app) ·
[Open the graph](https://neurips-2026-mlintern-repro-neurips26-workflow-a-dff982a.hf.space/?ui=canvas)

*Transformers Provably Implement In-Context Reinforcement Learning with Policy Improvement* trains a one-layer
linear-attention transformer on the updates of SARSA and actor-critic, and shows that its learned effective blocks
match a closed-form construction of those updates (Table 1). Our reproduction retrained it from scratch for five
seeds and **verified** the claim (|cos| ≥ 0.99999 for all four blocks at K = 5000). The earlier work this paper builds
on is the classical algorithm itself. This `gr.Workflow` runs them side by side on the same input: each trained
transformer next to the SARSA or actor-critic update it was trained to imitate, on one sampled test MDP, and next to a
transformer whose weights are the paper's construction P\*, V\* (no training). The paper's theorem is about that
constructed transformer. Here it runs through the same code as the trained one. Its update equals the classical one to
float32 rounding (about 1e-7 of the step, per update), and the trained transformer's update differs from both by about
2e-3 of the step (median). The app also shows the learned weights next to the construction. The one input a visitor
sets beyond the selection, **Perturbation ε**, adds noise of relative size ε to P\* and V\*: the constructed
transformer then runs with those weights, and a sweep shows how far one update moves from the classical update for
every ε, next to the trained transformer and the distance of its own blocks from the construction.

![A run on the canvas, recorded in headless Chromium on the test machine (aarch64): actor-critic, seed 2, K = 5000, test MDP 8, ε = 0.1 is selected and Run pressed; the nodes finish level by level in 8.4 s, and the view zooms in on the ε nodes (Perturb P*, V* by ε, Update error against ε) and the error-against-ε figure](assets/canvas_run.gif)

## Why I built this workflow

<!-- written by the user: why this workflow, and why it helps the ML community -->

As I read this paper, I had a question: can a transformer be made to run SARSA/Actor-Critic? The paper claims that it is constructed with a 1-layer linear attention transformer and that its operation is the same as the classical policy update described in Eq. 5 and Eq. 15. We re-ran the process (trained the model from scratch) and found that all 5 seeds show high (absolute) cosine similarity (some seeds show a cosine similarity of -1). Through this workflow, I want to describe step by step how this model works. On the same MDP, the model is run in 4 ways: in-context learning in the transformer, the constructed transformer with P* & V*, classical SARSA/AC, and value iteration. We also found that the constructed transformer differs from the classical SARSA/AC update on the same prompt by at most 6.0e-8 (SARSA) and 4.8e-7 (AC) per update over 1.55M inputs, which is almost the same in the float32 datatype. The workflow also shows the learned blocks, the construction, and the trends over K. This workflow will help the ML community understand the transformer's operation compared with the classical RL update. For trustworthiness, I used checkpoints from a fixed revision and checked them with SHA-256. 

## The pipeline

The Space opens in the app view: the five inputs, one **Run** button and the eight outputs. The **Workflow** button at
the bottom left switches to the canvas, which shows the graph, runs it level by level and shows each node's result;
[this link](https://neurips-2026-mlintern-repro-neurips26-workflow-a-dff982a.hf.space/?ui=canvas) opens the canvas
directly. Edits on the canvas stay in the visitor's browser; the graph of the Space does not change.

![The canvas at the end of the run in the GIF above (actor-critic, seed 2, K = 5000, test MDP 8, ε = 0.1; test machine): the returns lane on top, the ε lane in the middle (the ε input, Perturb P*, V* by ε, the constructed transformer and Update error against ε) and the blocks lane below](assets/canvas.jpg)

| Node | Inputs → output | What it runs |
|---|---|---|
| Algorithm, Training budget K, Training seed, Test MDP | | SARSA or actor-critic; K = 100, 500, 1000 or 5000 training tasks; seed 0-4 (the paper's is 2); test MDP 0-999 |
| Perturbation ε of P\*, V\* | | the visitor's input: 0 (no noise, the default), 0.0001, 0.001, 0.01, 0.1, 0.3, 1 or 3 on the canvas; any number from 0 to 10 in the app view |
| Load checkpoint | algorithm, K, seed → checkpoint record, sources text | the pinned checkpoint file, its SHA-256, the dataset revision and the run's config |
| Sample test MDP | checkpoint, test MDP → the MDP | test MDP *i* of the authors' `evaluate()` (seed from `default_rng(0)`, features from the training seed + *i*), passed on as its transition, reward and feature arrays |
| Transformer in context | checkpoint, MDP → run | the trained model computes each new parameter from the last window of 20 transitions: 100 updates (SARSA) or 3000 (actor-critic), with the return estimated every 10 updates. On each of its prompts it also computes the teacher's update, for the per-update error |
| Perturb P\*, V\* by ε | construction, ε → blocks | P12 and V21 of the construction plus noise of relative size ε: one fixed random direction (numpy seed 0), with its part along the construction removed and scaled to ε times the block's Frobenius norm, so each block's cosine with the construction is 1/√(1+ε²). At ε = 0 the blocks pass on value for value |
| Constructed transformer (P\*, V\* + ε) | perturbed blocks, MDP → run | the authors' transformer with those blocks as its weights (every other entry zero; no training), run in context exactly like the trained model: the same code (`core.transformer_run`), the same test MDP, the same initial parameter and random streams, and the same per-update error against the teacher's update. At ε = 0 this is P\*, V\* and its run is the one of the app's earlier version, bit for bit |
| Teacher: SARSA / AC update | MDP, transformer run → run | `model.teacher_update` on the same MDP with the same random streams. Actor-critic, as in the authors' evaluation: its first window is collected with the policy the transformer's run ended with, which is what the edge from the transformer carries |
| Value iteration + random | MDP → references | the oracle (value iteration on the true MDP) and a uniformly random policy, scored the same way |
| Committed evaluation row | checkpoint, MDP → row | row *i* of the committed `*_checkpoint_5000_control.npz` (K = 5000, test MDPs 0-99), or a note that there is none |
| Plot returns + check | transformer, constructed transformer, teacher, references, committed row → figure, text | return against in-context update for all five; the per-update error of both transformers; the numbers; whether the trained transformer's and the teacher's runs equal the committed row |
| Learned blocks P12, V21 | checkpoint → blocks | P12 = P[:r, r:] and V21 = V[r+1:, :r], r = 2d + m + 1, of the checkpoint's single attention layer |
| Construction (Eq. 5 / 15) | checkpoint → blocks | `model.theoretical_matrices`: the paper's closed form for the same d, m, α, β (unconstrained entries zero). These blocks are also the weights of the constructed transformer |
| Compare blocks | learned, construction → figure, text | signed cosine and least-squares scale c of each block, heatmaps of learned, construction (the constructed transformer's blocks) and residual, the committed cosines from `ours.json`, and why a cosine of −1 is the same operator |
| Table 1 trend over K | checkpoint → figure | 1 − \|cos\| against K for the five training seeds (the selected one in blue) |
| Update error against ε | checkpoint, construction, perturbed blocks, MDP → figure, text | one update against `model.teacher_update` on the same 100 prompts (the first 100 classical updates on this MDP from the transformers' start; all of a SARSA run) for the construction with noise of 16 sizes from 1e-7 to 3.16 along the same direction, the visitor's ε, ε = 0 and the trained transformer; and the trained blocks' distance from the construction after the best scale c, in the same units as ε (√(1 − cos²)/\|cos\|). Lines mark where Table 1 would still print 1.000 (ε up to 0.032) and the claim's falsification threshold \|cos\| = 0.99 (ε = 0.14) |

Choices in the design:

- **One MDP object feeds all four branches.** The test MDP travels as data from one node, so the trained and the
  constructed transformer, the teacher and the two reference policies run on the same transitions, rewards and
  features, and the canvas shows that MDP.
- **The construction runs.** The Construction node feeds both the block comparison and a transformer built from it,
  so the matrices compared with the learned blocks are the ones that run. That transformer goes through the trained
  model's code, so the returns figure shows the theorem at work on the sampled MDP. The constructed transformer
  equals the classical update to float32 rounding (per-update error about 1e-7, against about 2e-3 for the trained
  model), and the trained transformer is close to the constructed one.
- **Start policies.** SARSA starts all three runs at θ = 0, and there the constructed transformer's curve and the
  teacher's coincide. Actor-critic: the constructed transformer starts where the trained transformer starts (the
  same random initial parameter, the first window collected with the uniform policy, the same random streams), so
  those two curves differ only through the weights. The teacher keeps the authors' protocol: the next random draw,
  and its first window collected with the trained transformer's final policy. Its curve starts apart from the other
  two.
- **The protocol's hidden dependency is an edge.** In the authors' actor-critic evaluation the teacher's run starts
  from the transformer's final policy. The edge from the transformer to the teacher makes that visible, and it is
  why the two runs cannot run in parallel.
- **The check is part of the graph.** The committed row is its own node, so every run at K = 5000 on test MDPs 0-99
  says whether it equals the reproduction's committed evaluation.
- **The teacher never sees the weights.** It gets the MDP and the transformer's final policy only; the comparison
  of weights is a separate path from the same checkpoint.
- **The visitor's input changes the weights, not the data.** We chose a perturbation of P\*, V\* over the other
  option we considered, a small MDP the visitor defines (states, actions, rewards). The theorem says that one set of
  weights carries out the classical update on any MDP of the family, so a new MDP would show the same 1e-7 agreement
  again and teach nothing new; the test MDP input already gives 1000 MDPs. Moving the weights asks the question the
  verdict rests on: Table 1 prints cosines of 1.000, and the trained transformer is not exactly P\*, V\*. How close
  is close enough? The noise is orthogonal to the construction, so ε is exactly the quantity a cosine measures
  (\|cos\| = 1/√(1+ε²)), and the trained blocks' distance from the construction is in the same units. It is cheap:
  a new ε reruns one run (the constructed transformer's) and a 100-prompt sweep, and every other node comes from the
  cache.
- **The two lanes meet.** The error-against-ε node takes the checkpoint and the construction from the blocks lane and
  the test MDP from the returns lane, so the cosines of Table 1 and the per-update error of the in-context runs are
  read on one axis. The perturbed blocks feed both the closed-loop run (the returns figure: does in-context learning
  still work?) and the sweep (one update, the weights alone).

## What `gr.Workflow` could not express, and how the app handles it

- **Fixed choices.** The canvas shows the choices of an input as radio buttons; the app view shows plain text and
  number boxes. The Load checkpoint node checks every input and says which values are allowed.
- **No slider.** An input node can be a text, number or checkbox field or a set of choices, not a slider. The ε input
  is a set of eight choices on a log scale on the canvas (0 to 3) and a text box in the app view, where any number
  from 0 to 10 is accepted; the Perturb node checks it.
- **Partial results.** The app view runs the whole graph on the server and shows the outputs at the end; there is no
  way to show the transformer's curve before the teacher's run is done. The canvas runs the graph level by level and
  shows each node's result as it arrives.
- **Only JSON between nodes.** A torch model cannot be passed on, so Load checkpoint passes a record of the pinned
  file and the nodes that need the weights take the model that the app loaded and checked at start-up. The canvas
  passes an object on as its JSON text, reduces a list to its last element and reads an object with a `url` key as a
  file, so every node passes a JSON object without such a key and accepts it as an object or as text. Arrays travel
  as float32 values, which JSON carries exactly; non-finite values travel as `null`.
- **No interactive plots.** Figures are PNG images on image outputs.
- **Sign-in.** On a Space, the canvas asks the author to turn on sign-in (`hf_oauth: true`) so that visitors can run
  model nodes on their own inference quota, and shows every visitor a notice until it is on. This graph has no model
  nodes and nobody needs to sign in; the card turns sign-in on only to remove that notice.
- **A global random stream.** The authors' actor-critic protocol draws the initial parameters from torch's global
  random stream. Each run node replays those draws under one lock, so two visitors' runs cannot interleave them.
- **Threads in one process.** The canvas runs the nodes of one level at the same time, in threads of the server's one
  Python process, so the trained and the constructed transformer's runs started together. On this Space two
  actor-critic runs at once took 37 s each, against about 13 s one after the other (probably because each update is
  mostly Python work and the threads take turns on the interpreter). The app therefore lets one closed-loop run go at
  a time (a second visitor's run waits too). The numbers do not change, and a node's reported run time counts its run,
  not the wait.

## Where the numbers come from

- **Checkpoints and committed evaluations:** the Hub dataset
  [`chans/transformer-icrl-table1-repro`](https://huggingface.co/datasets/chans/transformer-icrl-table1-repro) at
  revision `42c293d0b385ec5b1d9ead27b9d19ad6e1f75bc4`. The app reads `{sarsa,ac}_seed{0..4}/checkpoint_{100,500,1000,5000}.pt`,
  the K = 5000 closed-loop evaluations `*_checkpoint_5000_control.{npz,json}` (100 test MDPs each) and `ours.json`.
  At start-up it downloads these 61 files at that revision and checks each one against the SHA-256 listed in
  `core.py` (`HUB_SHA256`). The reproduction trained them with the authors' `train.py`. This app does no training.
- **Author code:** `model.py`, `environments.py`, `protocol.py`, `train.py` and `evaluate.py` of
  [harris-liang/Transformer-in-context-RL](https://github.com/harris-liang/Transformer-in-context-RL) at commit
  `e9ad857a9603f89f69fa47a40bae45d4cc4757db`, copied unchanged into [`author_code/`](author_code/) (MIT License,
  Copyright (c) 2026 Haodong Liang). The app checks their SHA-256 at start-up.
- **Constructed transformer:** P\* and V\* from `model.theoretical_matrices` for the checkpoint's d, m, α and β; the
  trained weights are not used, and there are no committed numbers for it. Before it was added,
  [`check_construction.py`](check_construction.py) measured its update against `model.teacher_update` on every prompt
  of in-context runs over the 100 committed test MDPs of all five seeds: 100,000 SARSA and 3,000,000 actor-critic
  prompts ([`logs/check_construction.log`](logs/check_construction.log), aarch64 CPU). In float32 the largest
  difference is 6.0e-8 (SARSA) and 4.8e-7 (actor-critic), at most 6 and 3 rounding steps of the result. The float32
  teacher differs from a float64 teacher by about as much. In float64 the difference is 1.1e-16 and 8.9e-16. Run
  from the same start, SARSA constructed and teacher runs sample the same transitions throughout in 500 of 500
  test MDPs, and actor-critic in 496 of 500. In the other 4, a rounding difference changes one sampled transition,
  after 614 to 2472 updates.
- **Settings:** the authors' `evaluate.py` defaults, the same settings as the committed evaluation: SARSA 100 and
  actor-critic 3000 in-context updates, windows of 20 transitions, a return estimate every 10 updates from 32
  episodes of 50 steps, and test-MDP seeds drawn from `default_rng(0)`. The nodes split `core.run_control`, which
  replays test MDP *i* of `evaluate.evaluate` on its own, into the test MDP, the two runs and the reference policies,
  with the same random draws in the same order; the result is row *i* of a full evaluation.

## Correctness test

[`test_app.py`](test_app.py) checks the nodes against the functions of the earlier app and against the committed
results; [`logs/test_app.log`](logs/test_app.log) is its output (aarch64 CPU, 8 workers, 1039 s, 0 failed checks). The
checks that existed before the ε input was added give the same numbers as before, number for number (run times
aside); the constructed transformer's checks now run through the Perturb node at ε = 0.

- **Closed loop, all 1000 committed rows** (K = 5000, 2 algorithms × 5 seeds × test MDPs 0-99). The test calls the
  nodes the way the canvas does (arguments as JSON, objects as their JSON text) and compares every point of both
  curves, the oracle and random returns, the per-update error and the initial and final parameters of both runs with
  `core.run_control`, the single function the earlier app ran: equal on 1000 of 1000. `core.run_control` equals the
  authors' unchanged `evaluate()` on the same machine on 1000 of 1000, and the committed-row node returns the
  committed row on 1000 of 1000.
- **Against the committed numbers:** on the aarch64 test machine, 956 of the 1000 rows equal the committed x86 rows
  exactly. The other 44 are actor-critic rows, and the authors' `evaluate()` on the same machine gives the same 44
  differing rows: float32 rounding differs in the last bit between the CPUs and grows over 3000 updates (up to 0.14
  on one MDP; 28 of the 44 by less than 1e-6). The 100-MDP means move by at most 4.7e-4. The test reports these rows one by one.
  All 500 SARSA rows are equal.
- **Constructed transformer, the same 1000 test MDPs:** the Construction and Constructed transformer nodes equal a
  reference run of the construction in `check_construction.py` (P\* and V\* taken from `model.theoretical_matrices`
  directly) on 1000 of 1000 (every point, the per-update error, the initial and final parameters; the initial
  parameter is the trained transformer's). On every prompt of those runs (50,000 SARSA and 1,500,000 actor-critic),
  its update differs from `model.teacher_update` on the same prompt by at most 6.0e-8 (SARSA) and 4.8e-7
  (actor-critic), at most 6 and 3 float32 rounding steps of the update (pass at ≤ 1e-6 and ≤ 8). Its weights equal
  `theoretical_matrices` for all 40 checkpoint configs, and the trained checkpoints' P22 and V22 are exactly zero in
  all 40. The node refuses learned blocks.
- **The perturbation ε, the same 1000 test MDPs:** at ε = 0 the Perturb node passes the construction on value for
  value, and the run through it equals the reference run on 1000 of 1000 and the run of the earlier wiring
  (Construction straight into the run) on 10 of 10 checkpoints. On the error-against-ε node's 100 prompts of every
  row, the median one-update error rises strictly from ε = 0 through ε = 1e-6 ... 3.16 on 1000 of 1000 rows, and from
  ε = 1e-5 to 1e-2 it is proportional to ε within 2% in every row (pass at 25%; median error / ε at ε = 1e-3 from
  1.32 to 4.74 for SARSA and from 0.91 to 5.42 for actor-critic, depending on the row). At ε = 0 the median error is
  2.5e-7 (SARSA) and 1.9e-7 (actor-critic), at most 6.8e-7. In closed loop (test MDP 0, five checkpoints per
  algorithm) the constructed run's median error rises strictly over ε = 0, 1e-4, 1e-3, 1e-2 and 0.1. The Perturb node
  gives the same blocks twice for all 40 checkpoint configs at each of the 8 choices of ε, and the same in another
  process; their cosine with the construction is 1/√(1+ε²) and their scale 1, to float32 rounding (2.3e-9 and
  1.3e-8). Another noise seed gives another direction. The error-against-ε node gives the same figure, byte for byte,
  and the same text twice. The Perturb node refuses ε = 'abc', -1, NaN, infinity and 11.
- **Blocks, all 40 checkpoints:** the learned-blocks, construction and compare nodes give the cosines and scale
  factors of the earlier app's `block_stats` bit for bit, and the compare node prints them. Against `ours.json`: the
  80 scale factors are equal bit for bit, the 80 cosines within 1.1e-15 (20 equal bit for bit; the cosine divides by
  torch's `norm()`, whose last bits differ between CPUs).
- **The graph:** `workflow.json` is what `build_workflow.py` writes, and each node's input ports are its function's
  parameters in order (14 operators). Gradio's own server-side executor runs the whole graph (the app view's Run) for a SARSA and an
  actor-critic row with a committed check, and for a K = 100 selection without one. Two actor-critic runs in parallel
  threads give their committed rows. The canvas runs the nodes of one level at the same time, so the trained and the
  constructed transformer's nodes and the teacher's are started together in threads (5 rounds of 6 runs): 30 of 30
  equal the committed row or the same run alone, and at most one of them was inside the run code at a time (the
  app's run lock). The first canvas check of this version found why the random-stream lock matters: building the
  constructed transformer saved and restored torch's global random stream without it, and 3 of 16 such runs of the
  trained transformer came out wrong. The executor runs the actor-critic selection again with ε = 0.01: the returns
  and error-against-ε texts name ε, and only the constructed transformer runs again (one transformer run, no
  teacher run). A local server answers the app view's API endpoint (5 inputs, 8 outputs).
- The cliff walk, which is not in the graph: `core.run_cliff` equals the authors' `evaluate_cliff` for the five SARSA
  seeds.

## Run time

Each run node runs single-threaded, and the server runs one closed-loop run at a time (see *Threads in one process*
above). Actor-critic is three runs of 3000 in-context updates: the trained transformer, the constructed transformer
and the teacher, whose run needs the trained transformer's final policy. Most of the time goes to the authors' Python
loop that collects each window of transitions. SARSA is 100 updates.

Measured on this Space (free CPU) in a headless browser after the upload of the ε input on 2026-12-06 (Space commit
`99397fc`), from the click on Run to the last output, in the order below. The three run columns are the times the
returns text reports for each run (the run itself, not the wait for another run); a dash means the run came from the
cache:

| Selection | View | Whole graph | Trained transformer | Constructed transformer | Teacher |
|---|---|---|---|---|---|
| Actor-critic, K = 5000, seed 2, test MDP 8, ε = 0.1 | app | 37.0 s | 11.7 s | 10.9 s | 9.7 s |
| The same with a new ε = 0.01 | app | 14.3 s | – | 11.1 s | – |
| SARSA, K = 1000, seed 4, test MDP 12, ε = 0.001 (new checkpoint) | app | 5.8 s | 0.3 s | 0.3 s | 0.2 s |
| Actor-critic, K = 5000, seed 3, test MDP 20, ε = 0.3 (new checkpoint) | canvas | 41.5 s | | | |
| The same selection in the app view | app | 36.6 s | 11.3 s | 11.1 s | 9.8 s |
| The same selection on the canvas again | canvas | 3.9 s | – | – | – |
| The same with a new ε = 0.1 | canvas | 18.3 s | – | | – |
| SARSA, K = 5000, seed 0, test MDP 5, ε = 1 | canvas | 8.4 s | | | |
| Actor-critic, K = 5000, seed 2, test MDP 8, ε = 0.1 (the first row, now on the canvas) | canvas | 41.0 s | | | |
| Any of the app-view selections above, second time | app | 0.5-0.9 s | – | – | – |

The error-against-ε node took 0.9-1.0 s each time (17 or 18 noise sizes, 100 prompts each, and the trained transformer).
SARSA finishes within 10 s. An uncached actor-critic selection takes about 35-46 s, as before the ε input (earlier
measurements on this Space: 35.1-39.4 s in the app view, 44.5 s on the canvas): three runs of 3000 updates, one at a
time, and the app keeps the authors' computation unchanged. A new ε for a selection that already ran takes 14-18 s,
because only the constructed transformer runs again. On the canvas a run shares the CPU with the nodes of its level
that are not runs, such as the figures, which probably explains why the same runs take longer there than in the app
view. The canvas and the app view do not share results: a selection that ran on the canvas runs again in the app view
(36.6 s above), and a selection that ran in the app view runs again on the canvas (41.0 s). On the aarch64 test
machine an actor-critic selection takes about 8.4 s on the canvas (seed 2, test MDP 8, ε = 0.1, the GIF above).

The app keeps the last 48 results of each node. The default selection (SARSA, K = 5000, seed 2, test MDP 0) is
computed at start-up, and a selection that already ran on the server in the same view comes back from this cache in
about a second or less; the returns text says so next to the run times.

## What the app does not show

- No new training and no new claim: it replays checkpoints that the reproduction trained. The verdict and the
  numbers of the reproduction are unchanged.
- It covers only the four budgets K = 100, 500, 1000 and 5000 and the paper's random 9-state MDP family. The
  paper's MountainCar runs and its ReLU, softmax, two-head and raw-score ablations are not included.
- The SARSA cliff walk of the authors' `evaluate_cliff`, which the earlier version of this app showed, is left out of
  the graph: it is SARSA only, so its branch would fail for every actor-critic selection, and it has no committed
  numbers to check against. `core.run_cliff` and its check against `evaluate_cliff` stay in `core.py` and
  `test_app.py`.
- It runs one test MDP at a time. The 100-MDP means are quoted from the committed files, not recomputed.
- The committed files have closed-loop numbers only for K = 5000 and test MDPs 0-99. Other runs are computed live and
  have nothing to be checked against.
- In the authors' actor-critic evaluation, the transformer and the teacher start from different random initial
  parameters, and the teacher's first window is collected with the policy that the transformer's run ended with.
  The app keeps this protocol, so its numbers equal the committed ones, and it says so next to the plot. The
  constructed transformer starts from the trained transformer's start instead; there is no teacher run from that
  start, because the constructed run already shows it to rounding.
- The constructed transformer runs in float32, like the trained one, so it equals the classical update to float32
  rounding, not bit for bit. Over 3000 actor-critic updates a rounding difference can change a sampled transition
  (4 of the 500 committed actor-critic test MDPs in `check_construction.py`).
- The noise of the ε input has one direction (numpy seed 0), the same for every ε, so the slope of the
  error-against-ε line belongs to that direction; other directions give other slopes, and the app offers no other.
  The trained blocks' residual is one particular direction, not a random one: on actor-critic seed 2, test MDP 8,
  the trained transformer's updates err like this noise at ε ≈ 5.3e-4, while its blocks are at distance 2.0e-3 (P12)
  and 1.7e-3 (V21) from the construction. The noise goes into P12 and V21 only; every other entry of P and V stays
  zero, as in every trained checkpoint.
- No ablation node. Zeroing the trained transformer's P12 was considered and left out. In every trained checkpoint
  P22 and V22 are exactly zero (`test_app.py` checks all 40), so with P12 = 0 every attention score is zero. The
  layer then returns θ unchanged on every prompt, and its curve would stay at the start policy's return: this follows
  from the layer's formula, so the run would show nothing new.

## Run it locally

```bash
pip install -r requirements.txt     # Python 3.12; the CPU torch wheel comes from the extra index in the file
python app.py                       # http://127.0.0.1:7860 (add ?ui=canvas for the graph)
python test_app.py --workers 8      # about 15 min on 8 cores; --quick checks test MDPs 0 and 1 only
python build_workflow.py            # rewrites workflow.json from the node list in the script
python check_construction.py --workers 6   # constructed transformer vs. teacher_update, 3.1 million prompts (about 6 min)
```

## Files

| File | What it is |
|---|---|
| `workflow.json` | The graph: 5 inputs, 14 Python nodes, 8 outputs, 38 edges (schema version 2) |
| `build_workflow.py` | Writes `workflow.json`: the nodes, their ports, the edges and the initial layout |
| `app.py` | The 14 bound node functions, the figures and texts, the cache, and `gr.Workflow(graph="workflow.json", bind=...)` |
| `core.py` | Pinned inputs (dataset revision, SHA-256 lists) and the computations: `sample_task`, `transformer_run`, `teacher_run`, `reference_returns`, the block functions, `constructed_transformer`, `perturbed_pair` (the ε noise), `teacher_prompts`, `update_errors` and `residual_size` (the error-against-ε sweep), `run_control` (the reference for the node split) and `run_cliff` |
| `check_construction.py`, `logs/check_construction.log`, `logs/check_construction.json` | The check that a transformer with weights P\*, V\* equals `model.teacher_update` to rounding (float32 and float64), run before the node was added, and its output |
| `author_code/` | Unchanged copies of the authors' files and their license |
| `test_app.py`, `logs/test_app.log` | The correctness test and its output |
| `assets/canvas_run.gif`, `assets/canvas.jpg` | The run on the canvas at the top (1280 × 720, 31 frames) and the canvas at its end (1920 × 1080), recorded with headless Chromium on the test machine |
| `requirements.txt` | Every package pinned (gradio 6.33.0, torch 2.8.0+cpu, numpy 2.0.2, matplotlib 3.9.4) |

The app is MIT licensed, like the reproduction repository. The files in `author_code/` keep the authors' MIT
license.
