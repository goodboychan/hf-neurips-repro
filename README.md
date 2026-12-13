# NeurIPS 2026 reproductions (RL and in-context / meta-RL)

Reproductions of NeurIPS 2026 claims for the
[ML Intern reproduction hackathon](https://huggingface.co/Neurips-2026-MLIntern-Repro)
(Nov 30 – Dec 13, 2026). Each paper has one central claim from the
[claim list](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers); the goal is a
verdict of **verified**, **falsified** or **inconclusive**, with numbers next to the paper's.
All our Hub artifacts (paper Spaces, papers, results datasets, models, apps, RL environments, the Trackio
dashboard and the agent traces) are in one collection:
[Neurips-2026-MLIntern-Repro/five-rl-paper-reproductions-neurips-2026](https://huggingface.co/collections/Neurips-2026-MLIntern-Repro/five-rl-paper-reproductions-neurips-2026).

## Papers

| Paper | Title | Agent | Status |
|---|---|---|---|
| [2605.05755](papers/2605.05755-icrl-transformer-theory/) | Transformers Provably Implement In-Context Reinforcement Learning with Policy Improvement | ML Intern | **verified** ([Space](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755)) |
| [2605.25267](papers/2605.25267-q-barrier-safe-icrl/) | Latent Q-Barrier Shielding for Safe In-Context Reinforcement Learning | Claude Code | **inconclusive**, reduced scale, Modal entry ([Space](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.25267)) |
| [2509.23209](papers/2509.23209-cv-icrl/) | Context Value Informed In-Context Reinforcement Learning | Claude Code | **verified** for two training seeds of our own, 0 and 1 ([Space](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2509.23209)); open checkpoints (seed 0 [model](https://huggingface.co/chans/cvicrl-minigrid-seed0), both seeds in the [dataset](https://huggingface.co/datasets/chans/cvicrl-minigrid-table11-repro)) and an [explainer](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/cvicrl-explainer) |
| [2603.20103](papers/2603.20103-fb-spectral-alignment/) | Spectral Alignment in Forward–Backward Representations via Temporal Abstraction | Claude Code | **verified** ([Space](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2603.20103)); results dataset with every checkpoint ([chans/fb-fourrooms-spectral-repro](https://huggingface.co/datasets/chans/fb-fourrooms-spectral-repro)) |
| [2605.27946](papers/2605.27946-synthetic-gradients-bandit/) | Is Backpropagation Optimal? When Synthetic Gradients Improve Sample Efficiency | ML Intern, then Claude Code | **falsified** (reward part; the gradient-MSE number reproduces, but an always-zero estimator scores lower, so it does not show more accurate gradients), 40 seeds on Modal, Modal entry ([Space](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946)) |
| [2508.18741](papers/2508.18741-soft-brm-statistical-complexity/) | Statistical Complexity of Soft Bellman Residual Minimization | ML Intern | **verified**, reserve ([Space](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2508.18741)) |
| [2505.23686](papers/2505.23686-rotate/) | ROTATE: Regret-driven Open-ended Training for Ad Hoc Teamwork | Claude Code | dropped (5-paper limit) |

The hackathon allows at most 5 papers per person. Each paper is worked on in its own agent
session, and that session's trace is published with the paper.

## Next

- ML Intern: 2605.05755 done (verified); 2605.27946 done (falsified: reward part; the
  gradient-MSE part replicates). Task texts are in each paper's `ml_intern_task.md`.
- 2605.27946 second follow-up (Claude Code, Modal) done: the Table 4 sweep on Modal is byte-identical to the HF
  run, and over 40 seeds a test fixed in advance excludes the paper's reward gap (falsified, stronger than before);
  $5.34 of Modal (budget $20). Space and results dataset updated (dataset path `modal/`); agent trace published (`881662ec.jsonl`).
- Reserve: 2508.18741 done (verified, ML Intern, CPU only); submitted only if one of the five
  planned papers is dropped (the hackathon allows 5 papers per person).
- Claude Code: 2605.25267 (Q-Barrier) done (inconclusive: 130 of 3,000 epochs, one seed; $67.27 of
  Modal: $65.93 for probes and training, $1.34 for the evaluation runs on 2 Dec); Space and Hub dataset
  published; agent trace published (`e20849ef.jsonl`).
- Claude Code: 2509.23209 (CV-ICRL) done (verified for our own seed-0 checkpoint: zero and frozen value tokens
  drop AER by 0.65-0.89 on both tasks, close to Table 11; no author checkpoint is released; local GPU, about
  10 h); Space and Hub dataset published; agent trace published (`6fd7de92.jsonl`).
- Claude Code: 2603.20103 (FB) done (verified: 35 runs of 1M steps on the local GPU, 7 settings x 5 seeds, ended
  5 Dec; k = 10 reaches 0.896 [0.860, 0.932] against 0.108 [0.080, 0.136] for k = 1, and no k = 1 setting gets above
  0.16; the verdict holds with the t-interval and the final checkpoint. Our k = 1 baseline is below the paper's
  ~0.20, which widens the gap). Space and results dataset published (1.88 GB: every checkpoint the verdict uses and
  the evaluation files; `./run.sh reanalyze` rebuilds every number in about 1 s); added to the Trackio dashboard
  (35 runs, 3,605 values, identical on read-back). Tasks: `papers/2603.20103-fb-spectral-alignment/task.md`,
  `tasks/fb_publish_task.md`; agent trace published (`0b8ca7be.jsonl`).
- Award entries (Claude Code, no GPU): 2605.27946 for Best Reproduction on Modal and Best falsification done
  (summary, gap figure and three re-run levels on the Space; `falsify.sh` rerun with Modal client 1.7.0 gives a
  byte-identical report; trace `9b21aab5.jsonl`; task in
  `papers/2605.27946-synthetic-gradients-bandit/tasks/award_task.md`); 2509.23209 done: open
  checkpoints ([chans/cvicrl-minigrid-seed0](https://huggingface.co/chans/cvicrl-minigrid-seed0)) and an explainer
  Space ([Neurips-2026-MLIntern-Repro/cvicrl-explainer](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/cvicrl-explainer)); agent trace published
  (`dd6129c0.jsonl`; task in `papers/2509.23209-cv-icrl/award_task.md`).
- Best RL environment (Claude Code, CPU) done: a Harbor task built on the 2605.05755 reproduction. The
  agent re-runs Table 1 with seed 3 and is graded against our seed-3 run. The oracle scores 1.0 on x86
  (Modal, bit-identical, $0.20) and on linux/arm64 Docker. Other seeds, the authors' run, the printed
  Table 1 and `nop` score 0. Files are in `papers/2605.05755-icrl-transformer-theory/harbor/`, and the Hub
  dataset is [Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755)
  (task in `papers/2605.05755-icrl-transformer-theory/harbor_task.md`; trace `9f1ce039.jsonl`).
- Judging polish (Claude Code, no runs) done: a *Pre-registration* section in the 2605.27946, 2605.25267 and
  2509.23209 READMEs (rule commit before the results it judges, later changes, what was not fixed in advance),
  Modal run lists (`results/modal/attempts.md`) for 2605.27946 and 2605.25267, a return/cost figure for
  2605.25267, the 0-of-9,880 statistic in the 2605.27946 figure, and a shorter 2605.27946 page; Spaces updated
  (trace `e6a0339a.jsonl`).
- Clean-room re-run by another agent (Lor, fresh x86 VM, 2 Dec) done: 2508.18741 and 2605.05755 re-run with
  largest difference 0, and two 2605.27946 CPU runs agree to 3.05e-8; its four script findings are fixed
  ([`cleanroom/`](cleanroom/); trace `lor-cleanroom-2026-12-02.jsonl`).
- Independent review of the 2605.27946 and 2605.25267 verdicts by the same agent (Lor, 3 Dec) done: no bug that
  changes either verdict; wording fixes, one script bug (`aggregate.py` skipped two summary lines), an
  evaluation-setting gap for Q-Barrier and an open lead (sg_same at policy lr 3e-3)
  ([`cleanroom/review_report.md`](cleanroom/review_report.md); traces `lor-review-2026-12-03*.jsonl`).
- Review fixes (Claude Code, 3 Dec; task `tasks/review_fixes_task.md`) done; both verdicts unchanged. 2605.27946:
  `aggregate.py` fixed (10 of 10 recomputed outputs match), wording 1.1, 1.3, 1.4, a settings table, and the open
  lead run with a design committed first: sg_same at policy lr 3e-3 over 40 seeds is *excluded* (it falls behind
  backprop). 2605.25267: wording 2.1-2.6, validation-return curves, a costed next step ($560, not run), a
  `hub:<path>` checkpoint spec tested on Modal, and the epoch-130 Q-Barrier re-evaluated with its training-time
  shield (no change: return −0.001, cost +0.02 per task against the preset shield). Pages, Spaces
  (`license: mit`) and the 2605.27946 dataset card updated; findings list in
  [`cleanroom/README.md`](cleanroom/README.md) section 2. Modal: $3.39 for the open lead (2605.27946, $8.95 in
  all) and $1.53 for the re-evaluation (2605.25267, $68.80 in all). Trace `f7620678.jsonl`.
- Page polish (Claude Code, 3 Dec, no runs; task `tasks/polish_task.md`) done for 2605.05755, 2508.18741 and
  2509.23209: the 2605.05755 and 2508.18741 Space pages and cards brought into git with staging scripts, a summary
  figure for 2605.05755 and a rate figure with the T = 80,000 check for 2508.18741, Space READMEs synced with
  the repo, the explainer footer and tags, dataset card links, and a root [`LICENSE`](LICENSE) (MIT; files taken
  from the authors' repositories keep their licenses, listed at its end). Traces are CC BY 4.0. Trace
  `48ad2d37.jsonl`.
- UI pass (Claude Code, 3 Dec, no runs; task `tasks/ui_pass_task.md`) done: one shared style block on the five
  paper pages (verdict colours, right-aligned tabular numbers, white background, 76ch text, a link strip under the
  title), SVG figures on every page; 2605.25267: own marker for the paper's point, rule labels off the lines, the
  goal maps as a figure; 2605.27946: the paper's SE on the gap figure and a step-1000 MSE figure; 2509.23209:
  per-stream dots and value labels, a training-maximum line; explainer: hover linked across the note and episode
  charts, the normal run as a dashed reference, labelled start pictures, `frozen_final` bars. Numbers unchanged
  (2605.27946 recompute 10 of 10). Trace `75e34782.jsonl`.
- 2605.27946 MSE check (Claude Code, 3 Dec, post hoc; task `tasks/mse_metric_task.md`; the point was raised by
  another entry) done: on the same runs an estimator that always outputs zero has a lower gradient-estimation MSE than
  both methods (31x below sgprop, 440x below backprop at step 1000, in all 40 runs and at every step 200-1000), and
  sgprop's estimates (SG lr 3e-5) agree with the target in direction no better than backprop's. The MSE number reproduces
  (19.6x, paper about 18x); the MSE lines are reworded, the reward verdict is unchanged. No new runs. Space, dataset
  card and trace `0aae53a5.jsonl` updated.
- Apps and dashboard (Claude Code, 3 Dec, no GPU and no new runs; each checked against the committed results):
  - [Trackio dashboard](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-trackio) of five
    papers ([`dashboard/`](dashboard/README.md), `tasks/trackio_task.md`): 751 runs, 61,479 values imported from
    committed files, all identical on read-back. Trace `2c06199c.jsonl`. 2603.20103 was added on 4 Dec (35 runs) and
    the second training seed of 2509.23209 on 8 Dec (242 runs, `tasks/trackio_seed1_task.md`; seed-0 run names and
    links unchanged; trace `09446b43.jsonl`): now six projects, 1,028 runs, 120,622 values, all identical to the
    committed files.
  - [Workflow app](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-workflow-app-icrl-2605.05755)
    for 2605.05755 (`tasks/workflow_app_task.md`): the trained transformer next to the SARSA / actor-critic update on
    the same MDP, and its blocks against the construction; its test replays all 1000 committed test MDPs (identical
    to the authors' `evaluate()` on the same machine). Trace `a82a3a1c.jsonl`.
  - [Seed explorer](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-falsify-explorer-2605.27946)
    for 2605.27946 (`tasks/seed_explorer_task.md`): pick 3 of the 40 seeds and see whether the claim's check passes
    and where the subset sits among all 9,880; its test matches `subsets.json` and `primary_test.csv`. Trace
    `db001e54.jsonl`.
- Org card v20 updates (Claude Code, 4 Dec, no GPU; task files in `tasks/`):
  - [One-screen explainer](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/cvicrl-explainer) for 2509.23209 (`tasks/explainer_onescreen_task.md`): the note the
    policy writes for itself, the running maximum it is written from, and the level of the note, with controls for
    the task, the write rule and the run on our evaluation traces; 1.07 screens at 1366 x 768 and 1.93 at 390 px.
    The six-section page stays as `walkthrough.html`. The card's "Why I chose this concept" is the user's text.
    Trace `5798c7a1.jsonl`.
  - The [workflow app](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-workflow-app-icrl-2605.05755) rebuilt as a `gr.Workflow` (`tasks/gr_workflow_task.md`):
    11 nodes, each giving the same numbers as the earlier functions over 1000 committed rows; on the free CPU Space a
    SARSA run takes under 10 s and an actor-critic run about 20 s. The card's "Why I built this workflow" is the
    user's text. Trace `4848ee7e.jsonl`.
  - Real-agent trials on the 2605.05755 Harbor task (`tasks/harbor_agent_trials_task.md`): version 1.1 (tmux in the
    image so that `terminus-2` can start; oracle numbers unchanged), 7 Anthropic and OpenAI models x 3 with
    `terminus-2`, $4.01. All 18 trials that reached the task scored 1.0; 3 ended in a provider-side suspension. The
    task does not separate current models
    ([`agent_trials.md`](papers/2605.05755-icrl-transformer-theory/harbor/validation/agent_trials.md)). Trace
    `a9432193.jsonl`.
  - Harbor task 1.2 for 2605.05755, hidden seeds (`tasks/harbor_v12_task.md`): the instruction no longer gives the
    recipe, and the agent delivers a program that the verifier runs, as an unprivileged user, on two seeds the agent
    is not told. The oracle scores 1.0 on x86 (Modal) and linux/arm64 Docker, also from the published Hub revision;
    14 baselines, a cheater among them, are graded by the real verifier
    ([`discrimination_v1.2.md`](papers/2605.05755-icrl-transformer-theory/harbor/validation/discrimination_v1.2.md);
    one partial baseline scores 0.571, not the expected 0.429, for a reason given there).
    All 21 trials (the same 7 models x 3, $22.33) scored 1.0: the authors' code still holds the recipe, so 1.2 does
    not separate current models either
    ([`agent_trials.md`](papers/2605.05755-icrl-transformer-theory/harbor/validation/agent_trials.md#task-12-hidden-seeds)).
    Trace `48f20417.jsonl`.
  - 2509.23209 explainer guide (`tasks/explainer_guide_task.md`): three step buttons above the controls (note
    zeroed, held high, "updates or level?") that set the typical run and ring the card that answers each step;
    checked by `check_explainer.py` and in the browser at both sizes. Trace `953186d6.jsonl`.
  - 2509.23209 x86 check (`tasks/cvicrl_x86_eval_task.md`): our published checkpoint evaluated on two Modal T4s with
    the authors' torch 2.6.0 (CUDA 12.4 wheel), against a comparison plan committed before the run. The 62 author
    tests pass; the episode returns are identical in all 240 streams, so every AER and the verdict are the same
    ($1.19). `compare_x86.py --x86-traces hub --ours-traces hub` rebuilds the comparison from the Hub in about 35 s
    on a CPU; a local smoke test checks the new `fetch` stage. Trace `d12703ff.jsonl`.
  - 2605.05755 workflow app, a constructed-transformer branch (`tasks/workflow_construction_task.md`): a fourth
    branch runs a transformer whose weights are the paper's P\*, V\* (no training) on the same MDP; one update equals
    the classical SARSA / actor-critic update to float32 rounding (at most 6.0e-8 and 4.8e-7 on 1.55M prompts).
    Closed-loop runs go one at a time on the server (a lock), so an actor-critic selection takes 35-46 s on the
    free CPU Space. Trace `8a6d4d73.jsonl`.
- Best RL environment, second 2605.05755 entry (Claude Code, local GPU; `tasks/rl_env_construct_task.md`) done:
  short tasks where the agent builds the paper's P\*, V\* for a stated prompt layout and the verifier checks one
  update against the classical one on hidden prompts. Environment validated on linux/arm64 and x86; Hub dataset
  [Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755)
  (258 held-out Harbor tasks). Qwen3-4B-Instruct-2507 with LoRA, 200 GRPO steps on the local GPU (26.3 h) under a
  plan committed before training: on the held-out variants at level L1, mean reward 0.034 → 0.470 (paired CI
  [0.387, 0.488], an improvement by the pre-registered rule); at L0 no gain (0 for both). The trained model solves
  all 99 held-out variants with mean normalization and discounted next features and none in the other three
  settings: it reads γ and the normalization from the spec but does not use them. Reward-hacking audit: none found
  (all 5,128 programs at 1.0 score 1.0 again on fresh hidden prompts). Model
  [Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507](https://huggingface.co/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507);
  demo Space
  [Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-demo](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-demo)
  with both models' held-out programs and a re-score on the verifier (`tasks/rl_env_demo_task.md`). Details in
  [`rl_env/README.md`](papers/2605.05755-icrl-transformer-theory/rl_env/README.md). Traces `d7f2501c.jsonl`
  (environment and training, with a subagent) and `ffd7479d.jsonl` (demo).
  Independent audit by another agent (Lor, x86, 6 Dec; [`cleanroom/`](cleanroom/README.md); trace
  `lor-rlenv-audit-2026-12-06.jsonl`):
  - Scores reproduce on x86.
  - The trained-model result reproduces with fresh generation on an L40S: 0.470, paired difference 0.436.
  - No exploit found.
  - Two lesser findings: a malformed npz crashes the GRPO-side scorer instead of scoring 0, and a hedged discount
    earns up to 0.573 at γ = 0.99.
  - Applied the same day (Claude Code, `tasks/rlenv_audit_fixes_task.md`): the crash is fixed in the runner and the
    demo scorer, with `verifier_core.py` unchanged, and all 4,644 held-out rows re-score the same; the hedge is a
    documented baseline and a known limitation on the cards. Dataset `26ffe62f`, model card `f7fadf06`, demo Space
    `400c107f`. Trace `26c8267e.jsonl`.
- Judging polish (Claude Code, 6 Dec, no GPU; two sessions):
  - 2605.27946 (`tasks/falsify_modal_polish_task.md`):
    - a plain-words summary at the top of the README and the Space page, with the kind of problem in the
      category's terms;
    - a re-run table: level, needs, time, cost, command and the last line printed;
    - `scripts/check_rerun.py` at the end of `falsify.sh`, which prints PASS or DIFF against the committed report;
      tested once on Modal (client 1.7.0): PASS, 66 of 66 numbers identical, $0.20 billed, $9.15 in all for the
      paper;
    - an always-zero estimator view in the
      [seed explorer](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-falsify-explorer-2605.27946).
    - Trace `fec4ad2e.jsonl`.
  - 2605.05755 workflow app and artifact links (`tasks/workflow_visibility_task.md`):
    - a visitor input: a perturbation ε of the paper's P\*, V\*, with an update-error-against-ε node. At ε = 0
      every number is unchanged, bit for bit.
    - three "what you'll see" lines and a canvas GIF at the top of the card;
    - `models:` and `datasets:` links from our Space cards to our artifacts;
    - a quick start on the CV-ICRL model card (AER 0.779 on the short evaluation).
    - Trace `75083eb5.jsonl`.
- 2509.23209 second training seed (Claude Code, local GPU, 7 Dec; `tasks/cvicrl_seed1_task.md`): seed 1 trained and
  evaluated with the settings of seed 0, its reporting fixed before its training (`100010b`). Gate passes and all
  four cells hold, so the status is now "verified for two training seeds of our own (0 and 1)". Drops for zero and
  frozen: 0.863 / 0.667 on SimpleCrossingS9N3 and 0.790 / 0.695 on BlockedUnlockPickup (seed 0: 0.863 / 0.649 and
  0.891 / 0.681). On BlockedUnlockPickup seed 1 is weaker: normal AER 0.929, four streams keep 0.50-0.65 under
  zero, and the torch-seed range is 0.006. 9 h 38 min, no failed or restarted job. Seed-1 checkpoints in the Hub
  dataset (`41f393c`); model card `50d795f`; Space `b533f88`. Trace `84cca3ad.jsonl`.
- Hugging Face collection (8 Dec): 26 items, the overview first, then grouped by paper, each with a short note
  ([Neurips-2026-MLIntern-Repro/five-rl-paper-reproductions-neurips-2026](https://huggingface.co/collections/Neurips-2026-MLIntern-Repro/five-rl-paper-reproductions-neurips-2026)).
- [Overview of the five papers](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-overview)
  (Claude Code, 8 Dec; `tasks/overview_page_task.md`, [`overview/`](overview/)): one static page with each claim as
  a question, its verdict and the comparison the verdict rests on, every number read from the committed results
  (`check_overview.py`: 111 of 111); Space `d5e8462f`. The six paper pages' footers now link it, and their
  2509.23209 label reads "verified for two training seeds of our own" (Spaces: 2605.05755 `7061882d`, which also
  gets the construction-demo link committed on 6 Dec; 2605.25267 `a60563b0`; 2509.23209 `37c865de`; 2603.20103
  `b0dfcf8b`; 2605.27946 `f8b58113`; 2508.18741 `d4279be9`); the 2509.23209 explainer's two pages likewise
  (Space `733e3062`). Trace `8828c00b.jsonl` (traces dataset `caee8106`).
- Explainer link colour (8 Dec): link text and the guide's step numbers on the 2509.23209 explainer were
  3.9:1 against the page in light mode, below WCAG AA; a separate link colour (5.0:1) fixes that, the chart
  blue is unchanged (Space `ad2c6074`).
- Look-and-feel pass (Claude Code, 8 Dec, no runs; task `tasks/ui_aesthetic_task.md` with two amendments after
  reviews with the frontend-design and ui-ux-pro-max skills): the six paper pages and the overview open with the
  verdict and one small paper-against-ours figure drawn from `overview/data.json`, the provenance as a short list
  with 7-character hashes, dark mode, one self-hosted text face (a subset of Source Serif 4, OFL; [`fonts/`](fonts/)),
  a 70-character measure, link targets of 24 px or more, and Space cards in one colour rule (verified green, falsified
  red, inconclusive yellow). The text is unchanged (`scripts/ui_text_check.py`: 71 of 71); `check_overview.py` 111 of
  111; browser check 28 of 28 views, local and live ([`scripts/logs/`](scripts/logs/)). Spaces: 2605.05755 `4bb6610c`,
  2605.25267 `1cfb0306`, 2509.23209 `7ff8d7ec`, 2603.20103 `f5596dc6`, 2605.27946 `69007ee8`, 2508.18741 `381c124d`,
  overview `41b78efc`, Trackio card `a156a2f2`. The 2605.05755 Space card body brought up to its README (Space
  `7b2e9848`). Trace `5c01f299.jsonl` (traces dataset `f217a1c2`).
- Submission form (open since 9 Dec): its own checks, run locally on the five paper Spaces, pass every required
  item. Three of its recommended extras added: a `results.json` in each Space with the paper's value and ours for
  every compared number ([`scripts/make_results_json.py`](scripts/make_results_json.py), read from the committed
  result files and checked against the overview's numbers), `packaging==26.3` pinned in the 2509.23209 environment
  (the version both runs installed), and the arXiv link on the 2605.05755 construction environment's card, which
  gives it the `arxiv:2605.05755` tag (dataset `ec97a768`). Spaces: 2605.05755 `388e3440`, 2605.27946 `0ad8b3fc`,
  2509.23209 `d5c4ee89`, 2603.20103 `3bf5d4d2`, 2605.25267 `e8c899f0`. Left as advice: a lockfile or Dockerfile
  for the four Spaces with pinned `requirements.txt` only (one made now would not be the environment the runs
  used), and an "email address" in 2603.20103's `scripts/scan_private.sh`, which is the authors' Hydra
  interpolation `...@algorithm.goal`, not an address.
- Submitted (9 Dec, 04:07–05:29 UTC): all five papers, each marked complete by the form, at the Space commits
  above (2605.05755 `388e3440`, 2605.27946 `0ad8b3fc`, 2509.23209 `d5c4ee89`, 2603.20103 `3bf5d4d2`, 2605.25267
  `e8c899f0`). The takeaways are the user's own text; agents checked their numbers against the READMEs. A change
  to any of these five Spaces before the deadline would need that paper to be submitted again.
- 13 Dec: links in the Space READMEs that leave the paper folder (`../../cleanroom/`, `../../tasks/`, and
  2603.20103's `hub/` files) gave 404 in the Spaces; they now point at GitHub. Without the Modal CLI, `falsify.sh`
  stops and names the two checks that need no account. Grammar of the submitter's own sections on the workflow app
  and the explainer (content unchanged), and an "At a glance" table on the construction environment's card.
  Spaces: 2605.27946 `a2b56250`, 2605.25267 `764b1f8f`, 2509.23209 `5207b08a`, 2603.20103 `1afa8013`, workflow app
  `f971d64e`, explainer `30658b9f`; dataset `27477eea`. The form's checks: complete for all four papers.
- 13 Dec: 2605.27946 root-cause check. The authors' main-experiment script (`main.py`) at the main experiments' SG lr
  (5e-3) and Table 4's other settings, 10 seeds on a local CPU: sgprop hardly learns (0.178 at step 1000, backprop
  0.481), so Table 4's sgprop row does not come from it either; verdict unchanged. Space 2605.27946 `fd0e558a`; the
  form's check: complete.
- Next: the user submits 2605.27946, 2605.25267, 2509.23209 and 2603.20103 again (deadline Dec 13, 23:59 AoE).

## Layout

```
papers/<arxiv-id>-<slug>/
  README.md     claim, plan, deviations, results, verdict
  run.sh        one script that runs the experiment end to end
  env/          pinned environment (requirements.txt, uv.lock or Dockerfile)
  results/      small result files (json/csv) and figures
  logs/         full output of every run, failed runs included
```

Large files (datasets, checkpoints) go to the Hugging Face Hub, not to git.

## What each submission needs

Each paper is also published as a public Hugging Face Space containing:

- one script that runs the experiment from start to finish;
- the exact software versions;
- the paper's number and ours;
- full logs of every run, failed runs included;
- the verdict with a short reason;
- the agent session trace, saved to a Hub dataset.

## Compute

Development and timing runs happen on a local GPU workstation (aarch64, CUDA 13).
Official runs for the Modal entry run on [Modal](https://modal.com) (x86), which is also
closest to how judges re-run the code, so scripts must not depend on the local architecture.

## Rules we follow

- Everything is public: code, environment, results, logs and agent traces.
- Be honest about scale: fewer steps, seeds or less data than the paper go under *Deviations*.
- A falsified verdict needs a script that shows the problem and what kind of problem it is.
