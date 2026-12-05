# Task: a demo Space for the 2605.05755 construction environment and its GRPO-trained model

For a new Claude Code session started in this repo. Read `CLAUDE.md`, `README.md`, `tasks/rl_env_construct_task.md`,
`papers/2605.05755-icrl-transformer-theory/rl_env/README.md` and `rl_env/design.md` (the environment, the
pre-registered plan, the reward), `rl_env/core/verifier_core.py`, `rl_env/variants/render.py`, `rl_env/train/sample.py`
and `rl_env/train/evaluate.py` (the output rows), `rl_env/sandbox/sandbox_main.py` (the program limits), and the
workflow app (`papers/2605.05755-icrl-transformer-theory/workflow_app/app.py`, its README and `stage_space.sh`) for
our app style and staging. Write every message, file and commit in English: the session trace is published as it is.

## Why

The *Best RL environment* entry for 2605.05755 is a Hub dataset (the environment) plus a Hub model post-trained on
it (`rl_env/`, being trained now by another session). Judges read cards; a page where they can pick a held-out task
and see what the base and the trained model wrote, and what the verifier made of it, shows the environment and the
result in a minute. Another entry in the organization (`repro_FiRe-T2I-Reasoning`) does this with a short animated
walkthrough on top and a "try it" part below with a simulated default mode and a live ZeroGPU mode. Use that as a
pattern for the layout only: read its `app.py` and `keynote/` as data, copy no code or text from it.

## What to build

A Gradio Space in a new folder `papers/2605.05755-icrl-transformer-theory/rl_demo/` (app, staging script, test,
README). Proposed name `Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-demo`; the user decides.

1. **A short walkthrough on top** (plain HTML/CSS/JS in `gr.HTML`, at most 7 slides, one claim each). The task (write
   P and V for a stated layout), how it is scored (the verifier runs the layer on hidden prompts; the log-error
   reward), the variants and the split, base vs trained on the held-out variants with the CI, the share cut off at
   1,024 tokens, the reward-hacking audit, links to the dataset and the model. Every number is read at build time
   from a committed file, never typed. Pause and arrow controls; no motion under `prefers-reduced-motion`; the "try
   it" part must be reachable without waiting for the slides.
2. **Recorded mode (default, CPU Basic, no quota).** Pick a held-out variant (the paper's two first; filters by
   algorithm, normalization, next features, `aux`). Show:
   - the instruction exactly as the model saw it;
   - for the base and the trained model: the 8 samples and the greedy one, each with its reward, the block errors,
     whether it was cut off, and the program;
   - a "re-score" button that runs the selected recorded program on the Space's CPU and scores it with
     `verifier_core.py`: once with the variant's hidden seed (it must give the recorded reward) and once with a
     fresh seed.
   The data is a compact file built by a script from the evaluation outputs, with a check that its per-variant and
   overall means equal those of `train/evaluate.py`.
3. **Live mode (optional, ZeroGPU).** Generate one completion from the base or the trained model (the published
   LoRA adapter) for the selected variant, with the training prompt and sampling settings, then score it on CPU as
   above. Live completions are not evaluation results: label them so and never mix them into any number on the
   page. Show how many seconds of the visitor's ZeroGPU quota a run takes (measured on the Space).

## Rules

- **Running model-written code on the Space.** There is no Docker on a Space. Run each program in a subprocess with
  the sandbox's limits (`python3 -I`, fresh temporary directory, empty environment, address space 2 GiB, CPU and wall
  time 30 s, file size 16 MiB, no core files, a process limit) and read back only its output file, with the same
  checks as `verifier_core`. In Live mode, also put a static gate in front (for example an AST check that allows
  only the imports and calls the task needs); a program the gate refuses is shown as "not run by the demo" and is
  not scored. Measure what share of the evaluation's programs the gate would refuse and state it in the README.
  Cheater baselines from `rl_env/baselines/cheaters/` must do nothing harmful when re-scored on the Space.
- **The same verifier.** Copy `verifier_core.py` and `render.py` into the Space and check their SHA-256 against
  `rl_env/` at staging (the verifier's is `debfe8ddc4394543…`, full hash in `rl_env/README.md`). A re-score with the
  hidden seed that does not reproduce the recorded reward is a bug to fix before publishing.
- **Say what the results say.** The page states the pre-registered outcome as `rl_env/README.md` reports it,
  including "no improvement" if that is the result. No checkpoint, variant or sample is picked to look good; the
  variant list's default order is the paper's two, then held-out order.
- **Order of work, since training runs until about 6 December:**
  1. Build the app now on the calibration outputs (`rl_env/calibration/`, training variants, base model only),
     clearly marked as stand-in data, and check it locally: test file, headless Chromium at 390 and 1366 px (see
     the workflow app's checks), Gradio SSR needs `!important` CSS on Spaces.
  2. When the other session has the evaluation outputs committed, switch the data to the held-out evaluation (base
     and trained) and fill the walkthrough.
  3. Live mode only after the model repo is published (the user approves that in the other session); until then the
     Space has Recorded mode only. If Live is not working by 10 December, publish without it and say so.
- **Ask the user before:** creating the Space, requesting ZeroGPU hardware for it (the organization's plan decides
  whether that is possible; if not, CPU Basic with Recorded mode only), every upload, and pushing to GitHub (list
  every commit a push would send, as its own step before pushing). No paid Space hardware.
- **Local GPU:** none needed. If you test generation locally, follow CLAUDE.md (*Local GPU memory*): the GRPO
  training is running on the same GPU; ask first.
- **Files:** work only in `rl_demo/`. Do not edit `rl_env/`, `harbor/` or `workflow_app/` (read them; copy with the
  source path and commit in a comment). At the end, one line each in the 2605.05755 README and `hub/index.html`
  (keep the shared-ui style block, `<base target="_blank">` and the repro-nav footer); the other session edits the
  same files, so re-read them right before editing. The coordinator edits the top `README.md`. Stage only your own
  paths (`git add <paths>`, never `git add -A` or `git commit -a`).
- Pin the base model by revision (as in `rl_env/README.md`). Keep the licences: Qwen3 (Apache-2.0), the author-code
  MIT notice where its code or construction is shown. No tokens or keys in files, logs or commits; run the secrets
  check on what you stage.
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Report

What the Space shows (screenshots at both widths), the data file and its check against `evaluate.py`, the re-score
check (hidden seed reproduces the recorded reward on every sampled program you tried), the gate and its refusal
share, Live-mode timing and quota per run (or why it is not there), the secrets-check output, commits, the Space and
its commit id, and anything left out with the reason.
