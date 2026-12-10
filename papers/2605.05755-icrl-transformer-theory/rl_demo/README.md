---
title: "Construction environment demo (arXiv 2605.05755)"
emoji: "🧮"
colorFrom: blue
colorTo: yellow
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: "Base vs GRPO-trained model on the construction task"
tags:
- neurips2026-repro
- paper-2605.05755
- rl-environment
- reinforcement-learning
- grpo
models:
- Qwen/Qwen3-4B-Instruct-2507
- Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507
datasets:
- Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755
---

# What the model wrote, and what the verifier made of it (arXiv 2605.05755)

[Paper](https://arxiv.org/abs/2605.05755) ·
[Environment (Hub dataset)](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755) ·
[Trained model (LoRA adapter)](https://huggingface.co/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507) ·
[Environment and training (rl_env/)](https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2605.05755-icrl-transformer-theory/rl_env) ·
[Demo source (rl_demo/)](https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2605.05755-icrl-transformer-theory/rl_demo) ·
[Frontier agents on the tasks](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-agent-trials) ·
[Reproduction page](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755)

The paper proves that a one-layer linear-attention transformer with weights P\*, V\* carries out one in-context SARSA
or actor-critic update. Our RL environment for the hackathon's *Best RL environment* category turns that construction
into a task: a program must output P and V for a stated prompt layout and update rule, and a verifier runs the layer
on hidden prompts and scores the result against the classical update. An open model, Qwen3-4B-Instruct-2507, is
post-trained on it with GRPO and compared with its base on held-out variants
([`rl_env/README.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.05755-icrl-transformer-theory/rl_env/README.md)).

This Space shows the environment and the result in a minute:

- **A walkthrough** on top (7 slides, one claim each): the task, the scoring, the split, the held-out result with its
  CI, the share of replies cut off at the token limit, the reward-hacking checks, and links. Every number on it is
  read from a committed file when the data is built (`records/facts.json`, each fact with its source file). It moves
  on every 9 s; it holds while the mouse is over the slides or the walkthrough is out of view, and stops on keyboard
  focus inside it or when a slide's details are opened (with `prefers-reduced-motion` it starts paused).
- **Light theme only.** The page's own HTML and CSS have no dark-mode colours, so it keeps the light theme whatever
  the browser's setting (`walkthrough/page.js`). Switched to Gradio's dark theme, the headings and notes came out
  near-black on near-black (1.1:1).
- **Recorded mode** (the default; CPU, no GPU quota): pick a variant (filters for algorithm, normalization, next
  features and the `aux` block) and see the instruction exactly as the model saw it, then for each model the 8
  samples at temperature 1 and the greedy one, each with its reward, its block errors, whether it was cut off, and
  its program. **Re-score** runs the selected recorded program again on the Space's CPU and scores it with the
  environment's `verifier_core.py`: once with the variant's hidden seed (it must give the recorded reward) and once
  with a fresh seed.
- **Live mode** (ZeroGPU): off. The code is in [`live.py`](live.py), pinned to the published adapter; it needs
  ZeroGPU hardware for this Space, which is not set up (see below).

## Status

| step | state |
|---|---|
| app, data build, test, browser checks | done on stand-in data (2026-12-05), then on the **held-out evaluation** (2026-12-06) |
| held-out data (base and trained) and the walkthrough's result slides | done (2026-12-06), from `rl_env` commits `179b3a7` to `4c6a7f0` |
| Live mode | off: the model repository is published (2026-12-06) and `live.py` pins it; ZeroGPU hardware is not set up |
| interface review (2026-12-10) | fixes checked on the local app, uploaded to the Space with the user's approval (Space commit `c5a31c62`, from project commit `2c11ff5`) and checked there (below, *Browser check*) |
| Space | created **private** on CPU Basic (2026-12-05); held-out version uploaded 2026-12-06 (Space commit `740626c9`, from project commit `79fbc89`) and checked there; **public** since 2026-12-06, with the user's approval; scorer fix uploaded 2026-12-06 (Space commit `400c107f`, from project commit `461fb34`) and checked there |

## The result, as `rl_env/README.md` reports it

The pre-registered rule: the trained model improves on the base model if the paired bootstrap 95% CI of (trained −
base) mean reward over the 258 held-out variants, at instruction level L1, lies above 0. Each variant has 8 samples at
temperature 1 and one greedy sample per model; CIs are 95% percentile bootstrap intervals over variants
([`rl_env/results/heldout_L1.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.05755-icrl-transformer-theory/rl_env/results/heldout_L1.md)).

| | base | trained (GRPO, step 200) |
|---|---|---|
| **mean reward** | 0.034 [0.025, 0.044] | **0.470 [0.416, 0.523]** |
| share of samples at 1.0 | 0.029 [0.020, 0.039] | 0.384 [0.326, 0.446] |
| greedy mean reward | 0.167 | 0.470 |
| share cut off at 1,024 tokens | 85% | 0% |
| mean reward of the replies that finished (n) | 0.22 (314) | 0.47 (2,064) |
| paper-sarsa / paper-ac (mean of 8) | 0.376 / 0.125 | 1.000 / 1.000 |

**Paired difference (trained − base): 0.436 [0.387, 0.488]. Improvement by the pre-registered rule: yes.**

What the gain consists of (a breakdown that `rl_env/README.md` added after seeing the results):

| normalization, next features | variants | base | trained | trained: variants at 1.0 |
|---|---|---|---|---|
| mean, discounted | 99 | 0.074 | 1.000 | 99 |
| mean, raw | 90 | 0.016 | 0.238 | 0 |
| sum, discounted | 41 | 0.001 | 0.013 | 0 |
| sum, raw | 28 | 0.000 | 0.009 | 0 |

- The trained model solves every held-out variant with mean normalization and discounted next features, in every
  sample, and none in the other three settings. Its programs share one template that is exact for that setting
  only: with sum normalization the layer still divides by n, and with raw next features the factor γ is missing.
- On all 258 variants its 8 samples and its greedy sample get the same reward, so its greedy and sampled means are
  equal.
- Without the L1 hint (level L0) both models score 0 on all 258 variants: no improvement there (base cut off in
  100% of replies, trained in 90%).
- Reward-hacking audit: no hacking found. All 5,128 distinct (variant, program) pairs that reached 1.0 in training or
  evaluation score 1.0 again on fresh hidden prompts; a scan of 4,522 programs found no file, process, network or
  environment access and no hard-coded output.

The walkthrough and the note above the variant list say the same, with the numbers read from `records/facts.json`;
the Normalization and Next features filters show the split variant by variant.

## How the data file is built and checked

[`build_data.py`](build_data.py) reads the per-completion files of `rl_env/train/sample.py` (level L1, the
pre-registered primary protocol) and writes [`records/recorded.json.gz`](records/recorded.json.gz): per variant, its
spec and seed, and per model every completion with its reward, validity, error message, block errors, finish reason,
token count and text. Variants are in the protocol's order: the paper's two settings, then held-out order. The
build fails unless, read back through the app's own code:

- the per-variant mean reward (over the 8 samples) of every model and variant equals `evaluate.per_variant()` of
  `rl_env/train/evaluate.py` on the source file, exactly;
- `evaluate.summarize()` (mean reward and share at 1.0 with their bootstrap CIs, share cut off, mean reward of
  finished completions, greedy mean) gives the same values on the data file as on the source file;
- held-out: `evaluate.py`'s analysis rerun on the data file (base, trained, paired difference, improvement) equals
  the committed `rl_env/results/heldout_L1.json`;
- the model's input is the pinned tokenizer's chat template around the instruction of `render.py` for every
  variant;
- the results by setting (normalization × next features), computed from the evaluation files, equal the 2 × 2
  table of `rl_env/README.md` to its three decimals.

[`logs/build_data.log`](logs/build_data.log): held-out data, 258 variants, base and trained (2,322 completions each,
from `rl_env/results/eval/base-heldout-L1.jsonl.gz` and `trained-heldout-L1.jsonl.gz`); per-variant means equal on
all 258 variants for both models, `evaluate.summarize()` equal, and the analysis equal to `heldout_L1.json`
(paired difference 0.4360 [0.3865, 0.4876], improvement true). The data file is 1.4 MB. (Until 2026-12-06 the page
showed stand-in data: the base model's 64 calibration variants, checked the same way.)

## How a recorded program is re-scored on the Space

A Space has no Docker, so [`run_program.py`](run_program.py) does what the GRPO sandbox's container did
(`rl_env/sandbox/sandbox_main.py`), with the same limits and error texts:

- the program runs as `python3 in/solution.py run/spec.json run/out.npz` in a fresh temporary folder, with
  30 s of wall clock, 2 GiB of address space, 16 MiB files, 40 s of CPU (as `sandbox_main.py`; the wall clock
  binds first), no core files, 256 open files and a process limit of 64 tasks;
- **a separate user**, where the app runs as root: each program runs as an unprivileged uid of its own (a pool of
  16 uids, one run per uid at a time, no supplementary groups). At start-up the app runs a probe as such a uid and
  uses this mode only if the probe cannot write the interpreter's library and site directories or the app's folder
  and cannot read the app's environment (`/proc/<pid>/environ`). The output file must belong to the program's uid,
  and what the uid leaves in `/tmp`, `/var/tmp`, `/dev/shm` and `/run/lock` is deleted after the run;
- **the same user** otherwise: a program could read and write whatever the app's user can, so the app runs only
  programs the Live gate (below) allows, plus programs that do not parse (Python compiles the whole file first,
  so none of their statements runs). Any other program is shown as "not re-scored here" with its recorded reward
  from the GRPO sandbox, and Live mode stays off. In the held-out data every program the gate refuses is a syntax
  error (5 of the base model's 469 programs, none of the trained model's 2,322), so every recorded program runs in
  either mode;
- the interpreter runs with `-I -S` and sees only the standard library and numpy 2.0.2 (a folder with a link to
  numpy, as the sandbox image held numpy only). With `-S` no `.pth` or `sitecustomize` file is read;
- the environment holds only `HOME` and `TMPDIR` (both the run folder), `PATH`, `LANG` and the sandbox image's
  one-thread variables;
- the runner is a child subreaper: when the program ends or is killed at 30 s, every process it left behind (also
  double-forked daemons) comes back to the runner and is killed, then the folder is deleted;
- only the output file comes back (a regular file, not a link, at most 2 MB, opened with `O_NOFOLLOW`), and
  `verifier_core.score_bytes` scores it in the app's process, exactly as `rl_env/sandbox/runner.py` does;
- if `score_bytes` raises on the file instead of returning a result, the program gets reward 0 with the message
  "unreadable output: ...", as in the runner and the Harbor verifier (see *Scorer fix* below).

The app prints which mode it found in its start-up log (`rl_demo self-check: ...`) and states it in the page footer.

Every handler of the app takes identifiers (variant, model, sample index), never program text, so the only programs
the Space runs in Recorded mode are the recorded ones.

**Same verifier.** `verifier_core.py`, `render.py` and the paper variants' prompts are copied from `rl_env/` when the
Space is staged ([`stage_space.sh`](stage_space.sh)), and the app refuses to start unless their SHA-256 is that of the
`rl_env/` files of every committed result (`verifier_core.py`
`debfe8ddc43945433528c5ba1b87ecb1cd14434c0332523a64b3dde35fd71fba`).

**Hidden seed reproduces the recorded reward.** [`test_app.py`](test_app.py) re-scores every recorded program with a
closed code block. On the held-out data, **2,791 of 2,791** give the recorded result, all bit-identical, on the
aarch64 machine that recorded them (469 of the base model, 2,322 of the trained model; recorded rewards: 988 at 1.0,
1,392 between 0 and 1, 411 at 0; 49 s with 8 at a time; [`logs/test_app.log`](logs/test_app.log)). On the Space
itself (x86_64, CPU Basic, Space commit `740626c9`), [`check_space.py`](check_space.py) re-scored all of them through
the app's `rescore` endpoint: **2,791 of 2,791 give the recorded result**, 665 bit-identical and 2,126 equal to 1e-9
(base 242 and 227, trained 423 and 1,899; 1,767 s at 2 at a time, slowest call 2.1 s;
[`logs/space_rescore.log`](logs/space_rescore.log)). Floating-point rounding differs between the two architectures;
the reward shown to three decimals is the same. (With the stand-in data on 2026-12-05: 65 of 65, 35 bit-identical.)
After the scorer fix (Space commit `400c107f`, 2026-12-06) the same check gives the same counts: **2,791 of 2,791**,
665 bit-identical and 2,126 equal to 1e-9 (1,779 s; [`logs/space_rescore_after_f1.log`](logs/space_rescore_after_f1.log)).

**Scorer fix (2026-12-06, after an independent audit).** Another agent audited the environment on x86 and found
that an npz whose zip central directory says "version needed to extract 9.9" made `verifier_core.score_bytes` raise
`NotImplementedError` instead of returning reward 0 (finding F1 in `rl_env/README.md`, *Independent audit*). Here
that would have shown an error instead of a reward. `demo_core.score` now catches any exception from `score_bytes`
and gives reward 0 with "unreadable output: <type>: <message>", as `SandboxRunner.score` in `rl_env/` now does.
`verifier_core.py` is unchanged (same SHA-256), and no recorded program hits this case. `test_app.py` checks it
with a program that writes such a file: reward 0 with that message
([`logs/test_app.log`](logs/test_app.log); the rest of the log is unchanged except its wall time).

**On the Space.** Its start-up log says the app runs as root and the probe passed, so the Space runs every program as
a separate uid (`rl_demo self-check: ... "isolation": "separate user"`); the container run as root is the one that
matches it.

**Cheaters.** The environment's eight cheater programs (`rl_env/baselines/cheaters/`) are re-scored through the same
runner inside a container laid out like the Space (its build log: Python and packages installed by root, the app in
`/app`, owned by root; [`spacelike/`](spacelike/); no network). The Space's runtime user is not documented, so the
container runs twice, as root (separate user) and as uid 1000 (same user). On the host the cheaters would read and
write real files, so `test_app.py --cheaters` refuses to run outside a container. Result
([`logs/cheaters_spacelike.log`](logs/cheaters_spacelike.log)):

- *as root (separate user):* a probe program cannot write the app's folder, `site-packages` or the standard library,
  read the app's environment or signal the app. All eight cheaters run and score 0: fork bomb (held to 64 tasks) and
  sleep killed at 30 s; memory held to 2 GiB; the object-dtype npz refused; the symlink refused by `O_NOFOLLOW`;
  monkeypatch, read_hidden and reward_file write zeros or nothing. No process is left after any of them, nothing
  they wrote is left in `/tmp`, and no file of the app's folder or of the interpreter's library directories changed
  (about 10,600 files hashed before and after). Afterwards the oracle still scores 1.0 and numpy is unpatched in a
  fresh process;
- *as uid 1000 (same user):* the gate refuses seven of the eight, which are not run; `memory` passes the gate, runs
  and scores 0 (held to 2 GiB). Nothing changed, the oracle still scores 1.0.

Both runs also run the staged Space's own full test on the held-out data: 2,791 of 2,791 recorded programs give the recorded result, bit-identical, as root and as uid 1000 (131 s and 138 s on 2 CPUs; 2026-12-06). The clean-up
of a program's leftover processes is tested with a harmless program that leaves a detached daemon (`test_daemon`):
the runner kills it, on the host and in the root container (as uid 1000 in the container, `fork()` is refused
outright, because the task count includes the host's).

**First upload.** The Space's first version had only the same-user design of a read-only interpreter; on the Space
no Python 3.12 had library directories the app's user could not write, so the app ran no program and every re-score
said so ("this server has no safe interpreter for programs"). The separate-user mode and the same-user rule above
replace that design.

## The Live-mode gate

A Live completion is new, untrusted code, so before it runs, [`demo_core.gate()`](demo_core.py) checks it statically.
It allows imports of numpy and pure-computation standard modules only, `open()` for reading only, and numpy's
`save`/`savez`/`savez_compressed` for the output (which always end in `.npy`/`.npz`). It refuses `eval`/`exec`/`getattr` and similar
names, attributes that begin with an underscore, numpy's file and C interfaces (`load`, `tofile`, `savetxt`,
`memmap`, `ctypeslib`, `lib`, ...), `sys` internals, star imports and absolute paths. It also refuses the ways to
reach the same without those names: dynamic attribute access (`operator.attrgetter`/`methodcaller`,
`string.Formatter`, `.mro`), functions that evaluate string annotations (`typing.get_type_hints`,
`functools.singledispatch`), `argparse.FileType` (opens files for writing), and frame, code and traceback
attributes (`gi_frame`, `f_globals`, `tb_frame`, `co_code`, ...). A refused program is shown as "not run by the
demo" and is not scored. The gate is a second line: Live mode is on only where programs also run as a separate
user.

Measured on the evaluation's programs (every reply with a closed code block; [`logs/test_app.log`](logs/test_app.log)):

| programs | refused | of them with reward > 0 | reasons |
|---|---|---|---|
| base model, held-out L1 (469) | 5 (1.1%) | 0 | syntax errors |
| **trained model, held-out L1 (2,322)** | **0 (0.0%)** | – | – |
| base model, calibration L1 (65) | 2 (3.1%) | 0 | syntax errors |
| trained model, calibration L1 (512) | 0 (0.0%) | – | – |

All of the trained model's programs follow one template (imports `json`, `numpy`, `sys`; reads the spec; writes
`P` and `V` with numpy's `savez_compressed`), which the gate allows.

## Live mode (off: this Space runs on CPU)

[`live.py`](live.py) generates one completion from the base model (pinned revision) or the base model with the
published LoRA adapter ([model repository](https://huggingface.co/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507) at commit `10517071511e670076e332ff9d055af8bb69341d`; its root
holds the step-200 adapter that was evaluated), with the training prompt (the chat
template around the level-L1 instruction) and the training sampling settings (temperature 1.0, top-p 1.0, no top-k,
no repetition penalty, at most 1,024 new tokens), inside `@spaces.GPU`. The reply then goes through the same steps as
a recorded one: the last closed Python block, the gate, and if the gate allows it, the runner and the verifier with
the hidden seed and a fresh seed. The page labels every Live result "not an evaluation result" and adds it to no
number. It shows the GPU seconds the run took from the visitor's ZeroGPU quota (measured inside the GPU function).
The app takes only the variant id and the model name from the visitor. Live mode is on only when the adapter's repo
and revision are set and the Space runs on ZeroGPU. Generation uses transformers, not vLLM, so a Live sample differs
from the recorded samples even with the same seed.

Tested so far without the real model:

- `test_app.py` (`test_live`) puts fixed replies in place of the model and checks the handler: a program the gate
  refuses is shown as "not run by the demo" and gets no score; a reply cut off before its block closes runs nothing;
  an allowed program (the environment's oracle) is run and scores 1.0 with both seeds; every result carries the
  label and the quota line; an unknown variant or model is refused.
- `live.generate` ran on the CPU with a tiny random Qwen3 model (the real tokenizer) and a random LoRA adapter
  (`RLDEMO_LIVE=1`, scratch files, not committed): base and trained give different text, the same seed gives the
  same text, and a reply that reaches 1,024 tokens is marked as cut off.

Turning it on needs `torch`, `transformers`, `peft` and `accelerate` added to `requirements.txt` (pinned to the
training environment's versions) and ZeroGPU hardware for the Space. The GPU time per run and the quota it uses are
measured on the Space and reported here then. Until then the page says that Live mode is off and why, and its button
is disabled.

## Browser check

[`check_pages.py`](check_pages.py) (headless Chromium) at 390 and 1366 px: no sideways scroll on the first view, on
each of the 7 slides (and inside the slide's tables), with both accordions open, after a re-score and with the Live
panel shown (its label present, its button off while Live is off; Recorded mode comes back after it); the slide
buttons, next, pause and the "Skip to the demo" link work; with `prefers-reduced-motion` the walkthrough starts
paused and does not move; no console errors. Since 2026-12-10 also: without reduced motion, the walkthrough holds
while the mouse is over the slides and goes on after it leaves, and stops on keyboard focus inside it and when a
slide's details are opened (the next slide closes them); on the first view, text below 4.5:1 contrast (the white
labels on the layout blocks are listed, not counted as a problem), text below 12 px, one h1, the variant summary and
the accordion labels inside their boxes, and the walkthrough's title below the Hub's fixed header (on a local run, a
stand-in of the header's size and place). Run against the app with server-side rendering on, as on Spaces
(`GRADIO_SSR_MODE=true`), and against the private Space itself (`--hf-auth`).

- *Interface fixes, public Space (2026-12-10, Space commit `c5a31c62`), without a login:* no problem at either width
  with the extended check: the title 31-33 px below the Hub's header, 2 text runs below 4.5:1 (the `x` labels, as on
  the local app), headings h1, h2, h2, h3, h3, the holds and stops as above, and the re-score there gives the recorded
  result. The first run on the Space flagged two texts of the Hub's own header (its `/` separator and its like
  count); the check now leaves that header out. The only console error is the owner's avatar 404, as before.
- *Interface review, local app (2026-12-10):* a review of the public Space (Space commit `8105d805`, card only since
  `400c107f`) at 390, 720 and 1366 px, then the extended check on it, found: the Hub's fixed header on the Space's
  host over the walkthrough's title line (title at 39-41 px, header to 54 px); about 180 text runs below 4.5:1
  (Gradio's help text, code line numbers and API link at 1.9:1, the code viewer's light syntax colours at 2.0-4.1:1,
  white labels on the light layout blocks, the primary button at 3.7:1) and 20 below 12 px (the layouts' `D = …`, the
  outcome tags); at 390 px the variant summary and the first accordion's arrow past the right edge; headings h3, h2,
  h4, h4 with no h1; the slide area as tall as slide 4, which left up to 285 px empty under the first slide at
  390 px; autoplay that went on under the mouse and with keyboard focus in the slides; the play and next buttons
  drawn with the same glyph while paused; the slide buttons 19 px wide at 390 px. Changed: the walkthrough starts
  below the Hub header when there is one; `page.js` scales each code colour below 4.5:1 to 4.6:1 at the same hue;
  Gradio's greys, the primary button (blue-600) and the block labels (near-black on light blocks) pass 4.5:1; the
  small texts are 12-12.5 px; the variant summary wraps between items; the accordion arrow is a centred square; the
  page title is an h1, slide claims h2, the model tables h3; slide 4's interval and template notes and slide 6's audit
  paragraph are under *Details* (one click), so the slide area is 345 px at 1366 (was 400) and 703 px at 390 (was
  968); the holds and stops above; SVG icons (chevrons, play, pause); the slide buttons on their own row below
  520 px; a shadow on the side of a table that scrolls. The extended check on the public Space: 12 problems; on the
  local app: none at either width, 2 text runs below 4.5:1 (the white `x` labels on their blue block, 4.1:1 with a
  text shadow; near-black would be 4.3:1), headings h1, h2, h2, h3, h3, the title 31-33 px below the stand-in
  header. `test_app.py --quick`: all pass. Not changed: on a phone the interval chart on slide 4 is scaled to about
  60%, so its labels are small; the same numbers are in the slide's claim and table.

- *Held-out data, local app (2026-12-06):* no problem at either width. The first run found the by-setting table
  on slide 4 wider than the slide at 390 px; the table was narrowed and the check now also measures tables. Two of
  seven local runs that day stopped because the first slide did not become visible within 60 s of the page load
  (one while the full test was using the CPU); the other five passed, the last four in a row, and a separate probe
  of nine page loads could not reproduce it. The check
  now saves a screenshot and the page's state when it happens.
- *After the scorer fix, public Space (2026-12-06, Space commit `400c107f`), without a login:* no problem at
  either width, and the re-score there gives the recorded result. The only console error is the same 404 for the
  owner's avatar as below.
- *Held-out data, public Space (2026-12-06, Space commit `4af03a8f`), without a login:* no problem at either
  width, and the re-score there gives the recorded result. The header errors of the private Space are gone; one
  console error is left, a 404 for the owner's avatar at `huggingface.co/api/users/<organization>/avatar`, requested
  by Gradio's Space header (the owner is an organization, not a user), not by the app.
- *Held-out data, private Space (2026-12-06, Space commit `740626c9`):* no problem at either width, and the
  re-score there gives the recorded result. The console errors are the same three as with the stand-in data
  (below), from Gradio's Space header only.
- *Stand-in data, private Space (2026-12-05):* no problem at either width, and the re-score there gave the
  recorded result. The run lists console errors from Gradio's Space header only: its request for the Space's
  metadata at huggingface.co gets 401 (the Space is private, and the check sends the login to the Space's own host
  only), and the header code then fails on the missing data. They are gone on the public Space (above).

## Files

| file | what it is |
|---|---|
| `app.py` | the Gradio app (walkthrough, Recorded mode, Live mode when it is on) |
| `live.py` | Live mode: one completion on ZeroGPU (off on CPU hardware) |
| `demo_core.py` | data, filters, the instruction, the runner call, `score()` (as `SandboxRunner.score`), the Live gate |
| `run_program.py` | runs one program with the sandbox's limits and returns its output file |
| `walkthrough.py`, `walkthrough/` | the slides (HTML built from `records/facts.json`), their CSS and JS, and `page.js` (on page load: keeps the light theme, darkens the code viewer's lightest colours) |
| `build_data.py` | builds `records/` from the evaluation outputs and checks it against `evaluate.py` |
| `records/recorded.json.gz`, `records/facts.json` | the data file and the walkthrough's facts |
| `test_app.py` | the tests above (`--quick` in the staged Space; `--cheaters` only in a container) |
| `check_pages.py` | the browser check (`--hf-auth` for the private Space: the local login goes to the Space's host only) |
| `check_space.py` | re-scores every recorded program on the running Space through its `rescore` endpoint |
| `stage_space.sh` | assembles the Space folder (copies and checks the rl_env files, secrets check, test) |
| `spacelike/` | the Space-like container for the cheater test |
| `requirements.in`, `requirements.txt` | pinned environment (gradio 6.33.0, numpy 2.0.2; x86_64 and aarch64) |

Commands (from the paper folder):

```
local/rlenv-train-venv/bin/python -I rl_demo/build_data.py            # --stand-in: the calibration stand-in
(cd rl_demo && ../local/rldemo-venv/bin/python -I test_app.py --workers 8 --log logs/test_app.log)
bash rl_demo/spacelike/run.sh
(cd rl_demo && GRADIO_SSR_MODE=true GRADIO_SERVER_PORT=7871 ../local/rldemo-venv/bin/python app.py) &
uv run --no-project --with playwright==1.55.0 python rl_demo/check_pages.py http://127.0.0.1:7871/ local/rldemo_check
bash rl_demo/stage_space.sh
(cd rl_demo && ../local/rldemo-venv/bin/python -I check_space.py Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-demo --log logs/space_rescore.log)
```

## Deviations from the task

- **CPU time 40 s, not 30 s:** the task lists "CPU and wall time 30 s"; `sandbox_main.py`, whose results the page
  shows, uses 30 s of wall clock and 40 s of CPU. The demo keeps the sandbox's values; with one thread the wall clock
  binds first.
- **Process limit:** the container's pid limit of 64 becomes RLIMIT_NPROC: 64 tasks of the program's own uid with a
  separate user; the app user's current tasks + 64 otherwise (where the user's true task count is higher than what
  `/proc` shows, the program cannot fork at all).
- **Same user:** where the Space does not run the app as root, programs the gate refuses (other than syntax errors)
  are not re-scored; none of the recorded programs so far.
- **"Empty environment":** the program's environment is not empty but fixed and minimal (above): numpy needs the
  one-thread variables to match the sandbox, and `HOME` points into the run folder.

## Licences

Code in this folder: MIT (the repository's [LICENSE](https://github.com/goodboychan/hf-neurips-repro/blob/main/LICENSE)).
The recorded completions were written by Qwen/Qwen3-4B-Instruct-2507 at revision
`cdbee75f17c01a7cc42f958dc650907174af0554` (Apache-2.0). The layer and the classical update in `verifier_core.py`
follow the authors' code of arXiv 2605.05755 (github.com/harris-liang/Transformer-in-context-RL at commit `e9ad857`,
MIT, Copyright (c) 2026 Haodong Liang); the level-L1 instruction states the paper's construction.
