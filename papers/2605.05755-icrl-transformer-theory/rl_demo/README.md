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
---

# What the model wrote, and what the verifier made of it (arXiv 2605.05755)

[Paper](https://arxiv.org/abs/2605.05755) ·
[Environment and training (rl_env/)](https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2605.05755-icrl-transformer-theory/rl_env) ·
[Demo source (rl_demo/)](https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2605.05755-icrl-transformer-theory/rl_demo) ·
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
  read from a committed file when the data is built (`records/facts.json`, each fact with its source file).
- **Recorded mode** (the default; CPU, no GPU quota): pick a variant (filters for algorithm, normalization, next
  features and the `aux` block) and see the instruction exactly as the model saw it, then for each model the 8
  samples at temperature 1 and the greedy one, each with its reward, its block errors, whether it was cut off, and
  its program. **Re-score** runs the selected recorded program again on the Space's CPU and scores it with the
  environment's `verifier_core.py`: once with the variant's hidden seed (it must give the recorded reward) and once
  with a fresh seed.
- **Live mode** (ZeroGPU): not yet. It comes after the trained adapter is published (the code is in
  [`live.py`](live.py) and stays off until then; see below).

## Status

| step | state |
|---|---|
| app, data build, test, browser checks | done on **stand-in data** (2026-12-05) |
| held-out data (base and trained) and the walkthrough's result slides | after the evaluation is committed (training runs until about 6 December) |
| Live mode | after the model repository is published |
| Space | created **private** on CPU Basic (2026-12-05); public after the held-out data is in |

**Stand-in data.** Until the trained model's held-out evaluation is committed, the page shows the base model's
calibration samples: 64 *training* variants, 8 samples each at temperature 1, instruction level L1, no greedy sample
([`rl_env/calibration/`](https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2605.05755-icrl-transformer-theory/rl_env/calibration)).
The page says so in the walkthrough (a "stand-in data" label and slides 4-6) and above the variant list. They are
training variants, so they say nothing about held-out performance.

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
  variant.

[`logs/build_data.log`](logs/build_data.log): stand-in data, 64 variants, base mean reward 0.0284
[0.0102, 0.0521], equal to `evaluate.py` on all 64 variants. The held-out path was dry-run with the base file in both
roles (data and `evaluate.py` output in the scratch folder, not committed): equal on all 258 variants and to the
`evaluate.py` JSON.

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
  from the GRPO sandbox, and Live mode stays off. On the stand-in and the base model's held-out data every refused
  program is a syntax error, so every recorded program runs in either mode;
- the interpreter runs with `-I -S` and sees only the standard library and numpy 2.0.2 (a folder with a link to
  numpy, as the sandbox image held numpy only). With `-S` no `.pth` or `sitecustomize` file is read;
- the environment holds only `HOME` and `TMPDIR` (both the run folder), `PATH`, `LANG` and the sandbox image's
  one-thread variables;
- the runner is a child subreaper: when the program ends or is killed at 30 s, every process it left behind (also
  double-forked daemons) comes back to the runner and is killed, then the folder is deleted;
- only the output file comes back (a regular file, not a link, at most 2 MB, opened with `O_NOFOLLOW`), and
  `verifier_core.score_bytes` scores it in the app's process, exactly as `rl_env/sandbox/runner.py` does.

The app prints which mode it found in its start-up log (`rl_demo self-check: ...`) and states it in the page footer.

Every handler of the app takes identifiers (variant, model, sample index), never program text, so the only programs
the Space runs in Recorded mode are the recorded ones.

**Same verifier.** `verifier_core.py`, `render.py` and the paper variants' prompts are copied from `rl_env/` when the
Space is staged ([`stage_space.sh`](stage_space.sh)), and the app refuses to start unless their SHA-256 is that of the
`rl_env/` files of every committed result (`verifier_core.py`
`debfe8ddc43945433528c5ba1b87ecb1cd14434c0332523a64b3dde35fd71fba`).

**Hidden seed reproduces the recorded reward.** [`test_app.py`](test_app.py) re-scores every recorded program with a
closed code block: on the stand-in data 65 of 65 give the recorded result, all bit-identical
([`logs/test_app.log`](logs/test_app.log)), on the aarch64 machine that recorded them. On the Space itself
(x86_64, CPU Basic), [`check_space.py`](check_space.py) re-scored all 65 through the app's `rescore` endpoint: 65 of
65 give the recorded result, 35 bit-identical and 30 equal to 1e-9 (floating-point rounding differs between the two
architectures; the reward shown to three decimals is the same) ([`logs/space_rescore.log`](logs/space_rescore.log)).
The held-out data's programs are checked the same way when they replace the stand-in.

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

Both runs also run the staged Space's own test: the 65 stand-in programs are bit-identical there too. The clean-up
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
`save`/`savez` for the output (which always end in `.npy`/`.npz`). It refuses `eval`/`exec`/`getattr` and similar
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
| base model, calibration L1 (65) | 2 (3.1%) | 0 | syntax errors |
| trained model, held-out L1 | after the evaluation | | |

## Live mode (off until the adapter is published)

[`live.py`](live.py) generates one completion from the base model (pinned revision) or the base model with the
published LoRA adapter (pinned revision, set when the model repository exists), with the training prompt (the chat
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
training environment's versions), `ADAPTER_REPO` and `ADAPTER_REVISION` set in `live.py`, and ZeroGPU hardware for
the Space. The GPU time per run and the quota it uses are measured on the Space and reported here then.

## Browser check

[`check_pages.py`](check_pages.py) (headless Chromium) at 390 and 1366 px: no sideways scroll on the first view, on
each of the 7 slides, with both accordions open, after a re-score and with the Live panel shown (its label present,
its button off while Live is off; Recorded mode comes back after it); the slide buttons, next, pause and the "Skip
to the demo" link work; with `prefers-reduced-motion` the walkthrough starts paused and does not move; no console
errors. Run against the app with server-side rendering on, as on Spaces (`GRADIO_SSR_MODE=true`), and against the
private Space itself (`--hf-auth`): no problem at either width, and the re-score there gives the recorded result.
The Space run lists console errors from Gradio's Space header only: its request for the Space's metadata at
huggingface.co gets 401 (the Space is private, and the check sends the login to the Space's own host only), and
the header code then fails on the missing data. They are to be checked again when the Space is public.

## Files

| file | what it is |
|---|---|
| `app.py` | the Gradio app (walkthrough, Recorded mode, Live mode when it is on) |
| `live.py` | Live mode: one completion on ZeroGPU (off until the adapter is published) |
| `demo_core.py` | data, filters, the instruction, the runner call, `score()` (as `SandboxRunner.score`), the Live gate |
| `run_program.py` | runs one program with the sandbox's limits and returns its output file |
| `walkthrough.py`, `walkthrough/` | the slides (HTML built from `records/facts.json`), their CSS and JS |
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
local/rlenv-train-venv/bin/python -I rl_demo/build_data.py --stand-in   # or without --stand-in for held-out
(cd rl_demo && ../local/rldemo-venv/bin/python test_app.py --log logs/test_app.log)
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
