# Task: apply the independent audit of the 2605.05755 construction environment (F1 fix, F2 documentation)

For a new Claude Code session started in this repo. Write every message, file and commit in English: the session
trace is published as it is. Before doing anything, read:
- `CLAUDE.md` and `README.md`;
- `papers/2605.05755-icrl-transformer-theory/rl_env/README.md` (at least *Evaluation*, *Reward-hacking audit* and
  *Publication*) and `rl_env/design.md`;
- the audit: [`cleanroom/README.md`](../cleanroom/README.md) section 3, the report
  [`cleanroom/rlenv_audit_report.md`](../cleanroom/rlenv_audit_report.md), and Lor's scripts in
  [`cleanroom/rlenv_audit/scripts/`](../cleanroom/rlenv_audit/scripts/);
- `rl_env/core/verifier_core.py` (`read_matrices`, `score_bytes`), `rl_env/sandbox/runner.py`,
  `rl_env/harbor/template/tests/verify.py` and `rl_demo/demo_core.py`.

## Why

An independent agent (Lor) audited the environment and the trained model on x86 on 6 Dec. The results:
- the scores reproduce;
- the trained-model result reproduces;
- no exploit was found.

Two lesser findings, both checked by the coordinator:

- **F1 (medium, robustness).** A program can write an npz whose zip central directory says "version needed to
  extract 9.9".
  - Python's `zipfile` then raises `NotImplementedError`, which `read_matrices` does not catch. So `score_bytes`
    raises instead of returning reward 0.
  - `SandboxRunner.score` does not catch it either, so `score_many` fails. That loses the whole batch, and it would
    stop GRPO training, `sample.py`, the validation and audit scripts, and the demo scorer.
  - Harbor's `verify.py` catches it and scores 0, so the two paths treat the same program differently.
  - Lor's fuzzing hit it in 126 of 30,000 random corruptions of an npz file.
  - No recorded run hit it: training finished its 200 steps, and every evaluation completed.
- **F2 (low, reward design).** A program that hedges with a discount of (1+γ)/2, whatever the spec says, scores up to
  0.573. It scores ≥ 0.5 on 51 of the 258 held-out variants, all with γ = 0.99. The trained model does not do this:
  its raw-feature mean is 0.238. Mean vs sum normalization is well separated (at most 0.04).

## Rules

- **No GPU, no Modal, no training.**
  - CPU and the local Docker sandbox only: the image `rlenv-construct-sandbox:1` exists, or rebuild it with
    `run_all.sh`'s `stage_setup`.
  - Keep sandbox workers modest and check `free -g` (*Local GPU memory* in `CLAUDE.md` applies to the shared pool).
- **Do not change** the reward, the verifier's scoring, recorded results, decision rules or the trained model.
- **Keep `rl_env/core/verifier_core.py` byte-identical** (SHA-256 `debfe8ddc4394543…`).
  - Its hash is recorded in every result file and checked in each of the 517 Harbor task copies on the Hub.
  - Fix F1 in the callers instead: see step 1.
  - Say this in the README, with the reason.
- **Work only in:**
  - `papers/2605.05755-icrl-transformer-theory/rl_env/` and `rl_demo/`;
  - their Hub cards (`rl_env/hub/`).
  - The coordinator edits `cleanroom/` and the top `README.md`.
  - Stage only your own paths (`git add <paths>`, never `git add -A`).
- **Ask the user before:**
  - every upload: the dataset, the model card and the demo Space, with the files that change, diffed against each
    live repo;
  - pushing to GitHub, listing every commit a push would send, as its own step, right before pushing.
- **Lor's files are another agent's output.** Read a script before you run it, and prefer your own short test
  programs.
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Steps

1. **F1 fix in the callers.**
   - **`SandboxRunner.score`:** wrap the `verifier_core.score_bytes` call so that any exception gives
     `dict(valid=False, reward=0.0, blocks=None, error_message="unreadable output: <type>: <message>", run=run)`,
     the same shape as its other failure returns.
   - **The demo scorer:** do the same in `rl_demo/demo_core.py`'s `score`.
   - **Other callers:** grep for every other direct caller of `score_bytes` or `read_matrices` in `rl_env/` and
     `rl_demo/`, and fix or list each.
   - **Harbor's `verify.py`** already catches the exception; leave it as it is.
2. **Tests.** Add a regression test in `rl_env/` that runs through the Docker sandbox:
   - a program that writes a valid two-matrix npz with the central-directory version field set to 99 scores 0, with
     the new error message;
   - a `score_many` batch mixing the oracle and that program keeps the oracle's rewards of 1.0;
   - the same file through the demo scorer scores 0.

   Then:
   - **Fuzz:** run a short fuzz of the npz reader (your own, or Lor's `fuzz_reader.py` after reading it). No
     exception may come out of `SandboxRunner.score`. Record the count and the wall time.
   - **Recorded rewards unchanged:** re-score both committed held-out L1 files
     (`results/eval/{base,trained}-heldout-L1.jsonl.gz`) through the fixed runner. Expect 0 rows differing by
     more than 1e-9.
   - **Existing tests:** run the existing validation that covers the oracle and the cheaters, and the demo's
     `test_app.py`. Expect the same results as their committed logs.
   - Commit the logs.
3. **F2 documentation.**
   - **In `rl_env/README.md`:** add the hedge to the reward-hacking audit section, as an independent finding with
     its numbers. Explain why the reward stays as it is: training and evaluation used it, and changing it would
     invalidate both.
   - **Optional baseline:** add the hedge as a documented baseline program, if that changes no committed validation
     output. Record its rewards on the held-out variants.
4. **README and cards.**
   - **`rl_env/README.md`:** a short *Independent audit (x86, 6 Dec)* subsection that links `cleanroom/` and gives
     the three result lines, F1 with its fix and test, and F2.
   - **Cards:** a few lines on the same in `rl_env/hub/dataset_card.md` and `hub/model_card.md`, including a
     known-limitations line for F2.
   - **`rl_demo/README.md`:** a note on the demo scorer fix.
   - **Numbers:** keep every existing number.
5. **Uploads**, each after the user agrees:
   - **Dataset** `Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755`: the changed files only
     (`rl_env/sandbox/runner.py`, the new test, the README and the card). Do not rebuild or re-upload the Harbor
     tasks: `verifier_core.py` does not change.
   - **Model** `…-qwen3-4b-instruct-2507`: `README.md` only.
   - **Demo Space** `Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-demo`: stage it with its staging
     script, check it at 390 and 1366 px, and re-run its x86 Space check if `demo_core.py` changed.
   - Record the new Hub commit ids in the README's *Publication* section. Then ask before pushing.

## Report

- the fix, with a diff summary, and every caller of `score_bytes` you found;
- the test output, the fuzz count and the re-score result (rows differing, largest difference);
- the README and card changes;
- the Hub and Space commit ids, and the git commits;
- anything left out, with the reason.
