---
title: "CV-ICRL explained: an agent's note to itself"
emoji: 🧭
colorFrom: blue
colorTo: gray
sdk: static
models:
- chans/cvicrl-minigrid-seed0
datasets:
- chans/cvicrl-minigrid-table11-repro
tags:
- neurips2026-repro
- paper-2509.23209
- explainer
- reinforcement-learning
pinned: false
license: cc-by-4.0
short_description: Tampering with an RL agent's note to itself, explained
---

# An agent's note to itself

A one-screen interactive explainer of the value token in *Context Value Informed In-Context Reinforcement Learning*
([arXiv 2509.23209](https://arxiv.org/abs/2509.23209)), for readers without a background in reinforcement learning.
The page draws on the evaluation traces of our reproduction of the paper's Table 11. It covers three linked points:
how the note is written back (the highest of the critic's guesses so far), what zeroing or freezing it does to the
score, and what our extra test adds. That test holds the note high from the first move and never updates it, and it
scores as well as normal write-back.

## Why I chose this concept

While reading the paper, I saw its claim that the return decreases dramatically if the value token is set to 0 or frozen. It was also unclear what rule the memo follows. So we measured the maximum of the estimated values for the memo. What we needed to check was whether the memo collected from the evaluation traces is the same as the running max, as described in the paper. The result is verified: all memos collected from the 6 normal traces (3 evaluation seeds × 2 tasks) are exactly the same as the running max. We also found that if we freeze the memo at a high value, the score is similar to the score under normal conditions (0.950 vs 0.942 in SimpleCrossing). On this page, there are options to choose the task, the way the memo is written, and the run. When a value is changed, we can interactively check how the memo is written, the episode score (with the paper's score), and the relationship between the average memo and the score.

## What the page shows

One row of controls: the task (SimpleCrossing or BlockedUnlockPickup), how the note is written (normal, zero,
frozen, or held high) and one of the 20 runs of @@n_steps@@ moves.

Above the controls, a guide of three step buttons walks a first-time reader through the argument. Each step sets the
controls (SimpleCrossing, the run nearest the 20-run averages in all four ways, all moves) and rings the card that
answers it; the controls stay free to use afterwards. **1 Set the note to 0**: the 20-run average score falls, next
to the paper's value. **2 Hold it high**: the note is never updated, yet the score is back at normal. **3 Updates or
level?**: frozen never updates either but sits near one half, and card 3 shows that the note's level sorts the runs,
updated or not. The guide's numbers come from the same build data as the score tiles.

1. **How the note is written.** The written note of the selected run as a line. Behind it, the critic's raw
   guesses as a band, from the lowest to the highest guess in each 10 moves. A dashed line marks the highest note in
   the training data. Under normal, the line rides the top of the band and never goes down. A switch zooms in on the
   first 1,000 moves.
2. **What it does to the score.** Every finished episode of the run as a dot at the move where it ended, with the
   run's average. Cards 1 and 2 share one move position: pointing at either one (or the arrow keys) reads the note,
   the guesses and the last finished episode at that move. Next to them: the 20-run average for the selected way,
   the paper's Table 11 value and the selected run's score.
3. **Is it the updates, or the level?** All 80 runs of the task as dots: each run's average note against its
   average score, with the selected way highlighted. Tapping a dot opens that run in cards 1 and 2.

The earlier six-section walkthrough, with the maze pictures, episode clips and limits in text, is still in this Space
as `walkthrough.html` and is linked from the page.

## Sources

- **Evaluation traces**: dataset [__DATASET__](https://huggingface.co/datasets/__DATASET__) at revision
  `__DATASET_REV__`, files `eval/seed0/<task>/<arm>.npz` (the critic's raw guess and the written note for every move
  of every run). The local copies the page was built from have the same SHA-256 as the files at that revision
  (`check_explainer.py --hub`).
- **Results**: `results/seed0/summary.json` and `results/eval/seed0/<task>/<arm>.json` (per-run scores and episode
  returns) on GitHub.
- **Model**: [__MODEL__](https://huggingface.co/__MODEL__) at revision `__MODEL_REV__`, our epoch-15 checkpoints,
  trained once (seed 0) with the authors' trainer and data. Their SHA-256 match the checkpoint in every evaluation
  arm (`check_explainer.py --hub`).
- **Paper values**: Table 11 of arXiv 2509.23209v2 (mean and population SD over 20 runs).
- **Authors' code and data**: [Bluixe/CV-ICRL](https://github.com/Bluixe/CV-ICRL) at commit
  `8b3b44e85ef652678691dba3c4c0a5912b8f1207`; training data [bluixe/CV-ICRL](https://huggingface.co/datasets/bluixe/CV-ICRL)
  at revision `fefa021a1692670c991f3d63b80412ef2057babc` (CC BY 4.0).
- **This page**: built from GitHub commit [`__COMMIT__`](__COMMIT_URL__) by `scripts/build_explainer.py`.
  `scripts/check_explainer.py` derives every value again from the result files and traces, and asserts each
  statement the page makes about the data.
- Full reproduction, decision rule and verdict: [__SPACE__](https://huggingface.co/spaces/__SPACE__).
- Agent trace of the Claude Code session that built the walkthrough: [chans/neurips26-repro-traces · dd6129c0.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/dd6129c0.jsonl).

## Files

| File | What it is |
|---|---|
| `index.html`, `note.js` | the one-screen page |
| `note_sc.json`, `note_bup.json` | its data, one file per task, loaded when the task is first shown |
| `walkthrough.html`, `app.js`, `data.json`, `img/` | the six-section walkthrough |
| `README.md` | this card |

Plain HTML and JavaScript: no outside scripts, no tracking.

## Limits

- **Our model, not the authors'.** No checkpoint is released. We trained one per task with the authors' code and
  data, then ran their released evaluator. The paper's numbers came from an earlier evaluator version that is not
  public.
- **One training run per task**, as in the paper. How much a second training run would differ is not measured.
- **held high is exploratory.** It is `frozen_final` in our write-up. We added it after the main runs, its level
  is taken from the normal runs' own end state, and it is not part of the verdict. That level, like the normal note
  once it has climbed, lies above every note in the training data.
- **Band, not every guess.** Card 1 draws the lowest and highest guess per 10 moves; the traces hold every move.
  The model reads the note with a short delay (the release evaluator's alignment: the newest written note is not yet
  read by the current move), which the page does not show.
