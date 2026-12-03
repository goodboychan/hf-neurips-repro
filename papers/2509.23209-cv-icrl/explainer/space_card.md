---
title: "CV-ICRL explained: an agent's note to itself"
emoji: 🧭
colorFrom: blue
colorTo: gray
sdk: static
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

An interactive explainer, for readers without a background in reinforcement learning, of the value-token experiment
(Table 11) of *Context Value Informed In-Context Reinforcement Learning* ([arXiv 2509.23209](https://arxiv.org/abs/2509.23209)),
reproduced on our own trained model.

- Full reproduction write-up and verdict: https://huggingface.co/spaces/__SPACE__
- Our trained model: https://huggingface.co/__MODEL__
- Evaluation traces: https://huggingface.co/datasets/__DATASET__
- Source and build scripts: __GITHUB__ (`explainer/`, `scripts/build_explainer.py`, `scripts/check_explainer.py`)
- Agent trace of the Claude Code session that built this page: https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/dd6129c0.jsonl

Every number on the page comes from the committed result files through the build script, and a check script compares
the page and its data with them again. The page is plain HTML and JavaScript: no outside scripts, no tracking.
