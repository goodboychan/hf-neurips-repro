---
pretty_name: "Reproduction artifacts: synthetic gradients on the MNIST bandit, Table 4 (arXiv 2605.27946)"
license: cc-by-4.0
tags:
- reproducibility
- reinforcement-learning
- contextual-bandits
- neurips2026-repro
- paper-2605.27946
---

# Reproduction artifacts for arXiv 2605.27946

Per-run artifacts from a reproduction of Table 4 (Appendix K.1) of
[Is Backpropagation Optimal? When Synthetic Gradients Improve Sample Efficiency](https://arxiv.org/abs/2605.27946),
made for the NeurIPS 2026 reproduction hackathon in two stages: ML Intern on a Hugging Face T4 (the authors'
48-run sweep and a 21-run follow-up), then Claude Code on Modal (the sweep again on T4, a 40-seed test on CPU
and short re-checks).

**Verdict: falsified (reward part). The gradient-MSE number reproduces but does not show more accurate gradients.**
Over 40 seeds of the authors' code at the
Table 4 settings, a test fixed before the runs (SG lr chosen on seeds 0-9, gap on the held-out seeds 10-39)
puts the paper's reward gap of sgprop over backprop (+0.08 to +0.11 at steps 400-1000) above every 95% upper
bound; sgprop is level with backprop from step 600 on. The gradient-estimation MSE is about 19x lower for
sgprop, as in the paper; on the same runs an estimator that always outputs zero has a lower MSE than both (31x below
sgprop and 440x below backprop at step 1000), so the number reflects how large the estimates are rather than how close
they are to the target (Space, section "What the MSE number measures"; the point was raised by another entry in the
hackathon, [ayodejiades/neurips2026-repro-2605.27946](https://huggingface.co/datasets/ayodejiades/neurips2026-repro-2605.27946)).
Full write-up, tables and re-run commands on the Space.

- Submission Space (scripts, environment, tables, figure, logs, verdict):
  [Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946)
- Code on GitHub: [papers/2605.27946-synthetic-gradients-bandit](https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2605.27946-synthetic-gradients-bandit)
- Author code: [jackyzyb/sgprop](https://github.com/jackyzyb/sgprop) at commit `fb5c6e6dd6909bb61529f6e5f830e03a9f16f91c`
- Agent traces ([chans/neurips26-repro-traces](https://huggingface.co/datasets/chans/neurips26-repro-traces), tool
  calls included):
  [`d031a62d.jsonl`](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/d031a62d.jsonl) (ML Intern: Table 4 sweep and follow-up),
  [`881662ec.jsonl`](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/881662ec.jsonl) (Claude Code: Modal rerun and 40 seeds),
  [`9b21aab5.jsonl`](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/9b21aab5.jsonl) (Claude Code: re-run levels, client 1.7.0 rerun, gap figure),
  [`e6a0339a.jsonl`](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/e6a0339a.jsonl) (Claude Code: pre-registration section, Modal run list),
  [`lor-cleanroom-2026-12-02.jsonl`](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/lor-cleanroom-2026-12-02.jsonl) (another agent: clean-room CPU re-run on a fresh x86 VM),
  [`lor-review-2026-12-03.jsonl`](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/lor-review-2026-12-03.jsonl) (another agent: independent review of the verdict)

## Contents

104 MB in all: `modal/` 86 MB (2,250 files), `ablations/` 15 MB, `results/` 3.6 MB. Download everything, or one
folder with `allow_patterns`:

```python
from huggingface_hub import snapshot_download
path = snapshot_download("chans/sgprop-mnist-bandit-repro", repo_type="dataset", allow_patterns=["results/*"])
```

### `modal/`: the Modal runs (Claude Code)

One folder per sweep, written by
[`modal_app.py`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946/blob/main/modal_app.py)
on the Space. Every run is one call of its `train_run` function: the authors' `ablations/mse/train.py` at the
pinned commit, with the arguments of their `ablations/mse/sweep_sg_lr.sh`, in its own container, writing its
run directory to a Modal Volume in the authors' layout. The folders were copied from the Volume with
`modal volume get` and uploaded unchanged.

- `<sweep>/manifest.jsonl` (one line per run, the authors' manifest format) and `<sweep>/sweep.json`;
- `<sweep>/<variant>/seed_<s>/sg_lr_<lr>/` per run (`backprop/seed_<s>/sg_lr_none/` for backprop):
  `config.json` (the arguments `train.py` saw), `evaluations.csv` (reward and gradient MSE at steps 1, 200,
  ..., 1000), `run.log` (the full output) and `run_meta.json` (command, wall time, hardware, exit status).

| Sweep | Runs | Hardware | What it is |
|---|---|---|---|
| `table4_t4` | 48 | T4 | the authors' Table 4 sweep, seeds 0-2 (run A); all 48 `evaluations.csv` are byte-identical to the HF T4 run below |
| `seeds_cpu2` | 240 | CPU, 1 core, 2 threads | backprop and `sg_same` at five SG lrs, seeds 0-39: the 40-seed test (run B) |
| `seeds_cpu2_plr3e-3` | 200 | CPU, 1 core, 2 threads | `sg_same` at policy lr 3e-3 (the `train.py` default for sgprop) and five SG lrs, seeds 0-39: the open lead of the independent review, compared with run B's backprop rows; excluded (3 Dec) |
| `quick_cpu2` | 20 | CPU | `falsify.sh`: backprop and `sg_same` at SG lr 3e-5, seeds 0-9, on other containers |
| `quick_cpu2_modal170` | 20 | CPU | the same with Modal client 1.7.0; report byte-identical |
| `quick_cpu2_check1206` | 20 | CPU | the same with client 1.7.0 on 6 Dec, the end-to-end test of `falsify.sh`'s PASS/DIFF check: report byte-identical, PASS |
| `probe_t4`, `probe_cpu`, `probe_cpu2` | 4, 4, 2 | T4, CPU | timing probes before runs A and B |

The 40-seed analysis is `scripts/analysis_seeds.py` on the Space, committed with its plan before run B
(GitHub commit `d7f61f5`); its tables are in `results/modal/seeds_cpu2/analysis/` on the Space, and
`scripts/recompute_from_csv.py` recomputes them from the committed per-run rows on a CPU in about 2 s.
The open-lead analysis is `scripts/lead_policy_lr.py` (design committed before its runs, GitHub commit
`2be2a44`), with outputs in `results/modal/seeds_cpu2_plr3e-3/analysis/` on the Space. The always-zero estimator
analysis (`scripts/mse_baseline.py` on the Space, post hoc) reads the `evaluations.csv` files of `seeds_cpu2` and
`table4_t4` from this dataset at revision `043c5a5ed049fd70fa7f783a81f00a91a2f30572`; its per-run files and tables are
in `results/mse_baseline/` on the Space. Every Modal app run with its billed cost: `results/modal/attempts.md` on the Space. Index of all per-run logs
with SHA-256: `logs/modal/RUN_LOGS.md` on the Space.

### The first stage (ML Intern, Hugging Face T4)

- `ablations/mse/results/20261201-062920_mse_sweep/`: the 48 runs of the authors' sweep (seeds 0-2;
  `config.json`, `evaluations.csv` and `run.log` per run). Its `analysis/` folder comes from an
  aggregation run before the sweep finished and is superseded.
- `ablations/mse/analysis_reagg_062920/`: the final aggregation (author summarizer outputs, Table 4 comparison, per-run long CSV).
- `results/diag_20261201-090908/` and `ablations/mse/analysis_diag/`: 21 follow-up runs (entropy
  coefficient 0.0 with seeds 0-2; seeds 3-5 at the sweep settings) and their tables.
- `push_extra/`: the scripts as they ran, the environment freezes and the sweep driver log.
- `REPRODUCTION_REPORT.md`: the report of this first stage (3 and 6 seeds). The 40-seed test above
  supersedes its verdict paragraph; the Space README has the current one.

## License

The files here are released under CC BY 4.0. The authors' code that produced them is under its own license
in [jackyzyb/sgprop](https://github.com/jackyzyb/sgprop).
