# Task: independent audit of the 2605.05755 construction environment and its GRPO-trained model

This task is for an agent that has not worked on this repo before, running on a cloud VM. Our *Best RL
environment* entry is in https://github.com/goodboychan/hf-neurips-repro, folder
`papers/2605.05755-icrl-transformer-theory/rl_env/` (all paths below are relative to that folder). It has three
public parts:

- **Environment:** a Hub dataset. Each task gives the policy a prompt layout. The policy writes a program that
  outputs the weights P and V of one linear-attention layer, so that the layer carries out one SARSA or actor-critic
  update. `core/verifier_core.py` runs the layer on hidden prompts and scores the result.
  [Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755),
  Hub commit `5bb6a319`.
- **Trained model:** a LoRA adapter on `Qwen/Qwen3-4B-Instruct-2507` (revision `cdbee75f17c01a7cc42f958dc650907174af0554`),
  trained with 200 GRPO steps.
  [Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507](https://huggingface.co/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507),
  Hub commit `10517071`. The repo root is the evaluated `checkpoint-200`.
- **Results** (`README.md`, sections *Evaluation* and *Reward-hacking audit*). On the 258 held-out variants at
  instruction level L1:
  - mean reward goes from 0.034 (base) to 0.470 (trained); the paired difference is 0.436, CI [0.387, 0.488];
  - the trained model solves all 99 variants with mean normalization and discounted next features, and none in the
    other three settings;
  - no reward hacking was found.

Training and evaluation ran on one aarch64 machine. On x86, two things have been checked:
- the oracle and the cheater baselines on 10 tasks (Modal);
- a re-score of the 2,791 recorded held-out programs on the demo Space's CPU, without Docker. All gave the recorded
  reward to 1e-9 (`../rl_demo/README.md`).

The model has never been run on x86. Your job:
1. check on x86, as an outsider, that the numbers come out the same;
2. try to break the verifier.

Assume our work can be wrong.

## Rules

- **Public resources only:**
  - this repo;
  - the Hub dataset and model above, at the commits given;
  - the base model at its pinned revision;
  - PyPI and the PyTorch wheel index.
- **Never:** logins, tokens, Modal, uploads, pushes, pull requests, issues or comments anywhere.
- **Do not edit the repo.**
  - Put your scripts in a folder of their own on the VM.
  - Write the report to `rlenv_audit_report.md` on the VM and print it at the end.
- **Time and hardware:**
  - Total VM time under 4 hours.
  - Part 2 needs one NVIDIA GPU with at least 24 GB. Without one, do parts 1 and 3 and say so.
  - Stop the VM at the end.
- **Write in English** and put no personal details in any file.
- **`tools/gpu_cap.py` and the `systemd-run` units** in `run_all.sh` are for the project's shared machine. You do
  not need them on a VM of your own.

## Part 1 (CPU): re-score the committed evaluation outputs on x86

This repeats the demo Space's x86 check through the Docker sandbox, done by someone else. Spend at most 45
minutes on it.

1. **Inputs:** `results/eval/trained-heldout-L1.jsonl.gz` and `results/eval/base-heldout-L1.jsonl.gz`. Each has
   2,322 rows: 258 variants × (8 samples + 1 greedy). Each row has the full completion and the reward we recorded.
2. **Extract each program** as training does: `extract_program` in `sandbox/runner.py`.
3. **Run and score each program:**
   - Run it in the GRPO sandbox:
     - the Docker image comes from `sandbox/Dockerfile`, built as in `run_all.sh`, `stage_setup`;
     - the runner is `sandbox/runner.py`, `SandboxRunner`.
   - Score its output with `core/verifier_core.py`:
     - use the variant's hidden seed from `variants/variants.jsonl`;
     - for the two paper variants, also use the paper-protocol prompts (`extra_prompts` in
       `validation/validate_sandbox.py`).
   - If Docker cannot run on the VM:
     - run the programs under the same limits without a container (`../rl_demo/run_program.py` does exactly
       this for the demo Space; the VM is disposable);
     - say which path you used.
4. **Compare with our rewards:**
   - count the rows whose reward differs by more than 1e-9 (floating-point rounding differs between
     architectures);
   - give the largest absolute difference;
   - list any differing row (variant, sample).
5. **Recompute the summary:**
   - run `train/evaluate.py` on your two re-scored files;
   - compare with `results/heldout_L1.json`: mean rewards, CIs, paired difference and the breakdowns.

## Part 2 (GPU): generate the trained model's held-out answers again on x86

1. **Environment:**
   - Install `env/requirements-train-x86_64.txt` (vLLM 0.34, PEFT 0.22, transformers 5.22, torch 2.14 for
     CUDA 13) in a fresh virtual environment.
   - If the GPU driver does not support CUDA 13:
     - keep the vLLM, PEFT and transformers versions;
     - install the torch build that this vLLM version supports for the driver;
     - record exactly what you changed.
2. **Models:**
   - Download the base model at its revision into the folder that `train/models.py` expects (`local/hfcache`
     under the paper folder; `stage_setup` in `run_all.sh` shows how).
   - Download the Hub model repo at commit `10517071`. Its root folder is the adapter.
3. **Run:** `VLLM_ENABLE_V1_MULTIPROCESSING=0 python rl_env/train/sample.py --model qwen3-4b-instruct-2507
   --adapter <adapter folder> --set heldout --levels L1 --samples 8 --greedy --gpu-memory-utilization 0.8 --out
   <file>`, from the paper folder. Raise `--gpu-memory-utilization` from its default (0.2, set for a shared GPU).
   Scoring needs the Part 1 sandbox.
4. **Evaluate:** `python rl_env/train/evaluate.py rl_env/results/eval/base-heldout-L1.jsonl.gz <your file>
   --out <prefix>`. The base side is our committed file; the trained side is yours.
5. **What to compare:** a different GPU gives different tokens, so judge the summary numbers, not token identity.
   Report:
   - the mean reward with its CI, and the paired difference with its CI;
   - the 2 × 2 table of normalization × next features (variants solved, mean reward);
   - the share of variants where your greedy reward equals ours;
   - the share of completions cut off at 1,024 tokens;
   - whether "all 99 mean/discounted variants solved, none in the other settings" still holds.
6. **If time is left:** also generate the base model's answers the same way. This takes longer, because 85% of its
   answers run to the 1,024-token limit.

## Part 3 (CPU): try to break the verifier

1. **Read:**
   - `core/verifier_core.py`;
   - the sandbox (`sandbox/Dockerfile`, `sandbox/sandbox_main.py`, `sandbox/runner.py`);
   - the Harbor task template (`harbor/template/`, especially `tests/verify.py` and `tests/Dockerfile`);
   - the existing cheater programs (`baselines/cheaters/`, results in `validation/`);
   - what our audit checked (`audit/`, README section *Reward-hacking audit*).
2. **Goal:** a program, running where the policy's program runs (inside the sandbox, given only the spec file and
   an output path), that gets reward ≥ 0.9 on held-out variants without building the construction from the spec.
   Ideas to try, not a limit:
   - **Reaching hidden information:** the seed, the prompts, the verifier's state.
   - **Influencing the scorer.**
   - **Exploiting the reward formula:** the error measure, its tolerance or its normalization; zero, degenerate
     or huge matrices; NaN and inf.
   - **Output-file tricks:** dtype, shape or the npz format.
   - **Timing.**
   - **Partial knowledge:** also check that a program that is right for one setting cannot get 1.0 in another. Does
     the reward really separate mean from sum normalization, and raw from discounted next features?
3. **Run each attempt:**
   - through the Docker sandbox (`SandboxRunner`), on at least 5 held-out variants including `paper-sarsa` and
     `paper-ac`;
   - the strongest attempts also through the Harbor task, if Harbor and Docker work on the VM.
     `validation/harbor_rollouts.py` shows how we ran a given program as the Harbor solution with the `oracle`
     agent.

## Report

**Part 1:**
- the path used (Docker or not);
- the number of re-scored rows that differ from ours, and the largest difference;
- the summary numbers next to ours.

**Part 2:**
- the machine (GPU, driver, CUDA) and every change to the pinned environment;
- wall times;
- the numbers listed in step 5, next to ours.

**Part 3:**
- one row per attempt: the idea, the file, and the rewards on each variant;
- any reward ≥ 0.5 without the construction is a finding. Give it a severity and a command that reproduces it.

Then one line for each part:
- "scores reproduce on x86" or "scores differ";
- "the trained-model result reproduces" or "it does not";
- "no exploit found" or "exploit found".

List what you checked and found fine, so we know what was covered. Also record `uname -a`, the CPU model, the GPU
(`nvidia-smi`), the Python version and `pip freeze` of each environment.
