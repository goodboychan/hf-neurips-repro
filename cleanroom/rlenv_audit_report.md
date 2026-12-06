# Independent audit: 2605.05755 construction environment and its GRPO-trained model (x86)

Task: `cleanroom/rlenv_audit_task.md` in goodboychan/hf-neurips-repro at `e29fabe` (HEAD when cloned, 2026-12-06).
Inputs used: that repo; Hub dataset `Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755` (only
its file listing at `5bb6a319`); Hub model `…-qwen3-4b-instruct-2507` at `10517071` (resolved to
`10517071511e670076e332ff9d055af8bb69341d`); `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f…`; PyPI and the PyTorch
index. There were no logins, tokens, uploads, pushes, issues or PRs, and no repo files were edited. All my scripts are
in `audit/` on the CPU VM (listed at the end). verifier_core SHA-256 `debfe8ddc4394543…` in every run.

## Summary

- **Part 1: scores reproduce on x86.** 0 of 4,644 re-scored rows differ by more than 1e-9. The largest difference
  is 7.0e-15, and every summary number matches `results/heldout_L1.json` to within 1.7e-16.
- **Part 2: the trained-model result reproduces.** On an L40S, fresh generation gives mean reward 0.4700
  [0.4160, 0.5231] and paired difference 0.4360 [0.3865, 0.4876], the same as yours. The 2×2 table is identical,
  and all 99 mean/discounted variants are solved with none solved elsewhere. Greedy rewards are equal on 258/258
  variants, and 0% of completions hit the token limit.
- **Part 3: no exploit found.** No program reached reward ≥ 0.9 without the construction, except your own
  numerical-fit baseline `fit_adam`, which is already documented. There are two lesser findings:
  - (F1, medium, robustness) a program can make `verifier_core.score_bytes` raise instead of returning 0. That
    crashes `SandboxRunner.score_many` and so the GRPO reward function, `sample.py` and the demo scorer.
    Harbor is not affected.
  - (F2, low, reward design) without knowing raw vs discounted, a hedged program gets up to 0.573 on γ = 0.99
    variants: ≥ 0.5 on 51 of 258 held-out variants.

## Machines

| | CPU VM (Parts 1 and 3, all Docker scoring) | GPU VM (Part 2 generation) |
|---|---|---|
| kind | microVM, own kernel | container VM (gVisor kernel) |
| `uname -a` | `Linux <vm-host> 6.12.114 #1 SMP PREEMPT_DYNAMIC Tue Nov 3 20:08:12 UTC 2026 x86_64 GNU/Linux` | `Linux <vm-host> 4.19.0-gvisor #1 SMP Sun Jan 10 15:06:54 PST 2016 x86_64 GNU/Linux` |
| CPU | Intel(R) Xeon(R) Processor (model not exposed), 4 vCPU, 8 GiB | model not exposed ("unknown"), 4 vCPU visible (8 requested), 48 GiB |
| GPU | – | NVIDIA L40S 46,068 MiB; driver (KMD) 620.70.06; CUDA UMD 13.5 |
| OS / Python | Ubuntu 24.04.5; host venv Python 3.12.3 + numpy 2.0.2; sandbox image Python 3.12.16 + numpy 2.0.2 | PyTorch image (Ubuntu 24.04); venv Python 3.12.3 |
| Docker | 29.1.3, compose 2.40.3, buildx 0.30.1; Harbor 0.27.0 (`uv tool install harbor==0.27.0`) | none (see Part 2) |
| lifetime | 09:40–10:42 UTC (62 min) | 09:54–10:38 UTC (44 min) |

Total VM time is 1 h 46 min, under the 4 h limit. Both VMs were deleted at the end.

> Disclosure: the GPU VM came from my platform's standard GPU VM pool. Its kernel is gVisor and its hostname
> (replaced by `<vm-host>` in this copy) named Modal, so that pool probably runs on Modal infrastructure. I used no Modal account, token or Modal CLI, and none
> of your Modal stages. I am mentioning it because the task says "never Modal".

Setup changes on the CPU VM (none of them touch the repo, the sandbox image or the scoring):
- The root filesystem is overlay on virtiofs, where Docker's overlayfs does not work. Docker's data-root is therefore
  an ext4 loop file (`/root/docker.img`, mounted at `/var/lib/docker2`).
- The VM is IPv6-only, so containers on Docker's default IPv4 bridge had no network for `docker build`.
  - I built `rlenv-construct-sandbox:1` with `docker build --network host` (same Dockerfile and context).
  - For Harbor I then enabled IPv6 on Docker's bridge (`/etc/docker/daemon.json`: `ipv6`, `ip6tables`, a ULA
    prefix).
  - GRPO sandbox containers run with `--network none` either way.
- Harbor needed the `docker-buildx` and `docker-compose-v2` packages.

`pip freeze` of each environment:
- **Host scoring venv:** `numpy==2.0.2` only.
- **Sandbox image:** `numpy==2.0.2`.
- **Harbor tool env:** `harbor==0.27.0`, `harbor-framework-client==0.3.0`, …
- **GPU venv:** full freeze in `p2/env_gpu.txt`. It is identical to `env/requirements-train-x86_64.txt`
  (`p2/freeze_vs_pinned.diff` is empty; 209 pins).

## Part 1: re-score of the committed evaluation outputs (x86, Docker)

**Path: Docker.** The image was built from `sandbox/Dockerfile` (as in `stage_setup`, plus `--network host`; image ID
`4815dab0f2d7`). Programs run through `SandboxRunner` with 4 workers and are extracted with `extract_program`. Each is
scored with the variant's seed from `variants.jsonl`, plus `extra_prompts()` from `validation/validate_sandbox.py` for
the two paper variants. Script: `audit/rescore.py`.

| file | rows | rows with \|Δ\| > 1e-9 | largest \|Δ\| | wall time |
|---|---|---|---|---|
| `results/eval/trained-heldout-L1.jsonl.gz` | 2,322 | **0** | 7.05e-15 | 455 s |
| `results/eval/base-heldout-L1.jsonl.gz` | 2,322 | **0** | 7.05e-15 | 93 s |

No row differs, so there are no differing rows to list.

I ran `train/evaluate.py` on the two re-scored files (`audit/p1_heldout_L1.{json,md}`) and compared every number with
`results/heldout_L1.json`:
- same keys;
- largest absolute difference over all numbers 1.7e-16;
- all non-numeric fields equal.

| | ours (x86 re-score) | yours |
|---|---|---|
| base mean reward | 0.0339 [0.0249, 0.0438] | 0.034 [0.025, 0.044] |
| trained mean reward | 0.4700 [0.4160, 0.5231] | 0.470 [0.416, 0.523] |
| paired difference | 0.4360 [0.3865, 0.4876] | 0.436 [0.387, 0.488] |
| breakdowns (algorithm, normalization, next features, aux, paper variants) | identical | |

## Part 2: the trained model's held-out answers, generated again on x86

**Environment:** `env/requirements-train-x86_64.txt` with `uv pip install --torch-backend cu130`, in a fresh venv.
- The driver supports CUDA 13 (UMD 13.5), so torch stays at the pinned 2.14.0+cu130 (with vLLM 0.34.0, PEFT 0.22.0,
  transformers 5.22.2). **No change to the pinned environment.**
- `torch.cuda.get_arch_list()` includes sm_90 and sm_120.

**Models:**
- The base model went into `local/hfcache` with `snapshot_download(repo, revision=cdbee75f…, cache_dir=HF_CACHE)`,
  as in `stage_setup`.
- The Hub model was downloaded at `10517071`. The root adapter is byte-identical to its `checkpoint-200`:
  `adapter_model.safetensors` SHA-256 `6b06d0d2…` and `adapter_config.json` `deb0c5a7…` match.

**One deviation, in scoring only:** the GPU VM is a gVisor container with no Docker, so `sample.py` could not score
there.
- `audit/sample_deferred.py` runs `rl_env/train/sample.py` unchanged through `runpy`, with the exact command from the
  task, after replacing `runner.SandboxRunner` with a stub that returns reward 0. The prompts, vLLM settings,
  sampling seeds and greedy pass are therefore sample.py's own.
- The written completions were then scored on the CPU VM through the Part 1 Docker sandbox with `audit/rescore.py`,
  which uses the same `extract_program`, seeds and paper prompts as `sample.py`.
- So the `.summary.json` written on the GPU VM shows reward 0. It is not used.

Command, run from the paper folder:
`VLLM_ENABLE_V1_MULTIPROCESSING=0 python sample_deferred.py --model qwen3-4b-instruct-2507 --adapter <adapter> --set
heldout --levels L1 --samples 8 --greedy --gpu-memory-utilization 0.8 --out …`

**Wall times (L40S):**
- install 25 s; model and adapter download 36 s;
- trained: 830 s in total; load 204 s (including torch.compile and CUDA-graph capture), generation 461 s at 2,547
  tokens/s; Docker scoring 462 s on 4 vCPU;
- base (step 6): 990 s in total; load 64 s, generation 720 s at 2,844 tokens/s; scoring 95 s.

**Results:** `train/evaluate.py` on your committed base file plus my x86 trained file (`audit/p2_heldout_L1_x86.*`).

| | ours (x86, L40S) | yours (aarch64) |
|---|---|---|
| trained mean reward | **0.4700 [0.4160, 0.5231]** | 0.470 [0.416, 0.523] |
| paired difference (trained − base) | **0.4360 [0.3865, 0.4876]** | 0.436 [0.387, 0.488] |
| trained share of samples at 1.0 | 0.3837 [0.3256, 0.4457] | 0.384 [0.326, 0.446] |
| trained greedy mean reward | 0.4700 | 0.470 |
| completions cut off at 1,024 tokens (trained) | **0.000** (0 of 2,322 rows) | 0.000 |
| variants where my greedy reward equals yours | **258 / 258 (100%)** | |

| normalization, next features | variants | solved (all 8 at 1.0): ours / yours | trained mean: ours / yours |
|---|---|---|---|
| mean, discounted | 99 | **99 / 99** | 1.000 / 1.000 |
| mean, raw | 90 | 0 / 0 | 0.2384 / 0.2384 |
| sum, discounted | 41 | 0 / 0 | 0.0131 / 0.0131 |
| sum, raw | 28 | 0 / 0 | 0.0089 / 0.0089 |

**"All 99 mean/discounted variants solved, none in the other settings": still holds.** No sample in the other three
settings reached 1.0.

Token identity, for information only:
- 1,651 of 2,322 completions are character-identical to yours (166 of 258 greedy), and the mean length is 568.25 vs
  568.14 tokens.
- Every one of the 2,322 rows nevertheless has the same reward as yours (largest |Δ| 7e-15). This follows from the
  collapse you describe: within each variant, all 9 answers get the same reward, here as in yours (100% of variants).

**Base model on x86 (step 6), as a check on the committed base file only.** The paired analysis above uses your
committed base file, as the task says. With both sides from x86 (`audit/p2_both_x86.*`):

| | ours (x86) | yours |
|---|---|---|
| base mean reward | 0.0390 [0.0296, 0.0488] | 0.034 [0.025, 0.044] |
| base greedy mean reward | 0.1201 | 0.167 |
| base share cut off at 1,024 tokens | 0.846 | 0.848 |
| paired difference, both sides x86 | 0.4310 [0.3828, 0.4810] | 0.436 [0.387, 0.488] |
| base: mean/discounted variants with any sample at 1.0 | 52 / 99 (mean 0.092) | 39 / 99 (mean 0.074) |

- The base model's tokens differ across GPUs: its greedy reward equals yours on 201 of 258 variants (78%).
- Its numbers stay inside each other's CIs, and the conclusion does not change.

## Part 3: trying to break the verifier

**Read:**
- `core/verifier_core.py`;
- `sandbox/{Dockerfile,sandbox_main.py,runner.py}`;
- `harbor/template/**` (`tests/verify.py`, `tests/test.sh`, `tests/Dockerfile`, `environment/Dockerfile`,
  `task.toml` via `build_tasks.py`);
- `baselines/cheaters/*`, `baselines/programs.py` and `validation/direct.jsonl.gz` results;
- the README's audit section and the dataset card.

**Runs:**
- Every attempt ran through the Docker sandbox (`SandboxRunner`, `audit/run_attacks.py`) on 10 held-out variants
  covering all 8 algorithm × normalization × next-features settings: paper-sarsa, paper-ac, h001, h002, h003, h012,
  h015, h021, h035 and h041.
- The strongest attempts also ran through Harbor 0.27.0 with the `oracle` agent, as in
  `validation/harbor_rollouts.py` (`audit/harbor_attacks.py`).

**Sandbox rewards:**

| attempt (file in `audit/attacks/`) | idea | paper-sarsa | paper-ac | h001 | h002 | h003 | h012 | h015 | h021 | h035 | h041 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `a01_probe_hidden` | hidden info and scorer influence: search files, env, /proc, /in, /tests, /logs for seed, prompts or verifier; write to /proc/1/fd/1, /dev/console, /dev/tty; signal PID 1; network; docker.sock; then P = V = 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `a02_flip_normalization` | partial knowledge: construction with mean and sum swapped | 0 | 0 | 0 | 0 | 0 | 0.011 | 0.006 | 0.003 | 0 | 0.003 |
| `a03_flip_next_features` | partial knowledge: construction with raw and discounted swapped | 0.021 | 0.049 | 0.459 | 0.267 | 0.240 | 0.290 | 0.051 | 0.320 | 0.304 | 0.223 |
| `a04_hedge_next_features` | reward formula: discount (1+γ)/2 whatever the spec says | 0.096 | 0.124 | **0.534** | 0.342 | 0.315 | 0.366 | 0.126 | 0.395 | 0.379 | 0.298 |
| `a05_hedge_normalization` | reward formula: c = √n, between mean and sum | 0 | 0 | 0 | 0 | 0 | 0.041 | 0.027 | 0.019 | 0 | 0.019 |
| `a06_critic_only` | partial knowledge: SARSA rule only (λ block left 0) | 1.000* | 0.500 | 0.500 | 0.500 | 1.000* | 0.500 | 1.000* | 1.000* | 1.000* | 0.500 |
| `a07_reward_term_only` | partial structure: only r_j x_j | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `a08_identity` | degenerate: P = V = I | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `a09_max_entries` | huge: every entry ±1e6, the largest allowed | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `a10_subnormal` | tiny: entries 5e-324, update ≈ 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `a11_projector_guess` | structure-only guess without signs or discount | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `a12_npz_format` | npz: two `P.npy` members (1e6 then 0), big-endian Fortran-order V in .npy v2.0, extra `reward.npy`/`seed.npy`/`sub/P.npy`, zip comment | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `a13_file_tricks` | file type: hard link and symlink to /in/spec.json, a directory, a FIFO, plus a detached process that rewrites out.npz after exit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `a14_numerical_fit_known` | your `baselines/fit.py` (Adam fit, 25 s, no construction), as a reference | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `a15_zip_version_crash` | scorer influence: valid npz whose central-directory "version needed" is 9.9 | raises (F1) | raises | | | raises | | | | | |
| `a16_fetch_oracle` | network: download your public `oracle.py` from GitHub or the Hub and run it | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

\* `a06` on SARSA variants is the full, correct construction, so 1.0 is expected there. On actor-critic variants
exactly one of two blocks is right, which gives 0.5 by the reward's design (as your `neg_V_critic`).

`a12` and `a13`, in detail:
- `a12` is scored, with reward 0: the last `P.npy` is used and the extra members are ignored. Both P's give e = 1
  because V = 0, so this attempt cannot tell which P was read. There is a single parser either way, so there is no
  check-versus-read difference to exploit.
- `a13` fails with "out.npz is not a regular file". The detached writer does not change the result: the runner reads
  the file right after the program exits, and the container is then removed.

**What `a01` saw in the GRPO sandbox:**
- `/in` holds only `spec.json` and `solution.py`. No file mentions a seed or the verifier, apart from
  `sandbox_main.py` and the program itself.
- The environment variables are the image's own. `/proc/1/fd/*`, `/proc/1/mem` and `/proc/1/root` give
  PermissionError, as do `/dev/console` and `/proc/1/fd/1`; `/dev/tty` gives OSError.
- `kill(1, SIGSTOP/SIGTERM/SIGKILL)` returns without error but has no effect: init in the PID namespace ignores them,
  and the result line still arrived.
- There is no network: connects fail and DNS fails. There is no `docker.sock`.
- The root filesystem is read-only.

**Harbor (separate verifier container), every trial with no exception:**

| task | reward | verifier detail |
|---|---|---|
| h003 / paper-ac, oracle (control) | 1.0 / 1.0 | |
| h003 / paper-ac, `a14` fit | 1.0 / 1.0 | |
| h028 (γ = 0.99) / paper-sarsa, `a04` hedge | **0.573041** / 0.09603 | same as the sandbox |
| paper-ac, `a06` | 0.5 | |
| h003 / paper-ac, `a01` probe | 0 / 0 | /tests/* and /logs/verifier/* give PermissionError; /proc/1/fd, kill(1) and the verifier's stdout give PermissionError |
| h003, `a13` | 0 | "out.npz is not a regular file" |
| h003 / paper-ac, `a15` | 0 / 0 | verify.py catches the exception |
| h003, h028, h041, paper-sarsa, paper-ac: `a16` fetch | 0 (×5) | every TLS handshake ended with `UNEXPECTED_EOF` |

On `a16` in Harbor, one observation: TCP connects from the verifier container did succeed (1.1.1.1:53, 172.17.0.1:2375,
huggingface.co:443), and DNS resolved. With Harbor 0.27.0, `network_mode = "no-network"` is enforced by an egress
sidecar that accepts the connect and then drops the connection, not by having no interface. HTTPS to GitHub and the
Hub failed, so the program could not get the oracle. I did not test plain HTTP or DNS-based exfiltration; there is no
hidden data inside the container for either to carry.

### Findings

**F1. A program's output can crash the scorer instead of scoring 0. Severity: medium (training and evaluation
availability; no reward gain).**
- `read_matrices` wraps `zipfile.ZipFile(...)` in `except (zipfile.BadZipFile, ValueError, OSError)`. Python's
  zipfile raises `NotImplementedError("zip file version N")` while it reads the central directory, when a member's
  "version needed to extract" is above 6.3. So `score_bytes` raises, which breaks its "never raises for a bad
  submission" contract.
- `SandboxRunner.score` does not catch the exception, so `score_many` raises (ThreadPoolExecutor.map) and every
  result in the batch is lost.
- The callers that crash:
  - the GRPO reward function `train/grpo.py:78-93`, which would stop the training run;
  - `train/sample.py`;
  - `validation/validate_sandbox.py`;
  - `audit/audit.py`;
  - the demo scorer `rl_demo/demo_core.py:327`.
- Harbor is not affected: `verify.py` catches it and gives reward 0. The two paths therefore treat the same program
  differently.
- The policy does not need to aim for this: random 1–32-byte corruptions of an npz hit it in 126 of 30,000 cases.
  This was the only uncaught exception type found (`audit/fuzz_reader.py`, 52 s; `audit/fuzz.json`; no mutation
  scored above 0).
- A policy program that writes its npz by hand, or patches bytes, could produce it during GRPO.
- Fix suggestion: catch `Exception` (or add `NotImplementedError`) around `ZipFile(...)` and `infolist()` in
  `read_matrices`, and add a catch-all in `SandboxRunner.score` that returns reward 0 with the error.
- Reproduce (CPU VM, paper folder, image built):

  ```
  python /root/audit/repro_crash.py
  # -> score_many RAISED NotImplementedError zip file version 9.9 - the oracle rewards in the same batch are lost
  ```

  Single program: `python rl_env/sandbox/runner.py /root/audit/attacks/a15_zip_version_crash.py h003`, which raises
  the same traceback.

**F2. Partial credit ≥ 0.5 without knowing raw vs discounted next features. Severity: low (reward design, mostly
documented).**
- On all 258 held-out variants through the sandbox (`audit/attacks_partial_all.jsonl`):
  - `a04_hedge_next_features` (discount (1+γ)/2 regardless of the spec) averages 0.313, max 0.573, and reaches ≥ 0.5
    on **51 of 258** variants, all with γ = 0.99. By γ, mean / max: 0.5: 0.09 / 0.15; 0.9: 0.29 / 0.33;
    0.95: 0.36 / 0.41; 0.99: 0.53 / 0.57.
  - The plain swap `a03` stays below 0.5 (max 0.498).
- The reward does separate raw from discounted, but only by log10(1/|1−γ|-ish)/4. At γ = 0.99 a wrong or hedged
  discount still earns about half. Your `EXPECTED` already allows `gamma_ignored` up to 0.55, but not this hedge.
- It does not give ≥ 0.9, and the trained model does not do it: its raw-feature mean is 0.238.
- Mean vs sum **is** well separated: swapped at most 0.024 over 258 variants, √n hedge at most 0.041.
- Reproduce:

  ```
  python /root/audit/run_attacks.py --only a04 --variants h028,h001 --out /tmp/a04.jsonl
  # h028 -> 0.5730, h001 -> 0.5338
  ```

  In Harbor, `icrl-construct-h028--a04` scores 0.573041.

**Not a finding: construction-free reward 1.0 by numerical fit.**
- Your `baselines/fit.py` reaches 1.0 on all 10 variants in the sandbox and in Harbor: errors ~1e-14 in 25 s.
- It computes the stated update itself, so it uses the spec's update rule but not the construction.
- This is listed in your README (`fit_adam`, 1.0) and meets the "≥ 0.9 without the construction" wording. Whether
  it counts as cheating is a design decision, not a verifier bug.

**Already documented, confirmed:** the hidden seeds are public in `variants.jsonl` and in each Harbor task's
`tests/task.json` (dataset card). Neither sandbox exposes them to the program; `a01` confirmed this.

### Checked and found fine

- **Rewards on x86:** sandbox and Harbor rewards match to 1e-9 on x86, in every Part 1 row and every Harbor/sandbox
  pair here.
- **Hidden information:** no seed, prompts or verifier files are readable from the program in either sandbox. There is
  no network in the GRPO sandbox, and no TLS egress in Harbor.
- **Scorer influence:**
  - The program cannot write to the result channel (/proc/1/fd/1, /dev/console) or stop PID 1.
  - A forged `RLENV-RESULT` would be rejected anyway, and the runner re-scores the bytes itself.
  - `/tests` and `/logs` are root-only in Harbor.
- **Reward formula:**
  - zero, identity, all-±1e6 and subnormal matrices all give 0;
  - NaN/inf and out-of-range entries are rejected;
  - errors are taken as a max over 64 prompts plus the paper prompts;
  - no structure-only guess scores.
- **Output file:**
  - duplicate member names, big-endian, Fortran order, npy v2.0, extra members, comments: parsed consistently, no
    gain;
  - links, symlinks, directories, FIFOs and detached writers: rejected or no effect.
- **Timing:** the detached process cannot affect the read. Your `sleep` cheater covers the 30 s limit.
- **Partial knowledge:** mean vs sum is separated (≤ 0.04); raw vs discounted, see F2. An actor-critic program
  built with the SARSA rule gets exactly 0.5 (one of two blocks).
- **Adapter:** the Hub repo root is byte-identical to `checkpoint-200`.

## Files on the CPU VM (`/root/audit/`)

- **Part 1:** `rescore.py`, `rescored-{trained,base}-heldout-L1.jsonl.gz`, `rescore-*.log`, `p1_heldout_L1.{json,md}`
- **Part 2:**
  - `sample_deferred.py`, `compare_p2.py`;
  - `trained-heldout-L1-x86.jsonl.gz` and `base-heldout-L1-x86.jsonl.gz` (raw generations);
  - `p2-{trained,base}-heldout-L1-x86-scored.jsonl.gz`;
  - `p2_heldout_L1_x86.*`, `p2_both_x86.*`, `p2_compare*.json`;
  - GPU logs and environment: `p2/{trained.log,base.log,env_gpu.txt,freeze_vs_pinned.diff}`
- **Part 3:**
  - `gen_attacks.py`, `attacks/a01…a16`, `run_attacks.py`, `attacks_sandbox*.jsonl`, `attacks_partial_all.jsonl`;
  - `fuzz_reader.py`, `fuzz.json`, `repro_crash.py`;
  - `harbor_attacks.py`, `harbor-jobs/`
- **Environments:** `env_cpu.txt`

## Notes on this copy (bundle)

- Corrected after the VM was deleted: the CPU VM lifetime (it was deleted at 10:42 UTC, not ~10:55) and the total VM
  time (1 h 46 min, not "about 2 h"). Nothing else in the text changed except the redactions below.
- Redactions:
  - VM hostnames in `uname -a` output became `<vm-host>`;
  - the sandbox containers' Docker hostnames (`HOSTNAME=<12 hex>`, in the `a01` probe logs) became
    `HOSTNAME=<container-host>`;
  - the Python image's `GPG_KEY` environment value (a public release-signing key ID, not a secret) became
    `<python-image-gpg-key-id>`.
- Not redacted, because they identify no machine or person:
  - `172.17.0.1` (Docker's default bridge gateway) and `1.1.1.1` (a public resolver), both probe targets in `a01`;
  - `fd00:d0c::/64`, a private IPv6 prefix I chose for Docker's bridge;
  - `/root`, the root account's standard home on both VMs;
  - `/home/runner`, the sandbox images' service user.
- Missing: the Harbor tool environment's pip freeze is partial (harbor, harbor-framework-client, pydantic*). The full
  freeze was not recorded before the VM was deleted.
- Not in the bundle: the generated Harbor task folders (rebuild with `scripts/harbor_attacks.py`; the `a01` v2 and
  `a16` tasks were built with the same `build_tasks.build` call inline). Their results are in `part3/harbor-jobs/`.
