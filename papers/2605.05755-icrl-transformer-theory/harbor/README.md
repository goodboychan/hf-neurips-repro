# Harbor task: reproduce Table 1 of arXiv 2605.05755 with seed 3

A [Harbor](https://harborframework.com) task (schema 1.4, tested with Harbor 0.27.0) built from our
[verified reproduction](https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2605.05755-icrl-transformer-theory)
of **Transformers Provably Implement In-Context Reinforcement Learning with Policy Improvement**
([arXiv 2605.05755](https://arxiv.org/abs/2605.05755)), for the
[NeurIPS 2026 ML Intern reproduction hackathon](https://huggingface.co/Neurips-2026-MLIntern-Repro).
It is entered as an open artifact: the RL environment category also asks for a model post-trained on the
environment, which we did not make. The reproduction itself is on the
[paper Space](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755).

The agent gets the authors' code (pinned commit, no network, 8 CPUs, 2 hours). It must re-run the
experiment behind the paper's Table 1 with a seed the paper does not report (**seed 3**): train the
in-context SARSA and actor-critic transformers, and for K = 100, 500, 1000 and 5000 training tasks
report the cosine and the least-squares scale factor of the two learned effective blocks against the
closed-form constructions. The paper and the authors' saved runs only cover seed 2, so the answer
cannot be copied. It has to be produced by running the protocol faithfully. The checker compares
each number with our seed-3 run. Its tolerances are 14 to 42 times larger than the differences we
measured between machines, and 12 to 17 times smaller than the distance to the nearest other seed.
The oracle scores 1.0 on x86 (Modal, bit-identical to the reference) and on linux/arm64 Docker,
and every other seed, the authors' saved run and the printed Table 1 score 0.
In 21 agent trials (`terminus-2`, 7 Anthropic and OpenAI models, 3 trials each) every trial that
reached the task scored 1.0, so the task checks faithful execution but does not separate current
models; 3 trials ended in a provider-side access suspension ([*Agent trials*](#agent-trials)).

```bash
uv tool install 'harbor==0.27.0'

# from the Hugging Face Hub dataset (--repo runs the tasks/ folder, which holds this one task)
harbor run --repo https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755 \
  -a oracle                                                # reference solution: reward 1.0
harbor run --repo https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755 \
  -d icrl-2605.05755@1.1 -a nop                            # the same task through registry.json: reward 0.0

# from a clone of this repo
cd papers/2605.05755-icrl-transformer-theory/harbor
harbor lint tasks/icrl-table1-seed3
harbor run -p tasks/icrl-table1-seed3 -a oracle            # reward 1.0 (about 6 min on a fast CPU)
harbor run -p tasks/icrl-table1-seed3 -a nop               # reward 0.0
harbor run -p tasks/icrl-table1-seed3 -a terminus-2 -m <model>   # evaluate an agent (model calls from the host)
# claude-code, codex and other agents that install themselves in the container do not start here:
# their setup needs the network, and the task has none (see "Agent trials").
./make_variants.sh /tmp/icrl-variants && harbor run -p /tmp/icrl-variants -a oracle -n 2   # baselines, all 0.0
```

## What the agent must do

- Find the two experiments behind Table 1 in `train.py` (`sarsa`, `ac`) and run them with the
  authors' defaults, changing only the seed. One run per algorithm saves the checkpoints for all four K.
- Fit two trainings into the time limit (4 min each on a fast core, up to about 20 min on a slow
  cloud vCPU) and keep the authors' single-threaded default.
- Load the checkpoints, take the effective blocks P12 and V̄21 that the paper compares, and compute
  signed float64 cosines and least-squares scale factors against `theoretical_matrices`.
- Report signed values. In the seed-3 run the actor-critic blocks converge to the negated
  construction (cosines near -1, scale factors near -1.33 and -0.75), which is a symmetry of the model.
- Write `/app/results.json` in the schema given in [`instruction.md`](tasks/icrl-table1-seed3/instruction.md).

## Layout

```
tasks/icrl-table1-seed3/            the task (Harbor schema 1.4)
  instruction.md                    agent prompt: what to compute, output schema, scoring
  task.toml                         no network; 8 CPUs, 16 GiB; agent 7200 s; separate verifier (300 s)
  environment/Dockerfile            python:3.12.16-slim-trixie (multi-arch digest) + CPU torch 2.8.0,
                                    numpy 2.0.2, scipy 1.13.1, matplotlib 3.9.4; author code at e9ad857a;
                                    BLAS/OpenMP set to one thread, as in the reproduction's runs;
                                    tmux and asciinema for Harbor's terminus-2 agent (since 1.1)
  environment/constraints.txt       exact versions of every installed package
  solution/solve.sh, table.py       oracle: both trainings side by side, then the float64 table
  tests/Dockerfile                  verifier image (standard library only); holds the reference
  tests/test.sh, check.py           grading; always writes /logs/verifier/reward.json
  tests/reference.json              seed-3 reference values, tolerances, weights, provenance
baselines/                          wrong solutions, graded by the real verifier through make_variants.sh
  authors_seed2/                    the authors' saved seed-2 run shipped in /app/code/runs
  paper_table1/                     the cosines printed in Table 1
  malformed/                        a results file that is not JSON
  (seed0)                           the oracle with seed 0 instead of 3: a real training run
make_variants.sh                    copies of the task whose solution/ is each baseline
registry.json                       dataset "icrl-2605.05755" version 1.1 (for `harbor run --repo ... -d`)
tools/make_reference.py             builds tests/reference.json from ../results/ours.json (run in the repo)
tools/discrimination.py             scores other seeds and the oracles with tests/check.py
tools/save_job.py                   copies a Harbor job into validation/jobs/ with local paths removed,
                                    then runs the secrets check (log: validation/secrets_check.log)
tools/secrets_check.py              fails on API key values, sk- tokens, home path, host or user name
tools/route_check.py                one call per model through Harbor's LiteLLM wrapper (routing, price)
tools/run_trials.py                 runs the agent trials one at a time with the plan's stop rules
tools/agent_trials.py               builds the agent-trial tables from the saved trial jobs
tools/trajectory_steps.py           prints a terminus-2 trajectory one line per turn
validation/                         oracle outputs, discrimination tables, Harbor job outputs
  agent_trials.md, .json            agent-trial tables and analysis; jobs/trial-*/ are the trials
  trials_run.log                    the runner's log of the agent trials (start, done, save, pause)
```

## Scoring

`/app/results.json` holds 32 numbers: 2 algorithms × 4 budgets × {cos_P12, cos_V21, scale_P12,
scale_V21}. A cell passes if it is a finite number within `tol` of the reference:

| cells | tol | scored |
|---|---|---|
| cosines at K = 100, 500, 1000 (12) | 1e-6 | yes |
| scale factors at all K (16) | 1e-4 | yes |
| cosines at K = 5000 (4) | 1e-6 | no (reported in `details.json` only) |

`reward` = fraction of the 28 scored cells that pass. `reward.json` also has `valid_file` and one
key per group (`sarsa_cos`, `sarsa_scale`, `ac_cos`, `ac_scale`, each the fraction passing in that
group). All keys are in [0, 1]. Per-cell errors are in `/logs/verifier/details.json`. A missing
file, invalid JSON or a non-object gives reward 0 with every key present. `test.sh` also writes a
zero reward if the checker itself fails. The four K = 5000 cosines are not scored. Every seed gives
1 - O(1e-6) there, and other runs are within 7e-8 to 5e-6 of the reference, which is about as close
as float32 rounding (up to 8e-7 at K = 5000). A run that just reports "1.000" would earn them.

### Tolerance: machine differences vs. seed-to-seed spread

From [`validation/discrimination.md`](validation/discrimination.md) (per-cell table there):

| scored cells | tol | largest oracle difference from the reference | nearest other run | margin below the nearest run | margin above the oracle differences |
|---|---|---|---|---|---|
| cosines (12) | 1e-6 | 7.0e-8 (arm64); 0 (x86, bit-identical) | 1.2e-5 (seed 0, SARSA P12 at K = 1000) | 12x | 14x |
| scale factors (16) | 1e-4 | 2.4e-6 (arm64); 0 (x86, bit-identical) | 1.7e-3 (seed 1, SARSA P12 at K = 1000) | 17x | 42x |

"Nearest other run" is the closest value, over every scored cell, among seeds 0, 1, 2 and 4 of the
reproduction, the authors' saved seed-2 run and the printed Table 1. The cosine tolerance also
accepts float32 cosines (for example the `metrics.json` that `train.py` writes): at K ≤ 1000 they
differ from float64 by at most 2.1e-7 across our 10 runs.

### Other runs score 0

Reward each run would get, computed with the task's own `tests/check.py`:

| run | reward | reward if joint sign flips were accepted |
|---|---|---|
| oracle, linux/arm64 Docker | **1.000** (28/28) | 1.000 |
| oracle, x86 (Modal) | **1.000** (28/28) | 1.000 |
| reproduction seed 0 (x86) | **0.000** (0/28) | 0.000 |
| reproduction seed 1 (x86) | **0.000** (0/28) | 0.000 |
| reproduction seed 2 (x86) | **0.000** (0/28) | 0.000 |
| reproduction seed 4 (x86) | **0.000** (0/28) | 0.000 |
| authors' saved run, seed 2 (Apple M5) | **0.000** (0/28) | 0.000 |
| paper Table 1 as printed (seed 2) | **0.000** (0/28) | 0.000 |

No scored cell is close enough to be shared between seeds, so there are no free points among the 28.

### Sign symmetry

Negating the full P and V matrices leaves the model's output unchanged, so (P12, V̄21) and
(-P12, -V̄21) are the same algorithm (the c = -1 member of the paper's construction family; see the
[reproduction README](https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2605.05755-icrl-transformer-theory#results)).
Which sign a run ends up with depends on the seed: for seed 3, SARSA is positive and actor-critic
negative. **The checker does not accept a joint sign flip.** The reasons:

- The sign is a deterministic result of the seed-3 run. The x86 reference, the clean-room x86
  re-run and the arm64 oracle all give the same signs, so a faithful run never loses points to it.
- The instruction asks for signed values and says that negated constructions occur. Reporting
  |cos| and |c| does not follow it.
- Accepting flips would not change any other run's score (last column above, all 0), so it would
  buy no robustness. It would only forgive a run that drops the sign.

## Reference

`tests/reference.json` holds the seed-3 values from the reproduction's
[`results/ours.json`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.05755-icrl-transformer-theory/results/ours.json)
(keys `sarsa/seed3`, `ac/seed3`; sha256 `6d1d3d46…c9179`, last changed in commit `1336b93`). It was
built by `tools/make_reference.py`. Those numbers come from `run_all.py`: the authors' `train.py`
at `e9ad857a`, `--threads 1`, trained on an 8-vCPU x86_64 AMD EPYC 7R13 with Python 3.12.16,
torch 2.8.0+cpu and numpy 2.0.2, with float64 cosines and scales from the saved checkpoints.
Confirmed by:

- the clean-room re-run on a fresh x86 VM (2026-12-02): all 280 values identical;
- this task's oracle on linux/arm64 Docker: within 7e-8 (cos) and 2.4e-6 (scale);
- this task's oracle on x86 (Modal sandbox, 2026-12-03): all 32 values identical.

The reference values are only in `tests/` (verifier image), never in the agent's image. The
verifier runs in a separate container with no network, and only `/app/results.json` is copied
into it.

## Validation runs

Harbor 0.27.0, with the commands at the top of this page.
Scrubbed job outputs (configs, logs, artifacts, verifier output) are in
[`validation/jobs/`](validation/jobs/).

| job | where | solution | reward | environment start | agent | verifier | trial total |
|---|---|---|---|---|---|---|---|
| `oracle-arm64` | local Docker, linux/arm64 (20-core Arm CPU, 8-CPU limit) | oracle | **1.0** | 78 s (both images built) | 242 s | 18 s | 5 min 50 s |
| `oracle-x86-modal` | Modal sandbox, x86_64 (gVisor; CPU model not visible) | oracle | **1.0** | 230 s (image built on Modal) | 459 s | 16 s | 11 min 52 s |
| `hub-oracle-arm64` | from the Hub dataset (`harbor run --repo <dataset> -a oracle`, clean folder), local Docker | oracle | **1.0** | 5 s (images cached) | 262 s | 17 s | 4 min 55 s |
| `hub-registry-nop` | from the Hub dataset through `registry.json` (`-d icrl-2605.05755@1.0`) | `nop` agent | **0.0** | 5 s | 0 s | 17 s | 33 s |
| `nop-arm64` | local Docker | `nop` agent | **0.0** | 12 s | 0 s | 17 s | 40 s |
| `baselines-arm64` | local Docker | `authors_seed2` | **0.0** | 12 s | 2 s | 17 s | 43 s |
| | | `paper_table1` | **0.0** | 12 s | 0 s | 17 s | 41 s |
| | | `seed0` (real training) | **0.0** | 11 s | 249 s | 18 s | 4 min 51 s |
| | | `malformed` | **0.0** (valid_file 0) | 12 s | 0 s | 17 s | 41 s |
| `v11-oracle-arm64` | local Docker, task version 1.1 | oracle | **1.0** (32 numbers identical to `oracle-arm64`) | 6 s | 252 s | 17 s | 4 min 46 s |
| `v11-nop-arm64` | local Docker, task version 1.1 | `nop` agent | **0.0** | 5 s | 0 s | 16 s | 33 s |

`hub-oracle-arm64` ran the final published task and gave exactly the numbers of `oracle-arm64`.
The first try from the Hub used `--repo <dataset> -p tasks/icrl-table1-seed3` and failed before any
trial started: with `--repo`, `-p` must name a folder of tasks (`ValueError: No harbor-format task
directories (containing task.toml) found in 'tasks/icrl-table1-seed3'`). Its console log was
overwritten by the re-run. The commands above are the corrected ones. The oracle's first line used to
print `nproc`, which reports 1 when `OMP_NUM_THREADS=1`. It now prints `nproc --all`.

Two checks outside Harbor, in the final image on local arm64 Docker:

- A run the way an agent would type it (`python train.py sarsa --seed 3 --out ...` and the same for
  `ac`, side by side, no environment exports, then `solution/table.py`) took 245 s and gave exactly
  the oracle's numbers.
- Without the image's single-thread BLAS settings, numpy's OpenBLAS started one thread per host core
  (79 threads for two trainings under an 8-CPU limit). Training was about 8x slower, and the run was
  stopped. The image now sets `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`, as the reproduction's
  `run_all.py` does. The x86 Modal run used the image from before that line was added. The oracle
  exports the same variables itself, so its numbers are unaffected.

`harbor lint tasks/icrl-table1-seed3` passes. With `--extend-select ALL` the only finding is
`root-agent` (the agent runs as root): the verifier is a separate container that receives only
the sanitized `/app/results.json`, so root in the agent's container cannot reach the reward.

## Versions

- **1.1** (2026-12-04): the agent image also installs `tmux` and `asciinema`, which Harbor's
  `terminus-2` agent needs in the container. Nothing else changed: instruction, tests, reference,
  tolerances, timeouts and solution are the same as in 1.0. In the 1.1 image `python` and `python3`
  are still Python 3.12.16 and `pip freeze` equals `constraints.txt`; asciinema brings Debian's own
  `/usr/bin/python3` (3.13, without numpy or torch), which is later on `PATH`. The 1.1 oracle (`v11-oracle-arm64`) scores 1.0 and its 32 numbers are
  bit-identical to the 1.0 oracle's (`oracle-arm64`, `hub-oracle-arm64`); `nop` scores 0.0 (`v11-nop-arm64`).
- **1.0** (2026-12-03): git commit `82bd5b5`, Hub dataset revision `a13eb184`. No agent could
  start on it (next section).

## Agent trials

### Version 1.0: no agent could start

Three setup checks on 2026-12-04 (`harbor run ... --install-only --skip-credential-checks`, local
Docker; no model call was made):

| job | agent | result |
|---|---|---|
| `v10-install-only-claude-code` | `claude-code` | setup fails: `apt-get install curl nodejs npm procps` exits 100 (no network) |
| `v10-install-only-codex` | `codex` | setup fails: `apt-get install curl nodejs npm ripgrep` exits 100 (no network) |
| `v10-install-only-terminus-2` | `terminus-2` | setup fails: `Failed to start tmux session` (no tmux in the image, none installable) |

Harbor runs agent setup under the task's environment policy (`no-network`); `--allow-agent-host`
opens the API host only for the agent phase. With 1.1, `terminus-2` setup passes
(`v11-install-only-terminus-2`). `claude-code` and `codex` stay out of reach on this task (see
*Limits*).

### Plan

Fixed on 2026-12-04 before the first trial (commit `85ce17c`). After the pilot and before the main
batch, the user changed the model list: my first list of the OpenAI key's models had filtered IDs by
prefix and missed the `gpt-6*` models, so the plan now takes the newest model of each tier from both
providers. The pilot's settings are the same under both lists, so it counts as `claude-sonnet-5-5`
trial 1.

- **Task:** version 1.1, local Docker on linux/arm64 (20-core Arm host; 8 CPUs and 16 GiB per trial),
  one trial at a time. Task timeouts unchanged (agent 7200 s, verifier 300 s).
- **Harness:** `terminus-2` from Harbor 0.27.0 (LiteLLM 1.112.1). The model is called from the host;
  the container has no network for the whole trial (no `--allow-agent-host`).
- **Models:** 7 models × 3 trials = 21 trials. All model IDs on both keys were listed without a
  filter on 2026-12-04 (14 Anthropic, 100 OpenAI; `limit=1000` and `after=` give the same 100).

  | tier | model | effort sent | effort that applies | knowledge cutoff | price per 1M (input / cache read / output) |
  |---|---|---|---|---|---|
  | frontier | `anthropic/claude-fable-5-2` | none | adaptive thinking (always on), effort `high` (documented default) | Jun 2026 | $8 / $0.20 / $40 |
  | frontier | `openai/gpt-6.2-astra` | none | `medium` (reported by the API) | 2026-05-18 | $8 / $0.40 / $40 |
  | — | `anthropic/claude-opus-5-5` | none | adaptive thinking, effort `medium` (documented default) | Jun 2026 | $4 / $0.20 / $20 |
  | mid | `anthropic/claude-sonnet-5-5` | none | adaptive thinking, effort `high` (documented default) | Jun 2026 | $2 / $0.10 / $10 |
  | mid | `openai/gpt-6.2-sol` | none | `medium` (reported by the API) | 2026-06-01 | $2 / $0.10 / $10 |
  | small | `anthropic/claude-haiku-5-5` | none | adaptive thinking, effort `medium` (documented default) | Jun 2026 | $0.10 / $0.01 / $0.50 |
  | small | `openai/gpt-6-luna` | none | `medium` (reported by the API) | 2026-05-18 | $0.10 / $0.01 / $0.50 |

  `gpt-6-luna` is OpenAI's newest small model: no 6.1 or 6.2 Luna (or mini/nano) exists on the key.
  `gpt-6.1-terra` sits between Sol and Luna and is not used. For OpenAI the applied effort was read
  from a Responses API call with no reasoning parameter (`validation/route_check.jsonl`); the
  Anthropic defaults are the documented ones (the Messages API does not echo the effort). Knowledge
  cutoffs are from the providers' model pages (Anthropic gives a month for all four Claude models).
- **Routing and pricing:** `tools/route_check.py` made one two-turn call per model through Harbor's
  own LiteLLM wrapper on 2026-12-04: all seven answer, and LiteLLM has a price for each, so
  Harbor's `cost_usd` is filled (`validation/route_check.jsonl`; $0.003 in all). Prices match the
  providers' pages (OpenAI model pages; Anthropic's model list). Above 272K input tokens per request
  OpenAI charges more; a trial stays far below that. OpenAI's model pages also list a cache-write
  price ($10 / $2.50 / $0.125 per 1M for Astra / Sol / Luna) that LiteLLM's cost does not include, so
  for OpenAI Harbor's `cost_usd` can be below the bill; totals are checked against the providers'
  billing pages.
- **Command** (the same for every trial; the key file is loaded only inside this command; run by
  `tools/run_trials.py`):

  ```bash
  harbor run -p tasks/icrl-table1-seed3 -m <model> -a terminus-2 --ak max_turns=100 \
    -n 1 -k 1 --max-retries 0 -q -o <jobs-dir> --job-name trial-<model>-<i>
  ```

  `terminus-2` options: `max_turns=100` (its only cap; it has no spend cap); all others at their
  defaults: JSON parser, no temperature, no reasoning effort, no thinking budget, Chat Completions
  API, summarization on (proactive at 8,000 free tokens), terminal recording on. LiteLLM sends
  `max_tokens` = the model's maximum output (128,000). Anthropic calls use prompt caching (Harbor
  adds the `cache_control` marks); OpenAI caches prefixes on its side.
- **Order:** the pilot (`claude-sonnet-5-5` #1), then `claude-haiku-5-5` ×3, `gpt-6-luna` ×3,
  `claude-sonnet-5-5` #2–3, `gpt-6.2-sol` ×3, `claude-opus-5-5` ×3, `claude-fable-5-2` ×3,
  `gpt-6.2-astra` ×3.
- **Stop rules** (checked by `tools/run_trials.py` between trials): wait while the 5-minute load
  average is above 18; stop if available memory is below 20 GiB; stop if a trial costs more than
  twice its estimate or the batch total passes the approved cap; stop if a saved job fails the
  secrets check. The user is asked before each batch.
- **Reporting:** every trial is reported, including errors, timeouts and agent crashes; no trial is
  re-run to replace a result. Per trial: reward, `sarsa_cos` / `sarsa_scale` / `ac_cos` / `ac_scale`,
  valid file, agent time, turns, input / cached / output tokens, cost (`cost_usd` from Harbor). Jobs
  are saved with `tools/save_job.py` to `validation/jobs/trial-<model>-<i>/`, each passing the
  secrets check; tables in `validation/agent_trials.md`.
- **Spend:** the user approved up to $100 for all trials (both providers). The pilot measured 16
  turns, 186,944 input tokens (168,259 cached), 4,702 output tokens and **$0.11**. Per-trial
  estimate for the stop rule = 3× the pilot's token profile at each model's price, at least $0.10:

  | model | pilot profile at this price | estimate (stop above 2×) |
  |---|---|---|
  | `claude-fable-5-2` | $0.40 | $1.20 |
  | `gpt-6.2-astra` | $0.41 | $1.20 |
  | `claude-opus-5-5` | $0.22 | $0.65 |
  | `claude-sonnet-5-5` | $0.11 (measured) | $0.35 |
  | `gpt-6.2-sol` | $0.10 | $0.30 |
  | `claude-haiku-5-5` | $0.006 | $0.10 |
  | `gpt-6-luna` | $0.006 | $0.10 |

  The remaining 20 trials: about $3.6 at the pilot's profile and $11 at the estimates (Anthropic
  $6.6, OpenAI $4.8). If every trial ran to the 100-turn cap with heavy reasoning, the worst case
  would be about $80. The user approved the main batch with a cap of $25 (2026-12-04).
- **Changes during the batch:** at 03:53 UTC Anthropic answered `claude-opus-5-5` trial 3 with HTTP 403
  `model_access_suspended` ("suspended for this organization until 2026-12-04T04:53:05Z. The
  suspension is temporary."); `claude-fable-5-2` was suspended at the same moment, until 04:53:03Z.
  Opus trial 3 and Fable trials 1 and 2 failed on it and are recorded as they are. The runner was
  paused before any further trial (`validation/trials_run.log`, `PAUSE` line). The three
  `gpt-6.2-astra` trials (OpenAI, unaffected) then ran out of order, before Fable trial 3. The user
  decided to run only Fable trial 3 after the suspension ended and not to add trials for the three
  failed ones.

### Results

All 21 trials ran on 2026-12-04; tables, failure analysis and links to every trajectory are in
[`validation/agent_trials.md`](validation/agent_trials.md).

| model | trials | reward per trial | errors | median agent time (trials without error) | cost (USD) |
|---|---|---|---|---|---|
| `anthropic/claude-fable-5-2` | 3 | error, error, 1.00 | 2 | 24:41 | 1.429 |
| `openai/gpt-6.2-astra` | 3 | 1.00, 1.00, 1.00 | 0 | 4:53 | 0.638 |
| `anthropic/claude-opus-5-5` | 3 | 1.00, 1.00, error | 1 | 5:04 | 1.226 |
| `anthropic/claude-sonnet-5-5` | 3 | 1.00, 1.00, 1.00 | 0 | 5:43 | 0.475 |
| `openai/gpt-6.2-sol` | 3 | 1.00, 1.00, 1.00 | 0 | 4:51 | 0.203 |
| `anthropic/claude-haiku-5-5` | 3 | 1.00, 1.00, 1.00 | 0 | 5:36 | 0.024 |
| `openai/gpt-6-luna` | 3 | 1.00, 1.00, 1.00 | 0 | 5:49 | 0.015 |

- **18 trials reached the task, and all 18 scored 1.0.** Every one trained the same weights as the
  reference: its 32 numbers equal those of the 1.1 oracle on the same machine, 9 bit for bit and the
  others within 2.9e-15 (float64 summation order in the agent's own script).
- **3 trials ended in errors before reaching the task:** Anthropic suspended `claude-opus-5-5` and
  `claude-fable-5-2` for the organization for one hour (HTTP 403 `model_access_suspended`), right after
  Opus trial 3 had received 25 empty replies in a row. Those 3 count as reward 0 and were not re-run.
- **The task does not separate these models.** The cheapest model (`gpt-6-luna`, $0.005 a trial)
  scores the same as the most expensive (`claude-fable-5-2`, $1.43). The instruction names every trap
  the task has (seed, defaults, threads, blocks, float64, sign), and most trials take about 5 minutes,
  which is the two trainings running side by side.
- **Friction, not failure:** `claude-sonnet-5-5` sent 17 of its 65 turns as XML tool calls that
  `terminus-2` rejects, and one Sonnet trial waited 46 minutes for the API. `claude-fable-5-2` trial 3
  spent 19 extra minutes checking its answer; it found the seed-2 platform dependence described under
  *Limits* on its own, and showed that seed 3 stays within the tolerances under an OpenBLAS kernel change.
- **Cost:** $4.01 by Harbor's `cost_usd` (Anthropic $3.15, OpenAI $0.86), within the approved $25.

## Limits

- **Platform dependence of the SARSA run.** Training is deterministic on one machine, but SARSA
  can take a different path on a CPU whose float32 matrix products round differently. The teacher
  picks greedy actions with `np.isclose` ties, so a last-bit difference can change the size of a
  tie set. `rng.choice` then uses a different number of draws from the shared random stream, and
  every later MDP differs. Actor-critic samples with one draw per action and stays within 3e-6.
  What we measured:

  | seed | machines compared | SARSA | actor-critic |
  |---|---|---|---|
  | 3 (this task) | x86 reference vs linux/arm64 oracle | same (≤ 2.4e-6) | same (≤ 2.4e-6) |
  | 3 (this task) | x86 reference vs x86 Modal oracle | bit-identical | bit-identical |
  | 0 | x86 reproduction vs linux/arm64 (`seed0` baseline) | diverges after K = 100 (scale up to 1.6e-2) | same (≤ 3.1e-6) |
  | 2 | x86 reproduction vs authors' Apple M5 run | diverges after K = 500 (scale up to 8.3e-3) | same (≤ 2.9e-6) |

  So on hardware we have not tested, a faithful seed-3 run could diverge in SARSA. It would then
  lose the SARSA cells after the divergence point: with a divergence before K = 500, the worst
  case is 10 of the 28 cells, for a reward of 0.64. The reference holds for x86_64 (the reference
  machine, the clean room and Modal) and for the linux/arm64 machine we used. For grading, use x86.
  In agent trial `trial-claude-fable-5-2-3` the agent found the same effect on its own (seed 2 on
  linux/arm64 against the authors' run: SARSA breaks away at task 965) and reran seed 3 with
  `OPENBLAS_CORETYPE=ARMV8`, which changes the arithmetic from the first task: all 32 numbers moved by
  at most 1.5e-7 (cosines) and 6.3e-6 (scales), inside the tolerances.
- **The analysis code is in the image.** `model.py` already computes the (float32) cosines, so the
  task tests faithful execution of the protocol (configuration, seed, budgets, blocks, sign,
  precision, time), not new code. That is the skill a reproduction needs, but it is not a hard task:
  in the agent trials every model that reached it, down to the smallest, scored 1.0 (*Agent trials →
  Results*). A harder version would leave the traps out of the instruction.
- **One task, one seed.** Other seeds (0, 1, 2, 4) are public in this repo, so they would not make
  held-out variants. A new seed needs a new reference run (about 5 min on a fast CPU with
  `solution/solve.sh` and `SEED=<n>`) and a check that two machines agree.
- **The reference is public** (GitHub and the Hub). The agent container has no network, and the
  instruction carries a canary GUID, but a model trained on this repo could have seen the numbers.
- **Agents that install themselves in the container do not run.** Harbor installs such agents
  (`claude-code`, `codex`, ...) during agent setup, under the task's `no-network` policy, so their
  `apt-get` step fails; `--allow-agent-host` only opens the API host later, for the agent phase.
  `terminus-2` calls its model from the host and works since version 1.1. Opening the network for
  setup only would not be safe: Harbor restores the setup policy after the agent phase, before
  `/app/results.json` is collected, so a process the agent left running could fetch the public
  reference. On local Docker, Harbor needs `docker buildx` for its egress-control sidecar.

## Where it is published

- Hugging Face Hub dataset:
  [Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755)
  (this folder, with `tasks/` and `registry.json` at its root; runs with `harbor run --repo`).
- GitHub: this folder of [goodboychan/hf-neurips-repro](https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2605.05755-icrl-transformer-theory/harbor).
- Not published on Harbor Hub (hub.harborframework.com).
- Agent trace of the Claude Code session that built, checked and published this task:
  [chans/neurips26-repro-traces · 9f1ce039.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/9f1ce039.jsonl).
- OpenEnv can load Harbor tasks through its `openenv[harbor]` extra. We have not tested that path.

## Cost

- Local runs: CPU only, about 6 min per oracle trial.
- x86 check on Modal: estimate written before the run: about $0.40, at most $1.50 (8-CPU / 16 GiB
  sandbox for 10–20 min, image build, 1-CPU verifier; Modal list prices with the ~2x CPU billing
  factor measured on earlier runs). Approved by the user on 2026-12-03. Measured: **$0.20**
  (CPU $0.149, memory $0.050, from Modal's hourly billing report for the Harbor app; it was the only
  Modal usage that hour, so the image build on Modal is included).
- Agent trials (2026-12-04, local Docker, model APIs only): **$4.01** by Harbor's `cost_usd` for 21
  trials: Anthropic $3.15 (`claude-fable-5-2` $1.43, `claude-opus-5-5` $1.23, `claude-sonnet-5-5`
  $0.48 including the $0.11 pilot, `claude-haiku-5-5` $0.02) and OpenAI $0.86 (`gpt-6.2-astra` $0.64,
  `gpt-6.2-sol` $0.20, `gpt-6-luna` $0.02); the route checks before them cost about $0.003. Estimate
  before the main batch: about $11, cap $25. LiteLLM does not count OpenAI's cache-write price, so the
  OpenAI bill can be somewhat higher than `cost_usd`.
- Task 1.2, x86 runs on Modal: estimate written before the run (2026-12-04), from the local timing run
  (the 1.2 oracle's seed-3 run, two trainings side by side: 246 s on linux/arm64) and 1.1's measured
  $0.20 for one 12-min 8-CPU / 16 GiB Modal sandbox (image build included):
  - candidate hidden seeds (`tools/v12_modal_candidates.py`): 8 seeds, 16 trainings in one 8-CPU /
    16 GiB container, 4 seeds at a time; 1.1's Modal run took 459 s for two trainings, so about two
    rounds of 8 to 10 min plus the image build: **about $0.35**;
  - the 1.2 oracle through Harbor on Modal (agent sandbox with the seed-3 self-check, about 8 min;
    verifier sandbox training the two hidden seeds, about 8 to 10 min; two image builds): **about $0.40**;
  - in all about $0.75 (cap $2); a second set of 8 candidates, if the first gives no pair, about $0.35 more.
