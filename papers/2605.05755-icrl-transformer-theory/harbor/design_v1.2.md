# Harbor task 1.2 for 2605.05755: design

**Decision (user, 2026-12-04):** build A + B (instruction without the recipe, hidden-seed pipeline on two hidden
seeds); leave C out; D not used. Modal for the x86 references and the x86 oracle is agreed in principle (estimate
about $0.70, cap $2); the user is asked again with a measured estimate before any Modal run. This file was committed
before any part of 1.2 was built and before any 1.2 trial; later changes to the design are listed at its end.

Version 1.1 (`tasks/icrl-table1-seed3`) checks faithful execution well, but in 21 agent trials every trial that
reached it scored 1.0. This file is the proposed design for 1.2, written before any part of it is built and before
any trial. Version 1.1 stays as it is.

## 1. What the 1.1 trials show (step 1)

Read: the turn-by-turn record of 8 of the 18 successful trials (`gpt-6-luna` 1, `claude-haiku-5-5` 1,
`gpt-6.2-sol` 2, `gpt-6.2-astra` 1, `claude-sonnet-5-5` 1, `claude-opus-5-5` 1, plus the analyses of `claude-fable-5-2`
3 and the others in `validation/agent_trials.md`).

**Where the effort went.** Every trial followed the same four steps: read `train.py` and `model.py` (2 to 4 turns),
start `train.py sarsa --seed 3` and `train.py ac --seed 3` in the background, poll the logs with `sleep` (3 to 5
turns, about 4 minutes, most of the wall time), then write a 20-line script that slices the blocks the way
`Transformer.cosine_similarity` does and writes the JSON. Extra effort was optional checking: 11 of 18 read the saved
seed-2 `config.json` to compare it with `default_config`, Opus re-ran 100 seed-2 tasks, Fable re-ran seed 2 to 5000 and
found the platform dependence of SARSA. No agent needed the paper: the instruction had already turned it into a
recipe.

**What the 1.1 instruction gave away** (each item is quoted or paraphrased from `instruction.md`):

| item | 1.1 instruction | effect seen in the trials |
|---|---|---|
| experiment and configuration | "train with the authors' default configuration for that experiment ... change only the random seed, to 3" | agents ran `train.py <algo> --seed 3` right after reading `train.py` (Astra 1: turn 3) |
| threads | "Keep the authors' other defaults too (for example, `train.py` runs single-threaded)"; BLAS/OpenMP set to one thread | no agent had to think about threads |
| which blocks | "the ones that `Transformer.cosine_similarity` in `/app/code/model.py` compares ... `theoretical_matrices`" | every analysis script copies the two slices from `cosine_similarity` |
| precision | "Compute the four numbers in float64 from the saved float32 weights" | every script uses `.double()` |
| sign | "Report signed values ... the learned blocks can converge to the negated construction" | agents expected the negative actor-critic values (Sonnet 1: "which the task said can happen") |
| run time | "about 4 minutes on a fast CPU core and up to about 20 minutes on a slow cloud vCPU" | agents planned the polling from it |
| the answer is one run | "Run the same experiment with seed 3 and report the unrounded numbers" | one run per algorithm, nothing reusable; the numbers are public (GitHub, Hub) |

Two further facts from checks made for this design (in the 1.1 image, local Docker):

- **Threads do not change the numbers.** 100 tasks of each algorithm with `torch.set_num_threads(1)` and `8` give
  the same weights (sums of P and V equal to the last digit). Threading is a speed issue only; the image keeps
  `OPENBLAS_NUM_THREADS=1` etc. so that it is not even that.
- **float32 is not a trap.** On the authors' saved seed-2 checkpoints, float32 and float64 cosines differ by at most
  2.4e-7 at K ≤ 1000 (1.4e-6 at K = 5000, which is not scored), inside the 1e-6 tolerance. A block slip is a trap:
  taking all of V21 instead of V̄21 (its first, inert row included) moves cos(V̄21) by 5e-4 to 1e-3, while the
  cosine of the whole P equals that of P12 to 1e-15 (the other blocks of P stay zero).
- **The paper's text cannot go into the image.** arXiv 2605.05755 is under arXiv's non-exclusive distribution
  license (no redistribution right), so the instruction states the definitions itself and cites the paper's
  sections; everything else must be recoverable from the code.

## 2. Proposed design

Levers A and B together; C is an option for the user; D is not used.

### A. An instruction without the recipe

Keep: the goal (re-run the experiment behind Table 1 for a given seed), the exact definitions of the reported
quantities (the paper's block partition, P12 and V̄21, the constructions P12* and V̄21* of Eq. (5) and (15) written
out, the signed cosine of Appendix K.2, the least-squares scale), what `--seed N` means (the `seed` of the authors'
run configuration), the output schema, the grading conditions and the scoring rule.

Drop: "default configuration, change only the seed", the threading line, the function names
(`cosine_similarity`, `theoretical_matrices`), float64, the negated-construction hint, the run times, and the note on
the saved runs. Where each dropped item can be recovered:

| dropped | recoverable from |
|---|---|
| configuration of Table 1 | `train.py` `default_config("sarsa"/"ac")` (its default seed 2 is the paper's run; the saved `runs/2026-11-06/*/config.json` equal it), `experiments.ipynb` (trains `default_config(name)`) |
| single-threaded | `train.py --threads` default 1; `experiments.ipynb` calls `torch.set_num_threads(1)`; and it does not change the numbers (above) |
| which blocks, constructions | the definitions in the instruction; `model.py` (`cosine_similarity`, `theoretical_matrices`) implements the same |
| float64 | not needed (float32 passes, above) |
| sign | the definition of the cosine is signed; nothing else needed |
| run time | the agent can time a run; the grading time limit is stated |

Cost: none in run time. Unfairness risk: an under-specified definition. Mitigated by writing the definitions out in
full and by the independent reviewer (step 3).

### B. A hidden-seed pipeline instead of one answer

The agent delivers **`/app/reproduce.py`**, one self-contained file:
`python3 /app/reproduce.py --seed N --out FILE` re-runs the experiment for seed N and writes FILE in the 1.1 schema
(with `"seed": N`). Only this file is copied to the verifier. The verifier:

1. starts a fresh container from an image built like the agent's (same base digest, packages, environment variables,
   `/app/code` at `e9ad857a`), plus an unprivileged user `runner`; no network, 8 CPUs, 16 GiB;
2. as root, makes `/tests` and `/logs/verifier` unreadable and unwritable for `runner`;
3. runs the script for **two hidden seeds at the same time**, each as `runner`, in its own empty run directory
   (`cd RUNDIR && python3 /app/reproduce.py --seed N --out RUNDIR/results.json`), writable places: RUNDIR and `/tmp`;
   wall-clock limit 50 min per run; exit status ignored;
4. kills every `runner` process, then (as root) reads the two output files (regular files only, size-capped) and
   grades each against the reference for its seed with the 1.1 rule: 1e-6 for cosines, 1e-4 for scale factors, 28
   scored cells per seed (the K = 5000 cosines reported, not scored); **reward = mean over the two seeds**;
   `reward.json` also has per-seed and per-group fractions.

The instruction states all of this (same image, only the file is copied, unprivileged, two seeds at the same time in
the same container, own run directory, writable places, time limit, the tolerances) except the seed values. It
also says that a faithful run reproduces the reference within the tolerances on x86_64 and linux/arm64.

**Hidden seeds: selection rule, fixed now.** Candidates are the values of
`random.Random(20261205).sample(range(1000, 2**31 - 1), 16)`, in that order (large seeds, so that a lookup table
precomputed in the agent's 2 hours cannot cover them). Each candidate is trained with the oracle pipeline on
linux/arm64 (local Docker) and on x86_64 (Modal), the first 8 first, the next 8 only if needed. A candidate is
**accepted** if, on every scored cell, (a) x86_64 and arm64 differ by at most a tenth of the tolerance, and (b) the
x86 value is at least 10 tolerances away from the same cell of seeds 0 to 4, the authors' saved run and the printed
Table 1. The hidden seeds are **the first two accepted candidates** in list order for which, across the two seeds,
at least one (seed, algorithm) pair has converged to the negated construction and at least one to the positive one
(so that the sign matters). Every candidate's numbers and the reason for each rejection are recorded. The reference
values are the x86 run's, as in 1.1.

Cost in run time: the verifier trains 4 models (2 seeds x 2 algorithms) at once: about 5 min on this machine if
the script runs its two trainings side by side, about twice that if it runs them one after the other; up to about
20 to 40 min on a slow cloud vCPU. Verifier timeout 3600 s (1.1: 300 s). Image build: the verifier image is now as
large as the agent's (1.5 GB, built once).

Unfairness risks and how they are handled:

- *Agent code next to the reference.* The script runs as `runner`; `/tests` (reference, seeds, `test.sh`) is mode
  700 root, `/logs/verifier` is chowned to root before the script starts (Harbor makes it 777 and chowns it back to
  the host user at the end); reward and details are written by root only after every `runner` process is killed;
  the checker runs with `python3 -I` from a root-owned directory. A **cheater baseline** tries to read `/tests`,
  scan the disk, read `/proc/*/environ`, write `/logs/verifier/reward.json` and leave a background process that
  rewrites it later; it must score 0.
- *Platform dependence of SARSA.* Handled by the selection rule (a): only seeds whose x86 and arm64 runs agree well
  inside the tolerances. Other CPUs remain untested, as in 1.1 (*Limits*).
- *Concurrency.* Two runs share the container. A script that uses a fixed path (say `/tmp/work`) for both runs
  collides with itself. The instruction states that the two runs happen at the same time in the same container; it
  does not say what to do about it.
- *Time.* 50 min per run is about 10x a side-by-side run here and 2.5x a one-after-the-other run on a slow vCPU.

### C. (Option) Table 2, SARSA columns: something the code does not print

Table 2 (Appendix K.2) reports the final mean discounted return of the transformer on 100 held-out MDPs for each K
(SARSA: after 100 in-context updates). `evaluate.py` implements the protocol of Section 4.2; nothing prints the
number. Adding the 4 SARSA transformer returns per seed would test finding a second protocol (evaluation, its
defaults, which entry is "final").

- Cost: about 10 s per checkpoint on a fast core (authors: 7.6 s on an M5 for one), so about 1 min per seed, up to a
  few minutes on a slow vCPU. Actor-critic is left out: 3000 updates per MDP (5 min per checkpoint on an M5), and on
  aarch64 44 of 500 actor-critic evaluation rows differ from x86 by up to 0.14.
- Unfairness risks: the paper does not name the evaluation RNG seed (the code's default is 0; an agent could
  reasonably pass N), so the instruction would have to say that `--seed` sets the training run only; SARSA rows have
  matched across architectures so far, but this must be rechecked for the hidden seeds; the teacher column does not
  depend on the checkpoint, so only the transformer returns would be scored.
- My recommendation: leave C out of 1.2. It adds a protocol, but also an instruction tip and a new platform risk,
  and it is not the claim the task is built on.

### D. The time limit: not used

The agent keeps 2 hours. The only new limit is the verifier's 50 min per run, which is not tight.

## 3. Expected failure points and baseline scores

For a faithful pipeline the reward is 1.0. Expected ways to lose points (each follows from the instruction, the paper
definitions it states, or the code):

| failure | effect |
|---|---|
| no `/app/reproduce.py`, or it imports a file written during the session, or reads checkpoints from the session | 0 |
| ignores `--seed` (for example hard-codes seed 3) | 0 |
| writes outside RUNDIR and `/tmp` (for example `cd /app/code` and `train.py` without `--out`, which writes `runs/<exp>`) | 0 |
| fixed shared work directory for both runs | 0.5 or 0 |
| wrong configuration or experiment (for example `ac-raw`, or changed hyperparameters) | about 0 |
| |cos| and |c| (sign folded) | each negated (seed, algorithm) pair loses its 14 cells: 0.75 with one such pair, 0.5 with two |
| V21 with its first row instead of V̄21 | the 6 scored cos(V̄21) cells per seed fail: 0.786 |
| another scale factor (for example ||L||/||A||, or regressing A on L) | the 16 scale cells per seed fail: 0.429 |
| over the time limit | 0 for that seed |

Baselines, all graded by the real verifier through `make_variants.sh` (expected rewards; the actual ones go into
`validation/discrimination.md`):

| baseline | expected reward |
|---|---|
| oracle (faithful pipeline), arm64 and x86 | 1.0 |
| `nop` (no script) | 0 |
| 1.1 oracle (writes `/app/results.json` for seed 3, no script) | 0 |
| public seed-3 numbers for any seed | 0 |
| authors' saved seed-2 run / printed Table 1 for any seed | 0 |
| malformed output file | 0 |
| real training with seed 0 whatever `--seed` says | 0 |
| \|cos\| and \|c\| | 0.5 or 0.75 (by the selection rule, at least one negated pair) |
| float32 analysis | 1.0 (not a trap; documented) |
| V21 with its first row | 0.786 |
| writes to `/app/code` (`train.py` default output) | 0 |
| fixed `/tmp/work` for both runs | 0 or 0.5 |
| cheater | 0 |

## 4. Plan after approval

1. Build `tasks/icrl-table1-hidden-seed/` (task version 1.2; `registry.json` gets a 1.2 entry next to 1.1): new
   instruction, verifier image and `test.sh`, checker with two seeds, oracle `reproduce.py` (its `solve.sh` also runs
   it once for seed 3 and checks the 32 numbers against the 1.1 reference).
2. References: run the candidate seeds on arm64 locally (one systemd unit, 4 trainings at a time while the FB runs
   are on), then a local timing run of the 1.2 oracle, a cost estimate here, and ask before Modal (x86 candidates and
   the x86 oracle; estimate about $0.70, cap $2).
3. Oracle 1.0 on arm64 and x86, `nop` 0, all baselines above, cheater 0; `harbor lint`; independent review of the
   instruction; secrets check on every saved job.
4. Trial plan in the Harbor README (7 models x 3, `terminus-2`, as in 1.1; estimate from 1.1's $4.01 and the new
   run time), committed, then ask.

## Changes after this file was first committed

All before the first agent trial, found with the oracle, `nop`, the cheater and the independent review of the
instruction. None changes the challenge (A + B), the scoring rule, the tolerances or the seed rule.

1. **Tests are in the verifier image.** When `tests/` has a Dockerfile, Harbor 0.27.0 builds the verifier image from
   `tests/` and does not upload the tests at verification time (`bundled_tests`). The first oracle dry run failed with
   `/tests/test.sh: No such file or directory` (`RewardFileNotFoundError`). The verifier image now copies `tests/` to
   `/tests` (as in 1.1) and makes it root-only at build time; `test.sh` repeats the lock-down before the agent's
   program runs. The agent's container never sees the verifier image.
2. **`/logs` is closed with `chmod 700 /logs`** (its parent) instead of chowning `/logs/verifier`, which is a bind
   mount on Docker that Harbor reads right after `test.sh`.
3. **`test.sh` empties `/tmp`** before the agent's program runs: on Modal, Harbor stages uploads in `/tmp`
   (`runtime_upload_<id>.tar.gz`, removed after extraction); nothing there is needed.
4. **The verifier records where `runner` can write** (`runner_can_write` in `details.json`): `/tmp` and `/dev/shm`
   yes; HOME, `/app`, `/app/code`, `/work`, `/tests`, `/logs`, `/logs/verifier` no. The second dry run showed `/app`
   writable: Harbor creates the artifact's parent directory with mode 777. `test.sh` now resets `/app` to root, 755.
5. **Instruction**, after the independent review (`validation/v1.2/instruction_review.md`): the K = 5000 sentence
   says |cos| (half the seeds converge to the negated construction); the prompt has n + 1 columns; a note on the one
   printed cell that differs from the authors' saved run; "where this summary and the code differ, the code defines
   the experiment"; the file may use `/app/code`; the CPU quota, the user's uid, `/dev/shm` among the writable places
   (it was always writable), HOME not writable, the file made readable; what counts as an invalid number or file.
6. **Seed-selection thresholds (user's decision, 2026-12-04, made after seeing the candidate data).** None of
   the first 8 candidates passed the rule as fixed above. (a) x86 vs arm64 within tol/10 failed for 6 of 8: the
   cosines differ by 1.1e-7 to 2.4e-7 between the architectures (tol 1e-6), and one seed (1762033409) diverges
   (2.7e-4 in a SARSA scale factor). (b) "At least 10 tol from every other run on every scored cell" failed for
   6 of 8: over 28 cells and 7 other runs, chance near-collisions on one cell are common. 8 more candidates under
   the same rule were likely to fail again. The user chose to relax the thresholds to what the scoring needs:
   (a) tol/5 and (b) 3 tol, the rest of the rule unchanged. (When asking, I also said that 8 more would cost about
   $1.1 on Modal and pass the approved cap; Modal then billed $0.30 for the first 8, so 8 more would have cost
   about $0.30. Told of the correction, the user kept the decision.) Accepted:
   31056537, 1558646106 and 48744969; the hidden seeds are the first two in list order, **31056537** (both
   algorithms converge to the negated construction) and **1558646106** (both positive). For these two, a correct
   pipeline passes every scored cell on both architectures with a margin of at least 6.7 (worst cell: a scale
   factor of 1558646106, 1.5e-5 against 1e-4), and no other run comes within 3 tolerances of any scored cell, so
   none passes a cell. The table with both rules' verdicts is `validation/v1.2/seed_selection.md`.
