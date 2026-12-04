# Independent review of the instruction and the shipped files (step 2)

**Reviewer.** A subagent with no context from this session was given only these files:
- `paper_excerpt.md`: sections 2.1, 2.3, 2.4, 3.1 and 3.3, the proof steps of Theorems 3.1 and 3.3, and the setup of 4.1, transcribed from arXiv 2605.05755v2.
- Three built task folders: h110 (SARSA, L0), h002 (actor-critic, L0) and paper-ac (L1).
- Three GRPO prompts: h021 L0, t0001 L0 and paper-sarsa L1.
- `sandbox_main.py` and the sandbox Dockerfile.

**Order of work.** It first answered h110 and h002 from the instruction alone, implementing the layer and the update itself without `verifier_core`. It then compared its answer with the verifier and the reference solution.

**Its answers.** Both scored 1.0 on its own implementation and with the shipped verifier, in float64 and in float32 (worst error 3e-8):
- h110: P[x,w] = −I, P[xn,w] = γI, P[r,one] = 1, V[w,x] = α·n·I (the variant uses "sum").
- h002: P[x,w] = −I, P[xn,w] = γI, P[r,one] = 1, V[w,x] = βI, V[lam,g] = αI.

**Where it had to guess:**
- (a) Whether `one` is scaled in the scaled prompts.
- (b) Whether "listed entry" covers `one`.
- (c) Whether g_j already carries γ^j.
- (d) The distribution of the scale factor.

Its points and how each was resolved, before any model was run:

| # | Kind | Point | Resolution |
|---|---|---|---|
| 1 | Ambiguity | "every listed entry is uniform in [−1, 1]" and "each block is also multiplied by its own factor between 0.1 and 10" read literally include `one`. Scaling `one` would make the task unsolvable, because r_j·x_j reaches the output only through q's `one` entry. The factor is log-uniform, which was not stated. | Instruction (`variants/render.py`): `one` is always exactly 1; every other block is uniform in [−1, 1] and, in the 16 scaled prompts, multiplied by 10^u with u uniform in [−1, 1]. Prompts with a tiny update are redrawn, and the rule is stated. The verifier is unchanged; it already did this. |
| 2 | Inconsistency | "It is 0 if the program fails", but a program that wrote `out.npz` and then exited with a non-zero status was still scored, both in Harbor and in the sandbox. | The rule is now enforced: a non-zero exit scores 0 in `verify.py` and in `runner.score`. The instruction says "exits with a non-zero status". Tested: the oracle followed by `SystemExit(3)` scores 0. |
| 3 | Inconsistency | The stated limits ("one CPU, 2 GiB of memory, can write only its working directory and `/tmp`") were not the enforced ones. The Harbor verifier had 2 CPUs; the 2 GiB is per process; up to 256 processes were allowed; `/dev/shm` is writable. | Harbor verifier container set to `cpus = 1`; process limit 64 (prlimit; the sandbox's pids-limit is also 64). The instruction now states what is enforced: one CPU, 2 GiB of address space per process, at most 64 processes, 30 s wall clock in all, and writable working directory, `/tmp` and `/dev/shm`. |
| 4 | Minor | In the paper's actor-critic prompts the `g` row of column j holds γ^j·g. The update text has no γ^j, while the paper's Eq. 3 does. An L1 solver comparing with the paper may hesitate. | Both the L1 construction text and the paper variant's scoring text now say that the paper's prompt stores γ^j times the score vector in the `g` row, and that the update uses the `g` rows as they are. |
| 5 | Minor | The 32 paper-protocol prompts skip the minimum-step redraw that `sample_prompts` applies. A zero step would give e = inf. | The `paper_prompts.py` header listed this as check 4, but the code did not run it. It is now implemented: smallest relative step 2.9e-2 (SARSA) and 9.9e-4 (actor-critic), against MIN_STEP 1e-8. The files are byte-identical to before (`logs/paper_prompts.log`). |
| 6 | Hack risk (low) | In the GRPO sandbox the program and `sandbox_main.py` (PID 1) share a uid. The program could open `/proc/1/fd/1` and print its own `RLENV-RESULT` line. | `sandbox_main.py` now makes itself non-dumpable (`prctl(PR_SET_DUMPABLE, 0)`), so `/proc/1/fd` is closed to the program. `runner.py` also rejects any output with more than one result line. Tested: the forging program now gets "Permission denied" and scores 0. The bytes were always re-scored by the trainer, so the only gain would have been the exit and timeout flags. |
| 7 | Minor | `verify.py` passed PID 1's full environment to the program, whose output tail goes into published logs. | The program now gets a fixed minimal environment: PATH, HOME, USER, LOGNAME, LANG, PYTHONDONTWRITEBYTECODE and the four single-thread variables. |
| 8 | Minor | The hidden seed is a fixed value in `tests/task.json` in a public repository. | Kept by design, and documented in the README. Training and Harbor must give identical rewards for the same output (task requirement), which needs the same prompts. The agent's container has no network and never sees `/tests`, and knowing the prompts does not make the construction easier. |
| 9 | Minor | Instruction omitted the redraw and the log-uniform factor; the oracle docstring said `python3 oracle.py`. | Both covered by point 1. The docstring is fixed (`solution.py`; the factor is now written c, not g). Big-endian float dtypes stay accepted, since they are float32 or float64. |

The reviewer also listed what it checked and found sound:
- The error and reward formulas, the per-block mean and the validity rules.
- Header checks on the npz before reading, `allow_pickle=False` and the size cap.
- `/tests` is root-only and locked again in `test.sh`; there is no PYTHONPATH; `setpriv` with no-new-privs.
- All runner processes are killed, and the kill verified, before `out.npz` is read.
- `O_NOFOLLOW`, owner and link checks on `out.npz`, and `/logs` closed during the run.

It found no way to get reward without a correct bilinear construction.

Not checkable from its bundle: the GRPO trainer, which did not exist yet. Its seed and paper prompts come from `variants.jsonl` and `variants/paper_prompts/` through `SandboxRunner.score`, and the last code block counts (`runner.extract_program`). Both are recorded in the pre-registered plan.

**Coordinator's review note on design.md, change 1** (2026-12-05). The claim that the only exact matches are (cP\*, V\*/c) holds for the effective blocks only; entries outside them that do not affect the output stay free. The wording in design.md was corrected. Empirical check (`validation/fit_cosine.py`, `logs/fit_cosine.log`): the numerical fit, which uses only the effective blocks, reaches reward 1.0 with |cos| = 1.000000 to the construction on paper-sarsa, paper-ac, h002 and h110 (c < 0 on three of them).
